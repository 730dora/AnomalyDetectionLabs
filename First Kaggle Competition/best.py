import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, QuantileTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from pyod.utils.utility import standardizer
from pyod.models.combination import average

seed = 7
np.random.seed(seed)

# load dataset
df = pd.read_csv("data.csv")
ids = df["id"].values
X = df.drop(columns=["id"]).values

# PCA standardize -> covariance -> eigh -> normalize
# runs 5 passes on the closest 99% of points so outliers don't skew the covariance
def iterative_pca(data, n_passes=5):
    mask = np.ones(len(data), dtype=bool)

    for _ in range(n_passes):
        X_clean, X_std = standardizer(data[mask], data)

        Sigma = (X_clean.T @ X_clean) / len(X_clean)
        eigvals, P = np.linalg.eigh(Sigma)

        #eigh returns smallest-to-largest, so flip it
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 1e-12) #stop div by 0 crashout
        P = P[:, order]

        X_pca = (X_std @ P) / np.sqrt(eigvals)
        centroid = np.mean(X_pca[mask], axis=0)

        # update which 99% of points look closest to the normal center
        dist = np.sqrt(np.sum((X_pca - centroid) ** 2, axis=1))
        mask = dist <= np.quantile(dist, 0.99)

    return X_pca, mask


# Iterative PCA on raw features
X_pca, clean_mask = iterative_pca(X, n_passes=5)
clean_idx = np.where(clean_mask)[0]
print("normal points:", len(clean_idx))


# GMM in PCA space (average 3 runs so results are more stable)
gmm_runs = []
for r in range(3):
    idx = np.random.choice(clean_idx, size=min(70000, len(clean_idx)), replace=False)
    gmm = GaussianMixture(n_components=12, covariance_type="full", max_iter=150, random_state=seed + r)
    gmm.fit(X_pca[idx])
    # minus sign flips so weird points get higher scores
    gmm_runs.append(-gmm.score_samples(X_pca))

scores_gmm = np.mean(gmm_runs, axis=0)
print("first model done")


#Local PCA inside K-Means clusters (skipping top 8 high-variance PCs and catch anomalies that break tight local rules)
idx_loc = np.random.choice(clean_idx, size=min(80000, len(clean_idx)), replace=False)
local_runs = []

#average two cluster sizes so the score doesn't depend too heavily on one K
for i, K in enumerate([12, 20]):
    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, n_init=10, random_state=seed + i)
    km.fit(X_pca[idx_loc])

    train_labels = km.predict(X_pca[idx_loc])
    all_labels = km.predict(X_pca)
    run_score = np.zeros(len(X_pca))

    for c in range(K):
        pts = X_pca[idx_loc][train_labels == c]
        in_cluster = all_labels == c
        if len(pts) < 2 or not np.any(in_cluster):
            continue

        # Lab 5 PCA steps inside cluster c (+ small diagonal term so covariance stays invertible)
        mu_c = np.mean(pts, axis=0)
        centered = pts - mu_c
        Sigma_c = (centered.T @ centered) / len(pts) + 0.02 * np.eye(X.shape[1])

        vals_c, P_c = np.linalg.eigh(Sigma_c)
        order_c = np.argsort(vals_c)[::-1]
        vals_c = vals_c[order_c]
        P_c = P_c[:, order_c]

        X_c = ((X_pca[in_cluster] - mu_c) @ P_c) / np.sqrt(vals_c)
        run_score[in_cluster] = np.sqrt(np.sum(X_c[:, 8:] ** 2, axis=1))

    local_runs.append(run_score)

scores_local = np.mean(local_runs, axis=0)
print("second model done")


#Quantile transform to Gaussian + Iterative PCA + GMM (average 3 runs)
idx_qt = np.random.choice(clean_idx, size=min(50000, len(clean_idx)), replace=False)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=50000, random_state=seed)
qt.fit(X[idx_qt])
X_gauss = qt.transform(X)

X_pca2, clean_mask2 = iterative_pca(X_gauss, n_passes=5)
# only fit on rows that looked normal in both the raw and transformed space
clean_idx2 = np.where(clean_mask & clean_mask2)[0]

qt_gmm_runs = []
for r in range(3):
    idx = np.random.choice(clean_idx2, size=min(70000, len(clean_idx2)), replace=False)
    gmm_qt = GaussianMixture(n_components=12, covariance_type="full", max_iter=150, random_state=seed + r)
    gmm_qt.fit(X_pca2[idx])
    qt_gmm_runs.append(-gmm_qt.score_samples(X_pca2))

scores_qt_gmm = np.mean(qt_gmm_runs, axis=0)
print("Model 3 (Quantile PCA + GMM) done")


# combine all 3 scores with RobustScaler + pyod average
# log1p compresses extreme outlier spikes and RobustScaler uses median/IQR so outliers don't skew weights
scores_matrix = np.column_stack([
    np.log1p(scores_gmm - scores_gmm.min()),
    np.log1p(scores_qt_gmm - scores_qt_gmm.min()),
    np.log1p(scores_local - scores_local.min()),
])
scores_scaled = RobustScaler().fit_transform(scores_matrix)
weights = np.array([[0.40, 0.35, 0.25]])
combined = average(scores_scaled, weights)

# scale final scores to [0, 1]
final_scores = MinMaxScaler().fit_transform(combined.reshape(-1, 1)).ravel()

sub = pd.DataFrame({"id": ids, "score": final_scores})
sub.to_csv("tmain.csv", index=False)