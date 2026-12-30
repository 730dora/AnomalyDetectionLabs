import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer
from sklearn.mixture import GaussianMixture
from pyod.utils.utility import standardizer
from pyod.models.combination import average

#fix seed for reproducible subsampling and clustering
seed = 7
np.random.seed(seed)

df = pd.read_csv("data.csv")
ids = df["id"].values
X = df.drop(columns=["id"]).values

#Iterative PCA: standardize -> covariance matrix -> EVD with eigh -> X' = (X @ P) / sqrt(eigvals)
#this runs 5 passes keeping the closest 99% of points so extreme outliers do not distort the covariance matrix
def iterative_pca(data, n_passes=5, contamination=0.01):
    inlier_mask = np.ones(len(data), dtype=bool)

    for _ in range(n_passes):
        #standardize using only the current normal (inlier) points
        X_inliers, X_std = standardizer(data[inlier_mask], data)

        #covariance matrix and eigenvalue decomposition
        Sigma = (X_inliers.T @ X_inliers) / len(X_inliers)
        eigvals, P = np.linalg.eigh(Sigma)

        #sorting eigenvalues and eigenvectors in descending order
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 1e-12)
        P = P[:, order]

        #project and normalize along all principal components
        X_prime = (X_std @ P) / np.sqrt(eigvals)
        centroid = np.mean(X_prime[inlier_mask], axis=0)

        #distance to centroid and quantile threshold to drop top 1% outliers
        dist = np.sqrt(np.sum((X_prime - centroid) ** 2, axis=1))
        threshold = np.quantile(dist, 1.0 - contamination)
        inlier_mask = dist <= threshold

    cum_var = np.cumsum(eigvals) / np.sum(eigvals)
    return X_prime, inlier_mask, cum_var


#Iterative PCA on the raw features
n_major = 8
X_prime, clean_mask, cum_var = iterative_pca(X, n_passes=5, contamination=0.01)
print(f"Raw PCA done (first {n_major} PCs explain {cum_var[n_major - 1] * 100:.1f}% of variance)")

# keeps indices of normal points for novelty-style training
clean_idx = np.where(clean_mask)[0]
sample_size = min(50000, len(clean_idx))


#Gaussian Mixture on the normalized PCA space
sample1 = np.random.choice(clean_idx, size=sample_size, replace=False)
gmm_raw = GaussianMixture(n_components=12, covariance_type="full", max_iter=150, random_state=seed)
gmm_raw.fit(X_prime[sample1])

#higher score means less likely under the normal clusters (more anomalous)
scores_gmm = -gmm_raw.score_samples(X_prime)
print("first done")


#Local PCA inside clusters, scoring deviations along minor PCs
# fit two cluster counts (12 and 20) and average them to reduce clustercount sensitivity
local_runs = []

for i, K in enumerate([12, 20]):
    sample_loc = np.random.choice(clean_idx, size=sample_size, replace=False)

    # reg_covar=0.02 adds a small diagonal term so each cluster's covariance stays invertible
    gmm_loc = GaussianMixture(
        n_components=K,
        covariance_type="full",
        reg_covar=0.02,
        max_iter=150,
        random_state=seed + i,
    )
    gmm_loc.fit(X_prime[sample_loc])

    #soft cluster membership probabilities for every sample
    probs = gmm_loc.predict_proba(X_prime)
    run_score = np.zeros(len(X_prime))

    for c in range(K):
        mu_c = gmm_loc.means_[c]
        Sigma_c = gmm_loc.covariances_[c]

        vals_c, P_c = np.linalg.eigh(Sigma_c)
        order_c = np.argsort(vals_c)[::-1]
        vals_c = np.maximum(vals_c[order_c], 1e-12)
        P_c = P_c[:, order_c]

        X_c = ((X_prime - mu_c) @ P_c) / np.sqrt(vals_c)
        minor_dist = np.sqrt(np.sum(X_c[:, n_major:] ** 2, axis=1))

        # weight each cluster's score by how likely the point belongs to that cluster
        run_score += probs[:, c] * minor_dist

    local_runs.append(run_score)

scores_local = np.mean(local_runs, axis=0)
print("second done")


#map features to a Gaussian distribution, then run Iterative PCA + GMM
sample3 = np.random.choice(clean_idx, size=sample_size, replace=False)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=50000, random_state=seed)
qt.fit(X[sample3])
X_gauss = qt.transform(X)

X_prime2, clean_mask2, _ = iterative_pca(X_gauss, n_passes=5, contamination=0.01)

# now we can train only on points that looked normal in both the raw and transformed spaces
clean_idx2 = np.where(clean_mask & clean_mask2)[0]
sample4 = np.random.choice(clean_idx2, size=min(50000, len(clean_idx2)), replace=False)

gmm_qt = GaussianMixture(n_components=12, covariance_type="full", max_iter=150, random_state=seed)
gmm_qt.fit(X_prime2[sample4])
scores_qt_gmm = -gmm_qt.score_samples(X_prime2)
print("third done")


# combine 3 models
# apply log1p first so extreme outlier spikes don't distort the mean/std during standardization
def log_shift(s):
    return np.log1p(np.maximum(s - np.min(s), 0.0))

scores_matrix = np.column_stack([
    log_shift(scores_gmm),
    log_shift(scores_qt_gmm),
    log_shift(scores_local),
])

scores_std = standardizer(scores_matrix)
weights = np.array([[0.40, 0.35, 0.25]])
combined_scores = average(scores_std, weights)

final_scores = MinMaxScaler().fit_transform(combined_scores.reshape(-1, 1)).ravel()

sub = pd.DataFrame({"id": ids, "score": final_scores})
sub.to_csv("newmain.csv", index=False)
