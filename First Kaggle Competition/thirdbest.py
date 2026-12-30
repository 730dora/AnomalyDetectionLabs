import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from pyod.models.iforest import IForest
from pyod.utils.utility import standardizer
from pyod.models.combination import average

seed = 7
np.random.seed(seed)

# load dataset
df = pd.read_csv("data.csv")
ids = df["id"].values
X = df.drop(columns=["id"]).values


# PCA standardize -> covariance -> eigh -> normalize -> distance
# run twice so the farthest 1% of outliers don't mess up the mean and covariance
mask = np.ones(len(X), dtype=bool)
for _ in range(2):
    X_clean, X_std = standardizer(X[mask], X)

    Sigma = (X_clean.T @ X_clean) / len(X_clean)
    eigvals, P = np.linalg.eigh(Sigma)

    # sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    P = P[:, order]

    X_pca = (X_std @ P) / np.sqrt(eigvals + 1e-12)
    centroid = np.mean(X_pca[mask], axis=0)
    scores_pca = np.sqrt(np.sum((X_pca - centroid) ** 2, axis=1))

    # keep the closest 99% as normal points (novelty setup, Lab 1)
    threshold = np.quantile(scores_pca, 0.99)
    mask = scores_pca <= threshold

normal_idx = np.where(mask)[0]
print("normal points:", len(normal_idx))


# GMM on a sample of normal points (finds clusters in PCA space)
idx_gmm = np.random.choice(normal_idx, size=min(50000, len(normal_idx)), replace=False)
gmm = GaussianMixture(n_components=12, random_state=seed)
gmm.fit(X_pca[idx_gmm])
scores_gmm = -gmm.score_samples(X_pca)  # minus sign so higher = more anomalous
print("GMM done")


# Isolation Forest = fast tree-based detector
iforest = IForest(contamination=0.01, random_state=seed)
iforest.fit(X_pca[idx_gmm])
scores_if = iforest.decision_function(X_pca)
print("IForest done")


# LOF novelty=True so we fit on normal points only)
idx_lof = np.random.choice(normal_idx, size=min(6000, len(normal_idx)), replace=False)
lof = LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=-1)
lof.fit(X_pca[idx_lof])
scores_lof = -lof.score_samples(X_pca)
print("LOF done")


# combine all 4 scores
scores_pca_log = np.log1p(scores_pca - scores_pca.min())
scores_gmm_log = np.log1p(scores_gmm - scores_gmm.min())
scores_lof_log = np.log1p(scores_lof - scores_lof.min())

scores_matrix = np.column_stack([scores_pca_log, scores_gmm_log, scores_if, scores_lof_log])
scores_std = standardizer(scores_matrix)
combined = average(scores_std)

final_scores = MinMaxScaler().fit_transform(combined.reshape(-1, 1)).ravel()

sub = pd.DataFrame({"id": ids, "score": final_scores})
sub.to_csv("submission_sec.csv", index=False)