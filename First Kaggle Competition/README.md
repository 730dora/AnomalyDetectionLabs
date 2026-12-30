# Unsupervised Anomaly Detection
## Overview
This project is a fully unsupervised anomaly detection on an unlabeled tabular dataset (*data.csv*) which has a rare group of anomalies (roughly 0.1% - 0.2% of all rows).

Now, because no labels are provided and there is no separate training set, all models are fitted on the data itself.

The goal is to assign every row a continuous anomaly score between **0** and **1**, where higher values mean more abnormal points, so that the true anomalies are as close to the top as possible.

The dataset contains *id* plus 37 transformed numeric features (from f01 to f37)


## Methodology
* **`best.py` -> `tmain.csv`**: main 3 model ensemble using 5 pass Iterative PCA, 3 run GMM, K-Means Local PCA, and Quantile PCA + GMM, combined with *RobustScaler*
* **`secondbest.py` -> `newmain.csv`**: similar 3model PCA + GMM ensemble, but using soft GMM clusters for Local PCA, single-run GMMs, and *standardizer* to combine scores
* **`thirdbest.py` -> `submission_sec.csv`**: version combining four detectors: PCA distance, GMM, Isolation Forest, and LOF

### The steps to improvement
Regarding **`submission_sec.csv`**  I started with the main methods PCA distance, GMM, Isolation Forest and LOF inside a 2-pass PCA space to get a solid starting score. 

Then, since all 37 features are numbers with hidden relationships between them, PCA and GMM fit the data better than Isolation Forest or LOF which had to be limited to 6000 rows so it wouldn't run too slowly. I increased Iterative PCA to 5 passes, added **Local PCA** inside clusters to catch subtle anomalies, and added a **Quantile Transform** version to handle skewed features.

Finally, the one that got the best score **tmain.csv**, GMM can give slightly different results depending on its random starting point, so I ran each GMM 3 times (on 70.000 normal rows) and averaged the scores. I also switched Local PCA to `MiniBatchKMeans` which is faster, so I could use 80.000 rows, and swapped `standardizer` for `RobustScaler` so extreme outlier scores wouldn't mess up the combination step.

## Preprocessing and Models in more detail
### Iterative PCA
* **What:** Follows the steps (standardize -> covariance matrix -> `np.linalg.eigh` -> divide by `sqrt(eigvals)` so every PCA direction is on the same scale). It repeats this loop (**2 passes** in the baseline, **5 passes** in the main scripts), each time keeping the closest 99% of points (`clean_mask`) as the "normal" set.
* **Why:** Normal PCA gets pulled off track by extreme outliers, which makes those outliers harder to spot later. Because true anomalies are only around 0.1%–0.2%, excluding the farthest 1% during fitting (contamination = 0.01) while still scoring all 100% of rows giving a safe buffer so all the models learn from clean normal data.

### Global PCA Distance - `thirdbest.py`
* **What:** Measures each point's Euclidean distance from the center of the normal points in the normalized PCA space.
* **Why:** It is a fast, simple way to spot points that are far away from everything else but it treats normal data like one big cloud, so it can miss anomalies hiding in empty gaps between separate groups.

### Gaussian Mixture Model (GMM) in PCA Space - `all scripts`
* **What:** Fits a 12-cluster GMM (`covariance_type="full"`) on normal points in PCA space. Every row is scored with `-gmm.score_samples(X_pca)` (the minus sign is so that unlikely points get higher anomaly scores).
* **Why:** Real data usually has multiple normal groups, not just one cloud so using `full` covariance lets each cluster have its own tilted oval shape and in `best.py`, I average 3 runs (`seeds 7, 8, 9` on 70000 rows) so random starting points don't cause noisy predictions.

### Local PCA on Minor Components - `best.py`, `secondbest.py`
* **What:** Splits the PCA space into clusters using two different cluster counts and averages the two runs and inside each cluster, it runs PCA again (adding a tiny `0.02` to the diagonal so the covariance matrix stays valid) and scores points **only on the smaller PCA directions**, skipping the top 8 big-variation directions.
* **Why:** The first 8 directions mostly represent normal, wide differences across the data, while the smaller directions represent tight patterns that normal points almost always follow thus some anomalies look normal overall, but break these tight local patterns inside their cluster.

### Quantile Transform + Iterative PCA + GMM - `best.py`, `secondbest.py`
* **What:** Uses `QuantileTransformer(output_distribution="normal")` (fitted on 50.000 clean rows) to reshape every raw feature into a smooth bell-curve distribution, then it runs 5-pass Iterative PCA again, keeps only points that look normal in *both* the raw space and the transformed space (`clean_mask & clean_mask2`), and fits a 12-cluster GMM.
* **Why:** PCA and GMM work best when features aren't heavily skewed or full of extreme tails so transforming the features first gives a second, cleaner view of the same data and we catch anomalies that raw-space GMM might miss.

### Isolation Forest & LOF - `thirdbest.py`
* **What:** `IForest(contamination=0.01)` builds random decision trees on 50.000 normal rows (anomalies are easier to isolate in fewer splits). `LocalOutlierFactor(n_neighbors=25, novelty=True)` checks whether a point is in a much sparser area than its 25 nearest neighbors (fitted on 6000 normal rows to keep runtime fast).
* **Why:** They gave good variety to the baseline because they don't assume Gaussian clusters but I left them out of the final ensembles because trees split one feature at a time, which is less effective when features are closely linked, and LOF is too slow to fit on a large chunk of the dataset.

## Combining the scores
Because different models output scores on completely different ranges, they can't be averaged right away so every script combines them in three steps:
1. **Compressing huge spikes (`np.log1p`):** A few extreme anomalies can have massive distance or GMM scores that squash all the other points together when scaling so applying `np.log1p(score - min)` tones down those giant spikes *(but it's not needed for IForest since its scores are already in a small range)*.
2. **Putting scores on the same scale & averaging (`pyod.models.combination.average`):**
   * `thirdbest.py`: Uses `standardizer` and takes an equal average of all 4 models.
   * `secondbest.py`: Uses `standardizer` and a weighted average: `0.40` Raw PCA+GMM, `0.35` Quantile PCA+GMM, `0.25` Local PCA.
   * `best.py`: Uses `RobustScaler` (uses median spread instead of mean/std, so leftover extreme spikes don't throw off the weights) with the same `[0.40, 0.35, 0.25]` weights. This way the two global GMMs get most of the weight, while Local PCA acts as a helper for subtle correlation anomalies.
3. **Final `[0, 1]` range:** `MinMaxScaler` scales the combined score cleanly into `[0, 1]`.


### also:
* No labels or hand-labelling were used. The `id` column is dropped right after loading `data.csv` and only reattached when saving the final CSV.
* Every script uses base seed `seed = 7` (`np.random.seed(7)` for subsampling, and `random_state=7`, `7 + r`, or `7 + i` passed to every randomized model) so results are fully reproducible.