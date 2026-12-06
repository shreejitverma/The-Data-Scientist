---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [outliers-and-anomalous-values, classification-metrics, pca-in-practice]
est_hours: 3
sources: [Liu Ting and Zhou - Isolation forest - ICDM 2008, Breunig Kriegel Ng and Sander - LOF identifying density-based local outliers - SIGMOD 2000, Scholkopf Platt Shawe-Taylor Smola and Williamson - Estimating the support of a high-dimensional distribution - Neural Computation 2001, Rousseeuw and Van Driessen - A fast algorithm for the minimum covariance determinant estimator - Technometrics 1999, Chandola Banerjee and Kumar - Anomaly detection a survey - ACM Computing Surveys 2009, https://scikit-learn.org/stable/modules/outlier_detection.html]
---

# Anomaly Detection

Anomaly detection ranks records by how unlike the rest they are, usually with few or no labels, so that people can review the strangest first: fraud, intrusions, failing machines, broken pipelines.
Each detector encodes a different idea of "unlike the rest", and choosing one is choosing which anomalies you can find.

## TL;DR

- Detectors output a score; the threshold is a business decision set by review capacity or cost, not by the `contamination` parameter's default.
- Isolation forest isolates points with random splits and flags those isolated quickly; it is fast and a good first try for global outliers in tabular data.
- LOF compares each point's density with its neighbors' and finds local outliers that global methods miss.
- Elliptic envelope (robust Mahalanobis distance) and PCA reconstruction error find points that break the correlation structure, which per-feature rules and tree-based isolation can miss.
- With few labels, evaluate with average precision and precision at your review capacity, and report the uncertainty: ten labeled anomalies measure a detector only roughly.

## Learning objectives

- Distinguish outlier detection, novelty detection and the cleaning-level outlier rules of data wrangling.
- Explain how isolation forest, LOF, one-class SVM, elliptic envelope and reconstruction-based detectors score points.
- Match a detector to the kind of anomaly: global, local, or structural (correlation-breaking).
- Explain masking and why robust covariance estimates fix it.
- Evaluate and threshold detectors with few, biased labels.

## Core concepts

### What counts as an anomaly

| Kind | Example | Typical detector |
| :--- | :--- | :--- |
| Global point anomaly | A transaction 100 times the usual amount | Isolation forest, robust z-scores |
| Local anomaly | A value normal overall but odd for its neighborhood or segment | LOF, per-segment models |
| Structural anomaly | Each feature normal on its own, but the combination is impossible (tall and very light) | Elliptic envelope, PCA or autoencoder reconstruction |
| Contextual anomaly | Normal at noon, abnormal at 3 a.m. | Model the context explicitly; for time series see [Time-Series Anomaly Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md) |
| Collective anomaly | A burst of small logins that is only odd as a group | Aggregate features, sequence models |

Two settings matter for the API:

- **Outlier detection**: the training data is contaminated with the anomalies you want to find; fit and score the same data (`fit_predict`, or LOF's `negative_outlier_factor_`).
- **Novelty detection**: the training data is clean and new data is scored against it (`LocalOutlierFactor(novelty=True)`, `predict` on new rows).

Single-variable rules for cleaning data (z-scores, IQR fences, winsorizing) are covered in [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md); this note is about multivariate, model-based detectors.

### Isolation forest

Isolation forest (Liu, Ting and Zhou 2008) builds trees by picking a random feature and a random split value until every point is alone.
Anomalies are few and different, so random splits separate them early: their average path length $E[h(x)]$ is short.
Path lengths are normalized by $c(n)$, the average path length of an unsuccessful search in a binary search tree built on $n$ points:

$$
c(n) = 2H(n-1) - \frac{2(n-1)}{n}, \qquad s(x, n) = 2^{-E[h(x)]/c(n)},
$$

where $H(i) \approx \ln i + 0.5772$.
A score near 1 means "isolated much faster than average"; a score of 0.5 means typical depth.
Each tree uses a subsample of 256 points by default, which keeps it fast and limits masking by clusters of anomalies.
scikit-learn's `score_samples` returns the negative of $s$, so lower means more anomalous.

Axis-parallel random splits are its weakness: points that violate a correlation between features without being extreme on any single feature take many splits to isolate.

### Local outlier factor

LOF (Breunig et al. 2000) compares a point's local density with the densities of its $k$ neighbors.
With reachability distance $\text{reach}_k(a, b) = \max\{d_k(b), d(a, b)\}$, where $d_k(b)$ is the distance from $b$ to its $k$-th neighbor, the local reachability density of $a$ is the inverse of its mean reachability distance to its neighbors, and

$$
\text{LOF}_k(a) = \frac{1}{k}\sum_{b \in N_k(a)} \frac{\text{lrd}(b)}{\text{lrd}(a)} .
$$

LOF near 1 means "as dense as my neighbors"; well above 1 means "much sparser than my neighbors".
Because the comparison is local, a point slightly off a tight cluster can score higher than a point deep in a loose one.
Choose `n_neighbors` (default 20) larger than the size of any anomaly clump you want to catch, and scale features first.

### One-class SVM

The one-class SVM (Scholkopf et al. 2001) finds a boundary in kernel space that encloses most of the data, with `nu` an upper bound on the fraction of training points outside it.
It handles curved support well but scales as $O(n^2)$ or worse, is sensitive to `gamma` and scaling, and has no natural way to tune either without labels.
`SGDOneClassSVM` with a kernel approximation is the scalable variant.

### Elliptic envelope and masking

For roughly Gaussian data, the Mahalanobis distance $d^2(x) = (x - \mu)^\top \Sigma^{-1}(x - \mu)$ follows a $\chi^2_p$ distribution, which gives a principled cutoff.
It measures distance relative to the correlation structure, so it catches structural anomalies.

The catch is **masking**: if anomalies are in the data used to estimate $\mu$ and $\Sigma$, they inflate the covariance toward themselves and hide.
The minimum covariance determinant (MCD) estimator fits $\mu$ and $\Sigma$ on the subset of points whose covariance has the smallest determinant, ignoring up to half the data; `EllipticEnvelope` and `MinCovDet` use the FAST-MCD algorithm (Rousseeuw and Van Driessen 1999).
The opposite failure, **swamping**, flags normal points because the estimate is distorted; robust estimates reduce both.

> [!info] Covered in depth elsewhere
> Covariance matrices, positive definiteness and what goes wrong with too few observations are in [Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md) in The-Quant-Prep; heavy tails, which break the $\chi^2$ cutoff, are in [Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md).

### Reconstruction-based detectors

Learn a compressed representation of normal data, then score each point by how badly it is reconstructed:

- **PCA**: project onto the top $k$ components and back; the residual $\lVert x - \hat x\rVert^2$ is large for points off the main subspace (see [PCA in Practice](06-PCA-in-Practice.md)).
- **Autoencoders**: the nonlinear version, trained to reconstruct normal data; see [Autoencoders](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md).
- **Density models**: a [Gaussian mixture](05-Gaussian-Mixture-Models-and-EM.md)'s `score_samples` gives $\log p(x)$ directly; its negative, $-\log p(x)$, is the anomaly score.

Train these on data as clean as you can get, or the model learns to reconstruct the anomalies too.

### Choosing a detector

```mermaid
flowchart TD
    A[Tabular data, few or no labels] --> B[Scale features, encode categoricals]
    B --> C{Expect anomalies that break correlations between features?}
    C -- yes --> D[Elliptic envelope with MCD, or PCA reconstruction; autoencoder if nonlinear]
    C -- no --> E{Clusters of very different density?}
    E -- yes --> F[LOF, or per-segment models]
    E -- no --> G[Isolation forest as the fast baseline]
    D --> H[Combine rank-normalized scores if unsure]
    F --> H
    G --> H
    H --> I[Threshold at review capacity; collect feedback labels]
```

Ensembles of rank-normalized scores from different families are robust when you do not know which kind of anomaly to expect.

### The contamination parameter and thresholds

`contamination` sets only where `predict` draws the line between $+1$ and $-1$ (the `offset_`); it does not change the scores or the ranking.
Ignore its default and choose the threshold from operations: if the team can review 40 cases a day, flag the top 40.
If you have costs, the threshold logic of [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) applies once a few labels exist.

### Evaluating with few labels

Anomaly labels are rare, late and biased: you only learn the truth about cases someone investigated.

- Prefer **average precision** and **precision at k** (k = review capacity) to ROC AUC: with 1 percent anomalies, a high ROC AUC can coexist with a review queue full of false alarms.
- **Quantify uncertainty**: with ten labeled anomalies, the AP estimate swings widely between samples (Example 5); bootstrap it.
- **Inject synthetic anomalies** of the kinds you care about to test recall, while remembering that real anomalies may look different.
- **Close the loop**: log reviewer decisions, then use them to choose detectors, set thresholds and eventually train a supervised model, which beats unsupervised scores once labels accumulate (see [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md)).
- **Watch for drift**: a detector fit last quarter flags whatever changed since, which may be a new normal rather than an anomaly.

## Worked examples

All numbers below are computed in [code/anomaly_detection.py](code/anomaly_detection.py).

### Example 1: isolation depth to score

With the default subsample of 256 points, $c(256) = 2(\ln 255 + 0.5772) - 2 \cdot 255/256 \approx 10.24$.
A point isolated at the average depth scores $2^{-1} = 0.5$; a point isolated after 3 splits scores $2^{-3/10.24} \approx 0.82$, a strong anomaly.

### Example 2: anomalies that break correlations

2,000 inliers in 10 dimensions generated from 2 latent factors (so the features are strongly correlated), plus 40 anomalies drawn independently with the same per-feature spread.
The anomalies have the same per-feature spread as the inliers, so a per-feature rule sees them only weakly: the maximum absolute z-score ranks them with ROC AUC about 0.69.
What sets them apart is that each one ignores the correlation structure.

| Detector | ROC AUC | Average precision |
| :--- | :--- | :--- |
| Max absolute z-score (a per-feature rule) | 0.69 | 0.04 |
| Isolation forest | 0.77 | 0.05 |
| One-class SVM | 0.91 | 0.40 |
| PCA reconstruction (2 components) | 0.96 | 0.65 |
| LOF | 0.98 | 0.87 |
| Elliptic envelope | **above 0.99** | **0.96** |

The anomaly rate is 2 percent, so a random ranking has AP about 0.02: isolation forest is barely better than random at the top of its list.
Detectors that model the joint structure (Mahalanobis distance, reconstruction, local density) find these anomalies; per-feature rules and axis-parallel splits cannot.

### Example 3: local outliers

A tight cluster (standard deviation 0.3) and a loose one (standard deviation 3), 500 points each, plus 10 planted points on a ring of radius 1.6 just outside the tight cluster.
The planted points are close to the tight cluster in absolute terms, but five standard deviations from its center.

| Detector | ROC AUC | Average precision | Planted points in its top 10 |
| :--- | :--- | :--- | :--- |
| Elliptic envelope | 0.50 | 0.01 | 0 |
| Isolation forest | 0.91 | 0.06 | 0 |
| LOF | **above 0.99** | **0.68** | **8** |

![Top 10 scores of three detectors on data with local outliers](assets/anomaly-local-outliers.png)

Global detectors spend their top 10 on the edge of the loose cluster, which is far from everything but normal for its own density.
LOF compares each point with its neighbors and puts 8 of the 10 planted points at the top.
The elliptic envelope is the best detector in Example 2 and no better than chance in Example 3 (ROC AUC 0.50), while isolation forest moves from near the bottom to second place.
LOF happens to do well on both, but a ranking on one kind of anomaly says little about another: there is no best detector, only a best match to the kind of anomaly.

### Example 4: masking

850 correlated Gaussian points plus a tight clump of 150 anomalies (15 percent) off the main axis, flagged when $d^2$ exceeds the 97.5 percent $\chi^2_2$ quantile:

| Covariance estimate | Clump flagged | Inliers flagged |
| :--- | :--- | :--- |
| Classical (mean and covariance of all points) | about 1 percent | about 1.6 percent |
| Robust (MCD) | 100 percent | about 1.6 percent |

The clump drags the classical mean toward itself and stretches the covariance along its direction, so its own points look ordinary.
MCD fits the core of the data and exposes the whole clump.

### Example 5: how much can ten labels tell you?

Take LOF from Example 2 (true AP about 0.87 with all 40 labels) and evaluate it 500 times on 1,000 random inliers plus 10 random labeled anomalies.
Each draw has an anomaly rate of about 1 percent (10 of 1,010), half the 2 percent of the full data, and AP falls with prevalence, so the estimates center a little lower (median about 0.84).
90 percent of the AP estimates fall between about 0.68 and 0.96: a range wide enough to swap the ranking of two reasonable detectors.
Precision in the top 40 on the full data is about 0.80, which is the number the review team will actually experience.

## Pitfalls

- **Trusting the default `contamination`.**
  It only sets the cutoff; choose the threshold from review capacity or cost.
- **Unscaled or unencoded features.**
  Every detector here uses distances, densities or splits across features; standardize, and encode categoricals deliberately (rare categories are often the anomaly).
- **One detector for every kind of anomaly.**
  Isolation forest misses correlation-breaking points and local outliers (Examples 2 and 3); ensemble detectors of different families when unsure.
- **Fitting reconstruction models on contaminated data.**
  PCA and autoencoders learn whatever they see; train on the cleanest period available.
- **Using classical covariance with anomaly clumps.**
  Masking hides them; use MCD.
- **Reporting ROC AUC alone.**
  With rare anomalies it flatters; report average precision and precision at the review capacity, with bootstrap intervals.
- **Treating unreviewed cases as normal.**
  Labels exist only where someone looked; evaluation on reviewed cases is biased toward what the old system flagged.
- **Confusing cleaning outliers with anomalies of interest.**
  A data-entry error and a fraud can both be outliers; route them to different owners (see [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md)).

## Flashcards

#flashcards/ds/unsup

How does isolation forest score a point?
?
By the average number of random splits needed to isolate it, normalized by $c(n)$: $s = 2^{-E[h(x)]/c(n)}$.
Short paths (scores near 1) mean anomalous; 0.5 is typical.

What kind of anomaly does LOF find that global methods miss?
?
Local outliers: points much sparser than their own neighbors, even if they are close to the data in absolute terms.

What does the `contamination` parameter change?
?
Only the threshold used by `predict`; the anomaly scores and ranking are unchanged.

What is masking, and how do you fix it?
?
A clump of anomalies inflates the mean and covariance toward itself so it no longer looks anomalous.
Use a robust estimate such as the minimum covariance determinant.

Why can per-feature z-score rules miss anomalies?
?
An anomaly can be ordinary on every feature but impossible in combination; only methods that model joint structure, such as Mahalanobis distance or reconstruction error, see it.

Outlier detection versus novelty detection?
?
Outlier detection fits and scores contaminated data; novelty detection fits on clean data and scores new points (for example `LocalOutlierFactor(novelty=True)`).

How should you evaluate an anomaly detector with few labels?
?
Average precision and precision at the review capacity, with bootstrap intervals, plus synthetic injected anomalies for recall; ROC AUC alone flatters on rare events.

How does reconstruction error detect anomalies?
?
A model trained to compress and reconstruct normal data (PCA, autoencoder) reconstructs unusual points poorly, so the reconstruction error is the anomaly score.

## Connections

- Before this: [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md) for cleaning-level rules, [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for PR-based evaluation, and [PCA in Practice](06-PCA-in-Practice.md).
- Related: [Density-based clustering](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md), whose noise points are anomalies, and [Gaussian Mixture Models](05-Gaussian-Mixture-Models-and-EM.md) for density scores.
- Next: [Autoencoders](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md) for nonlinear reconstruction, [Time-Series Anomaly and Change-Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md), and [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md) once labels accumulate.
- In The-Quant-Prep: [Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) for when Gaussian cutoffs fail.
- In The-Distinguished-Engineer: [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) for production monitoring.
- Labs: [Codebasics outlier notebooks](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering) and [time-series anomaly detection](../90-Archive/14-Time-Series/Time-Series-Analysis/Anomaly%20Detection.ipynb).

## Further reading

- Chandola, Banerjee and Kumar, "Anomaly detection: a survey", *ACM Computing Surveys* 41 (2009): the standard taxonomy.
- Liu, Ting and Zhou, "Isolation forest", ICDM (2008).
- Breunig, Kriegel, Ng and Sander, "LOF: identifying density-based local outliers", SIGMOD (2000).
- Scholkopf, Platt, Shawe-Taylor, Smola and Williamson, "Estimating the support of a high-dimensional distribution", *Neural Computation* 13 (2001): the one-class SVM.
- Rousseeuw and Van Driessen, "A fast algorithm for the minimum covariance determinant estimator", *Technometrics* 41 (1999).
- Aggarwal, *Outlier Analysis*, 2nd ed. (2017): the book-length treatment.
- [scikit-learn user guide: novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html).
