---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [distance-similarity-and-kernels, bias-variance-overfitting-and-regularization]
est_hours: 2.5
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 2.3 2.5 and ch 13, Cover and Hart - Nearest neighbor pattern classification - IEEE Transactions on Information Theory 1967, Bentley - Multidimensional binary search trees used for associative searching - CACM 1975, Beyer Goldstein Ramakrishnan and Shaft - When is nearest neighbor meaningful - ICDT 1999, https://scikit-learn.org/stable/modules/neighbors.html]
---

# k-Nearest Neighbors

k-nearest neighbors (kNN) predicts for a new point by looking up the $k$ most similar training points and letting them vote.
It has no training step and almost no assumptions, which makes it the clearest way to see what distance, scaling and dimension do to a model.

## TL;DR

- Classification: majority vote of the $k$ nearest training points; regression: their average.
- $k$ is the complexity knob: $k = 1$ memorizes the training set (training accuracy 1.0), large $k$ smooths toward the global majority.
- Scaling is part of the model: on the wine data 5-NN scored about 0.66 unscaled and about 0.96 standardized, because one feature held 99.8 percent of the variance.
- In high dimensions every point is about equally far away, so neighborhoods stop being local; irrelevant features are poison (15-NN accuracy fell from about 0.97 to about 0.62 as 100 noise features were added).
- KD-trees and ball trees speed up exact search in low dimensions; beyond a few dozen dimensions use brute force or approximate nearest-neighbor indexes.

## Learning objectives

- State the kNN classifier and regressor and their hyperparameters.
- Choose $k$ with a validation curve and explain the bias-variance trade-off it controls.
- Explain why features must be scaled and why irrelevant features hurt.
- Quantify the curse of dimensionality with two simple calculations.
- Pick between brute force, KD-tree, ball tree and approximate search.

## Core concepts

### The algorithm

Given a query $x$, find the set $N_k(x)$ of the $k$ training points closest to it under a distance $d$, then predict

$$
\hat y(x) = \operatorname{mode}\{y_i : i \in N_k(x)\} \quad\text{(classification)}, \qquad
\hat y(x) = \frac{1}{k}\sum_{i \in N_k(x)} y_i \quad\text{(regression)}.
$$

The class proportions among the neighbors are the predicted probabilities.
With `weights="distance"`, each neighbor's vote is weighted by $1/d(x, x_i)$, so closer points count more.

kNN is a **lazy** learner: `fit` only stores (and optionally indexes) the data, and all the work happens at prediction time.
It is also **nonparametric**: its effective number of parameters grows with the data, roughly $n/k$ (ESL section 2.3.2).

> [!tip] Intuition
> kNN estimates $P(y \mid x)$ by looking at a small ball around $x$.
> Small balls are unbiased but noisy (few points); big balls are stable but blur over regions where the answer changes.

A classic guarantee: as $n \to \infty$, the 1-NN error rate is at most twice the Bayes error rate (Cover and Hart 1967), and with $k \to \infty$, $k/n \to 0$ kNN is consistent.
These are asymptotic statements; at realistic $n$ in many dimensions they say little.

### Choosing k

Small $k$ means low bias and high variance; large $k$ means the reverse.
Pick $k$ by cross-validation over a roughly log-spaced grid, and expect a broad plateau rather than a sharp optimum.
Odd $k$ avoids ties in binary problems.
The often-quoted $k \approx \sqrt n$ is a starting point for the grid, not an answer.

![kNN decision boundaries for k = 1, 15 and 101 on two interleaved half-moons](assets/knn-decision-boundaries.png)

### Distance and scaling

Everything in kNN flows through the distance, so the distance must reflect what "similar" means for the problem.

| Data | Sensible distance | Preprocessing |
| :--- | :--- | :--- |
| Continuous features | Euclidean or Manhattan | Standardize (or robust-scale) each feature |
| Mixed numeric and categorical | Gower distance (not in scikit-learn) or one-hot plus scaling | Decide the weight of categories deliberately |
| Text or embeddings | Cosine | L2-normalize the vectors |
| Binary sets | Jaccard or Hamming | None |

> [!info] Covered in depth elsewhere
> The menu of distances, when each is a metric, and Mahalanobis distance are in [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).

> [!warning] Common mistake
> Running kNN on raw features.
> A feature measured in thousands swamps one measured in fractions, so the model effectively uses a single feature.
> Put the scaler in a pipeline with the classifier.

Irrelevant features add noise to every distance.
Unlike a linear model or a tree, kNN cannot learn to ignore a feature, so feature selection or a learned metric matters more here than anywhere else.

### The curse of dimensionality

Two calculations show why kNN degrades as the dimension $d$ grows.

**Neighborhoods are not local.**
For data uniform on the unit cube, a sub-cube holding a fraction $r$ of the data has edge length $r^{1/d}$.
To capture 1 percent of the data you need an edge of 0.01 in one dimension, 0.1 in two, 0.631 in ten and 0.955 in a hundred: the "neighborhood" spans almost the whole range of every feature.

**Distances concentrate.**
For a random query and 1,000 uniform points, the relative contrast $(d_{\max} - d_{\min})/d_{\min}$ is about 135 in 2 dimensions, 3.48 in 10, 0.39 in 100 and 0.11 in 1,000.
When the nearest and farthest points are almost equally far away, "nearest" carries little information (Beyer et al. 1999).

The saving grace is that real data usually lives near a low-dimensional manifold, so the intrinsic dimension matters more than the column count.
Dimensionality reduction ([PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md)) or learned embeddings often rescue kNN.

### Finding neighbors fast

| Method | Build | Query (rough) | Works well when |
| :--- | :--- | :--- | :--- |
| Brute force | none | $O(nd)$ | Small $n$, high $d$, or GPU batch search |
| KD-tree (Bentley 1975) | $O(n \log n)$ | near $O(\log n)$ for small $d$ | $d$ below about 20 |
| Ball tree | $O(n \log n)$ | better than KD-tree for moderate $d$ or non-Euclidean metrics | Structured data, any metric |
| Approximate (HNSW, IVF, product quantization) | index build | sublinear, approximate | Millions of embedding vectors |

All exact methods return identical neighbors; only speed differs.
scikit-learn's `algorithm="auto"` chooses for you.
Approximate indexes (FAISS, hnswlib, vector databases) trade a little recall for orders of magnitude in speed; they are the engine of [semantic search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) and item-based [recommenders](../15-Applied-Domains/01-Recommender-Systems.md).

### kNN regression and its edges

kNN regression averages neighbor targets, so its predictions are piecewise constant and bounded by the observed targets.
Outside the training range it predicts the average of the edge points: it cannot extrapolate a trend.
Distance weighting makes large $k$ safer, because far neighbors get little weight.

```mermaid
flowchart TD
    A[Problem with a meaningful notion of similarity] --> B{More than about 20 informative dimensions?}
    B -- yes --> C[Reduce: feature selection, PCA, or embeddings]
    B -- no --> D[Standardize inside a Pipeline]
    C --> D
    D --> E[Validation curve over k, log-spaced]
    E --> F{n large and latency matters?}
    F -- yes --> G[Approximate index or tree index]
    F -- no --> H[algorithm auto]
```

### Where kNN still earns its place

- A quick nonparametric baseline that needs no assumptions about the boundary shape.
- Retrieval-style problems where "show me similar cases" is the product: recommendations, case-based reasoning, near-duplicate detection.
- On top of good embeddings, where the representation already did the hard work.
- Imputation (`KNNImputer`) and anomaly scores based on distance to neighbors.

Its weaknesses are slow prediction on large data, memory for the whole training set, sensitivity to scaling and irrelevant features, and poor probability calibration at small $k$.

## Worked examples

All numbers below are computed in [code/k_nearest_neighbors.py](code/k_nearest_neighbors.py).

### Example 1: scaling decides the answer

On the wine data (178 rows, 13 chemical features), proline ranges into the thousands while hue sits near 1.
Proline alone accounts for 99.8 percent of the total feature variance, so raw Euclidean distance is essentially distance in proline.
5-fold cross-validated accuracy of 5-NN is about 0.66 on raw features and about 0.96 after `StandardScaler` in a pipeline.

### Example 2: a validation curve over k

A noisy 8-feature problem with 600 rows, standardized, 5-fold CV.
`flip_y=0.1` gives 10 percent of the rows a label drawn at random from the two classes, so about half of those, 5 percent of all labels, actually change:

| $k$ | 1 | 3 | 5 | 15 | 25 | 61 | 101 | 201 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training accuracy | 1.000 | about 0.92 | about 0.90 | about 0.87 | about 0.86 | about 0.82 | about 0.79 | about 0.67 |
| CV accuracy | about 0.83 | about 0.87 | about 0.86 | about 0.85 | about 0.85 | about 0.80 | about 0.77 | about 0.64 |

$k = 1$ is perfect on training data and clearly worse in CV: memorization.
CV accuracy peaks at $k = 3$ to 5 but stays within 0.03 from 3 to 25, a plateau; picking anywhere on it is defensible, and a slightly larger $k$ gives smoother probabilities.
By $k = 201$ (about 42 percent of each training fold) the model has underfit badly.
With $n = 480$ rows in each training fold, the $\sqrt{n} \approx 22$ rule of thumb lands on the plateau but not at the peak.

### Example 3: the curse of dimensionality in numbers

- Edge of a cube holding 1 percent of uniform data: 0.01, 0.1, 0.631 and 0.955 in 1, 2, 10 and 100 dimensions.
- Relative contrast of distances from a random query to 1,000 uniform points: about 135, 3.48, 0.39 and 0.11 in 2, 10, 100 and 1,000 dimensions.
- A 2-feature problem with a linear boundary, 500 rows, 15-NN with scaling: CV accuracy about 0.97 with no extra features, about 0.86 with 10 pure-noise features and about 0.62 with 100.

The signal never changed; only the distances got diluted.

### Example 4: kNN regression

200 noisy points from $\sin(2\pi x)$ with noise standard deviation 0.3, scored on 5,000 test points:

| $k$ | Uniform weights RMSE | Distance weights RMSE |
| ---: | ---: | ---: |
| 1 | about 0.45 | about 0.45 |
| 10 | about 0.32 | about 0.35 |
| 50 | about 0.36 | about 0.34 |
| 150 | about 0.62 | about 0.35 |

The noise floor is 0.30.
At $k = 1$ the model copies noise; at $k = 10$ it is close to the floor; at $k = 150$ uniform averaging spans most of a sine period and flattens the curve, while distance weighting rescues it.
At $x = 1.5$, beyond all the data, 10-NN predicts -0.17: simply the average of the 10 rightmost training targets.

### Example 5: index structures are exact

On 20,000 points in 5 dimensions, brute force, KD-tree and ball tree return identical 10-neighbor sets for 200 queries.
The choice of index is purely a speed decision.

## Pitfalls

- **Skipping scaling.**
  Always standardize (or use a distance designed for the data) inside the pipeline.
- **Throwing in every column.**
  Irrelevant features dilute distances; select features or reduce dimension first.
- **Choosing $k$ on the test set or by $\sqrt n$ alone.**
  Use a validation curve and pick on the plateau.
- **Trusting small-$k$ probabilities.**
  With $k = 5$ the only possible probabilities are multiples of 0.2; calibrate or use larger $k$ if probabilities matter.
- **Ignoring prediction cost.**
  Every prediction scans or searches the full training set; for large $n$ or low latency use an index or a different model.
- **Expecting extrapolation.**
  Predictions are bounded by the targets of the edge points.
- **Duplicated rows across train and test.**
  1-NN finds the duplicate and looks perfect; deduplicate before splitting ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

## Flashcards

#flashcards/ds/sup

How does kNN classify a new point?
?
It finds the $k$ training points nearest under the chosen distance and predicts their majority class; the class fractions are the probabilities.

What does increasing $k$ do to bias and variance?
?
Raises bias and lowers variance: predictions average over larger neighborhoods, which smooths noise but blurs real boundaries.

Why is 1-NN training accuracy always 1.0 (without duplicate conflicts)?
?
Each training point is its own nearest neighbor, so the model just looks up its label.

Why must features be scaled for kNN?
?
Distances add squared differences across features, so the feature with the largest range dominates.
On the wine data, unscaled 5-NN scored about 0.66 against about 0.96 standardized.

How large must a sub-cube be to hold 1 percent of uniform data in 100 dimensions?
?
Edge length $0.01^{1/100} \approx 0.955$, nearly the full range of every feature, so the neighborhood is not local.

What happens to the ratio of nearest to farthest distance as dimension grows?
?
It approaches 1: distances concentrate, so the nearest neighbor is barely nearer than a random point.

When do KD-trees stop helping?
?
Beyond roughly 20 dimensions, where their pruning fails and query time approaches brute force; use ball trees, brute force or approximate indexes.

What does kNN regression predict far outside the training range?
?
The average target of the nearest edge points: it cannot extrapolate a trend.

What does the Cover-Hart result say?
?
Asymptotically, the 1-NN error rate is at most twice the Bayes error rate.

## Connections

- Before this: [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) and [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- Next: [Naive Bayes](04-Naive-Bayes.md), another simple baseline, and [Support Vector Machines](05-Support-Vector-Machines.md), where kernels replace explicit neighborhoods.
- Applications: [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) for item and user kNN, [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) for approximate search, [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for neighbor-based outlier scores, and [Missing Data](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md) for kNN imputation.
- In The-Quant-Prep: [geometric probability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/09-Geometric-Probability.md) for volume arguments like the cube-edge calculation.
- Labs: [Codebasics kNN classification](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/17_knn_classification) and [kNN lesson notebook](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), sections 2.3 and 2.5 (kNN against least squares, the curse of dimensionality) and chapter 13 (prototype and nearest-neighbor methods).
- Cover and Hart, "Nearest neighbor pattern classification", *IEEE Transactions on Information Theory* 13(1), 1967.
- Beyer, Goldstein, Ramakrishnan and Shaft, "When is nearest neighbor meaningful?", *International Conference on Database Theory* (1999).
- Bentley, "Multidimensional binary search trees used for associative searching", *Communications of the ACM* 18(9), 1975.
- Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs", *IEEE TPAMI* 42(4), 2020.
- [scikit-learn user guide: nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html).
