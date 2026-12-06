---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [clustering-overview-and-evaluation, distance-similarity-and-kernels]
est_hours: 3
sources: [Lloyd - Least squares quantization in PCM - IEEE Transactions on Information Theory 1982, Arthur and Vassilvitskii - k-means++ the advantages of careful seeding - SODA 2007, Sculley - Web-scale k-means clustering - WWW 2010, Kaufman and Rousseeuw - Finding Groups in Data 1990, Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 14.3, https://scikit-learn.org/stable/modules/clustering.html#k-means]
---

# k-Means and Variants

k-means is the default clustering algorithm because it is fast, simple and usually good enough on scaled, roughly spherical data.
Knowing exactly what it optimizes tells you when it is the right tool and when it will confidently return nonsense.

## TL;DR

- k-means minimizes the within-cluster sum of squared distances to $k$ centroids; Lloyd's algorithm alternates "assign to the nearest centroid" and "move each centroid to its cluster mean", and never increases the objective.
- It finds a local minimum that depends on the start: use k-means++ seeding and several restarts (`n_init`).
- It assumes convex, similarly sized, similarly spread clusters in a space where Euclidean distance is meaningful, so scale features and drop noise features first.
- Choose $k$ with silhouette, the gap statistic and usefulness; the elbow of the inertia curve is a weak hint, not a rule.
- Mini-batch k-means scales to millions of rows at a tiny cost in objective; k-medoids trades speed for robustness to outliers and arbitrary distances.

## Learning objectives

- State the k-means objective and show why each Lloyd step decreases it.
- Run Lloyd's algorithm by hand on a small example.
- Explain k-means++ seeding and why restarts matter.
- Prepare features for k-means: scaling, feature selection, and cosine geometry for text.
- Recognize the four classic failure modes and pick a better algorithm for each.
- Choose between k-means, mini-batch k-means, bisecting k-means and k-medoids.

## Core concepts

### The objective

Given points $x_1, \dots, x_n \in \mathbb{R}^d$, k-means seeks a partition into clusters $C_1, \dots, C_k$ with centroids $\mu_1, \dots, \mu_k$ that minimizes the inertia (within-cluster sum of squares):

$$
J(C, \mu) = \sum_{j=1}^{k} \sum_{i \in C_j} \lVert x_i - \mu_j \rVert^2 .
$$

Two facts make the algorithm work:

1. For fixed centroids, $J$ is minimized by assigning each point to its nearest centroid.
2. For a fixed assignment, $J$ is minimized by setting each centroid to its cluster mean, because $\sum_{i \in C}\lVert x_i - \mu\rVert^2 = \sum_{i \in C}\lVert x_i - \bar{x}_C\rVert^2 + |C|\,\lVert \bar{x}_C - \mu\rVert^2$.

Minimizing $J$ exactly is NP-hard even for $k = 2$ (Aloise et al. 2009), so every practical algorithm is a heuristic.
A useful identity: within-cluster sum of squares equals $\frac{1}{2|C_j|}\sum_{i, i' \in C_j} \lVert x_i - x_{i'} \rVert^2$, so k-means is also minimizing average pairwise squared distance inside clusters.

### Lloyd's algorithm

```mermaid
flowchart LR
    A[Seed k centroids, k-means++] --> B[Assign each point to its nearest centroid]
    B --> C[Move each centroid to the mean of its points]
    C --> D{Assignments changed?}
    D -- yes --> B
    D -- no --> E[Local minimum: report inertia]
    E --> F[Repeat from new seeds n_init times, keep the lowest inertia]
```

Each half-step can only lower $J$, and there are finitely many partitions, so the algorithm converges, usually in tens of iterations.
Cost per iteration is $O(nkd)$.
scikit-learn's default `algorithm="lloyd"` adds tricks, and `algorithm="elkan"` uses the triangle inequality to skip distance computations on low-dimensional, well-separated data.

> [!tip] Intuition
> k-means draws a Voronoi diagram: every cluster is the region closer to its centroid than to any other.
> Boundaries are therefore straight lines (hyperplanes) halfway between centroids.
> Any cluster shape that a set of straight cuts cannot carve out, k-means cannot find.

### Seeding: k-means++ and restarts

Lloyd's algorithm converges to whichever local minimum its seeds lead to.
k-means++ (Arthur and Vassilvitskii 2007) picks the first centroid uniformly at random and each next one with probability proportional to $D(x)^2$, the squared distance to the nearest centroid chosen so far.
Seeds spread out, and the expected objective is within $O(\log k)$ of optimal before any Lloyd iteration.
scikit-learn uses k-means++ by default and runs `n_init` starts, keeping the best; for large $k$ or messy data, raise `n_init`.

### Preparing features

k-means uses squared Euclidean distance, so the geometry of the feature space is the model:

- **Scale**: a feature measured in dollars dominates one measured in years.
  Standardize, or use robust scaling when there are outliers.
- **Select**: every included feature votes on distance with equal weight after standardization, so irrelevant features add noise that blurs real clusters (Example 3).
  Clustering has no target to tell you which features are noise; use domain knowledge.
- **Decorrelate or reduce**: ten highly correlated features act like one feature with ten times the weight.
  [PCA](06-PCA-in-Practice.md) before k-means fixes this and speeds it up.
- **Text and embeddings**: L2-normalize rows first; k-means on unit vectors approximates spherical k-means, which clusters by cosine similarity.
- **Categorical data**: k-means needs means, which do not exist for categories; use k-modes, k-prototypes, or a Gower distance with k-medoids.

### Choosing k

The inertia always falls as $k$ grows, so you look for an elbow where adding a cluster stops paying.
Elbows are often ambiguous; combine them with silhouette, the gap statistic and stability, as in [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md).
In business segmentation, $k$ is also bounded by how many treatments the organization can actually run.

### Where k-means fails

k-means is the maximum-likelihood fit of a Gaussian mixture with equal, spherical covariances and hard assignments (see [Gaussian Mixture Models](05-Gaussian-Mixture-Models-and-EM.md)).
Its failure modes are the data that break those assumptions:

| Data | What k-means does | Use instead |
| :--- | :--- | :--- |
| Non-convex shapes (moons, rings) | Cuts them with straight boundaries | [HDBSCAN or DBSCAN](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md), spectral clustering, single linkage |
| Elongated (anisotropic) clusters | Splits along the long axis | Full-covariance GMM, or whiten first |
| Very unequal spreads or sizes | Moves boundaries into the big cluster | GMM, HDBSCAN |
| Outliers | Spends a centroid on them or gets dragged | k-medoids, trimming, HDBSCAN |
| Uniform noise | Returns $k$ clusters anyway | Test for structure first |

### Variants

| Variant | Change | When |
| :--- | :--- | :--- |
| Mini-batch k-means (Sculley 2010) | Updates centroids from random batches with per-centroid learning rates | Over about $10^5$ rows, streaming data |
| Bisecting k-means | Repeatedly splits the largest or worst cluster in two | Hierarchical-looking output, large $k$ |
| k-medoids (PAM, Kaufman and Rousseeuw 1990) | Centers must be data points; any distance | Outliers, non-Euclidean distances, interpretable prototypes |
| k-medians | L1 distance, coordinate-wise medians | Heavy tails |
| Spherical k-means | Cosine similarity on unit vectors | Text, embeddings |
| Kernel k-means | k-means in a feature space via a kernel | Non-convex clusters, small $n$ |

k-medoids is not in scikit-learn itself (it lives in the separate `scikit-learn-extra` package); the example file implements a short alternating version in numpy.

> [!info] Covered in depth elsewhere
> k-means also builds vector indexes: IVF partitions and product-quantization codebooks are k-means centroids, as explained in [Vector Search Internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_03_Vector_Search_Internals.md) in The-Distinguished-Engineer.

## Worked examples

All numbers below are computed in [code/k_means_and_variants.py](code/k_means_and_variants.py).

### Example 1: Lloyd's algorithm by hand

Points $1, 2, 3, 8, 9, 10$ on a line, $k = 2$, starting centroids 1 and 4.

1. Assign: $\{1, 2\}$ go to 1; $\{3, 8, 9, 10\}$ go to 4.
   Inertia $= 0 + 1 + 1 + 16 + 25 + 36 = 79$.
2. Update: centroids move to 1.5 and 7.5.
3. Assign: 3 is now closer to 1.5 (distance 1.5) than to 7.5 (distance 4.5), so the clusters become $\{1, 2, 3\}$ and $\{8, 9, 10\}$.
   Inertia $= 11.5$.
4. Update: centroids move to 2 and 9.
   Inertia $= 4$.
5. Assign: nothing changes, so the algorithm stops.

The sequence 79, 11.5, 4 is monotone, as the theory promises.
The same numpy implementation run on 500 points matches scikit-learn's `KMeans` with the same seeds exactly (inertia 894.5, identical labels).

### Example 2: seeding matters

2,000 points from 12 well-separated blobs, 100 single-start runs each:

| Seeding | Runs within 1 percent of the best inertia | Median inertia / best | Worst |
| :--- | :--- | :--- | :--- |
| Random rows | about 0 percent | about 3.6 | about 16 |
| k-means++ | about 30 percent | about 1.05 | about 1.6 |

Random seeding almost always leaves two centroids in one blob and none in another, and Lloyd cannot move a centroid across empty space.
k-means++ is far better but still finds the best partition in only about 30 percent of single runs, which is why `n_init` restarts are part of the algorithm.

### Example 3: scaling and noise features

600 customers in three segments that differ in age (25, 45, 65 years) and monthly visits (2, 6, 10), plus income in dollars that is unrelated to segment.

| Features | ARI vs true segments |
| :--- | :--- |
| Raw age, visits, income | about 0.00 |
| Standardized, all three | about 0.44 |
| Standardized, age and visits only | about 0.97 |

Raw, income's variance (in dollars squared) is about 800,000 times that of age and about 18 million times that of visits, so k-means splits on income and finds nothing.
Standardizing helps, but income still gets one third of the vote and blurs the segments.
Dropping it recovers them almost perfectly: in clustering, feature choice is the model.

### Example 4: the elbow and mini-batch

On the four-blob data from the overview note, inertia for $k = 1, \dots, 8$ is about 44,500, 18,400, 5,240, 1,130, 1,020, 920, 810 and 730.
The drop from 3 to 4 clusters is large and from 4 to 5 tiny, so the elbow is clear at 4; on real data it rarely is.

On 200,000 points in 10 dimensions with 8 clusters, mini-batch k-means (batches of 2,048) ends within 0.01 percent of full k-means inertia with an essentially identical partition (ARI above 0.9995).
Each mini-batch step costs $O(bkd)$ for batch size $b$ instead of $O(nkd)$, which is what makes it the tool for data that does not fit comfortably in memory.

### Example 5: one outlier versus k-medoids

Two tight groups of 30 points at $(0, 0)$ and $(4, 0)$, plus one point at $(40, 40)$, clustered with $k = 2$:

- k-means gives the outlier its own cluster and merges the two real groups: sizes 60 and 1, ARI 0.00 on the 60 inliers.
- k-medoids with Euclidean (not squared) distance recovers both groups (ARI 1.00) and assigns the outlier to the nearer one.

Squared distance makes one far point as costly as hundreds of near ones; absolute distance does not.

### Example 6: the four failure modes

| Data | k-means ARI | Full-covariance GMM ARI |
| :--- | :--- | :--- |
| Two moons | about 0.25 | about 0.50 |
| Concentric circles | about 0.00 | about 0.00 |
| Anisotropic blobs | about 0.58 | about 1.00 |
| Unequal size and spread | about 0.26 | about 0.94 |

![k-means on moons, circles, anisotropic and unequal blobs](assets/k-means-failure-modes.png)

A Gaussian mixture fixes the elliptical and unequal cases because it models covariance and cluster weights.
Neither handles moons or rings: those need a density or graph-based method.

## Pitfalls

- **Running k-means on unscaled data.**
  Standardize, then check that each feature deserves an equal vote; drop features that do not describe the segments you care about.
- **Using `n_init=1` or random seeding.**
  Keep k-means++ and several restarts; check that the best inertia is reproducible across random states.
- **Trusting the elbow.**
  Most real inertia curves are smooth; use silhouette, gap and stability, and the business constraint on how many segments are usable.
- **Clustering one-hot categoricals with k-means.**
  Means of indicator columns are not categories; use k-prototypes or k-medoids on a Gower distance.
- **Interpreting centroids in standardized units.**
  Transform centroids back with `scaler.inverse_transform` before showing them to stakeholders.
- **Letting outliers own clusters.**
  A cluster with a handful of members is a flag; remove or cap outliers, or use k-medoids or HDBSCAN.
- **Treating labels as stable across refits.**
  Cluster 3 today is not cluster 3 tomorrow; match centroids across runs before tracking segments over time.
- **Fitting on all data, then evaluating a downstream model on the same rows.**
  Cluster ids used as features must be fit inside the cross-validation fold, like any learned transform (see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

## Flashcards

#flashcards/ds/unsup

What objective does k-means minimize?
?
The within-cluster sum of squared Euclidean distances to the cluster centroids (inertia).

Why does Lloyd's algorithm always converge?
?
The assignment step and the mean-update step each cannot increase the objective, and there are finitely many partitions.
It converges to a local, not global, minimum.

How does k-means++ choose seeds?
?
First seed uniformly at random, then each next seed with probability proportional to the squared distance to the nearest seed already chosen.
The expected objective is then within $O(\log k)$ of optimal.

Why is the centroid the mean and not the median?
?
For squared Euclidean distance, the point minimizing the sum of squared distances to a set is its mean.
L1 distance gives the coordinate-wise median (k-medians).

What shape are k-means cluster boundaries?
?
Hyperplanes halfway between centroids: the clusters are Voronoi cells, so each cluster is convex.

Name four data shapes where k-means fails.
?
Non-convex clusters (moons, rings), elongated clusters, clusters with very different sizes or spreads, and data with outliers.

When is k-medoids preferable to k-means?
?
With outliers, with non-Euclidean or arbitrary distances (Gower, edit distance), or when each center must be a real example.
It costs $O(n^2)$ distances.

Why must you scale features before k-means, and why is scaling not enough?
?
Unscaled, the largest-unit feature dominates distance.
After standardization every feature gets an equal vote, so irrelevant features still blur clusters and must be removed by judgment.

How do you cluster text embeddings with k-means?
?
L2-normalize the vectors first so that Euclidean distance is monotone in cosine similarity, approximating spherical k-means.

## Connections

- Before this: [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md) for choosing $k$ and judging results, and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- Next: [Gaussian Mixture Models](05-Gaussian-Mixture-Models-and-EM.md), the soft, elliptical generalization, and [Density-based clustering](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md) for the shapes k-means cannot find.
- Used in: [Customer Analytics and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md), and cluster features in [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- In The-Distinguished-Engineer: [Vector Search Internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_03_Vector_Search_Internals.md) uses k-means for IVF partitions and product quantization.
- Labs: [Codebasics k-means](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/13_kmeans), [scikit-learn k-means notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-k-means.ipynb), [Codecademy k-means and k-means++](../90-Archive/18-Career/Data-Scientist-Career-Path/12.%20Foundations%20of%20Machine%20Learning%20Unsupervised%20Learning), and [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., section 14.3.6: k-means, vector quantization and k-medoids.
- Arthur and Vassilvitskii, "k-means++: the advantages of careful seeding", SODA (2007).
- Lloyd, "Least squares quantization in PCM", *IEEE Transactions on Information Theory* 28 (1982): the algorithm, written in 1957.
- Sculley, "Web-scale k-means clustering", WWW (2010): mini-batch k-means.
- Kaufman and Rousseeuw, *Finding Groups in Data* (1990): PAM and k-medoids.
- Aloise, Deshpande, Hansen and Popat, "NP-hardness of Euclidean sum-of-squares clustering", *Machine Learning* 75 (2009).
- [scikit-learn user guide: k-means](https://scikit-learn.org/stable/modules/clustering.html#k-means).
