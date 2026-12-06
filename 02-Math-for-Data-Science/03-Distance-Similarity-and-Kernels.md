---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: []
est_hours: 3
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 2.5 and ch 12 and 13, Beyer Goldstein Ramakrishnan and Shaft - When Is Nearest Neighbor Meaningful - ICDT 1999, Aggarwal Hinneburg and Keim - On the Surprising Behavior of Distance Metrics in High Dimensional Space - ICDT 2001, Schoelkopf and Smola - Learning with Kernels (MIT Press 2002), https://scikit-learn.org/stable/modules/metrics.html]
---

# Distance, Similarity and Kernels

Nearest neighbors, clustering, recommendation, deduplication, anomaly detection, semantic search and kernel methods all rest on one choice: what it means for two records to be close.
The right distance depends on the data type and on what "similar" should mean for the task, and every distance is sensitive to how features are scaled and to how many there are.

## TL;DR

- $L_p$ norms: $L_1$ (Manhattan) is robust and sparse-friendly, $L_2$ (Euclidean) is the default for continuous features, $L_\infty$ takes the worst coordinate.
- Cosine similarity compares direction and ignores length, so it suits text, counts and embeddings; Mahalanobis distance accounts for scale and correlation, so it suits correlated numeric features.
- Sets use Jaccard, equal-length codes use Hamming, strings with typos use edit (Levenshtein) distance.
- Distances are dominated by the largest-scale features: on the wine data, standardizing raises 5-nearest-neighbor accuracy from 0.691 to 0.949.
- In high dimensions distances concentrate: with 1,000 uniform features the farthest point is only 12 percent farther than the nearest, so nearest neighbors lose meaning unless the data have low intrinsic dimension.
- A kernel is a similarity that equals an inner product in some feature space; the kernel trick lets linear methods work in that space without ever computing it.

## Learning objectives

- Choose a distance or similarity for numeric, count, set, string and mixed data, and justify it.
- Compute $L_p$, cosine, Mahalanobis, Jaccard, Hamming and edit distances.
- Show why feature scaling changes distance-based models and when to standardize.
- Explain distance concentration in high dimensions and measure it.
- Explain what makes a function a valid kernel and how the kernel trick turns a linear method into a nonlinear one.

## Core concepts

### Metrics and similarities

A **metric** $d$ satisfies nonnegativity, $d(x, y) = 0$ iff $x = y$, symmetry and the triangle inequality $d(x, z) \le d(x, y) + d(y, z)$.
The triangle inequality is what lets KD-trees and ball trees prune their search, so a "distance" that violates it (cosine distance, squared Euclidean) cannot use those indexes directly.
A **similarity** runs the other way, high for alike items; convert with $d = 1 - s$ when $s \in [0, 1]$.

### $L_p$ norms

$$
\lVert x - y\rVert_p = \Big(\sum_j |x_j - y_j|^p\Big)^{1/p}, \qquad \lVert x - y\rVert_\infty = \max_j |x_j - y_j| .
$$

| Norm | Unit ball in 2-D | Behavior | Typical use |
| :--- | :--- | :--- | :--- |
| $L_1$ (Manhattan) | Diamond | Sums absolute differences; less dominated by one large difference | Robust distances, grid movement, lasso penalty |
| $L_2$ (Euclidean) | Circle | Rotation invariant; squares amplify large differences | Default for continuous, standardized features |
| $L_\infty$ (Chebyshev) | Square | Only the worst coordinate matters | Tolerance checks, "every feature within $\epsilon$" |

Fractional $p < 1$ is not a norm, but Aggarwal et al. (2001) found that smaller $p$ keeps more contrast between near and far points in high dimensions.

### Cosine similarity

$$
\cos(x, y) = \frac{x^\top y}{\lVert x\rVert\,\lVert y\rVert} \in [-1, 1].
$$

It measures the angle and ignores magnitude: a document and the same document repeated four times have cosine 1.
For vectors normalized to unit length, $\lVert x - y\rVert^2 = 2 - 2\cos(x, y)$, so Euclidean nearest neighbors on normalized vectors are cosine nearest neighbors; vector databases rely on this.
Use it for bag-of-words and TF-IDF vectors, user-item interaction vectors and embeddings ([sentence embeddings and semantic search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md)).

### Mahalanobis distance

$$
d_M(x, y) = \sqrt{(x - y)^\top \Sigma^{-1}(x - y)} .
$$

It is the Euclidean distance after whitening: rescale each direction by its standard deviation and undo correlations.
A point that is unusual given the correlation structure is far even if each coordinate is ordinary.
Its square follows a $\chi^2_d$ distribution for Gaussian data, which makes it a classical outlier score; it needs a well-conditioned covariance estimate (use shrinkage when $d$ is large relative to $n$).
The covariance mathematics is in [The-Quant-Prep: Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md).

### Sets, codes and strings

| Distance | Definition | Data | Example use |
| :--- | :--- | :--- | :--- |
| Jaccard | $1 - \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert}$ | Sets, binary vectors with rare 1s | Market baskets, tags, MinHash near-duplicate detection |
| Hamming | Number of positions that differ | Equal-length strings or binary codes | Error-correcting codes, binary hashes, categorical profiles |
| Levenshtein (edit) | Minimum insertions, deletions and substitutions to turn one string into the other | Strings with typos | Name matching, deduplication ([entity resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md)) |
| Gower | Average of per-feature distances, each scaled to $[0, 1]$ by type | Mixed numeric and categorical | Clustering customer tables |

Jaccard ignores shared absences, which is what you want for baskets: two customers who both did not buy 9,990 products are not similar because of it.

### Scaling sensitivity

Every distance above sums or compares coordinates, so the feature with the largest numeric range dominates.
Income in dollars against age in years makes "nearest neighbor" mean "nearest income".

- Standardize (zero mean, unit variance) or robust-scale (median and IQR) numeric features before distance-based methods: kNN, k-means, hierarchical clustering, DBSCAN, SVMs with RBF kernels, PCA.
- Tree-based models are invariant to monotone rescaling and do not need it.
- Fit the scaler inside the cross-validation pipeline, not on the whole dataset ([data leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- Scaling is itself a weighting choice; if domain knowledge says one feature matters more, weight it deliberately.

### The curse of dimensionality: distance concentration

For many data distributions, as dimension $d$ grows the distances from a query to all points become nearly equal (Beyer et al. 1999):

$$
\frac{D_{\max} - D_{\min}}{D_{\min}} \to 0 \quad \text{in probability as } d \to \infty .
$$

The intuition: a squared Euclidean distance is a sum of $d$ independent terms, so its mean grows like $d$ while its standard deviation grows like $\sqrt d$, and the relative spread shrinks like $1/\sqrt d$.

![Histogram of pairwise distances divided by their mean for uniform data in 2, 10, 100 and 1000 dimensions](assets/distance-concentration.png)

Related facts: the ball inscribed in the unit cube holds a vanishing share of its volume (most of a high-dimensional cube is in its corners), and the neighborhood needed to capture a fixed fraction of the data covers most of the range of every feature.

> [!tip] Why nearest neighbors still work in practice
> Concentration is a theorem about data that truly fill $d$ dimensions.
> Real data usually lie near a low-dimensional structure (images, text embeddings, user behavior), so their intrinsic dimension is small and distances stay informative.
> When they do not, reduce dimension first ([PCA in practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md)), select features, or learn a representation.

### Kernels

A kernel $k(x, y)$ is a similarity that equals an inner product after some feature map $\phi$:

$$
k(x, y) = \langle \phi(x), \phi(y)\rangle .
$$

By Mercer's theorem, a symmetric $k$ is a valid kernel if and only if every Gram matrix $K_{ij} = k(x_i, x_j)$ it produces is positive semidefinite.

| Kernel | Formula | Feature space |
| :--- | :--- | :--- |
| Linear | $x^\top y$ | The original features |
| Polynomial | $(x^\top y + c)^m$ | All monomials up to degree $m$ |
| RBF (Gaussian) | $\exp(-\gamma\lVert x - y\rVert^2)$ | Infinite-dimensional; similarity decays with distance at rate set by $\gamma$ |
| Laplacian | $\exp(-\gamma\lVert x - y\rVert_1)$ | Infinite-dimensional, heavier tails |

**The kernel trick.**
Any algorithm that touches the data only through inner products $x_i^\top x_j$ (SVMs, ridge regression in dual form, PCA, k-means, Gaussian processes) can replace them with $k(x_i, x_j)$ and become a linear method in the feature space of $\phi$, which is nonlinear in the original space.
You never compute $\phi$, which may be infinite-dimensional; you only compute the $n \times n$ Gram matrix.

```mermaid
flowchart LR
    A[Data not linearly separable in the input space] --> B[Choose a kernel k, an inner product in a feature space phi]
    B --> C[Algorithm uses only inner products, replaced by k]
    C --> D[Linear boundary in the feature space]
    D --> E[Nonlinear boundary in the input space]
    C --> F[Cost: n by n Gram matrix, O of n squared memory]
```

The price is the Gram matrix: $O(n^2)$ memory and up to $O(n^3)$ training time, which is why kernel SVMs rarely scale past a few hundred thousand rows.
Approximations (Nystroem, random Fourier features) map to an explicit finite feature space so that a fast linear model can be used ([support vector machines](../09-Supervised-Learning/05-Support-Vector-Machines.md)).

### Choosing a distance

```mermaid
flowchart TD
    A[What are the records?] --> B{Numeric vectors?}
    B -- yes --> C{Magnitude meaningful?}
    C -- no: only direction or composition --> COS[Cosine]
    C -- yes --> D{Strongly correlated features?}
    D -- yes --> MAH[Mahalanobis, or PCA-whiten then Euclidean]
    D -- no --> E[Standardize, then Euclidean, or L1 if outliers]
    B -- no --> F{Sets or binary with rare 1s?}
    F -- yes --> JAC[Jaccard]
    F -- no --> G{Strings?}
    G -- equal-length codes --> HAM[Hamming]
    G -- free text names --> LEV[Edit distance or Jaro-Winkler]
    G -- no: mixed types --> GOW[Gower]
```

## Worked examples

All numbers below are computed in [code/distance_similarity_and_kernels.py](code/distance_similarity_and_kernels.py).

### Example 1: three norms of one vector

For $v = (1, -2, 2)$: $\lVert v\rVert_1 = 5$, $\lVert v\rVert_2 = 3$, $\lVert v\rVert_\infty = 2$.

### Example 2: cosine versus Euclidean on documents

Word counts over the vocabulary (model, data, train, recipe, oven): document A is $(3, 2, 1, 0, 0)$, document B is A four times over, and document C is a short baking text $(0, 0, 1, 3, 2)$.

- Euclidean distance: A to B is 11.22, A to C is 5.10, so the baking text looks closer to A.
- Cosine similarity: A to B is 1.000, A to C is 0.071, which matches the topics.

Euclidean distance on raw counts measures document length as much as content.

### Example 3: Mahalanobis on correlated features

Two standardized features with correlation 0.9.
The points $(1, 1)$ and $(1, -1)$ are both at Euclidean distance 1.414 from the origin.
Their Mahalanobis distances are $\sqrt{2/(1 + 0.9)} = 1.026$ and $\sqrt{2/(1 - 0.9)} = 4.472$: moving with the correlation is ordinary, moving against it is a 4.5-sigma event.

### Example 4: sets and strings

- Baskets {milk, bread, eggs, butter} and {milk, bread, jam}: Jaccard similarity $2/5 = 0.40$.
- Hamming distance between "karolin" and "kathrin": 3.
- Levenshtein distance between "kitten" and "sitting": 3 (two substitutions and one insertion); between "flaw" and "lawn": 2.

### Example 5: scaling changes the neighbors

The wine dataset has 13 features whose standard deviations range from 0.124 to 314.
Five-fold cross-validated 5-nearest-neighbor accuracy is 0.691 on raw features and 0.949 after standardizing inside a pipeline: unscaled, the distance is essentially the proline column.

### Example 6: distance concentration

For 1,000 uniform points in $[0, 1]^d$ and 20 random queries, the mean relative contrast $(D_{\max} - D_{\min})/D_{\min}$ is:

| Dimension $d$ | Relative contrast |
| --: | --: |
| 2 | 84.5 |
| 10 | 2.91 |
| 100 | 0.43 |
| 1000 | 0.12 |

At $d = 1000$ the farthest point is only 12 percent farther than the nearest.
The ball inscribed in the unit cube holds 0.785 of its volume in 2 dimensions, 0.00249 in 10 and $2.46 \times 10^{-8}$ in 20.

### Example 7: the kernel trick, checked

- For two random 2-D points, $(x^\top z + 1)^2 = 1.137769$, and the explicit 6-feature map $\phi(v) = (1, \sqrt2 v_1, \sqrt2 v_2, v_1^2, v_2^2, \sqrt2 v_1 v_2)$ gives the same inner product.
- A $200 \times 200$ RBF Gram matrix has smallest eigenvalue $3.68 \times 10^{-3} > 0$: positive definite, as Mercer requires.
- On two concentric circles (600 points, half held out), a linear SVM scores 0.543, no better than guessing, while an RBF SVM scores 1.000.

## Pitfalls

- **Distances on unscaled features.**
  The largest-range feature decides the neighbors; standardize inside the pipeline.
- **Euclidean distance on counts or text.**
  Length dominates; use cosine on normalized or TF-IDF vectors.
- **Encoding categories as integers and using Euclidean distance.**
  It invents an order and spacing; one-hot encode, use Hamming or Gower.
- **Trusting nearest neighbors in hundreds of raw dimensions.**
  Check the relative contrast or the neighbor-distance histogram; reduce dimension or learn an embedding first.
- **Mahalanobis with a singular or noisy covariance.**
  With many features and few rows the inverse explodes; use a shrinkage estimator such as Ledoit-Wolf.
- **Kernel methods on large data.**
  The $n \times n$ Gram matrix does not fit; use approximate feature maps or a different model.
- **Indexing a non-metric.**
  Tree-based neighbor search assumes the triangle inequality; cosine needs normalized vectors with Euclidean distance or a dedicated index.

## Flashcards

#flashcards/ds/math

When is cosine similarity preferable to Euclidean distance?
?
When magnitude is not meaningful and only direction or composition matters, as with text counts, TF-IDF and embeddings; a document and its repetition have cosine 1.

What does Mahalanobis distance do that Euclidean does not?
?
It rescales by each direction's variance and removes correlation, $\sqrt{(x-y)^\top \Sigma^{-1}(x-y)}$, so moves against the correlation structure count as far.

What is the Jaccard similarity of {milk, bread, eggs, butter} and {milk, bread, jam}?
?
$\lvert A \cap B\rvert / \lvert A \cup B\rvert = 2/5 = 0.40$.

What is the Levenshtein distance between "kitten" and "sitting"?
?
3: substitute k with s, substitute e with i, insert g.

Why must features be scaled before kNN or k-means?
?
Distances sum coordinate differences, so the largest-range feature dominates; on the wine data, scaling raised kNN accuracy from 0.691 to 0.949.

What is distance concentration?
?
In high dimensions the nearest and farthest points from a query are almost equally far, $(D_{\max} - D_{\min})/D_{\min} \to 0$; for uniform data in 1,000 dimensions the contrast was 0.12.

Why do nearest-neighbor methods still work on many real high-dimensional datasets?
?
Real data usually lie near low-dimensional structure, so their intrinsic dimension is small and distances remain informative.

What makes a function a valid kernel?
?
It is symmetric and every Gram matrix it produces is positive semidefinite (Mercer's condition), equivalently it is an inner product in some feature space.

What is the kernel trick?
?
Replacing every inner product in an algorithm by a kernel, which runs the linear algorithm in the kernel's feature space without computing the feature map.

What is the main computational cost of kernel methods?
?
The $n \times n$ Gram matrix: $O(n^2)$ memory and up to $O(n^3)$ time, so they need approximations beyond a few hundred thousand rows.

## Connections

- Before this: the linear algebra in [The-Quant-Prep: Vectors, Matrices and Linear Maps](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/01-Vectors-Matrices-and-Linear-Maps.md).
- Next: [k-Nearest Neighbors](../09-Supervised-Learning/03-k-Nearest-Neighbors.md), [Support Vector Machines](../09-Supervised-Learning/05-Support-Vector-Machines.md) and [k-Means and Variants](../10-Unsupervised-Learning/02-k-Means-and-Variants.md).
- Related: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for scaling, [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md) for string similarity, [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for distance-based outlier scores, and [Information Theory for ML](02-Information-Theory-for-ML.md) for divergences between distributions.
- In The-Quant-Prep: [Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md) for the matrix behind Mahalanobis and kernel Gram matrices, and [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) for whitening.
- In The-Distinguished-Engineer: [vector databases and similarity search](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_01_Vector_Databases_and_Similarity_Search_on_Cloud.md) for approximate nearest neighbor search at scale.
- Labs: [cosine similarity notebook](../90-Archive/02-Math/Maths-For-Machine-Learning/6_cosine_similarity) and [Linear Algebra notebook](../90-Archive/02-Math/Linear-Algebra).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed., 2009): section 2.5 on local methods in high dimensions, chapter 12 on SVMs and kernels, chapter 13 on nearest neighbors.
- Beyer, Goldstein, Ramakrishnan and Shaft, "When Is 'Nearest Neighbor' Meaningful?", ICDT (1999): the distance concentration result.
- Aggarwal, Hinneburg and Keim, "On the Surprising Behavior of Distance Metrics in High Dimensional Space", ICDT (2001): why smaller $p$ keeps more contrast.
- Schoelkopf and Smola, *Learning with Kernels* (MIT Press, 2002): kernel methods in depth.
- Rahimi and Recht, "Random Features for Large-Scale Kernel Machines", NeurIPS (2007): approximating kernels with explicit features.
- [scikit-learn pairwise metrics and kernels](https://scikit-learn.org/stable/modules/metrics.html).
