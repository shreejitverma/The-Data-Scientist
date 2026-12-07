---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [clustering-overview-and-evaluation, feature-engineering]
est_hours: 3
sources: [Jolliffe - Principal Component Analysis 2nd ed 2002, Jolliffe and Cadima - Principal component analysis a review and recent developments - Phil Trans R Soc A 2016, Halko Martinsson and Tropp - Finding structure with randomness - SIAM Review 2011, Scholkopf Smola and Muller - Nonlinear component analysis as a kernel eigenvalue problem - Neural Computation 1998, Minka - Automatic choice of dimensionality for PCA - NeurIPS 2000, https://scikit-learn.org/stable/modules/decomposition.html]
---

# PCA in Practice

Principal component analysis rotates the data onto the orthogonal directions of greatest variance, so that a few coordinates summarize many correlated columns.
The linear algebra is short; the practical decisions (scale or not, how many components, whether PCA helps the downstream task at all) are where projects go right or wrong.

## TL;DR

- PCA finds orthogonal directions of maximum variance; the scores are the data projected onto them, and keeping $k$ components gives the best rank-$k$ reconstruction in squared error.
- Standardize when features have different units, or the largest-unit column becomes PC1 by itself.
- Choose $k$ by the task: an explained-variance target (90 or 95 percent) for compression, cross-validated downstream performance for preprocessing, two or three for a picture.
- PCA ignores labels: the high-variance directions it keeps can be useless for prediction, and the low-variance ones it drops can hold all the signal.
- Use randomized PCA for wide data, `IncrementalPCA` for data that does not fit in memory, and kernel PCA for nonlinear structure in small datasets.

## Learning objectives

- Explain what PCA computes and connect scores, loadings, eigenvalues and explained variance.
- Decide whether to standardize, and predict what happens if you do not.
- Choose the number of components for compression, visualization and preprocessing.
- Reconstruct data from components and relate the error to dropped eigenvalues.
- Use whitening, randomized, incremental and kernel PCA appropriately.
- Recognize when PCA will hurt a supervised model.

## Core concepts

### What PCA computes

Center the data matrix $X$ ($n \times p$) and take its singular value decomposition $X = U S V^\top$.

- The columns of $V$ are the **principal axes** (loadings, `components_`), orthonormal directions in feature space.
- The **scores** are $Z = XV = US$: each row's coordinates along the axes (`transform`).
- The **eigenvalues** of the sample covariance are $\lambda_j = s_j^2/(n-1)$ (`explained_variance_`), and $\lambda_j / \sum_i \lambda_i$ is the explained variance ratio.

PC1 is the unit direction $v$ maximizing $\operatorname{Var}(Xv)$; PC2 maximizes it subject to being orthogonal to PC1, and so on.
Keeping $k$ axes and mapping back, $\hat X = Z_k V_k^\top$, gives the best rank-$k$ approximation (Eckart-Young), and the squared reconstruction error divided by $n-1$ equals the sum of the dropped eigenvalues $\sum_{j > k}\lambda_j$.

> [!info] Covered in depth elsewhere
> The SVD, the Eckart-Young theorem and the three equivalent definitions of PCA (variance maximization, reconstruction, eigenvectors of the covariance) are derived in The-Quant-Prep: [SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md) and [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md), which also covers random-matrix noise bounds.
> This note is about using PCA on real tabular data.

### To standardize or not

PCA maximizes variance, and variance depends on units.

| Situation | Choice | Why |
| :--- | :--- | :--- |
| Features in different units (dollars, years, counts) | Standardize (correlation PCA) | Otherwise the largest-unit column is PC1 by itself |
| Same units and scale matters (pixel intensities, spectra, returns in percent) | Center only (covariance PCA) | Variance differences are real information |
| Heavy-tailed features | Log-transform or robust-scale first | A few extreme rows otherwise define the axes |
| Sparse counts or TF-IDF | Do not center: use `TruncatedSVD` | Centering destroys sparsity (see [Matrix Factorization](08-Matrix-Factorization-SVD-and-NMF.md)) |

### Choosing the number of components

```mermaid
flowchart TD
    A[What is PCA for?] --> B{A picture?}
    B -- yes --> C[k = 2 or 3; report the variance they explain]
    B -- no --> D{Compression or denoising?}
    D -- yes --> E[Smallest k reaching 90 to 95 percent variance, check reconstructions by eye]
    D -- no --> F{Preprocessing for a model?}
    F -- yes --> G[Treat k as a hyperparameter: cross-validate the whole pipeline]
    F -- no --> H[Exploration: scree plot, look for an elbow, read the loadings]
```

Other rules exist (Kaiser's eigenvalue-above-1 for standardized data, parallel analysis against random data, Minka's Bayesian MLE via `PCA(n_components="mle")`), but none beats cross-validating the downstream task when there is one.
`PCA(n_components=0.95)` picks the smallest $k$ that reaches 95 percent of the variance.

### Reading components

- **Loadings**: `components_[j]` gives each feature's weight in component $j$; large absolute weights tell you what the component measures.
- **Signs are arbitrary**: $v$ and $-v$ are equally valid; scikit-learn fixes a convention, but never interpret the sign without checking which features load positively.
- **Biplots** overlay scores and loadings; useful for a dozen features, unreadable for hundreds.
- Components are linear combinations of everything, which makes them hard to name; sparse PCA and factor rotations (varimax) trade variance for interpretability.

### Whitening

Whitening rescales each score to unit variance: $z = \Lambda^{-1/2} V^\top (x - \mu)$, so the whitened data has identity covariance (`PCA(whiten=True)`).
It helps algorithms that assume isotropic, uncorrelated inputs (k-means on elongated clusters, ICA, some neural-network inputs).
It also multiplies each small-variance direction by $1/\sqrt{\lambda_j}$, so noise in the trailing components is amplified to the same size as the signal in the leading ones; whiten only the components you keep, and keep few.

### PCA as preprocessing

PCA before a model can remove collinearity, denoise, compress and speed up training.
But it is unsupervised: it ranks directions by variance, not by relevance to the target.
Fit it inside a `Pipeline` so it is refit on each training fold (see [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) and [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)), and compare against the model with no PCA.
If labels exist and you only need a low-dimensional discriminative projection, use linear discriminant analysis or partial least squares instead.

> [!warning] Common mistake
> Regularized linear models and tree ensembles rarely need PCA for accuracy; dropping components can only remove information.
> Reach for PCA when you need speed, a picture, denoising, or decorrelated inputs, and prove the benefit by cross-validation.

### Scaling up and bending

| Variant | scikit-learn | Use when |
| :--- | :--- | :--- |
| Exact (LAPACK SVD) | `PCA(svd_solver="full")` | Up to a few thousand columns |
| Randomized SVD (Halko et al. 2011) | `PCA(svd_solver="randomized")`, often picked by `"auto"` for large inputs with small $k$ | Many rows and columns, $k$ much smaller than $p$ |
| Incremental | `IncrementalPCA(batch_size=...)` with `partial_fit` | Data streamed from disk in chunks |
| Truncated SVD | `TruncatedSVD` | Sparse matrices, no centering |
| Kernel PCA (Scholkopf et al. 1998) | `KernelPCA(kernel="rbf", gamma=...)` | Nonlinear structure, $n$ below about 10,000 ($O(n^2)$ kernel matrix) |
| Sparse PCA | `SparsePCA` | You need components that use few features |

Kernel PCA runs PCA on the centered kernel matrix, which is PCA in an implicit feature space (see [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md)).
It has no exact inverse transform, and its kernel width $\gamma$ must be tuned: too small is linear PCA, too large makes every point its own neighborhood.
For nonlinear visualization specifically, see [Manifold Learning](07-Manifold-Learning-t-SNE-and-UMAP.md).

## Worked examples

All numbers below are computed in [code/pca_in_practice.py](code/pca_in_practice.py).

### Example 1: standardization changes everything

The wine dataset has 13 chemical measurements; proline has a standard deviation of 314 while hue has 0.23.

- Without scaling, PC1 explains 99.81 percent of the variance and is almost exactly the proline axis (loading above 0.999): PCA has rediscovered the column with the biggest units.
- After standardizing, PC1 explains 36.2 percent, the first two 55.4 percent and the first five 80.2 percent: the structure is spread across many correlated chemicals.
- A logistic regression on 2 components scores about 0.70 cross-validated accuracy from raw features and about 0.96 from standardized ones.

### Example 2: choosing k on handwritten digits

The 8x8 digits data has 64 pixel features.
Reaching 80, 90, 95 and 99 percent of the variance takes 13, 21, 29 and 41 components; the first two explain only 28.5 percent, so any 2-D picture of digits hides most of the structure.

Reconstruction error, the squared error summed over all pixels and rows and divided by $n-1$, matches the theory: it is about 314.7 with 10 components and about 127.1 with 20, each equal to the sum of the dropped eigenvalues up to floating-point rounding.

![Cumulative explained variance and downstream accuracy against the number of components](assets/pca-digits-variance-and-accuracy.png)

For preprocessing, cross-validate the pipeline (standardize, PCA, logistic regression):

| Components | 5 | 10 | 20 | 30 | 40 | 64 (no PCA) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CV accuracy | about 0.77 | about 0.84 | about 0.90 | about 0.91 | about 0.91 | about 0.92 |

Accuracy climbs quickly and then flattens, and none of the tested component counts beats the full feature set here; 20 to 30 components keep almost all of it at a third to a half of the width.
Three of the 64 pixels are always blank, so Minka's MLE is run on the other 61, and it keeps 60 of them, which is no help: automatic rules answer a different question than the downstream one.

### Example 3: whitening and noise

Whitening the first 10 digit components produces a covariance equal to the identity up to floating-point rounding (the code checks within $10^{-12}$).
Keeping 40 components and whitening would scale the 40th up by $\sqrt{\lambda_1/\lambda_{40}} \approx 8.4$ times relative to the first, so pixel noise in that direction would count as much as the dominant stroke pattern.

### Example 4: randomized and incremental solvers

On the digits with 10 components:

- Randomized PCA's explained-variance ratios differ from the exact solver's by less than $10^{-6}$.
- `IncrementalPCA` in batches of 200 rows differs by at most $8.2 \times 10^{-4}$, and the smallest absolute cosine between its axes and the exact ones is about 0.99.

Approximate solvers are accurate enough for every practical purpose; use them when the exact SVD is too slow or the data does not fit in memory.

### Example 5: PCA can throw away the signal

Two features: $x_1$ is noise with standard deviation 5, and $x_2$ is the class label ($\pm 1$) plus noise with standard deviation 0.5.

![PCA keeps the high-variance noise direction](assets/pca-discards-signal.png)

- PC1 is essentially $x_1$ and carries 95 percent of the variance.
- A classifier on PC1 alone scores about 0.55 accuracy, barely above a coin flip.
- Linear discriminant analysis, which uses the labels, finds $x_2$ and scores about 0.98 with a single component.

Variance is not relevance.

### Example 6: kernel PCA unrolls circles

Two concentric circles cannot be separated by any linear projection: logistic regression on linear PC1 scores about 0.48.
With an RBF kernel, the first kernel principal component separates them for $\gamma = 2$ and $\gamma = 5$ (accuracy above 0.99), but not for $\gamma = 1$ (about 0.49) or $\gamma = 15$ (about 0.73).
The kernel width is a hyperparameter that must be tuned, which is the main practical cost of kernel PCA.

## Pitfalls

- **Running PCA on unscaled mixed-unit data.**
  PC1 becomes the largest-unit column; standardize unless the units are shared and meaningful.
- **Fitting PCA on all data before cross-validation.**
  It is a learned transform; put it in the pipeline so each fold fits its own.
- **Choosing k by a variance threshold for a predictive model.**
  Variance retained is not accuracy retained; cross-validate $k$, and include "no PCA" as a candidate.
- **Interpreting signs or naming components carelessly.**
  Signs are arbitrary and components mix every feature; read the largest loadings and say what they share.
- **Reading cluster structure from PC1 versus PC2 alone.**
  On digits the first two components hold 28.5 percent of the variance; separation may live in later components or be nonlinear.
- **Centering sparse data.**
  Subtracting the mean makes a sparse matrix dense and can exhaust memory; use `TruncatedSVD`.
- **Letting outliers define the axes.**
  One extreme row can rotate PC1 toward itself; inspect score plots for isolated points, or use robust scaling first.
- **Whitening many components.**
  It amplifies noise in small-variance directions; whiten only a few leading components.

## Flashcards

#flashcards/ds/unsup

What are the loadings, scores and explained variance in PCA?
?
Loadings are the principal axes (columns of $V$ in $X = USV^\top$), scores are the projections $XV$, and explained variance is $s_j^2/(n-1)$, the variance along each axis.

When should you standardize before PCA?
?
When features have different units or scales that are not meaningful; otherwise the largest-unit feature dominates PC1 (99.8 percent of variance from proline in the wine data).

How do you choose the number of components for a predictive pipeline?
?
Treat it as a hyperparameter: cross-validate the whole pipeline over several $k$, including no PCA.

What is the reconstruction error of a rank-k PCA?
?
The sum of the dropped eigenvalues $\sum_{j>k}\lambda_j$ (times $n-1$ for the raw sum of squares); no other rank-$k$ linear projection does better.

Why can PCA hurt a classifier?
?
It keeps directions of high variance regardless of the label; the discriminative direction may have low variance and be discarded.

What does whitening do, and what is its risk?
?
It scales every component to unit variance so the covariance is the identity; it amplifies noise in small-variance directions.

When do you use TruncatedSVD instead of PCA?
?
For sparse matrices such as TF-IDF or one-hot data, because PCA's centering would make them dense.

What does kernel PCA add, and what does it cost?
?
Nonlinear components via PCA on a kernel matrix; it needs an $O(n^2)$ kernel matrix, has no exact inverse, and requires tuning the kernel width.

## Connections

- Before this: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for scaling and transforms; the linear algebra lives in The-Quant-Prep, below.
- Next: [Manifold Learning](07-Manifold-Learning-t-SNE-and-UMAP.md) for nonlinear embeddings, and [Matrix Factorization](08-Matrix-Factorization-SVD-and-NMF.md) for truncated SVD and NMF.
- Used in: [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) for projections, [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md) as an alternative to selection, and [Anomaly Detection](09-Anomaly-Detection.md) via reconstruction error.
- In The-Quant-Prep: [SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md), [Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md) and [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md).
- Labs: [Codebasics PCA on digits](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/18_PCA), [scikit-learn PCA notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-pca.ipynb), and [decorrelating data and dimension reduction](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/Decorrelating_your_data_and_dimension_reduction.py).

## Further reading

- Jolliffe and Cadima, "Principal component analysis: a review and recent developments", *Philosophical Transactions of the Royal Society A* 374 (2016): the best short survey.
- Jolliffe, *Principal Component Analysis*, 2nd ed. (2002): the reference book, including how many components to keep.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., section 14.5: principal components, curves and kernel PCA.
- Halko, Martinsson and Tropp, "Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions", *SIAM Review* 53 (2011).
- Scholkopf, Smola and Muller, "Nonlinear component analysis as a kernel eigenvalue problem", *Neural Computation* 10 (1998).
- Minka, "Automatic choice of dimensionality for PCA", NeurIPS (2000).
- [scikit-learn user guide: decomposing signals in components](https://scikit-learn.org/stable/modules/decomposition.html).
