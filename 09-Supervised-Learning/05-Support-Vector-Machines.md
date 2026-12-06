---
type: concept
level: core
track: [ml]
status: solid
prereqs: [logistic-regression, distance-similarity-and-kernels]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 12, Cortes and Vapnik - Support-vector networks - Machine Learning 1995, Scholkopf and Smola - Learning with Kernels 2002, Platt - Probabilistic outputs for support vector machines - 1999, Hsu Chang and Lin - A practical guide to support vector classification - 2003, https://scikit-learn.org/stable/modules/svm.html]
---

# Support Vector Machines

A support vector machine (SVM) draws the boundary that stays as far as possible from the nearest training points of each class.
With kernels, the same idea produces flexible nonlinear boundaries while only ever computing similarities between pairs of points.

## TL;DR

- A linear SVM maximizes the margin $2/\|w\|$ between classes; only the points on or inside the margin (the support vectors) determine the boundary.
- The soft-margin SVM is hinge loss plus an L2 penalty: $\min \frac12\|w\|^2 + C\sum_i \max(0, 1 - y_i f(x_i))$; large $C$ means fewer margin violations and a narrower margin.
- The dual problem depends on the data only through inner products, so replacing $x^\top x'$ with a kernel $k(x, x')$ fits a linear boundary in a richer feature space without building it.
- For the RBF kernel, $\gamma$ sets how far each point's influence reaches: too small underfits, too large memorizes (train about 0.99, test about 0.86 at $\gamma = 100$).
- Scale features first: RBF SVM on raw breast-cancer data scored about 0.92 against about 0.98 standardized.
- SVMs still win on small to medium, high-dimensional data with a clear margin; they scale poorly past about $10^5$ rows and give no native probabilities.

## Learning objectives

- Derive the margin and state the hard- and soft-margin optimization problems.
- Write the SVM as hinge loss plus L2 penalty and compare hinge with log loss.
- Explain the dual, support vectors and the kernel trick.
- Tune $C$ and $\gamma$ with cross-validation and read their effect on the boundary.
- Use support vector regression and its $\epsilon$-insensitive loss.
- Decide when an SVM is the right tool and which scikit-learn estimator to use.

## Core concepts

### The maximum-margin hyperplane

Labels are $y_i \in \{-1, +1\}$ and the classifier is $\operatorname{sign}(f(x))$ with $f(x) = w^\top x + b$.
The distance from a point to the hyperplane $f(x) = 0$ is $|w^\top x + b| / \|w\|$.
Rescale $w$ and $b$ so that the closest points satisfy $y_i f(x_i) = 1$; the margin, the width of the empty band between the classes, is then $2/\|w\|$.
Maximizing it is equivalent to

$$
\min_{w, b}\ \frac12\|w\|^2 \quad\text{subject to}\quad y_i(w^\top x_i + b) \ge 1 \ \text{for all } i .
$$

> [!tip] Intuition
> Of all the lines that separate the classes, pick the one with the widest street around it.
> A wide street leaves room for new points to fall slightly off from the training points without being misclassified.

### Soft margin and hinge loss

Real data overlaps, so slack variables $\xi_i \ge 0$ let points violate the margin at a price:

$$
\min_{w, b, \xi}\ \frac12\|w\|^2 + C\sum_i \xi_i \quad\text{subject to}\quad y_i f(x_i) \ge 1 - \xi_i,\ \ \xi_i \ge 0 .
$$

At the optimum $\xi_i = \max(0, 1 - y_i f(x_i))$, which is the **hinge loss**.
So the SVM is regularized empirical risk minimization, exactly like penalized logistic regression with the loss swapped:

| Loss of margin $m = y f(x)$ | Formula | At $m = 2$ | At $m = 1$ | At $m = 0.5$ | At $m = -0.5$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Hinge (SVM) | $\max(0, 1 - m)$ | 0 | 0 | 0.5 | 1.5 |
| Log loss (logistic) | $\log(1 + e^{-m})$ | 0.127 | 0.313 | 0.474 | 0.974 |

Hinge loss is exactly zero once a point is beyond the margin, so confidently correct points have no influence at all.
That is where sparsity in support vectors comes from, and also why an SVM does not estimate probabilities.

$C$ is the inverse regularization strength (scikit-learn multiplies the loss by $C$, as in `LogisticRegression`).
Small $C$ tolerates violations and widens the margin, so more points become support vectors; large $C$ chases every training point.

### The dual and the support vectors

The Lagrangian dual of the soft-margin problem is

$$
\max_{\alpha}\ \sum_i \alpha_i - \frac12\sum_{i,j}\alpha_i\alpha_j y_i y_j\, x_i^\top x_j
\quad\text{subject to}\quad 0 \le \alpha_i \le C,\ \ \sum_i \alpha_i y_i = 0,
$$

with $w = \sum_i \alpha_i y_i x_i$.
Complementary slackness from the KKT conditions sorts the points:

- $\alpha_i = 0$: beyond the margin, no influence on the solution;
- $0 < \alpha_i < C$: exactly on the margin;
- $\alpha_i = C$: inside the margin or misclassified.

Only points with $\alpha_i > 0$ are **support vectors**; deleting any other point leaves the model unchanged.

> [!info] Covered in depth elsewhere
> Lagrangians, KKT conditions, complementary slackness and strong duality are developed in [The-Quant-Prep: Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md).
> Kernels as similarity functions, Mercer's condition and common kernel families are in [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).

### The kernel trick

The dual touches the data only through inner products $x_i^\top x_j$, and the prediction is $f(x) = \sum_i \alpha_i y_i\, x_i^\top x + b$.
Replace every inner product with a kernel $k(x, x') = \phi(x)^\top\phi(x')$ and the SVM becomes linear in the feature space $\phi$, nonlinear in the original space, without ever computing $\phi$:

$$
f(x) = \sum_{i \in \text{SV}} \alpha_i y_i\, k(x_i, x) + b .
$$

| Kernel | Formula | Feature space |
| :--- | :--- | :--- |
| Linear | $x^\top x'$ | The original features |
| Polynomial | $(\gamma x^\top x' + r)^d$ | All monomials up to degree $d$ |
| RBF (Gaussian) | $\exp(-\gamma\|x - x'\|^2)$ | Infinite-dimensional |
| Sigmoid | $\tanh(\gamma x^\top x' + r)$ | Not always a valid kernel; rarely the right choice |

The RBF kernel is the default: each support vector spreads a Gaussian bump of influence with width about $1/\sqrt{\gamma}$.
scikit-learn's default `gamma="scale"` sets $\gamma = 1/(p \cdot \operatorname{Var}(X))$, a sensible starting point only after standardization.

![RBF SVM on two moons for gamma 0.1, 1 and 100](assets/svm-rbf-gamma.png)

### Tuning C and gamma

$C$ and $\gamma$ interact, so search them jointly on a log grid, for example $C \in \{10^{-2}, \dots, 10^3\}$ and $\gamma \in \{10^{-4}, \dots, 10^1\}$, with cross-validation (Hsu, Chang and Lin 2003).
Large $\gamma$ gives each point a tiny radius of influence, so the model memorizes; small $\gamma$ makes the boundary nearly linear.
A large number of support vectors, close to the training size, signals either underfitting (tiny $C$ or $\gamma$) or memorization (huge $\gamma$).

```mermaid
flowchart TD
    A[Classification or regression task] --> B{Rows above about 100k?}
    B -- yes --> C[LinearSVC or SGDClassifier with hinge loss, or switch to boosting]
    B -- no --> D{Features many and sparse, like text?}
    D -- yes --> E[LinearSVC, tune C]
    D -- no --> F[StandardScaler then SVC with RBF]
    F --> G[Grid search C and gamma on log scales]
    G --> H{Need probabilities?}
    H -- yes --> I[CalibratedClassifierCV, not raw decision values]
    H -- no --> J[Use decision_function for ranking]
```

### Support vector regression

SVR fits $f(x)$ with the $\epsilon$-insensitive loss $\max(0, |y - f(x)| - \epsilon)$: errors smaller than $\epsilon$ cost nothing.
At the exact optimum, points strictly inside the $\epsilon$ tube are not support vectors, so a wider tube gives a sparser, smoother model.
A numerical solver stops at a tolerance, so a few points just inside the tube boundary can still come back as support vectors (Example 6).
Set $\epsilon$ near the noise level you are willing to ignore; tune $C$ and $\gamma$ as for classification.

### Practical details

- **Scaling** is mandatory: both the RBF distance and the margin depend on feature units.
- **Probabilities**: an SVM outputs a signed distance, not a probability.
  `SVC(probability=True)`, which fit Platt's sigmoid with an internal 5-fold cross-validation and could disagree with `predict`, is deprecated since scikit-learn 1.9; use `CalibratedClassifierCV(SVC(), ensemble=False)` instead ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
- **Multiclass**: `SVC` trains one-versus-one ($K(K-1)/2$ classifiers); `LinearSVC` trains one-versus-rest.
- **Class imbalance**: `class_weight="balanced"` scales $C$ per class.
- **Cost**: kernel SVM training is between $O(n^2)$ and $O(n^3)$ in time and stores a kernel cache; `LinearSVC` (liblinear) and `SGDClassifier(loss="hinge")` scale linearly.
- **One-class SVM** fits a boundary around a single class for novelty detection ([Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md)).

### When SVMs still win

- Small to medium tabular data (hundreds to tens of thousands of rows) with a smooth nonlinear boundary.
- High-dimensional sparse data such as TF-IDF text, where a linear SVM is fast and strong.
- Custom similarity: string, graph or domain kernels let you plug in expert knowledge of "similar".
- When a convex problem with a unique solution and few hyperparameters is worth more than the last point of accuracy.

On large tabular data, gradient boosting usually beats them; on images, audio and raw text, deep networks do.

## Worked examples

All numbers below are computed in [code/support_vector_machines.py](code/support_vector_machines.py).

### Example 1: the margin by hand

Positives at $(1,1), (2,2), (3,1), (1,3)$ and negatives at their reflections through the origin.
By symmetry the boundary is $x_1 + x_2 = 0$, and the closest points are $(1,1)$ and $(-1,-1)$.
Requiring $y f(x) = 1$ at $(1,1)$ with $w = (a, a)$, $b = 0$ gives $2a = 1$, so $w = (0.5, 0.5)$.
The margin width is $2/\|w\| = 2/0.7071 = 2.828$, exactly the distance between $(1,1)$ and $(-1,-1)$.
A hard-margin `SVC(kernel="linear", C=1e6)` returns the same $w$, $b = 0$, and only those two points as support vectors; every other point has $y f(x) = 2$.

### Example 2: hinge loss against log loss

For margins $y f(x) = 2, 1, 0.5, -0.5$ the hinge loss is $0, 0, 0.5, 1.5$ and the log loss is $0.127, 0.313, 0.474, 0.974$.
Logistic regression keeps pushing correctly classified points further out; the SVM stops caring at margin 1.

### Example 3: the kernel trick in two dimensions

For $x = (1, 2)$ and $z = (3, -1)$, the polynomial kernel $(x^\top z + 1)^2 = (3 - 2 + 1)^2 = 4$.
The explicit map $\phi(v) = (1, \sqrt2 v_1, \sqrt2 v_2, v_1^2, v_2^2, \sqrt2 v_1 v_2)$ gives $\phi(x)^\top\phi(z) = 4$ as well, as does scikit-learn's `polynomial_kernel`.
The kernel did in one multiplication what the explicit map needed six dimensions for; for the RBF kernel the explicit map is infinite-dimensional.

### Example 4: scaling and C on the breast-cancer data

569 tumors, 30 features with very different units, 5-fold stratified CV.

- RBF `SVC` with defaults: accuracy about 0.92 on raw features and about 0.98 with `StandardScaler` in the pipeline.
- Linear SVM on standardized features:

| $C$ | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CV accuracy | about 0.97 | about 0.98 | about 0.98 | about 0.96 | about 0.96 | about 0.95 |
| Support vectors | about 118 | about 60 | about 40 | about 37 | about 31 | about 32 |

Raising $C$ shrinks the margin, so fewer points sit on or inside it and the support-vector count falls from about 118 to about 30.
Accuracy is highest for small and moderate $C$ and declines at large $C$ as the model starts chasing individual tumors.

### Example 5: gamma on two moons

300 training and 300 test points from two noisy interleaved half-moons, $C = 1$:

| $\gamma$ | 0.01 | 0.1 | 1 | 10 | 100 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Train accuracy | about 0.84 | about 0.88 | about 0.94 | about 0.94 | about 0.99 |
| Test accuracy | about 0.83 | about 0.85 | about 0.88 | about 0.88 | about 0.86 |
| Support vectors | about 198 | about 125 | about 79 | about 126 | about 256 |

Small $\gamma$ is nearly linear and underfits; $\gamma$ from 1 to 10 follows the moons; $\gamma = 100$ draws islands around individual points.
The support-vector count is U-shaped with its minimum at $\gamma = 1$, while test accuracy is essentially tied between $\gamma = 1$ and $\gamma = 10$ even though $\gamma = 10$ needs about 126 support vectors against about 79.
A low support-vector count goes with a good fit here, but it does not single out the best $\gamma$.

### Example 6: the epsilon tube in SVR

SVR with $C = 10$ and $\gamma = 10$ on 200 noisy points from $\sin(2\pi x)$ with noise standard deviation 0.2:

| $\epsilon$ | 0.01 | 0.1 | 0.3 | 0.5 |
| :--- | ---: | ---: | ---: | ---: |
| Support vectors | about 192 | about 132 | about 27 | about 9 |
| Share of points strictly inside the tube | about 0.05 | about 0.36 | about 0.88 | about 0.97 |

A tube narrower than the noise makes almost every point a support vector; a tube wider than the noise leaves only a handful.
The counts do not add up exactly: at every $\epsilon$ a few points (at most 5, each less than 0.001 inside the boundary) sit strictly inside the tube yet are support vectors, because libsvm stops at its tolerance rather than the exact optimum.

## Pitfalls

- **Unscaled features.**
  Always standardize in a pipeline; the default `gamma="scale"` assumes it.
- **Tuning C and gamma one at a time.**
  They interact; search a joint log grid.
- **Reading `decision_function` as a probability.**
  It is a signed distance; calibrate if you need probabilities.
- **Running kernel SVC on a million rows.**
  Training time grows quadratically or worse; use `LinearSVC`, kernel approximation (`Nystroem`, `RBFSampler`) plus a linear model, or boosting.
- **Expecting interpretable coefficients from an RBF SVM.**
  The model is a weighted sum of kernels around support vectors; use permutation importance or a different model if explanation is required.
- **Ignoring class imbalance.**
  Use `class_weight` and evaluate with PR AUC, not accuracy.

## Flashcards

#flashcards/ds/sup

What is the margin of a linear SVM in terms of $w$?
?
$2/\|w\|$, after scaling so the closest points satisfy $y f(x) = 1$; maximizing it means minimizing $\|w\|^2$.

Write the soft-margin SVM as a penalized loss.
?
$\min_w \frac12\|w\|^2 + C\sum_i \max(0, 1 - y_i f(x_i))$: hinge loss plus an L2 penalty, with $C$ the inverse penalty strength.

What are support vectors?
?
Training points with nonzero dual weight $\alpha_i$: those on or inside the margin.
Removing any other point leaves the solution unchanged.

Why does the kernel trick work for SVMs?
?
The dual objective and the prediction use the data only through inner products, so replacing them with $k(x, x') = \phi(x)^\top\phi(x')$ fits a linear model in feature space without computing $\phi$.

What does a large RBF gamma do?
?
Shrinks each support vector's radius of influence, so the boundary wraps around individual points and the model overfits.

What does a large C do?
?
Penalizes margin violations heavily, giving a narrower margin, fewer support vectors and a model that follows the training data more closely.

Hinge loss or log loss: which is zero for a confidently correct point?
?
Hinge loss, exactly zero for margin $y f(x) \ge 1$; log loss is positive for every finite margin.

How do you get probabilities from an SVM?
?
Calibrate the decision function (Platt sigmoid or isotonic) with `CalibratedClassifierCV(SVC(), ensemble=False)`; the old `probability=True` flag is deprecated since scikit-learn 1.9.

What is the epsilon-insensitive loss in SVR?
?
$\max(0, |y - f(x)| - \epsilon)$: errors inside a tube of half-width $\epsilon$ cost nothing, and at the exact optimum those points are not support vectors.

When is an SVM still a good choice today?
?
Small to medium data with a smooth boundary, high-dimensional sparse data such as text (linear SVM), or when a custom kernel encodes domain similarity.

## Connections

- Before this: [Logistic Regression](02-Logistic-Regression.md) for the loss-plus-penalty view and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- Next: [Decision Trees](06-Decision-Trees.md) and [Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), the usual winners on large tabular data, and [Ensembles](09-Ensembles-Stacking-and-Blending.md), where an SVM is a useful diverse base model.
- Related: [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md) for SGD on the hinge loss, [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for the one-class SVM, and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md) for searching $C$ and $\gamma$.
- In The-Quant-Prep: [Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md) for the dual and complementary slackness.
- Labs: [Codebasics SVM](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/10_svm), [scikit-learn SVM notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-svm.ipynb) and the [SVM lesson](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), chapter 12: SVMs as penalized loss, kernels and SVR.
- Cortes and Vapnik, "Support-vector networks", *Machine Learning* 20(3), 1995: the soft-margin SVM.
- Hsu, Chang and Lin, "A practical guide to support vector classification" (2003, National Taiwan University technical report): scaling and the $C$-$\gamma$ grid search.
- Scholkopf and Smola, *Learning with Kernels* (MIT Press, 2002): the full kernel-methods theory.
- Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods", in *Advances in Large Margin Classifiers* (1999).
- [scikit-learn user guide: support vector machines](https://scikit-learn.org/stable/modules/svm.html), including complexity and kernel notes.
