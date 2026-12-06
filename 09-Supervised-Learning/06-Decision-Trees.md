---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [information-theory-for-ml, bias-variance-overfitting-and-regularization]
est_hours: 3
sources: [Breiman Friedman Olshen and Stone - Classification and Regression Trees 1984, Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 9.2, James Witten Hastie and Tibshirani - An Introduction to Statistical Learning 2nd ed ch 8, Quinlan - C4.5 Programs for Machine Learning 1993, https://scikit-learn.org/stable/modules/tree.html]
---

# Decision Trees

A decision tree asks a sequence of yes-or-no questions about the features and predicts from the answers.
Trees are rarely the best model on their own, but they are the building block of random forests and gradient boosting, so understanding one tree well is understanding most of tabular machine learning.

## TL;DR

- CART grows a binary tree greedily: at each node it tries every feature and threshold and keeps the split that most reduces impurity (Gini or entropy for classes, squared error for regression).
- An unrestricted tree memorizes the training set (training accuracy 1.0); control it by limiting depth and leaf size, or grow it fully and prune.
- Cost-complexity pruning minimizes $R(T) + \alpha|T|$; choosing $\alpha$ by CV cut a 16-leaf tree to 4 leaves at about the same accuracy on the breast-cancer data.
- Trees need no scaling, handle mixed features and interactions, and scikit-learn trees accept missing values natively.
- Trees are unstable: across 200 bootstrap samples the root split used 5 different features; this high variance is what ensembles exploit.
- Trees cannot extrapolate: beyond the training range they predict a constant.

## Learning objectives

- Describe the CART algorithm and compute a split by hand for classification and regression.
- Compare Gini impurity, entropy and misclassification error.
- Control tree complexity with pre-pruning hyperparameters and cost-complexity pruning.
- Explain how trees handle missing values, categorical features and monotone transforms.
- Explain why trees are interpretable yet unstable, and what that implies for ensembles.

## Core concepts

### How CART grows a tree

CART (Breiman, Friedman, Olshen and Stone 1984) builds a binary tree top-down:

1. At a node holding samples $S$, consider every feature $j$ and every threshold $t$ between consecutive sorted values.
2. Split $S$ into $S_L = \{x_j \le t\}$ and $S_R = \{x_j > t\}$ and score the weighted child impurity $\frac{|S_L|}{|S|} I(S_L) + \frac{|S_R|}{|S|} I(S_R)$.
3. Keep the split with the largest impurity decrease, then recurse on each child.
4. Stop when a node is pure or a stopping rule fires; each leaf predicts the majority class (or class proportions) or the mean target.

The search is greedy: each split is the best one available now, with no lookahead.
Finding the globally optimal tree is NP-hard, so greedy growth plus pruning is the practical compromise.

```mermaid
flowchart TD
    A[Node with samples S] --> B[For each feature and threshold, compute weighted child impurity]
    B --> C{Best impurity decrease above min_impurity_decrease and children above min_samples_leaf?}
    C -- no --> D[Make a leaf: majority class or mean]
    C -- yes --> E[Split into left and right]
    E --> F[Recurse on left child]
    E --> G[Recurse on right child]
```

### Impurity measures

For a node with class proportions $p_k$:

| Measure | Formula | Notes |
| :--- | :--- | :--- |
| Gini impurity | $1 - \sum_k p_k^2$ | scikit-learn default; probability that two random draws disagree |
| Entropy | $-\sum_k p_k \log_2 p_k$ | Splits by information gain (ID3, C4.5); slightly favors balanced splits |
| Misclassification error | $1 - \max_k p_k$ | Too insensitive for growing; sometimes used for pruning |

Gini and entropy are both strictly concave, so any split that sharpens the class proportions lowers them; misclassification error is piecewise linear and can show zero gain for a split that clearly helps.
In practice Gini and entropy choose the same split most of the time.

For regression the impurity is the within-node squared error, so the best split minimizes $\sum_{i \in S_L}(y_i - \bar y_L)^2 + \sum_{i \in S_R}(y_i - \bar y_R)^2$ and leaves predict the mean.
`criterion="absolute_error"` (median leaves) is robust to outliers; `"poisson"` suits counts.

> [!info] Covered in depth elsewhere
> A Gini split worked by hand (6 up and 4 down days, two candidate splits) is in [The-Quant-Prep: Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md); Example 1 below redoes it with entropy.
> Entropy and information gain as quantities are defined in [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).

### Controlling complexity

An unrestricted tree keeps splitting until leaves are pure, so it memorizes the training set: low bias, very high variance.
Two strategies control it.

**Pre-pruning** (stopping rules) in scikit-learn:

| Hyperparameter | Effect |
| :--- | :--- |
| `max_depth` | Caps the number of questions per path; the bluntest control |
| `min_samples_leaf` | Each leaf must hold at least this many samples; smooths predictions and probabilities |
| `min_samples_split` | A node needs this many samples to be split |
| `max_leaf_nodes` | Grows best-first until this many leaves |
| `min_impurity_decrease` | A split must reduce weighted impurity by at least this much |

Stopping rules can be short-sighted: a split with little gain can enable a very good split below it (the XOR problem).

**Post-pruning** grows a large tree, then cuts it back.
Cost-complexity (weakest-link) pruning defines, for a subtree $T$ with $|T|$ leaves and training error $R(T)$,

$$
R_\alpha(T) = R(T) + \alpha\,|T| .
$$

For each $\alpha$ there is a unique smallest subtree minimizing $R_\alpha$, and as $\alpha$ grows these subtrees are nested: the algorithm repeatedly collapses the internal node whose removal increases $R(T)$ least per leaf removed.
`cost_complexity_pruning_path` returns the sequence of effective $\alpha$ values; pick $\alpha$ by cross-validation and pass it as `ccp_alpha`.
In scikit-learn, $R(T)$ is the weighted impurity of the leaves, not the misclassification rate.

### What trees do well

- **No scaling needed**: a split depends only on the order of values, so any monotone transform of a feature (log, rank, standardization) gives the same tree.
- **Interactions for free**: a path "income above 50k and age below 30" is an interaction learned without being specified.
- **Mixed types and messy data**: numeric and encoded categorical features side by side, robust to outliers in the features.
- **Missing values**: since version 1.3, scikit-learn trees try sending missing values left and right at each split and keep the better side; classic CART instead uses surrogate splits (rpart in R).
- **Readable when small**: a depth-3 tree is a flowchart a stakeholder can check.

Categorical features: scikit-learn's single trees need them encoded (one-hot or ordinal); `HistGradientBoosting`, LightGBM and CatBoost split on categories natively ([Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md)).

### What trees do badly

- **Instability**: an early split decides the whole subtree, so a small change in the data can produce a very different tree.
  Interpretations of a single tree are therefore fragile.
- **Axis-aligned, piecewise-constant fits**: a diagonal boundary or a smooth trend needs many small steps.
- **No extrapolation**: outside the training range each feature falls into an edge leaf, so predictions are flat.
- **Bias in impurity importance**: features with many possible thresholds get more chances at lucky splits ([Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md)).

> [!tip] Intuition
> One deep tree is a low-bias, high-variance estimator, which is exactly the ingredient averaging wants.
> Bagging and random forests average many such trees to kill the variance; boosting adds many shallow trees to kill the bias.

> [!warning] Common mistake
> Explaining a business process with the splits of one fully grown tree.
> Refit on a bootstrap sample and the story changes; prune hard, check stability across resamples, or use the tree only as a first look.

## Worked examples

All numbers below are computed in [code/decision_trees.py](code/decision_trees.py).

### Example 1: information gain for the QP split

A node has 6 positives and 4 negatives, entropy $H(0.6) = 0.971$ bits.

- Split A sends $(4, 0)$ left and $(2, 4)$ right: child entropy $0.4 \times 0 + 0.6 \times H(1/3) = 0.6 \times 0.918 = 0.551$, gain $0.420$.
- Split B sends $(3, 1)$ and $(3, 3)$: child entropy $0.4 \times 0.811 + 0.6 \times 1 = 0.925$, gain $0.046$.

Entropy agrees with Gini (worked in The-Quant-Prep) that split A is far better.

### Example 2: a regression split by hand

Eight points with $x = 1, \dots, 8$ and $y = (5, 6, 5, 7, 15, 16, 14, 17)$.
The root has squared error 197.88 around the mean 10.625.
Trying all seven thresholds, $x \le 4.5$ wins: the left leaf predicts 5.75 with squared error 2.75, the right leaf 15.5 with squared error 5.0, for a total of 7.75.
`DecisionTreeRegressor(max_depth=1)` picks the same threshold, 4.5, the midpoint between the two values it separates.

### Example 3: cost-complexity pruning on breast-cancer data

A stratified 70/30 split of the 569 tumors:

| Tree | Leaves | Depth | Train accuracy | 5-fold CV accuracy (train part) | Test accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fully grown | 16 | 6 | 1.000 | about 0.92 | about 0.91 |
| Pruned, $\alpha \approx 0.0196$ chosen by CV | 4 | 3 | about 0.96 | about 0.92 | about 0.90 |

The pruning path has 12 $\alpha$ values; CV compares the 11 that leave more than the root and picks one that leaves 4 leaves.
The pruned tree gives up perfect training accuracy, keeps about the same test accuracy (about 0.90 against about 0.91 on 171 rows), and is a quarter of the size:

```text
worst perimeter <= 106.10                                     -> benign
worst perimeter >  106.10 and <= 115.35, mean texture <= 19.48 -> benign
worst perimeter >  106.10 and <= 115.35, mean texture >  19.48 -> malignant
worst perimeter >  115.35                                     -> malignant
```

That is a rule set a clinician can check, which the 16-leaf tree is not.

### Example 4: instability

Refit a depth-3 tree on 200 bootstrap resamples of the breast-cancer data and record the root split:

- 5 different features appear at the root.
- The most common, worst perimeter, is chosen only about 79 times; worst concave points about 36 times and worst radius about 33 times.

Two fully grown trees trained on disjoint halves of the data disagree on about 6 percent of all 569 predictions.
Most of that disagreement is variance, which averaging removes ([Bagging and Random Forests](07-Bagging-and-Random-Forests.md)).

### Example 5: missing values that carry signal

4,000 rows, where positives hide feature $x_1$ 40 percent of the time and negatives only 5 percent (24.5 percent missing overall).
5-fold CV accuracy of a depth-5 tree:

| Handling | CV accuracy |
| :--- | ---: |
| Native NaN support (missing values routed to the better side) | about 0.86 |
| Mean imputation | about 0.85 |
| Mean imputation plus a missing-indicator column | about 0.85 |

Native handling treats "missing" as information and wins by about a point; imputing the mean blurs missing rows into the middle of the distribution.
The indicator did not help this depth-5 tree, which suggests it could already isolate the imputed value; with deeper trees or other models the indicator is the usual fix.

### Example 6: no extrapolation

A depth-4 regression tree fit to $y = 2x$ on $[0, 10]$ predicts 19.4 at $x = 10$, at $x = 20$ and at $x = 100$, where the truth is 20, 40 and 200.
Use a linear model, or model the trend separately, when predictions must go beyond the training range ([Forecasting with ML](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md)).

## Pitfalls

- **Leaving the defaults on a single tree.**
  scikit-learn grows until leaves are pure; set `min_samples_leaf`, `max_depth` or `ccp_alpha` from CV.
- **Interpreting one tree's splits as the truth.**
  Check stability across bootstrap samples before telling a story.
- **One-hot encoding a high-cardinality category for a single tree.**
  Each dummy is a weak split candidate; use target encoding with CV or a model with native categorical support.
- **Trusting leaf probabilities from deep trees.**
  Pure leaves give probabilities of exactly 0 or 1; use larger leaves or calibrate.
- **Expecting a trend beyond the data.**
  Trees predict a constant outside the training range.
- **Reading impurity importance as relevance.**
  It is in-sample and biased toward high-cardinality features; use permutation importance on held-out data.

## Flashcards

#flashcards/ds/sup

How does CART choose a split?
?
It tries every feature and every threshold between sorted values and keeps the one with the largest decrease in weighted child impurity.

Write Gini impurity and entropy for class proportions $p_k$.
?
Gini: $1 - \sum_k p_k^2$.
Entropy: $-\sum_k p_k \log_2 p_k$.

Why is misclassification error a poor criterion for growing trees?
?
It is piecewise linear in the proportions, so a split that sharpens class purity can show zero decrease; Gini and entropy are strictly concave and reward it.

What does a regression tree leaf predict, and what does the split minimize?
?
The mean target in the leaf; the split minimizes the total within-child squared error.

What is cost-complexity pruning?
?
Minimize $R(T) + \alpha|T|$ over subtrees; larger $\alpha$ gives smaller nested subtrees, and $\alpha$ is chosen by cross-validation.

Why don't trees need feature scaling?
?
Splits depend only on the order of a feature's values, so any monotone transform leaves the tree unchanged.

Why are single trees unstable?
?
Greedy early splits determine everything below them, so a small data change can change the root and the whole tree; in 200 bootstraps the root used 5 different features.

What does a tree predict beyond the training range of a feature?
?
The value of the edge leaf: a constant, so it cannot extrapolate trends.

How do scikit-learn trees handle missing values?
?
At each split they try sending missing values to the left and to the right and keep the better choice (since version 1.3).
Classic CART uses surrogate splits instead.

## Connections

- Before this: [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) and [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- Next: [Bagging and Random Forests](07-Bagging-and-Random-Forests.md) and [Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), which turn unstable trees into strong models, and [Rule Lists](10-Interpretable-Models-GAMs-and-Rule-Lists.md) for interpretable alternatives.
- Related: [Missing Data](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md), [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for encoding categories, and [Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for impurity versus permutation importance.
- In The-Quant-Prep: [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md) for the Gini worked example and trees on low signal-to-noise data, and [Feature Importance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for MDI bias.
- Labs: [Codebasics decision tree](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/9_decision_tree) and [Machine Learning with Tree-Based Models in Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python) (classification and regression trees chapter).

## Further reading

- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning* (2nd ed.), chapter 8: trees, pruning and the path to ensembles.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), section 9.2: CART, impurity measures, cost-complexity pruning, missing values and instability.
- Breiman, Friedman, Olshen and Stone, *Classification and Regression Trees* (Wadsworth, 1984): the original CART book.
- Quinlan, *C4.5: Programs for Machine Learning* (Morgan Kaufmann, 1993): the entropy-based family.
- [scikit-learn user guide: decision trees](https://scikit-learn.org/stable/modules/tree.html), including missing-value support and [minimal cost-complexity pruning](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html).
