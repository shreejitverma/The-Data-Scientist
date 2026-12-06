---
type: concept
level: core
track: [ml]
status: solid
prereqs: [feature-engineering, data-leakage, train-validation-test-splits-and-cross-validation]
est_hours: 3
sources: [Guyon and Elisseeff - An introduction to variable and feature selection - JMLR 2003, Guyon Weston Barnhill and Vapnik - Gene selection for cancer classification using support vector machines - Machine Learning 2002, Meinshausen and Buhlmann - Stability selection - JRSS B 2010, Tibshirani - Regression shrinkage and selection via the lasso - JRSS B 1996, Kuhn and Johnson - Feature Engineering and Selection 2019 ch 10-12, Strobl Boulesteix Zeileis and Hothorn - Bias in random forest variable importance measures - BMC Bioinformatics 2007, https://scikit-learn.org/stable/modules/feature_selection.html]
---

# Feature Selection

Feature selection keeps the inputs that carry signal and drops the rest, to make models simpler, cheaper, more stable and easier to explain.
It is also one of the easiest places to fool yourself, because every selection rule that looks at the labels is a fitted step that must be cross-validated.

## TL;DR

- Filters score each feature on its own (variance, correlation or ANOVA F, mutual information, chi-squared): fast and model-agnostic, but blind to interactions and redundancy, and linear filters miss nonlinear effects.
- Wrappers (recursive feature elimination, forward or backward sequential selection) search subsets with a model: they capture what the model can use, at a high compute cost and with a real risk of overfitting the selection.
- Embedded methods select while fitting: L1 penalties zero out coefficients, tree ensembles rank features by importance.
- Stability selection refits a sparse model on many subsamples and keeps features selected most of the time, which controls false selections far better than a single fit.
- Correlated features share or split importance, so "unimportant" can mean "redundant with something kept"; and selection must run inside each CV training fold.
- Selection rarely raises accuracy much for regularized or tree models; its main payoffs are cost, latency, robustness to drift and interpretability.

## Learning objectives

- Choose among filter, wrapper and embedded selection for a given dataset size, model and goal.
- Explain why linear filters miss nonlinear effects and why mutual information catches them.
- Run RFE, sequential selection, L1 selection and stability selection in scikit-learn.
- Interpret importance and selection results in the presence of correlated features.
- Embed selection in a pipeline so that its cross-validated score is honest.

## Core concepts

### Why select at all

| Goal | Why selection helps |
| :--- | :--- |
| Cost and latency | Fewer features to compute, store, join and serve |
| Robustness | Fewer inputs that can drift, break upstream or go missing |
| Interpretability | A short list of drivers is easier to explain and audit |
| Accuracy | For unregularized models, k-NN and small data, dropping noise reduces variance |
| Insight | Which signals matter is itself a finding, with caveats |

For ridge-penalized linear models and gradient boosting, accuracy gains from selection are usually small, because the model already down-weights weak inputs.

### Filter methods

Score each feature against the target independently, keep the top $k$ or those above a threshold.

| Filter | Measures | Catches nonlinear effects? | Notes |
| :--- | :--- | :--- | :--- |
| Variance threshold | Spread of the feature alone | n/a | Drops constant and near-constant columns; no label used |
| Pearson correlation, ANOVA F (`f_classif`, `f_regression`) | Linear association | No | Fast, interpretable p-values |
| Mutual information (`mutual_info_classif`) | Any dependence, from a nearest-neighbor estimate | Yes | Noisier; needs more rows |
| Chi-squared (`chi2`) | Dependence for non-negative counts or frequencies | Partly | Classic for bag-of-words text |

Mutual information is $I(X; Y) = \sum p(x, y) \log \frac{p(x, y)}{p(x)p(y)}$, zero exactly when $X$ and $Y$ are independent ([Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md)).

> [!warning] Filters judge features one at a time
> A feature useless alone can be essential in combination (an XOR-like interaction), and two copies of the same signal both score high.
> Filters are a first screen for very wide data, not a final answer.

### Wrapper methods

Wrappers use model performance to search over subsets.

- **Recursive feature elimination (RFE)**: fit, drop the feature with the smallest coefficient magnitude or importance, refit, repeat (Guyon et al., 2002).
  `RFECV` picks the number of features by cross-validation.
- **Sequential feature selection**: forward selection starts empty and adds the feature that most improves the CV score; backward starts full and removes.
  `SequentialFeatureSelector` costs about $p \times k \times$ folds fits for $k$ steps.

Exhaustive search over $2^p$ subsets is infeasible beyond about 20 features, and greedy searches can still overfit the validation score when $p$ is large and $n$ small.

### Embedded methods

Selection happens as a side effect of fitting:

- **L1 (lasso) penalties** drive some coefficients exactly to zero; the strength $\lambda$ (or $C = 1/\lambda$) sets how many survive.
  With correlated features, the lasso tends to keep one of a group somewhat arbitrarily ([The-Quant-Prep Regularization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md)).
- **Tree importances** (mean decrease in impurity) rank features by how much their splits reduce training loss; they are computed on training data and inflated for high-cardinality and continuous noise features (Strobl et al., 2007).
- **`SelectFromModel`** wraps either: keep features whose coefficient or importance exceeds a threshold.

Permutation importance on held-out data is the safer ranking for trees; see [Model Interpretability](13-Model-Interpretability-and-Explainability.md).

### Stability selection

A single lasso fit's selected set changes a lot with small data perturbations.
Stability selection (Meinshausen and Buhlmann, 2010) repeats the sparse fit on many random half-samples and keeps features selected in at least a fraction $\pi_{\text{thr}}$ (for example 0.8) of them.
Under mild conditions it bounds the expected number of falsely selected noise features, which a single fit cannot do.

### Correlated features and redundancy

```mermaid
flowchart TD
    A[Two correlated features carry the same signal] --> B{Method}
    B -->|Univariate filter| C[Both score high; both kept]
    B -->|Lasso| D[One kept, one dropped, somewhat arbitrarily]
    B -->|Tree importance| E[Credit split between them]
    B -->|Permutation importance| F[Each looks less important, because the other covers for it]
    F --> G[Group correlated features and test them together]
```

If a selected set is meant to inform people ("these are the drivers of churn"), cluster correlated features first and report groups; the choice within a group is often a coin flip.
Clustered importance is developed in [The-Quant-Prep Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md).

### Selection inside cross-validation

Any selection rule that uses labels is part of the model.
Put it in the pipeline (`make_pipeline(StandardScaler(), SelectKBest(f_classif, k=6), LogisticRegression())`) so each CV training fold selects its own features.
Selecting on all rows first can report high accuracy on pure noise, as [Data Leakage](04-Data-Leakage.md) shows with 87 percent CV accuracy on coin-flip labels.

```mermaid
flowchart LR
    A[Wide data] --> B[Unsupervised screens: drop constants, duplicates, near-empty columns]
    B --> C[Pipeline: supervised selection plus model]
    C --> D[Cross-validate the whole pipeline]
    D --> E[Check stability of the selected set across folds]
```

## Worked examples

All numbers below are computed in [code/feature_selection.py](code/feature_selection.py).
The data has 800 rows, 50 standard-normal features and a binary label from a known logistic model: $x_0$ to $x_3$ act linearly, $x_4$ acts only through $x_4^2$ (a U-shape), $x_5$ is a noisy copy of $x_0$, and $x_6$ to $x_{49}$ are pure noise.

### Example 1: filters

Adding a constant column and a column that is nonzero in one row, a variance threshold of 0.01 keeps 50 of 52 columns: exactly the two degenerate ones go.
Taking the top 6 by each filter:

| Filter | Linear features found (of 4) | U-shaped $x_4$ in top 6? | Rank of $x_4$ | Proxy $x_5$ kept? | Noise features kept |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ANOVA F | 4 | No | 47 | Yes | 1 |
| Chi-squared (on min-max scaled features) | 4 | No | 47 | Yes | 1 |
| Mutual information | 2 | Yes | 1 | Yes | 2 |

- The linear filters find every linear feature but rank $x_4$ 47th of 50: its effect is symmetric, so its correlation with the label is near zero.
- Mutual information ranks $x_4$ first, but its noisier estimates let two noise features displace two linear ones.
- Every filter also keeps the redundant proxy $x_5$, because filters do not know it duplicates $x_0$.

### Example 2: wrappers

| Method | Linear found | $x_4$ | Proxy | Noise |
| :--- | :--- | :--- | :--- | :--- |
| RFE with logistic regression, 6 features | 4 | No | No | 2 |
| Forward sequential selection, 6 features, 3-fold CV | 4 | No | No | 2 |

Both drop the redundant proxy, because given $x_0$ it adds nothing to the model.
Both miss $x_4$, because a linear model cannot use a U-shaped effect: a wrapper selects what its model can exploit, not what is informative.
With 6 slots and only 4 usable features, each fills the last two with noise.

### Example 3: embedded selection

- L1 logistic regression with $C = 0.05$ keeps 6 features: all 4 linear ones and 2 noise features; no proxy, no $x_4$.
- A random forest's top 6 by impurity importance contains all 4 linear features, $x_4$ and the proxy, with no noise: trees capture the U-shape, and they split credit between $x_0$ and its copy.

### Example 4: stability selection

L1 logistic regression refit on 100 random half-samples, with selection frequencies rounded to one decimal because solver details move them by a few hundredths:

| Feature | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ (proxy) | Most frequent noise feature |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Selection frequency (about) | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.2 | 0.1 |

At a threshold of 0.8 the stable set is exactly $\{x_0, x_1, x_2, x_3\}$.
The two noise features a single L1 fit kept in Example 3 are selected in at most about 10 percent of half-samples, so stability selection removes them.

### Example 5: selection inside CV

Logistic regression, 5-fold CV accuracy:

- All 50 features: between 0.70 and 0.74.
- Top 6 by ANOVA F, selected inside each training fold: between 0.73 and 0.77.
- Only $x_0$ to $x_3$ (an oracle that knows the truth): between 0.74 and 0.78.

For a logistic regression with only the default mild L2 penalty, 44 noise features on 800 rows still cost accuracy, and honest in-pipeline selection beats all 50 features by more than 0.02 and recovers more than half of the gap to the oracle.

### Example 6: a correlated proxy hides importance

A random forest on 3,000 rows, with permutation importance (drop in test accuracy) for $x_0$:

- Without the proxy in the data: about 0.11.
- With the proxy: $x_0$ falls to 0.02 to 0.05, and the proxy gets 0.01 to 0.04.

Together they sum to 0.04 to 0.07, about half of $x_0$'s importance alone, because when one is shuffled the forest falls back on the other.
A naive reading says "$x_0$ is weak"; the truth is "the signal is strong and shared between two columns".
Test accuracy is about 0.8 without the proxy and no higher with it: the redundant column did not help.

## Pitfalls

- **Selecting on all rows before cross-validation.**
  The CV score is then optimistic, without limit on wide data; put selection in the pipeline.
- **Using linear filters for nonlinear effects.**
  Symmetric or interaction effects score near zero on correlation and F tests; use mutual information or model-based selection.
- **Reading a dropped feature as irrelevant.**
  It may be redundant with a kept one, or unusable by the chosen model; say which.
- **Trusting one lasso fit's selected set.**
  Check stability across bootstrap or CV folds before naming "the drivers".
- **Using impurity importance for selection on raw data.**
  It favors high-cardinality and continuous features and is measured on training data; prefer permutation importance on held-out data.
- **Wrapper search on small data with many features.**
  Greedy subset search overfits the CV score; use nested CV or prefer embedded methods.
- **Selecting for accuracy when the goal is cost.**
  State the goal: a model with 10 features that loses 0.002 AUC may be the better product.

## Flashcards

#flashcards/ds/ml

What are the three families of feature selection?
?
Filters, which score features one at a time; wrappers, which search subsets using a model's CV score; and embedded methods, which select while fitting, such as L1 penalties and tree importance.

Why does an ANOVA F filter miss a feature with a U-shaped effect?
?
The F test measures linear association with the label.
A symmetric U-shape has near-zero linear correlation even when the dependence is strong.

What does mutual information detect that correlation does not?
?
Any statistical dependence, including nonlinear and non-monotone relationships.
It is zero only under independence.

How does recursive feature elimination work?
?
Fit a model, remove the feature with the smallest coefficient or importance, refit, and repeat until the target number of features remains.

What is stability selection?
?
Refit a sparse model on many random subsamples and keep features selected in at least a threshold fraction of them, which controls false selections.

How do correlated features affect permutation importance?
?
Shuffling one leaves its correlated partner intact, so each looks less important than the shared signal really is.

Where must supervised feature selection happen in a CV workflow?
?
Inside each training fold, as a pipeline step, so validation folds never influence which features are chosen.

Why might a wrapper with logistic regression drop an informative feature?
?
The wrapper keeps what its model can use.
A linear model cannot exploit a nonlinear effect, so the feature does not improve its score.

## Connections

- Before this: [Feature Engineering](06-Feature-Engineering.md), [Data Leakage](04-Data-Leakage.md) and [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Model Interpretability and Explainability](13-Model-Interpretability-and-Explainability.md) and [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md).
- Related: [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md) for reducing dimension by combining features instead of selecting them, and [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for mutual information.
- In The-Quant-Prep: [Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for MDI, MDA, single-feature and clustered importance, and [Regularization: Ridge, Lasso and Elastic Net](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md) for the lasso's geometry.
- Labs: [Data Science With Python: feature selection lesson](../90-Archive/08-Machine-Learning/Data-Science-With-Python) and [random forest notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/11_random_forest).

## Further reading

- Guyon and Elisseeff, "An introduction to variable and feature selection", *JMLR* 3 (2003): the standard overview.
- Guyon, Weston, Barnhill and Vapnik, "Gene selection for cancer classification using support vector machines", *Machine Learning* 46 (2002): recursive feature elimination.
- Meinshausen and Buhlmann, "Stability selection", *Journal of the Royal Statistical Society B* 72(4) (2010).
- Tibshirani, "Regression shrinkage and selection via the lasso", *Journal of the Royal Statistical Society B* 58(1) (1996).
- Kuhn and Johnson, *Feature Engineering and Selection* (2019), chapters 10 to 12: filters, wrappers and selection bias, free online.
- Strobl, Boulesteix, Zeileis and Hothorn, "Bias in random forest variable importance measures", *BMC Bioinformatics* 8 (2007).
- [scikit-learn user guide: feature selection](https://scikit-learn.org/stable/modules/feature_selection.html).
