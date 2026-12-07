---
type: concept
level: advanced
track: [analyst, product, ml]
status: solid
prereqs: [linear-and-regularized-regression-for-prediction, logistic-regression, gradient-boosting-xgboost-lightgbm-and-catboost]
est_hours: 3
sources: [Hastie and Tibshirani - Generalized Additive Models 1990, Wood - Generalized Additive Models An Introduction with R 2nd ed 2017, Lou Caruana Gehrke and Hooker - Accurate intelligible models with pairwise interactions - KDD 2013, Nori Jenkins Koch and Caruana - InterpretML a unified framework for machine learning interpretability - arXiv 2019, Rudin - Stop explaining black box machine learning models for high stakes decisions - Nature Machine Intelligence 2019, Letham Rudin McCormick and Madigan - Interpretable classifiers using rules and Bayesian analysis - Annals of Applied Statistics 2015, Siddiqi - Credit Risk Scorecards 2006, https://scikit-learn.org/stable/modules/ensemble.html#interaction-constraints]
---

# Interpretable Models: GAMs, EBMs, Rule Lists and Scorecards

An interpretable (glass-box) model is one whose full decision logic a person can read and check.
In credit, insurance, medicine and anything audited, that is often a requirement, and the accuracy cost is frequently much smaller than people assume.

## TL;DR

- A generalized additive model (GAM) predicts $g(\mathbb{E}[y]) = \beta_0 + \sum_j f_j(x_j)$: one learned curve per feature, which is the explanation.
- Fit the curves with penalized splines or with boosting restricted to one feature per tree (the explainable boosting machine, EBM, idea); adding a few pairwise terms gives a GA2M.
- On data with one real interaction, an additive model reached test $R^2$ about 0.77, a GA2M with that one pair about 0.85, and unrestricted boosting about 0.84: the glass box matched the black box.
- Rule lists and small trees are readable if-then logic; scorecards turn a binned logistic regression into integer points that sum to a score.
- Prefer a glass-box model when stakes are high and it performs close to the black box; post-hoc explanations of a black box are approximations that can mislead (Rudin 2019).

## Learning objectives

- Write the GAM and GA2M model forms and explain why their components are the explanation.
- Fit a GAM in scikit-learn with splines, and a boosted GAM with interaction constraints.
- Explain how an EBM is trained and implement the core of one.
- Build a points-based scorecard from a binned logistic regression with PDO scaling.
- Compare rule lists, small trees and sparse linear models against a black box.
- Decide between a glass-box model and post-hoc explanation for a given setting.

## Core concepts

### Glass-box versus post-hoc

| Approach | What you get | Faithful to the model? | Typical tools |
| :--- | :--- | :--- | :--- |
| Glass-box model | The model itself is the explanation | Exactly | Sparse linear and logistic models, GAMs, EBMs, rule lists, scorecards, small trees |
| Post-hoc explanation of a black box | An approximation of what the model does | Approximately, sometimes misleadingly | SHAP, LIME, permutation importance, partial dependence |

Rudin (2019) argues that for high-stakes decisions one should use interpretable models instead of explaining black boxes, because in many tabular problems the accuracy gap is small and post-hoc explanations can be incomplete or wrong.
Post-hoc methods are covered in [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md); this note is about models that need no such approximation.

> [!tip] Intuition
> A GAM is a linear model where each coefficient is replaced by a curve.
> You can plot every curve, read how each feature moves the prediction, and add up the contributions yourself for any individual case.

### Generalized additive models

$$
g\big(\mathbb{E}[y \mid x]\big) = \beta_0 + f_1(x_1) + f_2(x_2) + \cdots + f_p(x_p),
$$

with link $g$ (identity for regression, logit for classification) and each $f_j$ a smooth function with mean zero over the data (Hastie and Tibshirani 1990).

- **Splines**: represent each $f_j$ in a B-spline basis and fit all coefficients at once with a smoothness penalty.
  In scikit-learn, `SplineTransformer` plus `Ridge` or `LogisticRegression` is a GAM, because the spline columns of different features never multiply.
  Dedicated tools (R's `mgcv`, Python's `pyGAM`) choose the smoothness of each curve automatically.
- **Backfitting**: cycle through the features, fitting each $f_j$ to the partial residual $y - \beta_0 - \sum_{k \ne j} f_k(x_k)$ until convergence; this is the classic algorithm.
- **Categorical features** get one value per level, which is just a one-hot term.

A GAM cannot represent interactions: the effect of $x_1$ is the same whatever $x_2$ is.
That is both its strength (each feature has one story) and its limitation.

### GA2M and explainable boosting machines

A **GA2M** adds a small number of pairwise terms $f_{jk}(x_j, x_k)$, each viewable as a heat map (Lou, Caruana, Gehrke and Hooker 2013).
The pairs are chosen by a fast screening step (FAST) that ranks candidate pairs by how much they reduce the residual error.

An **explainable boosting machine** (EBM, in Microsoft's InterpretML) fits a GA2M by gradient boosting:

1. Cycle round-robin through the features; for each feature, fit a tiny tree using only that feature to the current residuals, and add it with a very small learning rate.
2. Repeat for thousands of rounds, so the order of features does not matter.
3. Bag the whole procedure and average, then detect and add the strongest pairwise interactions the same way.
4. Collapse each feature's trees into a lookup table: the shape function.

Prediction is a sum of table lookups, so it is fast, and each term can be plotted and edited by a domain expert.

scikit-learn's histogram gradient boosting gets close with `interaction_cst`: `"no_interactions"` gives a boosted GAM, and a list of feature groups such as `[[0], [1], [2], [3], [4, 5], [6], [7]]` for 8 features allows only the interaction inside $\{4, 5\}$, giving a GA2M.
List every feature: scikit-learn puts any unlisted features into one extra group whose members can all interact, so `[[0], [1], [4, 5]]` would let features 2, 3, 6 and 7 interact freely.

```python
# Not executed: pygam and interpret are not installed in this vault's environment.
from interpret.glassbox import ExplainableBoostingClassifier
from pygam import LogisticGAM, s, f

ebm = ExplainableBoostingClassifier(interactions=10).fit(X_train, y_train)
ebm.explain_global()  # one shape plot per feature and per pair

gam = LogisticGAM(s(0) + s(1) + f(2)).gridsearch(X_train, y_train)  # spline, spline, factor
```

### Rule lists and small trees

A **rule list** is an ordered sequence of if-then rules ending in a default:

```text
if prior_arrests > 3 and age < 25: high risk
else if prior_arrests > 0:         medium risk
else:                              low risk
```

- A shallow decision tree is a set of rules, one per leaf ([Decision Trees](06-Decision-Trees.md)).
- Bayesian rule lists (Letham et al. 2015) and CORELS (Angelino et al. 2018) search for short, accurate lists with a prior or certificate of optimality.
- RuleFit (Friedman and Popescu 2008) extracts many rules from a tree ensemble and selects a few with the lasso.

Rule models shine when a decision must be stated in a sentence or a policy document; they struggle with smooth, additive effects that need many thresholds.

### Scorecards

A scorecard is a logistic regression on binned features, rescaled so that each bin is worth a whole number of points and the points add up to a score.
Credit scoring has used it for decades because a loan officer can compute and explain a score by hand (Siddiqi 2006).

1. Bin each feature (quantiles or domain cut points; credit practice often uses weight of evidence and enforces monotone bins).
2. Fit a logistic regression on the bin indicators, leaving out one reference bin per feature: a full set of indicators sums to one, which is collinear with the intercept and leaves the solver crawling along a flat direction.
3. Scale: choose a base score $S_0$ at base odds $O_0$ (good to bad) and the points to double the odds, PDO.
   Then $\text{factor} = \text{PDO}/\ln 2$ and $\text{offset} = S_0 - \text{factor}\cdot\ln O_0$, and
   $$
   \text{score} = \text{offset} + \text{factor}\cdot\ln(\text{odds of good}) .
   $$
4. Each bin's points are $-\text{factor}\times$ its coefficient on the log-odds of bad, rounded; the reference bins get 0 points and the base points absorb the intercept.

Integer-programming methods such as RiskSLIM (Ustun and Rudin 2019) learn small-integer scores directly instead of rounding a fitted model.

```mermaid
flowchart TD
    A[Need a model people must read or audit?] -- no --> B[Best black box, post-hoc explanations for debugging]
    A -- yes --> C{Decision stated as a few rules?}
    C -- yes --> D[Rule list or depth-2 to 3 tree]
    C -- no --> E{Must be computable by hand?}
    E -- yes --> F[Scorecard: binned logistic with integer points]
    E -- no --> G[GAM or EBM; add a few pairs if validation demands]
    D --> H[Compare against the black box on the same folds]
    F --> H
    G --> H
    H --> I{Gap small?}
    I -- yes --> J[Ship the glass box]
    I -- no --> K[Revisit features or accept a black box with safeguards]
```

## Worked examples

All numbers below are computed in [code/interpretable_models_gams_and_rule_lists.py](code/interpretable_models_gams_and_rule_lists.py).

### Example 1: glass box against black box

The target is $\sin(2x_0) + 0.5x_1^2 + \text{step}(x_2) + 0.8x_3 + 0.5\,x_4x_5 + \varepsilon$ with two extra pure-noise features; 3,000 training and 10,000 test rows.
The noise caps test $R^2$ at 0.899.

| Model | Test $R^2$ |
| :--- | ---: |
| Linear regression | about 0.36 |
| Spline GAM (10 knots per feature, ridge) | about 0.77 |
| Boosted GAM (`interaction_cst="no_interactions"`) | about 0.75 |
| Mini-EBM written from scratch (cyclic one-feature trees) | about 0.75 |
| GA2M: boosting with only the $(x_4, x_5)$ pair allowed | about 0.85 |
| Gradient boosting with all interactions | about 0.84 |

The additive models capture all four main effects but not the $x_4x_5$ interaction, which explains the gap to 0.899.
Allowing that single pair lifts the GA2M to about 0.85, level with unrestricted boosting, while it remains fully inspectable.
The rest of the gap to 0.899 is estimation error that neither model removes with 3,000 training rows.
The mini-EBM is about 15 lines: 300 rounds over 8 features, each step a 4-leaf tree on one feature with learning rate 0.1.

### Example 2: the shape functions are the explanation

Compare each fitted curve (centered) with the true one at the test points:

| Feature | True shape | RMSE, mini-EBM | RMSE, spline GAM |
| :--- | :--- | ---: | ---: |
| $x_0$ | $\sin(2x)$ | about 0.13 | about 0.053 |
| $x_1$ | $0.5x^2$ | about 0.16 | about 0.067 |
| $x_2$ | step at 0.5 | about 0.12 | about 0.223 |
| $x_3$ | $0.8x$ | about 0.13 | about 0.034 |

Splines recover smooth shapes better; trees recover the jump better.
Real EBMs bag many runs and use a much smaller learning rate, which smooths their step-shaped curves.

![True, spline-GAM and mini-EBM shape functions for four features](assets/gam-shape-functions.png)

### Example 3: a credit scorecard

Scale: 600 points at good-to-bad odds of 50 to 1, and 20 points to double the odds.
Then $\text{factor} = 20/\ln 2 = 28.854$ and $\text{offset} = 600 - 28.854\ln 50 = 487.12$; odds of 100 to 1 score 620 and odds of 25 to 1 score 580.

On 20,000 simulated applicants, where the risk of default rises with credit utilization and falls with age, utilization and age are each cut into four quantile bins and a logistic regression is fitted to the bin indicators, with the lowest bin of each feature as the 0-point reference:

| Feature | Bin edges | Points per bin |
| :--- | :--- | :--- |
| Utilization | 0.01, 0.24, 0.39, 0.55, 0.96 | 0, -7, -12, -39 |
| Age | 21, 33.3, 45.7, 57.8, 70 | 0, 11, 22, 34 |

Base points are about 559.2, rounded to 559 on the printed card.
An applicant with utilization 0.75 and age 30 scores $559 - 39 + 0 = 520$, which maps back to a default probability of 0.242; without rounding the score is about 520.0 and the model's probability about 0.242.
The scorecard's 5-fold CV AUC (about 0.69) and gradient boosting's on the raw features (about 0.68) agree to within 0.01: with two features and monotone effects, nothing is lost.

### Example 4: how small can a rule model be?

5-fold CV accuracy on the breast-cancer data (569 tumors, 30 features):

| Model | CV accuracy |
| :--- | ---: |
| Depth-1 tree (one split, 2 leaf rules) | about 0.90 |
| Depth-2 tree (3 splits, 4 leaf rules) | about 0.92 |
| Depth-3 tree (8 leaf rules) | about 0.93 |
| Sparse logistic regression (L1, 7 nonzero features) | about 0.96 |
| Gradient boosting | about 0.97 |

A single threshold already gets about 0.90, and a 7-feature sparse linear model is about as accurate as gradient boosting.
Rules are the most readable but pay a few points here, because malignancy depends smoothly on several measurements.

## Pitfalls

- **Assuming interpretability costs a lot of accuracy.**
  Measure it: fit a GAM, EBM or sparse model on the same folds as the black box before deciding.
- **Reading GAM curves where data is sparse.**
  Shape functions at the edges rest on few points; show data density (a rug plot) under every curve.
- **Interpreting additive terms of correlated features causally.**
  Credit is split between correlated features somewhat arbitrarily, exactly as in linear models.
- **Adding many pairwise terms.**
  Each pair is a heat map someone must read; keep only the few that validation clearly supports.
- **Rounding scorecard points without checking.**
  Rounding shifts scores; verify ranking and calibration of the integer card, not just the fitted model.
- **Non-monotone bins in a regulated scorecard.**
  Merge bins or constrain them so that points move in the direction a reviewer expects.
- **Explaining a black box with SHAP when a glass box would do.**
  Post-hoc explanations approximate the model; a glass box is the model.

## Flashcards

#flashcards/ds/sup

Write the GAM model form.
?
$g(\mathbb{E}[y \mid x]) = \beta_0 + \sum_j f_j(x_j)$: one smooth shape function per feature and a link $g$.

Why is a GAM interpretable?
?
Each feature's whole effect is one curve you can plot, and a prediction is the sum of the curves' values, which anyone can verify.

What does a GA2M add to a GAM?
?
A few pairwise interaction terms $f_{jk}(x_j, x_k)$, each viewable as a heat map.

How is an explainable boosting machine trained?
?
By cyclic gradient boosting: round-robin over features, each step a tiny tree on one feature with a very small learning rate, bagged, then pairwise terms added; each feature's trees collapse into a lookup table.

How do you get a boosted GAM from scikit-learn?
?
`HistGradientBoostingRegressor` or `Classifier` with `interaction_cst="no_interactions"`; a list of feature groups that names every feature allows only the interactions inside each group (a GA2M).

Give the PDO scaling of a scorecard.
?
$\text{factor} = \text{PDO}/\ln 2$, $\text{offset} = S_0 - \text{factor}\ln O_0$, $\text{score} = \text{offset} + \text{factor}\ln(\text{odds of good})$.
With 600 at 50:1 and PDO 20, factor 28.854 and offset 487.12.

What is a rule list?
?
An ordered sequence of if-then rules ending in a default prediction; the first rule that fires decides.

What is Rudin's argument for glass-box models?
?
In high-stakes settings, use inherently interpretable models instead of explaining black boxes, since the accuracy gap is often small and post-hoc explanations can be unfaithful.

When does a GAM fall short?
?
When important interactions exist; the fix is to add the few pairs that matter (GA2M) rather than abandon interpretability.

## Connections

- Before this: [Linear and Regularized Regression](01-Linear-and-Regularized-Regression-for-Prediction.md) for spline bases, [Logistic Regression](02-Logistic-Regression.md) for scorecards, and [Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) for interaction constraints.
- Related: [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for post-hoc methods, [Decision Trees](06-Decision-Trees.md) for rule extraction, [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md) for link functions, and [Fairness and Bias in ML](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md), where glass-box models make audits possible.
- In The-Quant-Prep: [Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for exact Shapley values and why importance is model-relative.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) (preprocessing and pipelines) and [Codebasics decision tree](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/9_decision_tree); refit their models as GAMs and small rule sets and compare.

## Further reading

- Rudin, "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead", *Nature Machine Intelligence* 1, 2019.
- Hastie and Tibshirani, *Generalized Additive Models* (Chapman and Hall, 1990), and Wood, *Generalized Additive Models: An Introduction with R* (2nd ed., CRC Press, 2017).
- Lou, Caruana, Gehrke and Hooker, "Accurate intelligible models with pairwise interactions", *KDD* 2013: GA2M and FAST.
- Nori, Jenkins, Koch and Caruana, "InterpretML: a unified framework for machine learning interpretability", arXiv:1909.09223, 2019: explainable boosting machines.
- Letham, Rudin, McCormick and Madigan, "Interpretable classifiers using rules and Bayesian analysis", *Annals of Applied Statistics* 9(3), 2015.
- Friedman and Popescu, "Predictive learning via rule ensembles", *Annals of Applied Statistics* 2(3), 2008: RuleFit.
- Ustun and Rudin, "Learning optimized risk scores", *Journal of Machine Learning Research* 20, 2019.
- Siddiqi, *Credit Risk Scorecards* (Wiley, 2006): binning, weight of evidence and scaling in practice.
- Molnar, [*Interpretable Machine Learning*](https://christophm.github.io/interpretable-ml-book/): a free book covering both glass-box and post-hoc methods.
