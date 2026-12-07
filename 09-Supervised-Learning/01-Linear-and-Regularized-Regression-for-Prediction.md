---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [bias-variance-overfitting-and-regularization, scikit-learn-api-pipelines-and-columntransformer]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 3 and 5, James Witten Hastie and Tibshirani - An Introduction to Statistical Learning 2nd ed ch 6 and 7, Hastie Tibshirani and Wainwright - Statistical Learning with Sparsity ch 2 to 4, Zou and Hastie - Regularization and variable selection via the elastic net - JRSS B 2005, Meinshausen and Buhlmann - Stability selection - JRSS B 2010, https://scikit-learn.org/stable/modules/linear_model.html]
---

# Linear and Regularized Regression for Prediction

A linear model is the strongest cheap baseline in machine learning, and with the right features and penalty it is often the final model.
This note is about using it to predict well, not to estimate causal effects or p-values.

## TL;DR

- For prediction, "linear" means linear in the parameters: polynomial, spline, interaction and one-hot features all keep the model linear while fitting curves.
- Splines are the better default basis: a degree-15 polynomial on 20 points had test RMSE about 1.50 and predicted about 472 just past the data, while a ridge-penalized cubic spline had about 0.37.
- Ridge shrinks every coefficient, lasso sets some exactly to zero, elastic net mixes both; pick the penalty by cross-validation, not by eye.
- Standardize features inside the pipeline before any penalty: the penalty charges by coefficient size, so a feature's units decide whether it survives.
- Lasso's selected set is unstable when features are correlated; read it as "a good predictive subset", never as "the true causes".
- With 100 correlated features and 150 rows, test $R^2$ went from about 0.18 (OLS) to about 0.60 (ridge) to about 0.70 (lasso), against a noise ceiling of 0.73.

## Learning objectives

- Build polynomial, spline and interaction features and explain why they keep the model linear.
- Fit ridge, lasso and elastic net in a scikit-learn pipeline with the penalty chosen by cross-validation.
- Read a regularization path and apply the one-standard-error rule.
- Explain why standardization is required and where it must happen.
- Diagnose lasso instability and choose elastic net or stability selection when it matters.
- Decide when a regularized linear model is the right final model.

## Core concepts

### Prediction is a different job from inference

The same equation $\hat y = \beta_0 + x^\top\beta$ serves two goals.
For inference you want unbiased coefficients with honest standard errors, so you fight omitted variables and avoid penalties.
For prediction you want low expected error on new data, so you happily accept biased coefficients if variance falls by more.

> [!info] Covered in depth elsewhere
> The OLS estimator, its sampling distribution and Gauss-Markov are derived in [The-Quant-Prep: Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md).
> The ridge closed form, its SVD shrinkage factors $d_j^2/(d_j^2+\lambda)$, the lasso soft-threshold and the Bayesian priors behind both are derived in [The-Quant-Prep: Regularization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md).
> Inference-oriented regression (interpreting coefficients, robust errors, formulas) lives in [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).

The practical consequences of the prediction goal:

| Question | Inference answer | Prediction answer |
| :--- | :--- | :--- |
| Add a correlated feature? | Careful: it inflates standard errors | Yes, if cross-validated error falls |
| Penalize coefficients? | Rarely; it biases them | Almost always |
| Judge the model by | Coefficient CIs, diagnostics | Out-of-sample error on held-out data |
| Collinearity | A problem to fix | Mostly harmless once penalized |
| Nonlinearity | Model it to avoid bias | Model it if it lowers validation error |

### Basis expansions: curves from a linear model

Replace $x$ by a vector of fixed functions $h_1(x), \dots, h_M(x)$ and fit $\hat y = \beta_0 + \sum_m \beta_m h_m(x)$.
The fit is still least squares in $\beta$, so every tool for linear models still applies.

- **Polynomial** ($x, x^2, \dots, x^d$): global, so one outlier moves the curve everywhere, and high powers explode outside the training range.
- **Splines**: piecewise polynomials joined smoothly at knots.
  Each B-spline basis function is nonzero on only a few adjacent intervals, so the fit is local and well conditioned.
  `SplineTransformer` builds them; a ridge penalty on the spline coefficients gives a smoothing spline in spirit.
- **Interactions** ($x_1 x_2$): let one feature's effect depend on another; `PolynomialFeatures(interaction_only=True)` generates them.
- **One-hot categories**: a separate intercept shift per level.

> [!tip] Intuition
> A polynomial is one rubber band stretched over the whole range; a spline is a chain of short rods hinged at the knots.
> Pull one point and the band moves everywhere, while the chain bends only nearby.

![Ridge, lasso and elastic net coefficient paths on 100 correlated features with 10 true signals](assets/regularization-paths.png)

### The three penalties as scikit-learn writes them

scikit-learn uses different scalings for different estimators, which is a frequent source of confusion:

$$
\text{Ridge:}\quad \|y - Xw\|_2^2 + \alpha\|w\|_2^2
$$

$$
\text{Lasso:}\quad \frac{1}{2n}\|y - Xw\|_2^2 + \alpha\|w\|_1
$$

$$
\text{ElasticNet:}\quad \frac{1}{2n}\|y - Xw\|_2^2 + \alpha\,\rho\,\|w\|_1 + \frac{\alpha(1-\rho)}{2}\|w\|_2^2, \qquad \rho = \text{the l1 ratio}.
$$

Ridge's loss is not divided by $n$ and the lasso's is, so a good ridge $\alpha$ is typically orders of magnitude larger than a good lasso $\alpha$ on the same data (31.6 against about 0.225 in Example 2).
Never compare or transfer $\alpha$ values across estimators.
`LogisticRegression` uses yet another convention, $C = 1/\alpha$ on the loss sum ([Logistic Regression](02-Logistic-Regression.md)).

| Penalty | What it does | Use it when |
| :--- | :--- | :--- |
| Ridge (L2) | Shrinks all coefficients smoothly, never to zero; splits weight among correlated features | Many small effects, strong collinearity, $p$ near or above $n$ |
| Lasso (L1) | Sets some coefficients exactly to zero | You believe few features matter, or need a short model |
| Elastic net | Selects like lasso, groups correlated features like ridge | Correlated groups of features and you want sparsity |

### Choosing the penalty: CV paths and the one-standard-error rule

`LassoCV` and `ElasticNetCV` fit the whole regularization path, from a penalty strong enough to zero every coefficient down to nearly none, using warm starts, and pick $\alpha$ by cross-validation.
`RidgeCV` instead scores a given grid of $\alpha$ values; ridge never zeroes a coefficient, and with the default `cv=None` it uses an efficient exact leave-one-out formula rather than warm starts.

The CV error curve is usually flat near its minimum.
The **one-standard-error rule** (ESL section 7.10) picks the largest $\alpha$ whose mean CV error is within one standard error of the minimum: a simpler model that is statistically indistinguishable from the best one.

```mermaid
flowchart TD
    A[Regression target, tabular features] --> B[Standardize inside a Pipeline]
    B --> C{Expect few strong signals?}
    C -- yes --> D{Features correlated in groups?}
    D -- yes --> E[ElasticNetCV with l1_ratio grid]
    D -- no --> F[LassoCV]
    C -- no --> G[RidgeCV]
    E --> H[Check CV curve, consider 1-SE alpha]
    F --> H
    G --> H
    H --> I{Nonlinear residual pattern?}
    I -- yes --> J[Add spline or interaction features, refit]
    I -- no --> K[Compare with a gradient-boosted baseline on the same folds]
```

### Standardization is part of the model

The penalty charges for the size of each coefficient.
A feature measured in thousands needs a coefficient 1000 times larger to have the same effect, so the penalty silently pushes it out.
Standardizing to unit variance puts every feature on the same footing.

> [!warning] Common mistake
> Calling `StandardScaler().fit_transform(X)` on the full data before splitting leaks test-set means and variances into training.
> Put the scaler inside a `Pipeline` so every CV fold fits it on its own training part only ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

Do not standardize one-hot dummies blindly: scaling a rare dummy inflates it, which weakens its penalty.
A common compromise is to standardize numeric columns and leave dummies as 0 and 1, via a `ColumnTransformer` ([scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md)).

### Lasso instability and what to do about it

When two features are nearly copies, the lasso objective barely changes whether weight goes on one, the other, or both.
Small perturbations of the data flip the choice, so the selected set changes from sample to sample.
This is harmless for prediction (either copy predicts equally well) and fatal for interpretation.

Remedies:

- **Elastic net**: the L2 part makes correlated features enter together with similar weights (the grouping effect).
- **Stability selection** (Meinshausen and Buhlmann 2010): refit the lasso on many half-samples and keep features selected in a large fraction of them.
- **Cluster first**: replace each tight cluster of correlated features with one representative or their average.

### When a regularized linear model is the final model

- Few rows relative to features (genomics, small business datasets): high-capacity models overfit.
- Extrapolation matters: a linear trend extends past the data, while trees predict a flat constant beyond it.
- Latency, memory or auditability constraints: a dot product is fast, tiny and explainable.
- Monotonic or regulatory requirements: each coefficient is directly a sensitivity.

Otherwise, use it as the baseline a gradient-boosted model must beat on the same folds ([Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md)).

## Worked examples

All numbers below are computed in [code/linear_and_regularized_regression_for_prediction.py](code/linear_and_regularized_regression_for_prediction.py).

### Example 1: polynomial versus spline basis

Twenty training points come from $y = \sin(2\pi x) + \varepsilon$ with $\varepsilon \sim N(0, 0.3^2)$ and $x$ uniform on $[0, 1]$; the test set has 2,000 fresh points.

| Model | Test RMSE |
| :--- | ---: |
| Straight line | about 0.56 |
| Degree-15 polynomial, unpenalized | about 1.50 |
| Polynomial, degree chosen by 5-fold CV (picked 4) | about 0.34 |
| Cubic spline, 12 knots, ridge penalty chosen by CV | about 0.37 |

The noise floor is 0.30.
The degree-15 polynomial interpolates noise between the sparse points and is worse than a straight line.
Cross-validation rescues the polynomial by picking a low degree, and the penalized spline needs no degree choice at all.
Just past the data, at $x = 1.15$ where the truth is 0.81, the degree-15 polynomial predicts about 472 while the spline predicts about -0.15.
Both are wrong outside the data, but only one is catastrophically wrong.

### Example 2: OLS, ridge, lasso and elastic net on 100 correlated features

There are 150 training rows and 100 features with correlation $0.5^{|i-j|}$; ten coefficients are nonzero and the noise standard deviation is 3, so the best achievable test $R^2$ is about 0.73.
Each model is a `StandardScaler` plus estimator pipeline, evaluated on 5,000 test rows.

| Model | Chosen penalty | Nonzero coefficients | Test $R^2$ |
| :--- | :--- | ---: | ---: |
| OLS | none | 100 | about 0.18 |
| RidgeCV | $\alpha = 31.6$ | 100 | about 0.60 |
| LassoCV | $\alpha \approx 0.225$ | 28 | about 0.70 |
| ElasticNetCV | picked `l1_ratio = 1.0`, $\alpha \approx 0.225$ | 28 | about 0.70 |
| Lasso at the 1-SE $\alpha \approx 0.392$ | | 17 | about 0.69 |

Reasoning through the table:

- OLS has 100 parameters for 150 rows and fits noise; its test $R^2$ is a quarter of the ceiling.
- Ridge cuts the variance and more than triples $R^2$, but it must still spend weight on 90 useless features.
- The lasso drops 72 features, keeps 9 of the 10 true ones and gets within about 0.03 of the ceiling.
- `ElasticNetCV` was offered L1 ratios from 0.2 to 1.0 and picked pure lasso: with only moderate correlation, there is no grouping to exploit.
- The one-standard-error rule keeps 17 features instead of 28 and gives up less than 0.02 of $R^2$.

### Example 3: units decide what the lasso keeps

Three features, $y = 2x_1 + x_2 + \varepsilon$, 500 rows.
Record $x_1$ in thousands (divide it by 1000) and fit `Lasso(alpha=0.1)`:

- Without scaling, the coefficients are about $(0, 0.88, 0)$ and in-sample $R^2$ is about 0.16: the strongest feature is gone, because it would need a coefficient near 2000.
- With `StandardScaler` in the pipeline, they are about $(1.83, 0.92, 0)$ and $R^2$ is about 0.81.

Same data, same $\alpha$, different units, opposite conclusions.

### Example 4: lasso picks a twin at random

Two features share a common factor with correlation 0.995, a third is noise, and $y = x_1 + x_2 + \varepsilon$ on 100 rows.
Over 200 bootstrap resamples with $\alpha = 0.3$ on standardized features:

- The lasso keeps exactly one of the twins and zeros the other in about 34 percent of resamples.
- The lasso coefficient on $x_1$ has a bootstrap mean of about 0.8 and a standard deviation of about 0.65, nearly the size of the coefficient itself.
- Elastic net with `l1_ratio = 0.2` and the same $\alpha$ keeps both twins in 100 percent of resamples.

Predictions are almost identical in every resample; only the story about "which feature matters" changes.

## Pitfalls

- **Fitting the scaler, spline transformer or feature selection on all the data.**
  Put every data-dependent step inside the pipeline that cross-validation refits.
- **Copying an $\alpha$ from ridge to lasso, or from scikit-learn to glmnet.**
  The objectives are scaled differently; re-tune per estimator and per library.
- **Reading lasso zeros as "no effect".**
  A zero can mean the feature's information was already carried by a correlated feature; check stability across bootstraps before telling a stakeholder.
- **High-degree polynomials for flexibility.**
  Use splines with a penalty; polynomials are ill-conditioned and explode at the edges.
- **Penalizing the intercept or centering by hand inconsistently.**
  scikit-learn's linear estimators fit an unpenalized intercept by default; keep `fit_intercept=True`.
- **Quoting p-values from a penalized fit.**
  Penalized coefficients are biased and post-selection inference needs special methods; use [Regression for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md) when you need inference.
- **Choosing the penalty with shuffled K-fold on time-ordered data.**
  Use a time-respecting split ([Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).

## Flashcards

#flashcards/ds/sup

Why is a cubic spline regression still a linear model?
?
It is linear in the parameters: the spline basis functions are fixed transformations of $x$, and the fit is ordinary (or penalized) least squares on those columns.

Why prefer splines over high-degree polynomials?
?
B-spline basis functions are local and well conditioned, so the fit bends only near the data that demand it.
Polynomials are global and explode outside the training range: a degree-15 fit predicted about 472 where the truth was 0.81.

What does the lasso do that ridge cannot?
?
It sets coefficients exactly to zero, giving a sparse model.
Ridge shrinks every coefficient toward zero but never reaches it.

Why must features be standardized before a penalized fit?
?
The penalty charges for coefficient size, which depends on units.
Unscaled, a feature recorded in thousands needs a huge coefficient and gets zeroed even when it is the strongest signal.

Where must the scaler be fitted?
?
Inside the pipeline, on each training fold only.
Fitting it on all data leaks test-set statistics into training.

What is the one-standard-error rule?
?
Choose the largest penalty whose mean CV error is within one standard error of the minimum.
It gives a simpler model that is statistically indistinguishable from the best one.

Why can't you reuse a ridge alpha for the lasso in scikit-learn?
?
Ridge's squared loss is not divided by $n$ while the lasso's is divided by $2n$, so the penalties are on different scales.

Lasso selects $x_1$ but not its near-duplicate $x_2$. What should you conclude?
?
Only that one of the pair suffices for prediction.
The choice is unstable across resamples; use elastic net, stability selection or clustering before interpreting it.

When does elastic net beat the lasso?
?
When features come in correlated groups: the L2 part spreads weight across the group and stabilizes selection.
With weakly correlated features, CV often picks `l1_ratio` near 1, which is just the lasso.

When is a regularized linear model the right final model?
?
With few rows per feature, when extrapolation matters, or when latency, size or auditability rule out bigger models.
Otherwise it is the baseline that a boosted model must beat.

## Connections

- Before this: [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md), [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) and [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- Next: [Logistic Regression](02-Logistic-Regression.md) for classification with the same penalties, [GAMs and rule lists](10-Interpretable-Models-GAMs-and-Rule-Lists.md) for additive spline models, and [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- Related: [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md) for L1 as an embedded selector, and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- In The-Quant-Prep: [OLS derivation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md), [ridge and lasso theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md), and [linear models at scale](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/04-Online-Learning-and-Linear-Models-at-Scale.md) for online refits.
- Labs: [Codebasics linear regression](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/1_linear_reg), [multivariate regression](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/2_linear_reg_multivariate), [regularization](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/16_regularization) and [scikit-learn linear regression notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-linear-reg.ipynb).

## Further reading

- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning* (2nd ed.), chapter 6 (ridge, lasso, CV paths) and chapter 7 (splines and basis expansions): the most readable treatment.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), sections 3.4, 5.2 and 7.10: shrinkage, B-splines and the one-standard-error rule.
- Hastie, Tibshirani and Wainwright, *Statistical Learning with Sparsity* (2015), chapters 2 to 4: the lasso, elastic net and their paths.
- Zou and Hastie, "Regularization and variable selection via the elastic net", *Journal of the Royal Statistical Society B* 67(2), 2005.
- Meinshausen and Buhlmann, "Stability selection", *Journal of the Royal Statistical Society B* 72(4), 2010.
- [scikit-learn user guide: linear models](https://scikit-learn.org/stable/modules/linear_model.html) and [SplineTransformer](https://scikit-learn.org/stable/modules/preprocessing.html#spline-transformer).
