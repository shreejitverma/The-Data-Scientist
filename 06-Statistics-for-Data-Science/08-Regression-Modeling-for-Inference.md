---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [correlation-association-and-contingency-tables, effect-sizes-and-practical-significance]
est_hours: 5
sources: [Gelman Hill and Vehtari - Regression and Other Stories 2020, Angrist and Pischke - Mostly Harmless Econometrics 2009, Wooldridge - Introductory Econometrics 7th ed 2019, Duan - Smearing estimate a nonparametric retransformation method - JASA 1983, https://www.statsmodels.org/stable/example_formulas.html]
---

# Regression Modeling for Inference

A regression for inference is a question in disguise: "how much does $y$ change with $x$, holding these other things fixed, and how sure are we?".
Getting the question right (what to hold fixed), the scale right (logs, interactions) and the uncertainty right (robust and clustered errors) matters far more than the fitting, which statsmodels does in one line.

## TL;DR

- Write models as formulas in statsmodels (`smf.ols("np.log(salary) ~ experience + C(edu) + remote", data=df)`), and read each coefficient on its scale: in a log-outcome model, $e^{\beta} - 1$ is the percent change per unit.
- With an interaction, the main effect is the effect when the other variable is 0; center continuous variables so it is the effect at the mean (here $-8.6$ percent at 0 years of experience versus $-3.1$ percent at the mean).
- Categorical coding changes coefficients and their meaning, never the fit; always name the reference level.
- Controls are for confounders: omitting store size inflates an ad-spend effect 2.6-fold (about 6.41 versus 2.44); adjusting for a mediator erases a real effect (19.5 to $-0.3$).
  Draw the causal graph before choosing controls.
- Default to heteroskedasticity-robust (HC3) standard errors, and cluster them when observations share a group; here clustering multiplies the SE by 3.75 and turns $p < 10^{-10}$ into $p = 0.078$.

## Learning objectives

- Fit linear models with the statsmodels formula API, including transforms, categorical variables and interactions.
- Interpret coefficients in level-level, log-level, level-log and log-log models, and with interactions and centering.
- Read every part of a statsmodels regression table and know which parts matter.
- Choose controls by their causal role, and recognize omitted-variable bias and bad controls.
- Choose and compute classic, robust (HC) and cluster-robust standard errors.
- Back-transform predictions from a log model without bias.

## Core concepts

### Inference versus prediction

The same OLS fit serves two different goals:

| | Inference (this note) | Prediction ([Linear and Regularized Regression](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md)) |
| :--- | :--- | :--- |
| Question | How does $y$ change with $x_j$, other things fixed? | What will $y$ be for a new case? |
| What matters | Unbiased $\hat\beta_j$ with honest SE | Out-of-sample error |
| Variable choice | By causal role (confounder, mediator, collider) | By validation performance |
| Regularization | Usually none (it biases $\hat\beta$) | Usually helps |
| Judged by | Interval, robustness to specification | Cross-validated error |

The algebra (normal equations, $\operatorname{Var}(\hat\beta) = \sigma^2(X^\top X)^{-1}$, Gauss-Markov, Frisch-Waugh-Lovell, omitted-variable bias) is derived in [QP Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md); diagnostics (leverage, Cook's distance, VIF, the sandwich estimator) in [QP Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md).

### The formula API

| Formula piece | Meaning |
| :--- | :--- |
| `y ~ x1 + x2` | Intercept plus two slopes |
| `np.log(y) ~ x` | Transform inside the formula; predictions come back on the log scale |
| `C(edu)` | Treat as categorical, first level (alphabetical) as reference |
| `C(edu, Treatment('HS'))` | Categorical with an explicit reference level |
| `C(edu, Sum)` | Sum (deviation) coding: each level against the grand mean |
| `x1:x2` | Interaction only |
| `x1 * x2` | `x1 + x2 + x1:x2` |
| `I(x**2)` | Arithmetic inside the formula |
| `- 1` or `+ 0` | Drop the intercept |

```python
import statsmodels.formula.api as smf

m = smf.ols("np.log(salary) ~ experience + C(edu, Treatment('HS')) + remote", data=df).fit(
    cov_type="HC3"
)
print(m.summary())
```

### Reading the regression table

| Output | What it tells you | How much to care |
| :--- | :--- | :--- |
| `coef` | The estimate $\hat\beta_j$ on the model's scale | Most: interpret it in units |
| `std err`, `[0.025 0.975]` | Uncertainty; the interval is what you report | Most: check the `cov_type` used |
| `t`, `P>\|t\|` | Test of $\beta_j = 0$ | Secondary; see [Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md) |
| `R-squared`, `Adj. R-squared` | Share of variance explained | Low for inference is fine; high does not mean causal |
| `F-statistic` | All slopes zero jointly | Rarely the question |
| `Cond. No.` | Scaling and collinearity of $X$ | Large values: check VIFs, rescale |
| `Omnibus`, `Jarque-Bera`, `Skew`, `Kurtosis` | Normality of residuals | Matters for small-sample intervals and prediction intervals, little for large-$n$ coefficients |
| `Durbin-Watson` | First-order residual autocorrelation | Only for ordered data (time) |

### Interpreting coefficients on different scales

| Model | Interpretation of $\beta$ | Exact form |
| :--- | :--- | :--- |
| $y = \beta x$ (level-level) | $+1$ in $x$ gives $+\beta$ in $y$ | - |
| $\log y = \beta x$ (log-level) | $+1$ in $x$ multiplies $y$ by $e^\beta$ | $e^\beta - 1 \approx \beta$ for small $\beta$ |
| $y = \beta \log x$ (level-log) | $+1$ percent in $x$ gives about $+\beta/100$ in $y$ | $\beta \log(1.01)$ |
| $\log y = \beta \log x$ (log-log) | $+1$ percent in $x$ gives about $+\beta$ percent in $y$ (elasticity) | $1.01^\beta - 1$ |
| Dummy in a log model | Group differs by $e^\beta - 1$ | Use $e^\beta - 1$ once $\lvert\beta\rvert > 0.1$ |

Transform the interval endpoints the same way; do not transform the SE.

> [!tip] Intuition
> Logs turn multiplicative stories ("10 percent more per year") into additive ones the regression can fit.
> Use them when effects are naturally proportional (salary, revenue, prices), and remember the model is then about the geometric mean, not the mean.

### Interactions and centering

With $y = \beta_0 + \beta_1 x + \beta_2 z + \beta_3 xz$, the effect of $z$ is $\beta_2 + \beta_3 x$: it depends on $x$.
$\beta_2$ alone is the effect of $z$ at $x = 0$, which may be meaningless (zero years of experience, zero price).
Centering $x$ at its mean makes $\beta_2$ the effect at the average $x$, without changing the fit.

### Categorical coding

A factor with $K$ levels enters as $K - 1$ columns.

- **Treatment (dummy) coding**: each coefficient is a level minus the reference level.
  Pick a meaningful reference (the control group, the largest group).
- **Sum coding**: each coefficient is a level minus the unweighted mean of level means; the intercept is that grand mean.

Changing the coding changes every coefficient and p-value of the factor, but not the fitted values, $R^2$ or the joint test of the factor.

### Choosing controls: confounders, mediators, colliders

```mermaid
flowchart TD
    A[Candidate control Z for the effect of X on Y] --> B{Does Z cause both X and Y?}
    B -- yes --> C[Confounder: include it]
    B -- no --> D{Is Z caused by X and causes Y?}
    D -- yes --> E[Mediator: exclude for the total effect]
    D -- no --> F{Is Z caused by both X and Y?}
    F -- yes --> G[Collider: never include]
    F -- no --> H{Does Z predict Y only?}
    H -- yes --> I[Precision variable: include, it shrinks SEs]
    H -- no --> J[Predicts X only: leave out, it inflates SEs]
```

Omitting a confounder $Z$ biases the coefficient on $X$ by $\beta_Z \delta$, where $\delta$ is the slope of $Z$ on $X$ (omitted-variable bias, in the QP OLS note).
Including a mediator removes the part of the effect that flows through it; including a collider creates an association that was not there.
The formal rules (backdoor criterion, d-separation) are in [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
Regression adjustment controls only for what you measured, and only as well as the functional form captures it.

### Standard errors in practice

Classic OLS SEs assume constant error variance and independent errors.
Real data rarely oblige, and the coefficients survive while the SEs do not.

| Situation | statsmodels | Notes |
| :--- | :--- | :--- |
| Independent rows, constant variance | `fit()` | Rarely safe to assume |
| Independent rows, unequal variance | `fit(cov_type="HC3")` | Good default for cross-sections; HC3 behaves best in small samples |
| Rows grouped (users, stores, schools, days) | `fit(cov_type="cluster", cov_kwds={"groups": g})` | Cluster at the level treatment varies or sampling happened; needs dozens of clusters |
| Time series | `fit(cov_type="HAC", cov_kwds={"maxlags": L})` | Newey-West; see QP diagnostics |
| Few clusters (under about 30) | Wild cluster bootstrap | Cluster-robust SEs are too small with few clusters |

The design effect intuition from [Sampling](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) applies: when the regressor of interest is constant within clusters, the naive SE is too small by about $\sqrt{1 + (m-1)\rho}$.
An alternative to cluster-robust errors is to model the clusters directly with [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md).

### Back-transforming log models

If $\log y = X\beta + \varepsilon$, then $e^{X\hat\beta}$ estimates the median of $y$, not its mean, because $E[e^\varepsilon] > 1$ (Jensen).
Duan's smearing estimator multiplies by $\frac1n\sum e^{\hat\varepsilon_i}$; with normal errors the factor is $e^{\sigma^2/2}$.
For totals (payroll, revenue forecasts) this correction is not optional.

## Worked examples

All numbers below are computed in [code/regression_modeling_for_inference.py](code/regression_modeling_for_inference.py).
The data are 2,000 simulated salaries where log salary rises with experience and education, remote work carries a penalty that shrinks with experience, and noise has SD 0.2 on the log scale.

### Example 1: reading a log-salary regression

`np.log(salary) ~ experience + C(edu, Treatment('HS')) + remote` gives about these estimates:

| Term | coef | std err | 95 percent CI |
| :--- | :--- | :--- | :--- |
| Intercept | 10.7007 | 0.012 | [10.677, 10.725] |
| BA vs HS | 0.2406 | 0.010 | [0.220, 0.261] |
| MS vs HS | 0.3968 | 0.013 | [0.371, 0.423] |
| experience | 0.0317 | 0.001 | [0.030, 0.033] |
| remote | $-0.0310$ | 0.009 | [$-0.049$, $-0.013$] |

- Each year of experience multiplies salary by $e^{0.0317}$: $+3.22$ percent, holding education and remote status fixed.
- A master's degree versus high school: $e^{0.3968} - 1 = 48.7$ percent, 95 percent CI 44.9 to 52.6 percent (endpoints transformed, not the SE).
- $R^2 = 0.576$, condition number 44, $n = 2{,}000$; remote has $t = -3.44$.
- The $-3.1$ percent remote coefficient averages over an interaction this model leaves out, which the next example fixes.

### Example 2: interaction and centering

Adding `experience * remote`:

- The `remote` coefficient becomes a $-8.6$ percent effect ($p < 10^{-6}$): the remote penalty for someone with zero experience.
- The interaction is $+0.0059$ per year ($p$ about $1.5 \times 10^{-4}$): the penalty shrinks by about 0.6 points per year of experience.
- Centering experience at its mean of 9.98 years makes the `remote` coefficient $-3.1$ percent: the penalty for a typical employee.

Same model, same $R^2$; the uncentered main effect answered a question nobody asked.

### Example 3: coding changes coefficients, not fit

Regressing log salary on education alone:

| Coding | Intercept | Coefficient 1 | Coefficient 2 |
| :--- | :--- | :--- | :--- |
| Treatment, reference HS | 10.997 | BA $+0.245$ | MS $+0.404$ |
| Treatment, reference MS | about 11.401 | BA $-0.159$ | HS $-0.404$ |
| Sum | 11.213 (grand mean of level means) | BA $+0.029$ | HS $-0.216$ |

All three produce identical fitted values; only the questions the coefficients answer differ.

### Example 4: confounding by store size

500 stores; bigger stores spend more on ads and sell more; the true effect of one unit of spend is 2.

- `sales ~ spend`: about 6.41.
  Store size is attributed to spend.
- `sales ~ spend + size`: about 2.44, 95 percent CI about [1.998, 2.87], which just includes the truth.
- The omitted-variable formula reproduces the gap exactly in-sample: naive slope = adjusted slope + size coefficient times the slope of size on spend; with the true size effect of 50 it predicts $2 + 50\delta \approx 6.33$.

### Example 5: robust and clustered standard errors

Heteroskedastic errors (noise SD proportional to $x^2$), $n = 200$, 2,000 simulations:

| SE | Coverage of nominal 95 percent CI for the slope |
| :--- | :--- |
| Classic | 0.881 |
| HC3 | 0.951 |

A training program assigned to 21 of 40 teams of 25 people, with team-level variation in scores:

| SE | SE of treatment effect | p-value |
| :--- | :--- | :--- |
| Classic | 0.090 | below $10^{-10}$ |
| Clustered by team | 0.338 | 0.078 |

The ratio is 3.75, so the variance is inflated about $3.75^2 \approx 14$ times.
Team and individual noise both have variance 1, so the intraclass correlation is $\rho = 0.5$ and the design effect is $1 + (25 - 1) \times 0.5 = 13$.
With treatment constant within teams the 1,000 people carry about as much information as $1000 / 13 \approx 77$ independent observations, not 1,000.

### Example 6: a bad control

A discount raises revenue entirely by bringing more visits.

- `revenue ~ discount`: 19.52 (true total effect 20).
- `revenue ~ discount + visits`: $-0.29$. "Controlling for visits" asks what the discount does at a fixed number of visits, which is nothing.

If the question is "does the discount pay?", the first number is the answer.

### Example 7: back-transforming the salary model

- Mean salary in the data: 76,624.
- Mean of $e^{\text{fitted log salary}}$: 75,133, about 2 percent low.
- Duan's smearing factor, about 1.0204, brings it to 76,666.

## Pitfalls

- **Interpreting a main effect in the presence of an interaction as "the effect".**
  It is the effect where the other variable is 0; center, or report effects at meaningful values.
- **Reading log-model coefficients as percent effects when they are large.**
  Use $e^\beta - 1$; 0.40 is 49 percent, not 40.
- **Adding every available control.**
  Mediators and colliders bias the estimate; choose controls from a causal diagram, not from p-values or $R^2$.
- **Classic SEs by default.**
  Use HC3 for cross-sections and cluster by the unit of assignment or sampling.
- **Clustering with very few clusters.**
  With fewer than about 30 clusters cluster-robust SEs are too small; use a wild cluster bootstrap or a mixed model.
- **Treating a significant coefficient as causal.**
  Regression adjusts for measured confounders only; unmeasured ones remain (see [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md)).
- **Exponentiating log-scale predictions for totals.**
  That gives medians; apply a smearing correction.
- **Stepwise selection on p-values, then reporting the p-values.**
  The selection invalidates them; specify the model from the question, or validate on new data.

## Flashcards

#flashcards/ds/stat

In $\log y = \beta_0 + \beta_1 x$, what does $\beta_1 = 0.03$ mean?
?
A one-unit increase in $x$ multiplies $y$ by $e^{0.03}$, about a 3.0 percent increase.

What does the coefficient in a log-log model measure?
?
An elasticity: the percent change in $y$ for a 1 percent change in $x$.

With an interaction $x \cdot z$, what is the coefficient on $z$?
?
The effect of $z$ when $x = 0$; center $x$ to make it the effect at the mean of $x$.

Does changing the reference level of a categorical change the model fit?
?
No: coefficients and their p-values change, fitted values and $R^2$ do not.

What is omitted-variable bias?
?
Leaving out a confounder $Z$ biases the coefficient on $X$ by $\beta_Z\delta$, where $\delta$ is the slope of $Z$ on $X$.

Why is controlling for a mediator a mistake when you want the total effect?
?
It blocks the path through which $X$ affects $Y$, so the coefficient shows only the remaining direct effect, possibly zero.

Which standard errors should be your default for cross-sectional regression?
?
Heteroskedasticity-robust HC3; cluster-robust when rows share groups such as users or stores.

When the treatment is constant within clusters, why do classic SEs understate uncertainty?
?
Rows within a cluster are correlated, so the effective sample size is closer to the number of clusters; the SE is too small by roughly the square root of the design effect.

Why does $e^{\hat y}$ from a log model underpredict the mean?
?
It estimates the median; $E[e^\varepsilon] > 1$ by Jensen's inequality.
Multiply by Duan's smearing factor $\frac1n\sum e^{\hat\varepsilon_i}$.

## Connections

- Before this: [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md) and [Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md).
- Next: [Generalized Linear Models](09-Generalized-Linear-Models.md) for binary, count and positive outcomes, and [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md) for clustered data.
- Causal use: [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) and [Variance Reduction with CUPED](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md), which is regression adjustment in experiments.
- Prediction use: [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md) and [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- In The-Quant-Prep: [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for the derivations and omitted-variable bias, and [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) for the sandwich, HAC, leverage, VIF and clustering theory.
- Labs: [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) (parameter estimation by optimization: linear regression and pairs bootstrap).

## Further reading

- Gelman, Hill and Vehtari, *Regression and Other Stories* (2020): chapters 10 to 12 on interpreting coefficients, transforms and interactions.
- Angrist and Pischke, *Mostly Harmless Econometrics* (2009): regression as a causal tool, bad controls (chapter 3) and clustered errors (chapter 8).
- Wooldridge, *Introductory Econometrics: A Modern Approach*, 7th ed. (2019): functional form, dummy variables and robust inference.
- Duan, "Smearing estimate: a nonparametric retransformation method", *JASA* 78 (1983).
- [statsmodels formula guide](https://www.statsmodels.org/stable/example_formulas.html) and [regression results and covariance types](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.html).
