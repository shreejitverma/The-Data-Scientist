---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [data-cleaning-workflow, train-validation-test-splits-and-cross-validation]
est_hours: 4
sources: [Little and Rubin - Statistical Analysis with Missing Data 3rd ed 2019, van Buuren - Flexible Imputation of Missing Data 2nd ed 2018, Rubin - Multiple Imputation for Nonresponse in Surveys 1987, Little - A test of missing completely at random for multivariate data with missing values - JASA 1988, Rubin - Inference and missing data - Biometrika 1976, https://scikit-learn.org/stable/modules/impute.html]
---

# Missing Data: Mechanisms and Imputation

Missing values are not a nuisance to be filled in; they are a selection process that decides which data you get to see.
Whether dropping or filling them is harmless depends entirely on why they are missing.

## TL;DR

- Rubin's three mechanisms: **MCAR** (missingness unrelated to anything), **MAR** (related only to observed variables), **MNAR** (related to the missing value itself).
- Dropping incomplete rows is unbiased only under MCAR; with 30 percent of incomes missing, complete-case means were off by 0.06 (MCAR), -8.13 (MAR) and -8.51 (MNAR) on a true mean of 57.24.
- You can test MCAR against the data (Little's test, or predicting the missingness flag), but no test can tell MAR from MNAR: that takes domain knowledge or a sensitivity analysis.
- Mean imputation keeps the mean under MCAR but shrinks the standard deviation and correlations by about $\sqrt{1 - f}$; model-based imputers (iterative, KNN) cut imputation error from 32 to about 8 in the example.
- Fit imputers inside the cross-validation pipeline, never on the full data with the target: doing it wrong inflated CV $R^2$ from 0.44 to 0.93.
- For inference, use multiple imputation and Rubin's rules, which widen standard errors by the uncertainty in the imputed values; for prediction, add missing-indicator columns, which raised $R^2$ from 0.48 to 0.70 under MNAR.

## Learning objectives

- Classify a missing-data problem as MCAR, MAR or MNAR from how the data were collected.
- Quantify the bias of complete-case analysis and of single imputation.
- Run and interpret a test of MCAR, and explain why MAR versus MNAR is untestable.
- Choose among deletion, simple, KNN, iterative and multiple imputation for a given goal.
- Put imputation inside a scikit-learn pipeline and avoid leakage.
- Pool estimates from multiple imputations with Rubin's rules.

## Core concepts

### The three mechanisms

Let $Y$ be the data, split into observed $Y_{obs}$ and missing $Y_{mis}$ parts, and let $R$ be the indicator matrix ($R_{ij} = 1$ if $Y_{ij}$ is missing).
Rubin (1976) classifies the missingness mechanism $P(R \mid Y)$:

| Mechanism | Definition | Example | Complete-case analysis |
| :--- | :--- | :--- | :--- |
| MCAR | $P(R \mid Y) = P(R)$ | A lab sample is dropped; a random subset skips a survey page | Unbiased, less precise |
| MAR | $P(R \mid Y) = P(R \mid Y_{obs})$ | Older respondents skip the income question more, and age is recorded | Biased for means; regressions that condition on the drivers are fine |
| MNAR | $P(R \mid Y)$ depends on $Y_{mis}$ | High earners decline to report income; sick patients miss follow-ups | Biased, and no imputation from observed data alone fixes it |

> [!tip] Intuition
> Ask "could I predict which values are missing if I knew everything?"
> MCAR: no.
> MAR: yes, from the columns I have.
> MNAR: only from the values I do not have.

MAR is the assumption that makes principled imputation possible: if missingness depends only on what you observe, then within groups defined by the observed variables, the missing values look like the observed ones, and a model of $Y_{mis}$ given $Y_{obs}$ fitted on complete rows applies to incomplete rows too.

```mermaid
flowchart TD
    A[Values are missing] --> B{Does missingness depend on anything?}
    B -- "no (check: Little's test, AUC of flag ~ 0.5)" --> C[MCAR: deletion unbiased; imputation adds power]
    B -- yes --> D{Only on observed variables?}
    D -- "yes (assumed, from domain knowledge)" --> E[MAR: impute with a model that includes those variables; MI for inference]
    D -- "no, on the missing value itself" --> F[MNAR: missing indicators for prediction; selection or pattern-mixture models and sensitivity analysis for inference]
```

### Why deletion biases

Listwise (complete-case) deletion analyzes only rows with no missing values.
Under MCAR the complete cases are a random subsample, so estimates stay unbiased and only lose precision.
Under MAR they are a subsample selected on the observed drivers: if older people skip the income question and older people earn more, the complete cases under-represent high earners and the mean income is too low.

A subtle and useful result: a regression of $Y$ on $X$ fitted on complete cases is unbiased when missingness in $Y$ depends only on $X$, because conditioning on $X$ already accounts for the selection.
It becomes biased when missingness depends on $Y$ itself (MNAR), because selection then cuts the conditional distribution of $Y$ given $X$.

Pairwise deletion (each statistic uses whatever rows are available for it) keeps more data but can produce covariance matrices that are not positive definite, and different statistics then describe different populations.

### Testing for MCAR

Two practical checks:

1. **Predict the missingness flag** from the observed variables (a t-test per variable, or a classifier's AUC).
   If anything predicts it, the data are not MCAR.
2. **Little's test** (1988) formalizes this for multivariate normal data.
   Estimate the mean $\hat\mu$ and covariance $\hat\Sigma$ by maximum likelihood with EM, then for each missingness pattern $j$ with $n_j$ rows, observed-variable mean $\bar y_j$, and the matching sub-vector and sub-matrix $\hat\mu_j$, $\hat\Sigma_j$:

$$
d^2 = \sum_j n_j (\bar y_j - \hat\mu_j)^\top \hat\Sigma_j^{-1} (\bar y_j - \hat\mu_j) \;\sim\; \chi^2_{\sum_j p_j - p} \text{ under MCAR},
$$

where $p_j$ is the number of observed variables in pattern $j$ and $p$ the total.
A small p-value rejects MCAR.

Neither check can distinguish MAR from MNAR: the evidence for MNAR is in the values you do not have.
Under MNAR the flag is often predictable from observed variables too (because they correlate with the missing value), so "the flag is predictable" means "not MCAR", not "MAR".
Decide between MAR and MNAR from how the data were collected, and test how much conclusions change under plausible MNAR departures (a **sensitivity analysis**, such as shifting imputed values by $\delta$ and watching the estimate).

> [!info] Covered in depth elsewhere
> Maximum-likelihood estimation, which underlies EM and Little's test, is developed in [QP Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md); the EM algorithm itself appears in [Gaussian Mixture Models and EM](../10-Unsupervised-Learning/05-Gaussian-Mixture-Models-and-EM.md).

### Single imputation methods

| Method | How | Preserves | Distorts | Use when |
| :--- | :--- | :--- | :--- | :--- |
| Mean / median / mode | Fill with a column statistic | The mean (MCAR only) | Variance, correlations, distribution shape | Quick baselines, tree models with an indicator |
| Constant + indicator | Fill with a value and add `is_missing` | Information in missingness | Nothing if the model uses the flag | Prediction, especially MNAR |
| Regression | Predict from other columns | Means under MAR | Variance (imputed values sit on the line) | Rarely alone; MICE generalizes it |
| KNN | Average of $k$ nearest complete neighbors | Local structure | Scale-sensitive; slow on big data | Moderate sizes, nonlinear relations |
| Iterative (MICE-style) | Model each column on the others, cycle until stable | Means and relations under MAR | Variance unless `sample_posterior=True` | The default model-based imputer |
| Forward fill / interpolation | Use neighboring time points | Smooth series | Creates look-ahead if done carelessly | Time series (see [Time-Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md)) |

Mean imputation's variance shrinkage is easy to derive under MCAR: with a fraction $f$ missing and filled with the observed mean $\bar y$, the filled values contribute zero squared deviation, so

$$
\widehat{\text{Var}}_{\text{filled}} \approx (1 - f)\,\widehat{\text{Var}}_{\text{obs}}, \qquad \text{sd ratio} \approx \sqrt{1 - f}.
$$

Correlations with other variables shrink by roughly the same factor, because the filled rows carry no covariance.

> [!warning] Single imputation lies about certainty
> Any single imputation treats invented values as if they were observed.
> Standard errors, p-values and confidence intervals computed afterwards are too small, by an amount that grows with the fraction missing and the uncertainty of the imputation model.

### Imputation inside the modeling pipeline

For prediction, imputation is a preprocessing step learned from data, so it must be fitted on training folds only:

```python
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.pipeline import make_pipeline

model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), LogisticRegression())
cross_val_score(model, X, y, cv=5)  # imputer refitted inside each fold
```

The common leak is imputing the whole table, target column included, before splitting.
The imputer then fills missing features from the target, so the filled features encode $y$ and cross-validation scores soar; at prediction time the target is unknown and the advantage vanishes.
See [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md).

Gradient-boosted trees (LightGBM, XGBoost, scikit-learn's `HistGradientBoosting*`) handle missing values natively by learning which branch they go to, which is often better than imputing at all.

### Missing indicators

Under MNAR, the fact that a value is missing carries information about the value and often about the target ("declined to state income" predicts income).
Adding a binary indicator per column with missing values (`add_indicator=True`) lets the model learn that signal.
It is cheap, rarely hurts prediction, and is the standard defense against MNAR in predictive models; it does not fix biased descriptive statistics.

### Multiple imputation and Rubin's rules

Multiple imputation (MI) draws $m$ completed datasets from the predictive distribution of the missing values, analyzes each, and pools:

$$
\bar Q = \frac{1}{m}\sum_{i=1}^{m} \hat Q_i, \qquad
W = \frac{1}{m}\sum_{i=1}^{m} \widehat{\text{Var}}(\hat Q_i), \qquad
B = \frac{1}{m-1}\sum_{i=1}^{m} (\hat Q_i - \bar Q)^2,
$$

$$
T = W + \left(1 + \frac{1}{m}\right) B .
$$

$W$ is the ordinary sampling variance, $B$ the extra variance due to not knowing the missing values, and $\sqrt{T}$ the honest standard error.
The **fraction of missing information** $(1 + 1/m)B / T$ says how much of the uncertainty comes from missingness; it is small when the imputation model predicts well and approaches the fraction missing when it predicts nothing.
Each imputation must add noise (in scikit-learn, `IterativeImputer(sample_posterior=True)` with different seeds; in R, the `mice` package); deterministic imputations give $B = 0$ and defeat the purpose.
Modern guidance uses $m$ of 20 or more; a common rule of thumb (White, Royston and Wood, 2011) sets $m$ to about the percentage of incomplete cases.

```mermaid
flowchart LR
    A[Incomplete data] --> B1[Imputation 1] --> C1[Analysis 1: Q1, U1]
    A --> B2[Imputation 2] --> C2[Analysis 2: Q2, U2]
    A --> B3[Imputation m] --> C3[Analysis m: Qm, Um]
    C1 --> D["Pool with Rubin's rules:<br/>Q-bar, T = W + (1 + 1/m) B"]
    C2 --> D
    C3 --> D
```

## Worked examples

All numbers below are computed in [code/missing_data_mechanisms_and_imputation.py](code/missing_data_mechanisms_and_imputation.py), on 5,000 simulated people whose income (in thousands) depends on age, experience and education, with about 30 percent of incomes then hidden by each mechanism.

### Example 1: what deletion does under each mechanism

True mean income is 57.24 and the true slope of income on age is 1.763.

| Mechanism | Fraction missing | Complete-case mean bias | Complete-case slope bias | AUC of age predicting missingness |
| :--- | ---: | ---: | ---: | ---: |
| MCAR | 0.304 | +0.06 | +0.008 | 0.495 |
| MAR (depends on age) | 0.316 | -8.13 | -0.016 | 0.833 |
| MNAR (depends on income) | 0.306 | -8.51 | -0.121 | 0.797 |

- Under MCAR, deletion costs precision only.
- Under MAR, the mean is badly biased because older, higher-earning people are missing, but the regression on age (the driver of missingness) is essentially unbiased.
- Under MNAR, even that regression is biased, by about 7 percent.
- Age predicts missingness under both MAR and MNAR (AUC 0.83 and 0.80), so this check cannot separate them.

### Example 2: Little's test

On the first 1,000 people, with age and income only, there are two patterns (complete, income missing), so the test has $3 - 2 = 1$ degree of freedom:

| Mechanism | $d^2$ | p-value |
| :--- | ---: | ---: |
| MCAR | 0.39 | 0.53 |
| MAR | 279.51 | about $10^{-62}$ |
| MNAR | 227.95 | about $10^{-51}$ |

The test correctly fails to reject MCAR and overwhelmingly rejects it otherwise; it says nothing about whether the rejection is MAR or MNAR.

### Example 3: mean imputation shrinks variance and correlation

Under MCAR with 30.4 percent missing, filling with the observed mean leaves the mean almost unchanged but multiplies the standard deviation by 0.837, matching $\sqrt{1 - 0.304} \approx 0.834$, and drops the income-age correlation from 0.902 to 0.750.

### Example 4: imputation accuracy under MAR

Hiding incomes under the MAR mechanism and imputing them from age, experience and education:

| Imputer | RMSE on the hidden values | Mean error |
| :--- | ---: | ---: |
| Mean | 32.06 | -25.73 |
| Median | 34.19 | -28.33 |
| KNN, $k = 10$, standardized features | 8.21 | -0.50 |
| Iterative (MICE-style) | 7.84 | -0.27 |

The column mean is computed from the observed people, who are younger, so it under-imputes the missing people by about 26 thousand on average.
Both model-based imputers use the variables that drive missingness and are almost unbiased.

### Example 5: missing indicators under MNAR

A target depends on income; a model sees only education and an MNAR-incomplete income.
Five-fold CV $R^2$ is 0.475 with mean imputation and 0.696 with mean imputation plus a missing indicator: the flag carries the information that high earners withheld their income.

### Example 6: imputation leakage

With half of income missing (MCAR), imputing the whole table including the target, then cross-validating a linear model, gives CV $R^2 = 0.927$.
Fitting the imputer inside the pipeline gives 0.440, and on freshly simulated data the pipeline scores 0.473, confirming that 0.44 is the honest estimate and 0.93 is leakage.

### Example 7: multiple imputation and Rubin's rules

With $m = 20$ stochastic iterative imputations:

- **Strong imputation model, MAR**: the MI estimate of mean income is 57.14 (true 57.24, complete cases 49.11).
  The single-imputation standard error is 0.344 and the pooled MI standard error 0.348; the fraction of missing information is only 0.02, because age, experience and education predict income well.
- **Weak imputation model (education only), MCAR**: the single-imputation standard error is 0.345 but the MI standard error is 0.389, and the fraction of missing information is 0.21.

Single imputation would understate the uncertainty by 11 percent in the second case, and the gap grows as the imputation model weakens or the fraction missing rises.

## Pitfalls

- **`dropna()` by reflex.**
  It silently changes the population; report how many rows it removed and test whether they differ from the rest.
- **Treating sentinels as values.**
  `-999`, `0` and `9999` are missing values in disguise; convert them before any statistic.
- **Imputing before splitting, or with the target.**
  Fit the imputer inside the pipeline on training folds, and never include the target among the imputation features for a predictive model.
- **Reporting statistics from singly imputed data as if observed.**
  Use multiple imputation or likelihood-based methods for inference.
- **Leaving the drivers of missingness out of the imputation model.**
  MAR imputation is valid only if the model includes the variables that predict missingness, including ones you will not use in the final analysis.
- **Assuming MAR because a test did not reject MCAR or because it is convenient.**
  MAR versus MNAR is a judgment about the data-collection process; state it and run a sensitivity analysis.
- **KNN imputation on unscaled features.**
  Distances are dominated by the largest-scale column; standardize first.
- **Forward-filling across entities or into the future.**
  Group by entity before `ffill`, and never fill a training row from a later observation (see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

## Flashcards

#flashcards/ds/wr

Define MCAR, MAR and MNAR.
?
MCAR: missingness is unrelated to any data.
MAR: it depends only on observed variables.
MNAR: it depends on the unobserved value itself.

Under which mechanism is complete-case analysis unbiased for a mean?
?
Only MCAR; under MAR and MNAR the complete cases are a selected subsample.

When is a complete-case regression of Y on X still unbiased?
?
When missingness in Y depends only on X (the regressors), because conditioning on X accounts for the selection.
It fails when missingness depends on Y itself.

Can you test MAR against MNAR from the data?
?
No: the evidence is in the values you do not observe.
You can reject MCAR (Little's test, predicting the missing flag) but must argue MAR versus MNAR from domain knowledge and sensitivity analysis.

By how much does mean imputation shrink the standard deviation under MCAR with fraction f missing?
?
By a factor of about $\sqrt{1 - f}$, because imputed values add no squared deviation; correlations shrink similarly.

What is the main leakage trap with imputation in predictive modeling?
?
Fitting the imputer on all data, especially with the target included, before cross-validation; the filled features then encode the target.
Fit the imputer inside the pipeline on training folds.

Why add missing-indicator columns?
?
Under MNAR the fact of missingness predicts the value and often the target; the indicator lets the model use that signal.

State Rubin's rules for the total variance.
?
$T = W + (1 + 1/m)B$, where $W$ is the mean within-imputation variance and $B$ the between-imputation variance of the $m$ estimates.

Why must multiple imputations be stochastic?
?
Deterministic imputations are identical, so the between-imputation variance is zero and the pooled standard error ignores the uncertainty about the missing values.

What does the fraction of missing information measure?
?
The share of the total variance due to missingness, $(1 + 1/m)B/T$: near 0 when the imputation model predicts the missing values well, and near the fraction missing when it predicts nothing.

## Connections

- Before this: [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) (turning sentinels into real missing values) and [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [scikit-learn Pipelines and ColumnTransformer](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md), [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- Related: [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md), where censoring is a structured form of missingness, and [Sampling and the CLT in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) for selection bias.
- In The-Quant-Prep: [maximum-likelihood estimation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) and the [Kalman filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md), which handles missing time-series observations by skipping the update step.
- Labs: [handling missing data with fillna, dropna and interpolate](../90-Archive/03-Python/Pandas/5_handling_missing_data_fillna_dropna_interpolate), [replacing sentinel values](../90-Archive/03-Python/Pandas/6_handling_missing_data_replace) and the [Python Data Science Handbook missing-values notebook](../90-Archive/03-Python/Pandas/03.04-Missing-Values.ipynb).

## Further reading

- Little and Rubin, *Statistical Analysis with Missing Data*, 3rd edition (Wiley, 2019): the definitive reference.
- van Buuren, *Flexible Imputation of Missing Data*, 2nd edition (CRC, 2018), free online: MICE in practice, choice of $m$, diagnostics and sensitivity analysis.
- Rubin, "Inference and missing data", *Biometrika* 63 (1976): the MCAR, MAR and MNAR taxonomy.
- Little, "A test of missing completely at random for multivariate data with missing values", *JASA* 83 (1988).
- Rubin, *Multiple Imputation for Nonresponse in Surveys* (Wiley, 1987): the pooling rules.
- [scikit-learn user guide: imputation of missing values](https://scikit-learn.org/stable/modules/impute.html).
