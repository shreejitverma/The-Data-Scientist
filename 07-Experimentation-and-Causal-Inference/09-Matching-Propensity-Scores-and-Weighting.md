---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [causal-inference-foundations-potential-outcomes-and-dags, logistic-regression]
est_hours: 4
sources: [Rosenbaum and Rubin - The central role of the propensity score in observational studies for causal effects - Biometrika 1983, Austin - An introduction to propensity score methods for reducing the effects of confounding in observational studies - Multivariate Behavioral Research 2011, Bang and Robins - Doubly robust estimation in missing data and causal inference models - Biometrics 2005, Stuart - Matching methods for causal inference - Statistical Science 2010, Crump Hotz Imbens and Mitnik - Dealing with limited overlap in estimation of average treatment effects - Biometrika 2009, Hernan and Robins - Causal Inference - What If 2020 ch 12 13 and 15]
---

# Matching, Propensity Scores and Weighting

When treatment was not randomized but we have measured every confounder, we can reconstruct the comparison a randomized experiment would have made.
Matching, inverse-probability weighting and doubly robust estimators are three ways to do it, all built on the propensity score.

## TL;DR

- The propensity score $e(x) = P(T = 1 \mid X = x)$ compresses all confounders into one number: if treatment is ignorable given $X$, it is ignorable given $e(X)$.
- Matching pairs each treated unit with similar controls and targets the ATT; inverse-probability weighting (IPW) reweights both groups to the whole population and targets the ATE.
- The doubly robust AIPW estimator combines an outcome model and a propensity model and is consistent if either one is right; in our simulation it recovered the true ATE of 1.99 with a wrong outcome model (1.98) or a wrong propensity model (1.97), and failed only when both were wrong (3.81).
- Always check balance (standardized mean differences under 0.1 after weighting) and overlap; weak overlap made the IPW estimate four times noisier.
- None of these methods fixes an unmeasured confounder: hiding one variable moved the doubly robust estimate from 1.95 to 2.21, more than five standard errors from the true 1.99.

## Learning objectives

- Estimate a propensity score and explain the balancing property.
- Implement nearest-neighbor matching, Horvitz-Thompson and Hajek IPW, and AIPW, and state which estimand each targets.
- Diagnose balance with standardized mean differences and weight quality with the effective sample size.
- Recognize positivity problems and choose among trimming, overlap weights and changing the estimand.
- Explain why these methods cannot detect unmeasured confounding, and what sensitivity analysis does instead.

## Core concepts

### The propensity score

Under ignorability given $X$ and positivity ([Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md)), comparing treated and control units with the same $X$ gives a causal effect.
With many covariates, exact matches on $X$ do not exist.
Rosenbaum and Rubin (1983) showed that the scalar

$$
e(x) = P(T = 1 \mid X = x)
$$

is enough: $X \perp T \mid e(X)$ (the balancing property), and if $(Y(0), Y(1)) \perp T \mid X$ then $(Y(0), Y(1)) \perp T \mid e(X)$.
Units with the same propensity score have the same distribution of covariates in both arms, as in a randomized experiment with assignment probability $e$.

In practice $e(x)$ is estimated, usually with [logistic regression](../09-Supervised-Learning/02-Logistic-Regression.md) or gradient boosting.
The goal is balance, not prediction: a propensity model with AUC near 1 is a warning about overlap, not a success.

> [!tip] Intuition
> The propensity score answers "how likely was this customer to enroll, given what we know about them?".
> Comparing enrolled and non-enrolled customers who were equally likely to enroll is like comparing the two sides of a coin flip.

### Matching

For each treated unit, find one or more control units with the closest propensity score (often on the logit scale), discard treated units without a match within a caliper (commonly 0.2 standard deviations of the logit), and compare outcomes in the matched sample.

- Matching treated units to controls estimates the **ATT**; matching in both directions estimates the ATE.
- Matching with replacement reduces bias and increases variance.
- The standard errors must account for matching; Abadie and Imbens (2006) give the correct formulas, or use a bootstrap over the full procedure with caution.

### Inverse-probability weighting

Weight each unit by the inverse probability of the treatment it actually received:

$$
\hat\tau_{HT} = \frac{1}{n}\sum_i \frac{T_i Y_i}{\hat e(X_i)} - \frac{1}{n}\sum_i \frac{(1-T_i) Y_i}{1 - \hat e(X_i)} .
$$

A treated unit with $e = 0.1$ stands for ten similar units, nine of which were not treated.
The weighted treated group and the weighted control group each look like the whole population, so their difference estimates the ATE.

The Horvitz-Thompson form above is unbiased but unstable because the weights need not sum to $n$.
The **Hajek** (normalized) estimator divides each weighted sum by the sum of its weights; it is usually preferred and is equivalent to using **stabilized weights** $P(T=1)/e$ and $P(T=0)/(1-e)$.

| Target | Treated weight | Control weight |
| :--- | :--- | :--- |
| ATE | $1/e$ | $1/(1-e)$ |
| ATT | $1$ | $e/(1-e)$ |
| ATO (overlap population) | $1 - e$ | $e$ |

Overlap weights target the population where both treatments are plausible; they are bounded, so they never explode, at the cost of a different estimand.

### Doubly robust estimation (AIPW)

Fit an outcome model $\hat m_t(x) \approx E[Y \mid T = t, X = x]$ in each arm, and a propensity model $\hat e(x)$.
The augmented IPW estimator is

$$
\hat\tau_{DR} = \frac{1}{n}\sum_i \left[\hat m_1(X_i) - \hat m_0(X_i) + \frac{T_i(Y_i - \hat m_1(X_i))}{\hat e(X_i)} - \frac{(1-T_i)(Y_i - \hat m_0(X_i))}{1 - \hat e(X_i)}\right] .
$$

The first term is regression adjustment; the second and third use the propensity score to correct the outcome model's residual bias.
If the outcome model is right, the residual terms have mean zero; if the propensity model is right, the residual terms exactly remove the outcome model's bias.
Either way the estimator is consistent: it is **doubly robust** (Robins, Rotnitzky and Zhao 1994; Bang and Robins 2005).
Its standard error comes from the sample variance of the bracketed term (the influence function) divided by $n$.
With flexible machine learning models for $\hat m$ and $\hat e$, fit them with cross-fitting, which is double/debiased machine learning (Chernozhukov et al. 2018).

```mermaid
flowchart TD
    A[Observational data with measured confounders] --> B[Draw the DAG and pick the adjustment set]
    B --> C[Fit the propensity model]
    C --> D{Overlap OK? Propensities away from 0 and 1}
    D -- no --> E[Trim, use overlap weights, or change the estimand]
    D -- yes --> F[Weight or match]
    E --> F
    F --> G{Balance OK? All SMD under 0.1}
    G -- no --> C
    G -- yes --> H[Fit outcome models and compute AIPW]
    H --> I[Sensitivity analysis for unmeasured confounding]
```

### Diagnostics

- **Balance**: the standardized mean difference of each covariate, $\text{SMD} = (\bar x_T - \bar x_C)/\sqrt{(s_T^2 + s_C^2)/2}$, before and after weighting or matching.
  Aim for $|\text{SMD}| < 0.1$ for every covariate, including squares and interactions you believe matter.
  Use SMDs, not p-values: p-values shrink with sample size and say nothing about the size of the imbalance.
- **Overlap**: plot the propensity distributions of both arms; regions where one arm has no units cannot be compared.
- **Weights**: report the maximum weight and Kish's effective sample size, $(\sum w)^2/\sum w^2$; a few huge weights mean the estimate rests on a handful of units.

### What these methods cannot do

All of them assume that every confounder is measured.
No balance check can detect an unmeasured one, because balance is checked on the variables you have.
Sensitivity analysis asks how strong an unmeasured confounder would have to be to explain away the estimate: the E-value of VanderWeele and Ding (2017) and the omitted-variable bounds of Cinelli and Hazlett (2020).
When an unmeasured confounder is likely, use a design that does not need ignorability: [Difference-in-Differences](10-Difference-in-Differences-and-Synthetic-Control.md) or [Regression Discontinuity and IV](11-Regression-Discontinuity-and-Instrumental-Variables.md).

## Worked examples

All numbers below are computed in [code/matching_propensity_scores_and_weighting.py](code/matching_propensity_scores_and_weighting.py).
A simulated loyalty program enrolls customers with probability depending on $x_1$ (prior spend), $x_2^2$ (distance from typical tenure) and $x_3$ (app user).
Enrollment raises spend by $\tau(x) = 2 + x_1$, so the ATE is 2 and the ATT is larger because high spenders enroll more.
The outcome also depends on all three confounders.

### Example 1: estimators on one sample of 20,000

46.3 percent enroll; the sample ATE is 1.988 and the sample ATT is 2.341.

| Estimator | Target | Estimate |
| :--- | :--- | :--- |
| Naive difference in means | none | 6.099 |
| Linear regression on $x_1, x_2, x_3$ (misses $x_2^2$) | ATE | about 3.815 |
| IPW, Horvitz-Thompson | ATE | about 1.897 |
| IPW, Hajek | ATE | about 1.933 |
| Propensity matching, 1:1 with caliper (about 99.2 percent of treated matched) | ATT | about 2.305 |
| AIPW, both models right | ATE | about 1.948 (SE about 0.039) |
| AIPW, outcome model wrong, propensity right | ATE | about 1.979 (SE about 0.118) |
| AIPW, outcome model right, propensity wrong | ATE | about 1.972 (SE about 0.032) |
| AIPW, both wrong | ATE | about 3.807 (SE about 0.057) |

The naive comparison triples the effect.
A regression that misses one nonlinear confounder is still off by 92 percent.
Matching recovers the ATT, the weighting estimators the ATE.
The doubly robust estimator survives one wrong model, but not two; its standard error is larger when it leans on the propensity correction (about 0.118) than when the outcome model does the work (about 0.032).

### Example 2: balance diagnostics

Standardized mean differences before and after IPW with the correct propensity model:

| Covariate | Before | After |
| :--- | :--- | :--- |
| $x_1$ | 0.70 | about $-0.014$ |
| $x_2^2$ | 0.58 | about 0.012 |
| $x_3$ | 0.28 | about $-0.011$ |

All three fall well below 0.1.
The price is information: the weighted samples behave like about 6,261 treated and 5,486 control units, out of 9,258 and 10,742.

### Example 3: repeated samples, coverage and weak overlap

Over 200 samples of 4,000 customers:

| Scenario | SD of Hajek IPW | SD of AIPW | AIPW 95 percent interval coverage | Median largest weight |
| :--- | :--- | :--- | :--- | :--- |
| Good overlap | about 0.264 | about 0.081 | about 0.965 | about 37 |
| Weak overlap (confounding twice as strong) | about 1.130 | about 0.747 | about 0.945 | about 115 |

With good overlap, AIPW is three times more precise than IPW and its influence-function intervals cover at about the nominal rate.
When confounding is strong enough that some customers almost always or almost never enroll, the largest weights triple, IPW becomes four times noisier, and even AIPW is nine times noisier than before.
The intervals stay honest, but the estimate is nearly useless; trimming or overlap weights would trade the ATE for a better-estimated, narrower estimand.

### Example 4: an unmeasured confounder

Drop $x_3$ from both models, as if app usage were not logged.
AIPW now gives about 2.206 with standard error about 0.039 against the true 1.988: a bias of more than five standard errors, with nothing in the data to warn you.

## Pitfalls

- **Tuning the propensity model for AUC.**
  The goal is covariate balance; a very accurate propensity model often signals poor overlap.
- **Adjusting for post-treatment variables or colliders.**
  The covariate set comes from the DAG; see [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- **Checking balance with p-values.**
  Use standardized mean differences, including for squares and interactions.
- **Ignoring extreme weights.**
  Report the maximum weight and effective sample size; consider trimming, overlap weights or a narrower estimand, and say which estimand you report.
- **Mixing up ATT and ATE.**
  Matching treated units estimates the ATT; inverse weights estimate the ATE; they differ whenever effects are heterogeneous.
- **Naive standard errors after matching or weighting.**
  Use influence-function, Abadie-Imbens or robust sandwich errors, or bootstrap the whole pipeline including the propensity fit.
- **Believing balance proves no confounding.**
  Unmeasured confounders are invisible to every diagnostic; run a sensitivity analysis.

## Flashcards

#flashcards/ds/exp

What is the propensity score and its key property?
?
$e(x) = P(T = 1 \mid X = x)$; conditional on it, covariates are balanced between arms, and ignorability given $X$ implies ignorability given $e(X)$.

Which estimand does matching treated units to controls target?
?
The ATT, the average effect on the treated.

Write the Horvitz-Thompson IPW estimator of the ATE.
?
$\frac{1}{n}\sum T_i Y_i/\hat e_i - \frac{1}{n}\sum (1-T_i) Y_i/(1-\hat e_i)$.

What is the Hajek estimator and why prefer it?
?
IPW with each arm's weighted sum divided by the sum of its weights; it is far more stable than Horvitz-Thompson, whose raw weights need not sum to $n$.

Why is AIPW called doubly robust?
?
It is consistent if either the outcome model or the propensity model is correctly specified.

What is the standardized mean difference and its usual threshold?
?
$(\bar x_T - \bar x_C)/\sqrt{(s_T^2 + s_C^2)/2}$; aim for absolute values under 0.1 after adjustment.

How do you measure how much information weighting costs?
?
Kish's effective sample size $(\sum w)^2/\sum w^2$, and the maximum weight.

What do overlap weights estimate, and why use them?
?
The effect in the population where both treatments are plausible (ATO); treated weight $1-e$, control weight $e$, which are bounded and never explode.

Can balance diagnostics detect unmeasured confounding?
?
No; they only check measured covariates.
Use sensitivity analysis such as E-values or omitted-variable bounds.

Why can a propensity model with very high AUC be bad news?
?
It means treatment is nearly determined by covariates, so overlap is poor and weights become extreme.

## Connections

- Before this: [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) and [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md).
- Next: [Heterogeneous Treatment Effects and Uplift](12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md), which reuses the same outcome and propensity models per unit, and [Difference-in-Differences](10-Difference-in-Differences-and-Synthetic-Control.md) for when confounders are unmeasured.
- Related: [Variance Reduction with CUPED](04-Variance-Reduction-CUPED-and-Stratification.md), the randomized cousin of regression adjustment, [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md), where inverse-probability weighting also appears, and [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) for propensity models used as probabilities.
- In The-Quant-Prep: [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for omitted variable bias and [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) for resampling the whole pipeline.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) for fitting the propensity and outcome models.

## Further reading

- Hernan and Robins, *Causal Inference: What If* (2020), chapters 12 (IP weighting), 13 (standardization) and 15 (propensity scores).
- Rosenbaum and Rubin, "The central role of the propensity score in observational studies for causal effects", *Biometrika* 70 (1983).
- Austin, "An introduction to propensity score methods for reducing the effects of confounding in observational studies", *Multivariate Behavioral Research* 46 (2011).
- Stuart, "Matching methods for causal inference: a review and a look forward", *Statistical Science* 25 (2010).
- Bang and Robins, "Doubly robust estimation in missing data and causal inference models", *Biometrics* 61 (2005).
- Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey and Robins, "Double/debiased machine learning for treatment and structural parameters", *The Econometrics Journal* 21 (2018).
- Crump, Hotz, Imbens and Mitnik, "Dealing with limited overlap in estimation of average treatment effects", *Biometrika* 96 (2009).
- VanderWeele and Ding, "Sensitivity analysis in observational research: introducing the E-value", *Annals of Internal Medicine* 167 (2017).
