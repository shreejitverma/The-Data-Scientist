---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [regression-modeling-for-inference, probability-distributions-in-practice]
est_hours: 5
sources: [McCullagh and Nelder - Generalized Linear Models 2nd ed 1989, Agresti - Foundations of Linear and Generalized Linear Models 2015, Dobson and Barnett - An Introduction to Generalized Linear Models 4th ed 2018, Hilbe - Negative Binomial Regression 2nd ed 2011, https://www.statsmodels.org/stable/glm.html]
---

# Generalized Linear Models

Ordinary regression assumes the outcome is continuous, unbounded and equally noisy everywhere.
Churn is 0 or 1, claims are counts, costs are positive and skewed: a generalized linear model keeps the linear predictor you already know and swaps in the right distribution and a link function that maps the mean onto the real line.

## TL;DR

- A GLM has three parts: a distribution for $y$ from the exponential family, a linear predictor $\eta = X\beta$, and a link $g(\mu) = \eta$. Logistic, Poisson, negative binomial and gamma regression are all GLMs, fitted by maximum likelihood.
- With a log link, $e^\beta$ is a multiplicative effect on the mean (a rate ratio); with a logit link, $e^\beta$ is an odds ratio.
  Translate both into probabilities or counts at realistic covariate values before reporting.
- Counts observed over different exposures need an offset $\log(\text{exposure})$; leaving it out here turned an estimated rate ratio of 1.66 (true value $e^{0.5} \approx 1.65$) into 0.985.
- Check overdispersion with the Pearson $\chi^2/\text{df}$; above about 1.2, the Poisson SEs are too small.
  Use quasi-Poisson (scale the SEs) or a negative binomial.
- Deviance plays the role of the residual sum of squares: nested models compare by a likelihood-ratio test on the deviance difference.

## Learning objectives

- Specify a GLM by its distribution and link, and choose them for binary, count, rate and positive continuous outcomes.
- Fit logistic, Poisson, negative binomial and gamma GLMs with statsmodels formulas, including offsets.
- Interpret odds ratios and rate ratios, and convert them to probabilities, counts and average marginal effects.
- Diagnose overdispersion and fix it.
- Use deviance and likelihood-ratio tests to compare nested models.

## Core concepts

### The three parts

$$
y_i \sim \text{ExpFamily}(\mu_i, \phi), \qquad g(\mu_i) = \eta_i = x_i^\top \beta .
$$

- **Random component**: the distribution of $y$ given $x$ (normal, binomial, Poisson, gamma, ...), with mean $\mu$ and variance $V(\mu)\phi$.
- **Systematic component**: the linear predictor $\eta = X\beta$, with all the formula machinery of [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md): categoricals, interactions, splines.
- **Link**: a monotone $g$ mapping the mean's range onto the real line.

The variance function is the key difference from OLS: a Poisson count's variance equals its mean, a binary outcome's is $\mu(1-\mu)$, a gamma's grows with $\mu^2$.
The model gets the noise right for each observation, so the standard errors are right without a transform.
Estimation is maximum likelihood (iteratively reweighted least squares); its theory is in [QP Estimation and MLE](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md), the distributions in [QP Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md).

### Which GLM

| Outcome | Family | Canonical or usual link | $e^\beta$ means | statsmodels |
| :--- | :--- | :--- | :--- | :--- |
| Continuous, symmetric noise | Gaussian | identity | (no exponent: $\beta$ is a difference) | `sm.families.Gaussian()` |
| Binary (churn, click) | Binomial | logit $\log\frac{\mu}{1-\mu}$ | Odds ratio | `sm.families.Binomial()` |
| Successes out of $n$ | Binomial with trials | logit | Odds ratio | `Binomial()` with a two-column `successes + failures` outcome |
| Counts (claims, tickets) | Poisson | log | Rate ratio | `sm.families.Poisson()` |
| Overdispersed counts | Negative binomial | log | Rate ratio | `smf.negativebinomial(...)` |
| Positive, skewed, variance grows with mean (costs, durations) | Gamma | log (canonical is inverse) | Ratio of means | `sm.families.Gamma(link=sm.families.links.Log())` |
| Positive with exact zeros (spend including non-buyers) | Tweedie, $1 < p < 2$ | log | Ratio of means | `sm.families.Tweedie(var_power=1.5)` |

```mermaid
flowchart TD
    A[Outcome type] --> B{Binary or a share of n trials?}
    B -- yes --> C[Binomial with logit link]
    B -- no --> D{Non-negative counts?}
    D -- yes --> E{Different exposure per row?}
    E -- yes --> F[Add offset log exposure]
    E -- no --> G[No offset]
    F --> H{Pearson chi2 over df well above 1?}
    G --> H
    H -- yes --> I[Negative binomial, or quasi-Poisson SEs]
    H -- no --> J[Poisson]
    D -- no --> K{Positive and right-skewed?}
    K -- yes --> L{Exact zeros present?}
    L -- yes --> M[Tweedie, or a two-part hurdle model]
    L -- no --> N[Gamma with log link]
    K -- no --> O[Gaussian: ordinary regression]
```

### Interpreting coefficients

Under a log link, $\mu = e^{\beta_0} e^{\beta_1 x_1} \cdots$: each coefficient multiplies the mean.

- **Rate ratio** (Poisson, negative binomial): $e^{\beta_j}$ is the factor by which the expected count per unit exposure changes per unit of $x_j$.
- **Ratio of means** (gamma, Tweedie with log link): the same reading for costs and durations.

Under the logit link, $e^{\beta_j}$ multiplies the **odds** $p/(1-p)$, not the probability.
Odds ratios are hard to communicate and differ from risk ratios when outcomes are common ([Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md)), so also report:

- **Predicted probabilities** at realistic covariate profiles (a new monthly customer with one ticket).
- **Average marginal effects**: the average over the data of $\partial \hat p_i/\partial x_j$, a change in probability per unit of $x_j$ (`result.get_margeff()`).

> [!tip] Intuition
> The link function is where the "multiplicative world" lives: effects add on the link scale and multiply on the data scale.
> That is why the same rate ratio means a large absolute change for a high-risk group and a small one for a low-risk group.

### Offsets and exposure

When counts are observed over different exposures (policy-years, page views, hours watched), model the rate:

$$
\log E[y_i] = \log(t_i) + x_i^\top \beta \iff \log\frac{E[y_i]}{t_i} = x_i^\top\beta .
$$

$\log t_i$ is an **offset**: a column with a coefficient fixed at 1.
Without it, a group that is observed for less time looks less risky, and any covariate correlated with exposure absorbs the difference.

### Deviance and model comparison

The **deviance** $D = 2(\ell_{\text{saturated}} - \ell_{\text{model}})$ generalizes the residual sum of squares (for the Gaussian family it is exactly the RSS).
For nested models, $D_{\text{reduced}} - D_{\text{full}} = 2(\ell_{\text{full}} - \ell_{\text{reduced}})$ is the likelihood-ratio statistic, approximately $\chi^2$ with degrees of freedom equal to the number of dropped parameters.
AIC compares non-nested models fitted to the same data.

### Overdispersion

A Poisson model forces $\operatorname{Var}(y) = \mu$.
Real counts usually vary more (unmodeled heterogeneity, clustering, contagion), which leaves the coefficients roughly right but the SEs too small.

- **Diagnose**: the Pearson statistic $\sum (y_i - \hat\mu_i)^2/\hat\mu_i$ divided by the residual degrees of freedom should be near 1.
- **Quasi-Poisson**: keep the Poisson fit and multiply SEs by $\sqrt{\chi^2/\text{df}}$ (`fit(scale="X2")`).
- **Negative binomial**: $\operatorname{Var}(y) = \mu + \alpha\mu^2$, a gamma-mixed Poisson ([Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md)); gives a likelihood, AIC and predictive distributions.
- **Excess zeros** beyond what the NB predicts: zero-inflated or hurdle models (`statsmodels.discrete.count_model`).
- **Clustered counts**: a mixed model or cluster-robust SEs ([Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md)).

### Gamma versus log-OLS for positive outcomes

OLS on $\log y$ models $E[\log y]$: back-transformed, it is a geometric mean (a median for lognormal data) and needs a smearing correction.
A gamma GLM with a log link models $E[y]$ directly, which is what totals, budgets and pricing need, and its multiplicative coefficients are ratios of means.

### Practical issues

- **Perfect separation** in logistic regression (a covariate splits outcomes perfectly) sends coefficients to infinity; statsmodels raises `PerfectSeparationError` or warns.
  Use penalization or combine categories.
- **Rare events**: with few positives, maximum likelihood odds ratios are biased away from 1 in small samples (Firth's penalized likelihood fixes this; not in statsmodels).
- **Prediction versus inference**: for prediction, the same logistic model with regularization lives in [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md); here the goal is coefficients with honest intervals.

## Worked examples

All numbers below are computed in [code/generalized_linear_models.py](code/generalized_linear_models.py).

### Example 1: what drives churn

5,000 customers, churn rate 0.204, modeled as `churn ~ tenure + C(plan, Treatment('monthly')) + tickets` with a binomial family.

| Term | Odds ratio | Reading |
| :--- | :--- | :--- |
| tenure (per month) | about 0.939 | Odds fall about 6 percent per month, to about 0.469 of their starting value over a year |
| annual vs monthly | about 0.421, 95 percent CI about [0.359, 0.493] | Annual plans have under half the odds of churning |
| per support ticket | about 1.265 | Each ticket raises the odds about 26.5 percent |

In probabilities, for a customer at 12 months with one ticket: about 0.278 on a monthly plan and about 0.140 on an annual plan.
The average marginal effect of one more ticket is about $+0.0346$: 3.5 percentage points of churn probability, averaged over the customer base.

### Example 2: claim frequency with an exposure offset

4,000 motor policies observed for up to a year; young drivers' policies are shorter (mean exposure 0.329 versus 0.553 years).

- With the offset: base rate about 0.731 claims per policy-year, rate ratio about 1.661 for young drivers and about 1.420 for urban.
- Without the offset: the intercept becomes about 0.410 claims per policy (not per year), and the young-driver rate ratio collapses to about 0.985.

Young drivers claim 66 percent more often per year of driving, but they are observed for less time, and the model without exposure concludes they are no riskier.

### Example 3: overdispersion in the claim counts

The data were generated with a gamma frailty, so counts are overdispersed.

- Pearson $\chi^2/\text{df}$ is about 1.460 for the Poisson fit; the NB estimates $\alpha$ at about 1.042.
- SE of the young-driver coefficient: Poisson about 0.0453, quasi-Poisson about 0.0548 (the Poisson SE times the square root of the Pearson ratio), negative binomial about 0.0574.
- AIC: Poisson about 7,472, negative binomial about 7,124.

The point estimates barely move; the Poisson standard errors are about 20 percent too small, and every interval and p-value built on them is too optimistic.

### Example 4: claim cost with a gamma GLM

1,218 policies with claims; the base group's mean cost is 1,854.

- Gamma GLM with log link: $e^{\beta_0} = 1{,}854$, exactly the base group's mean, and the young-driver ratio of means is about 1.236.
- OLS on log cost: $e^{\beta_0}$ is about 1,421, the geometric mean, 23 percent below the mean; the young-driver ratio is about 1.258.

For pricing, which needs expected cost, the gamma model's numbers can be used directly; the log-OLS intercept understates every premium unless corrected.

### Example 5: is urban worth keeping?

Deviance of `claims ~ young` is about 4,726.4 and of `claims ~ young + urban` is about 4,667.4 (Poisson with offset).
The difference, about 58.99, equals twice the log-likelihood gain and, on 1 degree of freedom, gives $p$ of about $1.6 \times 10^{-14}$.
(With the overdispersion of example 3, the honest test divides the difference by the dispersion or uses the NB likelihood; urban survives either way.)

## Pitfalls

- **Reading odds ratios as risk ratios.**
  With 20 percent churn they differ noticeably; report predicted probabilities or marginal effects.
- **Forgetting the offset.**
  Counts over varying exposure need $\log(\text{exposure})$ as an offset, or covariates correlated with exposure absorb it.
- **Trusting Poisson SEs without checking dispersion.**
  Compute Pearson $\chi^2/\text{df}$; switch to quasi-Poisson or negative binomial when it is well above 1.
- **Modeling costs with OLS on logs and reporting $e^{\hat\beta_0}$ as the mean.**
  It is a geometric mean; use a gamma GLM or apply a smearing correction.
- **Comparing deviances across families or datasets.**
  Deviance and likelihood-ratio tests are for nested models on the same data; use AIC across families.
- **Ignoring separation and rare events.**
  Huge coefficients with huge SEs signal separation; regularize or collapse categories.
- **Coefficient tables without a story in units.**
  Translate the final model into "per 100 customers", "per policy-year" or "per dollar" before presenting it.

## Flashcards

#flashcards/ds/stat

What are the three components of a GLM?
?
A distribution from the exponential family for $y$, a linear predictor $\eta = X\beta$, and a link function with $g(\mu) = \eta$.

What does $e^\beta$ mean in a Poisson regression with a log link?
?
A rate ratio: the multiplicative change in the expected count (per unit exposure) for a one-unit increase in that covariate.

What is an offset and when do you need one?
?
A term with coefficient fixed at 1, usually $\log(\text{exposure})$, so the model describes counts per unit of exposure when rows are observed for different amounts of time or volume.

How do you detect overdispersion in a Poisson GLM?
?
Pearson $\chi^2$ divided by the residual degrees of freedom; values well above 1 mean the variance exceeds the mean and the SEs are too small.

Quasi-Poisson versus negative binomial: what does each do?
?
Quasi-Poisson keeps the Poisson estimates and inflates SEs by $\sqrt{\chi^2/\text{df}}$.
Negative binomial changes the likelihood to $\operatorname{Var} = \mu + \alpha\mu^2$ and gives AIC and predictive distributions.

What is deviance and how do you compare nested GLMs with it?
?
$D = 2(\ell_{\text{saturated}} - \ell_{\text{model}})$; the drop in deviance between nested models is a likelihood-ratio statistic, approximately $\chi^2$ with df equal to the number of extra parameters.

Why prefer a gamma GLM with log link over OLS on log(y) for costs?
?
The gamma GLM models $E[y]$, so its intercept and ratios refer to means; log-OLS models the geometric mean and needs retransformation.

What is an average marginal effect in logistic regression?
?
The average over observations of the derivative of the predicted probability with respect to a covariate: a change in probability per unit, easier to communicate than an odds ratio.

## Connections

- Before this: [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md) and [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md).
- Next: [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md) for grouped data, and [Survival Analysis](12-Survival-Analysis.md), whose Cox model is a close relative of the Poisson GLM.
- Prediction view: [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) and [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).
- Applied: [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) and [Marketing Mix Models](../15-Applied-Domains/08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md).
- In The-Quant-Prep: [Estimation and MLE](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) for likelihood theory and [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) for the families.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) (logistic regression from the prediction side).

## Further reading

- McCullagh and Nelder, *Generalized Linear Models*, 2nd ed. (1989): the original systematic treatment.
- Agresti, *Foundations of Linear and Generalized Linear Models* (2015): rigorous and modern.
- Dobson and Barnett, *An Introduction to Generalized Linear Models*, 4th ed. (2018): the gentlest complete introduction.
- Hilbe, *Negative Binomial Regression*, 2nd ed. (2011): overdispersion, offsets and count-model diagnostics.
- [statsmodels GLM documentation](https://www.statsmodels.org/stable/glm.html) and [discrete count models](https://www.statsmodels.org/stable/discretemod.html).
