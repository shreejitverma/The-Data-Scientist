---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [descriptive-statistics-and-robust-summaries]
est_hours: 4
sources: [Casella and Berger - Statistical Inference 2nd ed ch 3 and 7, Hilbe - Negative Binomial Regression 2nd ed 2011, Clauset Shalizi and Newman - Power-law distributions in empirical data - SIAM Review 2009, Lilliefors - On the Kolmogorov-Smirnov test for normality with mean and variance unknown - JASA 1967, https://docs.scipy.org/doc/scipy/reference/stats.html]
---

# Probability Distributions in Practice

A distribution is a compact, testable story about how your data were generated.
Pick it from the mechanism, fit it by maximum likelihood, check it with a picture, and use it to answer the question the raw data cannot: the tail, the future, the unseen.

## TL;DR

- Choose the family from the data-generating mechanism: counts in a window (Poisson, negative binomial), time until an event (exponential, Weibull, gamma), a share of trials (binomial, beta), positive skewed amounts (lognormal, gamma), heavy tails (Pareto, Student-t).
- Count data are almost always overdispersed: variance well above the mean means negative binomial, not Poisson, and the Poisson's tail can be wrong by a factor of hundreds.
- Fit by maximum likelihood (`dist.fit(x, floc=0)` in scipy), compare families with AIC, and always fix the location for positive data.
- Judge fit with a QQ plot first.
  KS with estimated parameters is far too lenient (0.65 percent false rejection instead of 5 percent), and with 200,000 rows every model is rejected.
- The fitted distribution earns its keep in the tails and in simulation: staffing for rare peaks, SLA risk, worst-case planning.

## Learning objectives

- Map a measurement to a plausible distribution family from its mechanism and support.
- Fit discrete and continuous distributions by maximum likelihood with scipy, and compare them with log-likelihood and AIC.
- Diagnose overdispersion in counts and switch to a negative binomial.
- Assess fit with QQ plots, and run KS and Anderson-Darling tests correctly when parameters are estimated.
- Use a fitted distribution to simulate and to estimate tail probabilities, and know when the fit cannot be trusted there.

## Core concepts

### The distribution chooser

The definitions, moments and relationships of the named distributions live in [QP Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md); learn the table there.
Here is the applied map from "what was measured" to "what to try first".

| What you measured | Support | First try | When it fails, try |
| :--- | :--- | :--- | :--- |
| Did it happen? (click, churn, default) | $\{0,1\}$ | Bernoulli | Logistic regression for covariates ([GLMs](09-Generalized-Linear-Models.md)) |
| Successes out of $n$ trials | $0..n$ | Binomial | Beta-binomial when the rate varies between units |
| Rates or shares of many units (store conversion) | $(0,1)$ | Beta | Logit-normal, mixture |
| Events in a fixed window (tickets per hour) | $0,1,2,\dots$ | Poisson | Negative binomial (overdispersion), zero-inflated or hurdle (excess zeros) |
| Time until an event, constant hazard | $[0,\infty)$ | Exponential | Weibull (hazard rising or falling), gamma, lognormal |
| Positive amounts (order value, latency, income) | $(0,\infty)$ | Lognormal | Gamma (lighter tail), Pareto tail above a threshold |
| Measurement error, sums of many small effects | $\mathbb R$ | Normal | Student-t (outliers), skew-normal |
| Sizes with a power-law tail (file sizes, city sizes, wealth) | $[x_m,\infty)$ | Pareto above $x_m$ | Lognormal body plus Pareto tail; see [QP Heavy Tails](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) |
| Counts in $K$ categories | simplex | Multinomial | Dirichlet-multinomial |

```mermaid
flowchart TD
    A[What is the value?] --> B{Discrete count?}
    B -- yes --> C{Out of a known n?}
    C -- yes --> D[Binomial, then beta-binomial if rates vary]
    C -- no --> E{Variance about equal to mean?}
    E -- yes --> F[Poisson]
    E -- no, larger --> G[Negative binomial; zero-inflated if many extra zeros]
    B -- no --> H{Bounded in 0 to 1?}
    H -- yes --> I[Beta]
    H -- no --> J{Positive only?}
    J -- no --> K[Normal, or Student-t with outliers]
    J -- yes --> L{A waiting time?}
    L -- yes --> M[Exponential, then Weibull or gamma]
    L -- no --> N{Log of it looks symmetric?}
    N -- yes --> O[Lognormal]
    N -- no, tail straight on log-log plot --> P[Pareto tail]
```

> [!tip] Intuition
> The mechanism suggests the family; the data choose among the candidates.
> "Independent events at a constant rate" is the Poisson story; when the rate itself wanders (busy and quiet hours, heavy and light users), you get a gamma mixture of Poissons, which is the negative binomial.

### Fitting by maximum likelihood with scipy

Maximum likelihood picks the parameters that make the observed data most probable; its theory (consistency, asymptotic normality, Fisher information, standard errors) is in [QP Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md).
In practice:

- Continuous: `stats.weibull_min.fit(x, floc=0)` returns shape, loc and scale.
  Always fix `floc=0` for positive data, or scipy will also fit a shift and often lands on a nonsense location.
- Discrete: `stats.fit(stats.nbinom, y, bounds=...)` or minimize the negative log-likelihood yourself with `scipy.optimize.minimize`, optimizing on the log scale so parameters stay positive.
- statsmodels' count models (`sm.NegativeBinomial`, `sm.GLM`) fit the same thing with standard errors, and extend to covariates.

> [!warning] Parameterizations differ between tools
> scipy writes every continuous distribution as `loc` and `scale`: the exponential's `scale` is the mean $1/\lambda$, the gamma's `scale` is $1/\text{rate}$.
> numpy's `negative_binomial(n, p)` and scipy's `nbinom(n, p)` count failures before the $n$-th success, with mean $n(1-p)/p$; to get mean $\mu$ and size $r$ use $p = r/(r+\mu)$, which gives variance $\mu + \mu^2/r$.
> Write the mean and variance of your parameterization down before you trust a fitted number.

### Comparing families

Compare candidate families on the same data with the log-likelihood penalized for parameters:

$$
\text{AIC} = 2k - 2\ell(\hat\theta), \qquad \text{BIC} = k\log n - 2\ell(\hat\theta).
$$

Lower is better; differences above about 10 are decisive.
A nested comparison (Poisson inside negative binomial as $r \to \infty$, exponential inside Weibull at shape 1) can also use a likelihood-ratio test, with the caveat that a boundary null (like $1/r = 0$) halves the usual $\chi^2_1$ p-value.

### Checking fit: pictures first

```mermaid
flowchart LR
    A[Fit candidate families by MLE] --> B[QQ plot or PP plot for each]
    B --> C{Systematic curvature?}
    C -- yes --> D[Wrong family or a mixture; revisit the mechanism]
    C -- no --> E[Compare AIC]
    E --> F{Formal test needed?}
    F -- yes --> G[Parametric bootstrap AD or KS: scipy.stats.goodness_of_fit]
    F -- no --> H[Check the quantity you care about: tail probability, quantile]
```

- **QQ plot**: sorted data against the fitted distribution's quantiles.
  A straight line is a good fit; curvature at the ends shows the tails are wrong, which is usually what matters.
- **Kolmogorov-Smirnov (KS)**: the largest vertical gap between the empirical and fitted CDFs.
  Sensitive in the middle, weak in the tails.
- **Anderson-Darling (AD)**: a weighted CDF distance that up-weights the tails; usually more powerful than KS.
- **Chi-square goodness of fit**: for binned or discrete data; needs expected counts of at least about 5 per bin.

Two traps make formal tests less useful than they look.

1. **Estimated parameters.** KS and AD p-values assume the parameters were known in advance.
   Fitting them to the same data pulls the fitted CDF toward the data, so the test almost never rejects (Lilliefors 1967).
   Use `scipy.stats.goodness_of_fit`, which simulates the null distribution with refitting (a parametric bootstrap), or `scipy.stats.anderson` for the families it tabulates.
2. **Large samples.** With hundreds of thousands of rows every real dataset fails every test, because no named distribution is exactly true.
   The question is whether the misfit matters for your decision, which a test cannot answer.

### Simulation from a fitted model

Once fitted, the distribution is a generator: `rng = np.random.default_rng(seed)` and `dist.rvs(size=..., random_state=rng)` give synthetic data for capacity planning, power analysis, or stress-testing a pipeline.
Simulate the full process (hours in a day, users in a cohort) rather than computing one closed-form number, and propagate parameter uncertainty by refitting on bootstrap resamples when it matters (see [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md)).

## Worked examples

All numbers below are computed in [code/probability_distributions_in_practice.py](code/probability_distributions_in_practice.py).

### Example 1: hourly support tickets, Poisson or negative binomial?

Two thousand hours of ticket counts, simulated from a negative binomial with mean 4 and size 2.

- The sample mean is 3.98 and the variance 12.24, a dispersion index (variance over mean) of 3.07.
  A Poisson forces it to 1.
- The negative binomial MLE gives mean about 3.98 and size about 1.90.
  AIC is 11,517 for the Poisson and 9,816 for the negative binomial: a difference of about 1,700, overwhelming.
- The operations team staffs for hours with 15 or more tickets.
  Empirically 36 of the 2,000 hours, 1.80 percent, reach that.

| Model | $P(\text{tickets} \ge 15)$ | Such hours per year (8,760 h) |
| :--- | :--- | :--- |
| Empirical | 0.0180 | - |
| Poisson($\lambda = 3.98$) | $1.91 \times 10^{-5}$ | 0.17 |
| Negative binomial | 0.0146 | 128 |

Both models agree on the mean; the Poisson says a 15-ticket hour happens once every six years, the negative binomial says about 128 times a year.
The mean was never the question.

### Example 2: gaps between a user's sessions

Five hundred gaps between sessions, simulated from a Weibull with shape 0.7 (bursty: short gaps are common, but long silences happen).

- The exponential fit has mean 2.45 days; the Weibull fit has shape about 0.69 and scale about 1.91.
- AIC is 1,900 for the exponential and 1,766 for the Weibull.
- The QQ plots below show the exponential's failure where it matters: it puts the long gaps much too early.
- The naive KS p-value is $5.8 \times 10^{-12}$ for the exponential and 0.94 for the Weibull; the parametric-bootstrap Anderson-Darling test (`goodness_of_fit`, 499 simulations) gives the Weibull a p-value of about 0.53.
- For a "dormant for more than 14 days" alert, the empirical rate is 0.018, the Weibull says 0.019 and the exponential says 0.0033, under-counting dormancy more than fivefold.

![QQ plots of session gaps against fitted exponential and Weibull distributions](assets/qq-exponential-vs-weibull.png)

A Weibull shape below 1 means a falling hazard: the longer a user has been away, the less likely they are to return tomorrow, which is the survival-analysis view of churn in [Survival Analysis](12-Survival-Analysis.md).

### Example 3: the naive KS test almost never rejects

Draw 2,000 samples of 200 exponential values, estimate the rate from each sample, and run `kstest` against the fitted exponential.
The data really are exponential, so a valid 5 percent test should reject 5 percent of the time.
It rejects 0.65 percent of the time: plugging in fitted parameters makes the test about eight times too lenient, and correspondingly blind to real misfit.

### Example 4: two hundred thousand rows reject a near-normal

Draw 200,000 values from a Student-t with 20 degrees of freedom and test them against a fitted normal.
KS gives $D = 0.0077$ and $p$ of order $10^{-10}$: decisively "not normal".
The true largest gap between the two CDFs is 0.0074, invisible on any plot.
Whether it matters depends on the question: the 99.9th percentile is 3.55 under the t and 3.26 under the matched normal, so for tail risk the difference is real, and for a mean or median it is irrelevant.

### Example 5: conversion rates across stores

Three hundred stores, each with 2,000 visits and a true conversion rate drawn from Beta(8, 92) (mean 8 percent).
A Beta fit to the observed rates gives $a \approx 8.3$, $b \approx 93.3$, mean about 0.082, and says 90 percent of stores convert between about 0.042 and 0.131.
The true 90 percent range is 0.041 to 0.129.
The fit has the same width as the true range, about 0.088, but sits slightly higher, a sampling shift: these 300 stores' observed rates average 0.082 against the true mean of 0.080.
Binomial noise does widen the fit: a Beta fitted to the 300 true rates gives a 90 percent range about 6 percent narrower than one fitted to the observed rates.
With fewer visits per store that noise dominates, and you should fit a beta-binomial or a hierarchical model instead, as in [Mixed Effects and Hierarchical Models](10-Mixed-Effects-and-Hierarchical-Models.md).

### Example 6: a lognormal fit to a power-law tail

Five thousand values from a Pareto with tail index 1.5, fitted with a lognormal.

| Quantile | True | Empirical | Lognormal fit |
| :--- | :--- | :--- | :--- |
| Median | 1.6 | 1.6 | 1.9 |
| 99th percentile | 21.5 | 18.9 | 8.5 |
| 99.99th percentile | 464.2 | 252.9 | 20.7 |

The lognormal underestimates the 1-in-10,000 value more than twentyfold.
Even the empirical quantile is off by half, because 5,000 points contain about half a draw beyond the 99.99th percentile: extreme quantiles need a tail model (generalized Pareto), not more data you do not have.

## Pitfalls

- **Assuming Poisson for counts.**
  Compute variance over mean first; real counts are overdispersed, and the Poisson understates every tail and every standard error.
- **Letting scipy fit a location for positive data.**
  Pass `floc=0` unless a shift is part of the mechanism.
- **Trusting KS or AD p-values with estimated parameters.**
  Use `scipy.stats.goodness_of_fit` (parametric bootstrap) or the Lilliefors-corrected tables.
- **Treating "the test rejected" as "the model is useless".**
  At large $n$ every model is rejected; judge the misfit on the quantity your decision depends on.
- **Judging a tail model by its overall fit.**
  A family can match the bulk and still be wrong by an order of magnitude at the 99.9th percentile; look at the top of the QQ plot.
- **Ignoring the parameterization.**
  Exponential scale versus rate, negative binomial failures versus trials, and gamma shape-scale versus shape-rate silently change every number.
- **Fitting one distribution to a mixture.**
  Bimodal data (weekday and weekend, new and returning users) need a mixture or a covariate, not a better single family.

## Flashcards

#flashcards/ds/stat

What is the quickest check that Poisson is wrong for count data?
?
Compare variance to mean.
A Poisson has dispersion index 1; values well above 1 (overdispersion) call for a negative binomial.

How does the negative binomial arise from the Poisson?
?
As a Poisson whose rate varies across units or time according to a gamma distribution.
Its variance is $\mu + \mu^2/r$, so smaller size $r$ means more overdispersion.

Why should you pass `floc=0` when fitting a lognormal, Weibull or gamma in scipy?
?
Otherwise scipy also fits a location shift, which is usually not part of the mechanism and can make the fit unstable or nonsensical.

Why is a KS test against a distribution fitted to the same data too lenient?
?
The fitted CDF is pulled toward the data, so the maximum gap is smaller than the test's null distribution assumes.
Use a parametric bootstrap such as `scipy.stats.goodness_of_fit`, or Lilliefors tables.

KS versus Anderson-Darling: which is more sensitive to the tails?
?
Anderson-Darling, because it weights CDF differences by $1/[F(1-F)]$, which is large in the tails.

Why do goodness-of-fit tests become uninformative with very large n?
?
No named distribution is exactly true, so with enough data every model is rejected, including misfits too small to matter.

What does a Weibull shape parameter below 1 mean for waiting times?
?
A decreasing hazard: the longer since the last event, the less likely the next one soon (bursty users, dormancy).
Shape 1 is the exponential, above 1 is wear-out.

What is the first diagnostic to look at after fitting a distribution?
?
A QQ plot against the fitted distribution, paying most attention to the ends, where tail decisions are made.

When is AIC appropriate for comparing distributions?
?
When all candidates are fitted by maximum likelihood to the same data; lower is better and a gap above about 10 is decisive.

## Connections

- Before this: [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md).
- Next: [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) for the distribution of a statistic, and [Generalized Linear Models](09-Generalized-Linear-Models.md) for these same families with covariates.
- Applied: [Survival Analysis](12-Survival-Analysis.md) for waiting times with censoring, and [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md) for histograms, KDEs and QQ plots.
- In The-Quant-Prep: [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) for the table and relationships, [Poisson Processes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/13-Poisson-Processes.md) for the arrival mechanism, [Estimation and MLE](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) for MLE theory, and [Heavy Tails and EVT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) for tail fitting.
- Labs: [Statistical Thinking in Python, part 1](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-1) (discrete and continuous distributions, ECDFs) and [Parameter estimation by optimization](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2).

## Further reading

- Casella and Berger, *Statistical Inference*, 2nd ed., chapters 3 (common families) and 7 (point estimation).
- Hilbe, *Negative Binomial Regression*, 2nd ed. (2011): overdispersion in practice.
- Clauset, Shalizi and Newman, "Power-law distributions in empirical data", *SIAM Review* 51 (2009): how not to fit a power law, and how to.
- Lilliefors, "On the Kolmogorov-Smirnov test for normality with mean and variance unknown", *JASA* 62 (1967).
- [scipy.stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html): every distribution's parameterization, `fit`, `goodness_of_fit`, `anderson`.
