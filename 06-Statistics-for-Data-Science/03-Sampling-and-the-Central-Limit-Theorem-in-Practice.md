---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [descriptive-statistics-and-robust-summaries, probability-distributions-in-practice]
est_hours: 4
sources: [Cochran - Sampling Techniques 3rd ed 1977, Lohr - Sampling Design and Analysis 3rd ed 2021, Kish - Survey Sampling 1965, Kohavi Deng Longbotham and Xu - Seven rules of thumb for web site experimenters - KDD 2014, Lumley - Complex Surveys A Guide to Analysis Using R 2010]
---

# Sampling and the Central Limit Theorem in Practice

Every estimate is a draw from a sampling distribution you never see: the spread of answers you would have got from other samples.
How the sample was drawn decides that spread, and the central limit theorem says when you may pretend it is normal.

## TL;DR

- The standard error is the standard deviation of the sampling distribution; for a mean under simple random sampling it is $\sigma/\sqrt n$, so halving it costs four times the data.
- When no formula exists (medians, ratios, model outputs), get the standard error by simulation or the bootstrap.
- The CLT is slow for skewed metrics: revenue per user with 95 percent zeros gives a nominal 95 percent t-interval only 73 percent coverage at $n = 100$ and 88 percent at $n = 1{,}000$, with misses almost all on one side.
- Stratified sampling with Neyman allocation can cut variance by orders of magnitude when strata differ (113 times here); cluster sampling inflates it by the design effect $1 + (m-1)\rho$.
- Analyze data the way they were sampled: ignore clustering and a "95 percent" interval covers 56 percent of the time; ignore unequal selection and the estimate is biased.

## Learning objectives

- Compute a standard error by formula, by plug-in and by simulation, and explain why they differ.
- Predict when the normal approximation for a mean is unreliable, using skewness, and check it by simulation.
- Design simple random, stratified (proportional and Neyman) and cluster samples, and compute their variances.
- Compute a design effect and an effective sample size, and correct standard errors for clustering.
- Apply inverse-probability survey weights and compute the Kish effective sample size.

## Core concepts

### Sampling distributions and standard errors

A statistic $T$ computed from a random sample is itself random.
Its distribution over repeated samples is the **sampling distribution**, and its standard deviation is the **standard error** $\text{SE}(T)$.
The pivots, $t$, $\chi^2$ and $F$ intervals and the interpretation of a confidence interval are derived in [QP Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md); here we care about getting the SE right on real data.

Three ways to get an SE:

| Method | How | When |
| :--- | :--- | :--- |
| Formula | $\sigma/\sqrt n$ for a mean, $\sqrt{p(1-p)/n}$ for a proportion | Simple statistics, simple random samples |
| Plug-in | Replace $\sigma$ by $s$ from the sample | What you actually compute; itself noisy for skewed data |
| Simulation or bootstrap | Recompute the statistic on many resamples | Medians, ratios, quantiles, model metrics, complex designs |

When sampling $n$ units without replacement from a population of $N$, multiply the SE by the finite population correction $\sqrt{1 - n/N}$; it matters only when you sample a sizable fraction (at $f = n/N = 0.5$ it is 0.707).

### The CLT and when it is slow

The CLT ([QP Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md)) says $\sqrt n(\bar X - \mu)/\sigma \Rightarrow N(0,1)$ for finite variance.
It says nothing about how large $n$ must be.
The Berry-Esseen bound puts the error at order $E\lvert X-\mu\rvert^3/(\sigma^3\sqrt n)$, so the convergence rate is governed by skewness.

The practical consequences for skewed metrics (revenue, time spent, sessions):

- The sampling distribution of the mean is right-skewed for small $n$.
- The plug-in SE is correlated with the mean: samples that miss the rare whales have both a low mean and a small $s$, so their intervals are too short and sit too low.
- Coverage falls below nominal, and the misses are lopsided: the interval mostly lies entirely below the truth.

Kohavi, Deng, Longbotham and Xu (2014) give a rule of thumb for online metrics: the normal approximation for the mean is adequate when

$$
n > 355\, s^2,
$$

where $s$ is the skewness of the metric.
For heavily skewed metrics this is far more than "$n > 30$"; the usual fixes are capping (winsorizing) the metric, a log transform when the question allows, or the bootstrap (see [Nonparametric Methods](06-Nonparametric-Methods-and-Permutation-Tests.md)).

![Sampling distribution of mean revenue per user at n = 100, 1,000 and 10,000, with the normal approximation overlaid](assets/clt-skewed-revenue.png)

> [!warning] "n > 30" is folklore
> It is roughly right for symmetric, light-tailed data and badly wrong for revenue-like metrics.
> Check the skewness and simulate the coverage before trusting a normal interval.

### Sampling designs

```mermaid
flowchart TD
    A[Need an estimate for a population] --> B{Have a list of every unit?}
    B -- no --> C[Cluster or multistage sampling: sample groups, then units within]
    B -- yes --> D{Known subgroups that differ a lot in the outcome?}
    D -- yes --> E[Stratified sampling]
    E --> F{Strata differ in spread or cost?}
    F -- yes --> G[Neyman or optimal allocation]
    F -- no --> H[Proportional allocation]
    D -- no --> I[Simple random sampling]
    C --> J[Analyze with cluster-robust SEs or a mixed model]
```

**Simple random sampling (SRS)**: every subset of size $n$ is equally likely.
The baseline; variance $\frac{S^2}{n}(1 - \frac nN)$.

**Stratified sampling**: split the population into strata $h$ with shares $W_h = N_h/N$, sample $n_h$ independently in each, and combine $\bar y_{st} = \sum_h W_h \bar y_h$.

$$
\operatorname{Var}(\bar y_{st}) = \sum_h W_h^2 \frac{S_h^2}{n_h}\left(1 - \frac{n_h}{N_h}\right).
$$

- Proportional allocation $n_h \propto N_h$ removes between-stratum variance and never does worse than SRS (up to finite-population terms).
- **Neyman allocation** $n_h \propto N_h S_h$ minimizes the variance for a fixed $n$: sample more where the population is large and where the outcome varies most.
  With costs $c_h$ per unit, use $n_h \propto N_h S_h/\sqrt{c_h}$.

**Cluster sampling**: sample whole groups (stores, schools, days, households) and measure units within them.
It is cheap when units are only reachable through their group, but units in a cluster resemble each other.
With clusters of size $m$ and intraclass correlation $\rho$, the variance is inflated by the **design effect**

$$
\text{deff} = 1 + (m - 1)\rho, \qquad n_{\text{eff}} = n/\text{deff}.
$$

Even a small $\rho$ is expensive when $m$ is large: $\rho = 0.1$ with 50 units per cluster gives deff 5.9.
In experiments the same arithmetic applies whenever the randomization unit is coarser than the analysis unit; see [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) and [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md).

**Systematic sampling** (every $k$-th unit from a list) behaves like SRS unless the list has periodicity that lines up with $k$ (every 7th day is always a Monday).

### Survey weights basics

When units have unequal inclusion probabilities $\pi_i$ (by design, or because some groups respond less), the sample is not a miniature of the population.
The **Horvitz-Thompson** estimator weights each unit by $w_i = 1/\pi_i$:

$$
\hat Y = \sum_{i \in S} w_i y_i, \qquad \hat{\bar Y} = \frac{\sum w_i y_i}{\sum w_i}.
$$

Post-stratification sets weights so the weighted sample matches known population shares (age, region); raking does the same for several margins at once.
Weights remove bias but add variance; the Kish effective sample size summarizes the cost:

$$
n_{\text{eff}} = \frac{\left(\sum w_i\right)^2}{\sum w_i^2}.
$$

> [!info] Tools
> statsmodels has no full design-based survey module; for complex designs (strata, clusters, weights together) the reference implementation is R's `survey` package (Lumley).
> In Python, weighted point estimates are easy (`np.average`, `DescrStatsW`), and cluster-robust standard errors come from `statsmodels` regressions with `cov_type="cluster"` ([Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md)).

### Selection bias is not a sampling-variance problem

All of the above assumes you control or know how units enter the sample.
Convenience samples, opt-in surveys, survivorship (only active users are in the table) and nonresponse that depends on the outcome create bias that no amount of $n$ fixes; see [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md).
A biased sample of a million gives a confident wrong answer.

## Worked examples

All numbers below are computed in [code/sampling_and_the_central_limit_theorem_in_practice.py](code/sampling_and_the_central_limit_theorem_in_practice.py).

### Example 1: standard error three ways

A population of a million order values (lognormal, log-sd 0.6), samples of $n = 400$, 4,000 replications.

- Formula $\sigma/\sqrt n$: 1.30.
  Simulated SD of the sample means: 1.29.
- Plug-in from one sample, $s/\sqrt n$: 1.23.
  A single sample's estimate is itself noisy.
- The SE of the median, which has no simple formula, is 1.23 by simulation.
  That is smaller than the mean's 1.29 only because the median is a smaller target, 33.1 against a mean of 39.6.
  Relative to its target the median is the less precise: 3.7 percent against 3.3 percent for the mean.
- At $n = 1{,}600$ the formula SE is 0.652 and the simulated SE 0.657: four times the data, half the error.

### Example 2: when the CLT is not yet true

Revenue per user for a population of a million: 95 percent of users spend nothing, buyers spend a lognormal amount.
The population mean is 2.06 and the skewness 33.6, so the Kohavi rule asks for $355 \times 33.6^2 \approx 401{,}000$ users.
Coverage of the nominal 95 percent t-interval:

| $n$ | Coverage | Interval entirely above truth | Interval entirely below truth |
| :--- | :--- | :--- | :--- |
| 100 | 0.727 | 0.000 | 0.273 |
| 1,000 | 0.880 | 0.002 | 0.118 |
| 10,000 | 0.938 | 0.010 | 0.053 |
| 100,000 | 0.942 | 0.018 | 0.040 |

At $n = 100$ more than a quarter of intervals miss, and nearly all of those (over 99 percent) miss by sitting too low.
Even at 100,000 the two tails are still unbalanced (1.8 and 4.0 percent instead of 2.5 each), which matters for one-sided decisions such as "is the new price better?".
The figure above shows why: the sampling distribution at $n = 100$ is nothing like the normal curve drawn over it.

### Example 3: stratified sampling of account spend

A population of 100,000 accounts: 80,000 small (mean spend 50), 18,000 mid-market (mean 300) and 2,000 enterprise (mean 5,000, SD 2,000).
Budget: 500 accounts.

| Design | Allocation (small, mid, enterprise) | SE of mean spend |
| :--- | :--- | :--- |
| Simple random sample | random | 33.67 |
| Proportional stratified | 400, 90, 10 | 12.69 |
| Neyman stratified | 108, 122, 270 | 3.17 |

Simulation agrees (34.17 for SRS, 3.15 for Neyman).
Neyman allocation puts more than half the sample into the 2 percent of accounts that drive the variance, and cuts the variance 113-fold relative to SRS.
The estimate stays unbiased because each stratum mean is weighted by its population share $W_h$, not its sample share.

### Example 4: sampling whole stores

A population of 1,000 stores with 50 customers each and intraclass correlation 0.1.
Sample 20 stores and survey all 1,000 of their customers.

- Design effect: theory $1 + 49 \times 0.1 = 5.9$, simulation 6.2.
- The 1,000 customers carry the information of about 169 independent ones.
- An interval built with the naive SE $s/\sqrt{1000}$ covers the truth 56 percent of the time.
- An interval built from the 20 store means (a t-interval with 19 degrees of freedom) covers 94.8 percent.

The data are the same; only the analysis respected how they were collected.

### Example 5: reweighting a survey

Under-35s are 40 percent of customers but only 200 of 1,000 respondents.
Support for a feature is 70 percent among under-35s and 40 percent among the rest.

- Unweighted support: $(200 \times 0.7 + 800 \times 0.4)/1000 = 0.46$.
- Post-stratified: $0.4 \times 0.7 + 0.6 \times 0.4 = 0.52$, with weights 2.00 for under-35 respondents and 0.75 for the rest.
- Kish effective sample size: 800.
  The correction cost 20 percent of the sample's information, and was worth it: the unweighted estimate was 6 points off.

Weighting fixes the age imbalance only; if under-35 respondents differ from under-35 non-respondents, the bias remains.

## Pitfalls

- **Assuming "n > 30" makes the mean normal.**
  Check the skewness; for revenue-like metrics simulate coverage, cap the metric or bootstrap.
- **Ignoring clustering.**
  Users within a store, sessions within a user and days within a region are correlated; naive SEs can be several times too small.
  Use cluster-robust SEs or a mixed model.
- **Analyzing a stratified sample as if it were simple random.**
  Weight each stratum by its population share; the unweighted mean of a Neyman sample is badly biased toward the oversampled stratum.
- **Confusing the analysis unit with the sampling unit.**
  If you sampled stores, you have as many independent observations as stores, not as customers.
- **Treating weights as free.**
  Extreme weights inflate variance; report the Kish effective sample size and consider trimming weights.
- **Fighting bias with sample size.**
  A large biased sample gives a precise wrong answer; fix the selection mechanism or model it.
- **Reporting the plug-in SE of a heavy-tailed metric without caveat.**
  It is unstable and correlated with the estimate; a bootstrap or a capped metric is more honest.

## Flashcards

#flashcards/ds/stat

What is a standard error?
?
The standard deviation of an estimator's sampling distribution: how much the estimate would vary across repeated samples.

How does the SE of a mean scale with n, and what does halving it cost?
?
As $\sigma/\sqrt n$; halving the SE needs four times the data.

What governs how fast the CLT kicks in for a sample mean?
?
The skewness of the data (Berry-Esseen bounds the error by a third-moment term over $\sqrt n$).
Kohavi et al. suggest $n > 355 s^2$ for skewness $s$.

Why do t-intervals for skewed revenue miss mostly on one side?
?
Samples that miss the rare large values have both a low mean and a small SD, so their intervals are short and sit entirely below the truth.

What is Neyman allocation?
?
In stratified sampling, set $n_h \propto N_h S_h$: sample more from large strata and from strata with a high outcome SD. It minimizes the variance for a fixed total $n$.

What is the design effect for cluster sampling?
?
$1 + (m-1)\rho$ for clusters of size $m$ and intraclass correlation $\rho$; the effective sample size is $n$ divided by it.

What is the Kish effective sample size for weighted data?
?
$(\sum w_i)^2/\sum w_i^2$; it equals $n$ for equal weights and falls as weights become more unequal.

What does the Horvitz-Thompson estimator do?
?
Weights each sampled unit by the inverse of its inclusion probability, giving an unbiased estimate of a population total under unequal-probability sampling.

When does the finite population correction matter?
?
When the sample is a sizable fraction of the population; it multiplies the SE by $\sqrt{1 - n/N}$.

## Connections

- Before this: [Descriptive Statistics](01-Descriptive-Statistics-and-Robust-Summaries.md) and [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md).
- Next: [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md), and [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md) for bootstrap intervals when the CLT is slow.
- Applied: [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md), [Variance Reduction with CUPED and Stratification](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md), and [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md) for clustered data.
- In The-Quant-Prep: [Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md) for the CLT, Berry-Esseen and the delta method, and [Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md) for interval construction.
- Labs: [SciPy sampling notebook](../90-Archive/06-Statistics/SciPy/sampling.ipynb) (Think Stats sampling distributions on the NSFG data) and [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2).

## Further reading

- Lohr, *Sampling: Design and Analysis*, 3rd ed. (2021): the modern applied text; chapters 2 to 7 cover everything here.
- Cochran, *Sampling Techniques*, 3rd ed. (1977): the classic derivations of stratified and cluster variances and Neyman allocation.
- Kish, *Survey Sampling* (1965): design effects and effective sample size.
- Kohavi, Deng, Longbotham and Xu, "Seven rules of thumb for web site experimenters", KDD (2014): the $355 s^2$ rule and skewed metrics.
- Lumley, *Complex Surveys: A Guide to Analysis Using R* (2010): design-based analysis in practice.
