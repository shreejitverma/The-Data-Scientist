---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [choosing-and-running-statistical-tests, effect-sizes-and-practical-significance]
est_hours: 4
sources: [Efron and Tibshirani - An Introduction to the Bootstrap 1993, Hesterberg - What teachers should know about the bootstrap - The American Statistician 2015, Good - Permutation Parametric and Bootstrap Tests of Hypotheses 3rd ed 2005, Hollander Wolfe and Chicken - Nonparametric Statistical Methods 3rd ed 2014, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html]
---

# Nonparametric Methods and Permutation Tests

When you do not trust a distributional assumption, let the data stand in for it.
Rank tests replace values by their order, permutation tests build the null distribution by shuffling labels, and the bootstrap builds the sampling distribution by resampling: three ideas that cover most of what a working data scientist needs beyond the t-test.

## TL;DR

- A permutation test is exact under exchangeability for any statistic you can compute (difference in means, medians, ratio metrics, AUC): shuffle the labels, recompute, and see where the observed value falls. `scipy.stats.permutation_test` does it in one line.
- Rank tests (Mann-Whitney, Wilcoxon, Kruskal-Wallis) are permutation tests on ranks; they are robust to outliers, but Mann-Whitney tests $P(X > Y) = 1/2$, not equal medians.
- The bootstrap gives intervals for statistics without formulas (p90 latency, ratio lift, a model metric); prefer BCa to percentile, and `scipy.stats.bootstrap` does both.
- The bootstrap does not rescue tiny skewed samples: for the mean of 30 lognormal values every 95 percent interval covers only about 90 percent.
- Resample the independent unit: bootstrapping sessions when users are the unit understates the SE by almost half here (a factor of 1.87).

## Learning objectives

- Run a permutation test by hand and with scipy, for any test statistic, and compute an exact p-value for small samples.
- Choose and interpret rank tests, and pair Mann-Whitney with the Hodges-Lehmann shift estimate.
- Compute percentile, basic and BCa bootstrap intervals with scipy and explain how they differ.
- Recognize where the bootstrap fails, and bootstrap clustered data at the right level.

## Core concepts

### Permutation tests

The null hypothesis "the label does not matter" means that, under the null, every reassignment of labels to the observed values was equally likely.
So the null distribution of any statistic $T$ is the distribution of $T$ over all relabelings:

1. Compute $T_{\text{obs}}$ on the real labels.
2. Shuffle labels (all $\binom{n_1+n_2}{n_1}$ ways if feasible, otherwise $B$ random shuffles) and recompute $T$.
3. $p = \dfrac{1 + \#\{\lvert T_b\rvert \ge \lvert T_{\text{obs}}\rvert\}}{B + 1}$; the $+1$ counts the observed labeling and keeps the test exact.

The theory (exchangeability, exactness, the strategy-testing variants) is in [QP Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md).
In practice the power is in the freedom to pick $T$: a difference in medians, a ratio of sums, a trimmed mean, the AUC of a classifier, the gap between two models' scores on the same folds.

| Design | What to permute | scipy `permutation_type` |
| :--- | :--- | :--- |
| Two independent groups | Group labels | `"independent"` (default) |
| Paired (before and after, two models on the same folds) | Signs of the within-pair differences | `"samples"` |
| Association between two variables | One variable against the other | `"pairings"` |
| Clustered (users with many sessions) | Labels of whole clusters | Write it by hand: shuffle at the cluster level |

> [!warning] Exchangeability is the assumption
> A permutation test is exact only if, under the null, the units are exchangeable.
> If treatment was assigned per user but you permute sessions, or the groups differ in variance and you test the means, the test is no longer exact.

### Rank tests

Replace each value by its rank in the pooled sample, then run a permutation test on the ranks.
That is all a rank test is, and it is why they are robust: no single value can have more influence than its rank.

| Rank test | Replaces | Tests |
| :--- | :--- | :--- |
| Mann-Whitney U (Wilcoxon rank-sum) | Two-sample t | $P(X > Y) = 1/2$ |
| Wilcoxon signed-rank | Paired or one-sample t | Differences symmetric about 0 |
| Kruskal-Wallis | One-way ANOVA | All groups stochastically equal |
| Friedman | Repeated-measures ANOVA | Conditions equal within blocks |
| Spearman, Kendall | Pearson correlation | Monotone association; see [Correlation](07-Correlation-Association-and-Contingency-Tables.md) |

The Mann-Whitney statistic $U$ divided by $n_1 n_2$ is exactly the estimated probability that a random draw from one group exceeds one from the other, the ROC AUC in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
Its natural companion estimate is the **Hodges-Lehmann shift**, the median of all $n_1 n_2$ pairwise differences $y_j - x_i$: robust like the median, more efficient than the difference of medians.

### The bootstrap in practice

The bootstrap approximates the sampling distribution of a statistic by recomputing it on samples drawn with replacement from the data.
Its theory, the interval families and their coverage accuracy are in [QP Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md).
The practical summary:

| Interval | scipy `method` | Use when |
| :--- | :--- | :--- |
| Percentile | `"percentile"` | Quick look; statistic roughly unbiased and symmetric |
| Basic (reverse percentile) | `"basic"` | Rarely better than percentile; can leave the parameter space |
| BCa | `"BCa"` (default) | The default: corrects bias and skewness of the bootstrap distribution |
| Bootstrap-t | write by hand | Best one-sided accuracy when an SE is available inside each resample |

```python
from scipy import stats

res = stats.bootstrap((x,), np.median, n_resamples=9_999, method="BCa", rng=rng)
res.confidence_interval, res.standard_error
```

Use at least a few thousand resamples for interval endpoints (they live in the tails of the bootstrap distribution) and a few hundred for an SE.

```mermaid
flowchart TD
    A[Need uncertainty for a statistic] --> B{Closed-form SE trustworthy?}
    B -- yes --> C[Use it: t-interval, Wilson, delta method]
    B -- no --> D{Observations independent?}
    D -- no, clustered --> E[Resample clusters: users, stores, days]
    D -- no, time series --> F[Block bootstrap, see QP]
    D -- yes --> G{Statistic is an extreme, like a max or p99.9 of small n?}
    G -- yes --> H[Bootstrap unreliable: use a tail model or more data]
    G -- no --> I[BCa with 5,000 to 10,000 resamples]
```

### Where the bootstrap fails

- **Small, skewed samples.** The bootstrap can only resample what it has seen; if the sample missed the long tail, so does every resample.
- **Extremes and boundary parameters.** The maximum, extreme quantiles, and parameters at the edge of their space.
- **Dependent data resampled as independent.** Sessions within users, days within a time series, observations within a store: resample the independent unit, or use a block bootstrap for time series.
- **Heavy tails with infinite variance**, where the mean itself is unstable.

## Worked examples

All numbers below are computed in [code/nonparametric_methods_and_permutation_tests.py](code/nonparametric_methods_and_permutation_tests.py).

### Example 1: a permutation test by hand

Revenue per user for 25 users per arm (lognormal; the treatment's true median is 65 percent higher).
The observed difference in means is 43.52.

| Test | p-value |
| :--- | :--- |
| Permutation, 10,000 shuffles written as a loop | 0.0010 |
| `scipy.stats.permutation_test`, 10,000 shuffles | 0.0010 |
| Welch t | 0.0031 |
| Mann-Whitney U | 0.0034 |

The permutation p-value needs no normality, and with 10,000 shuffles its own Monte Carlo error is about $\sqrt{p(1-p)/B} \approx 0.0003$.

### Example 2: an exact p-value from all 252 relabelings

Five values per group: 12, 15, 9, 14, 18 against 8, 7, 11, 6, 10.
The difference in means is 5.2.
There are $\binom{10}{5} = 252$ ways to split the ten values into two groups of five; 8 of them give a difference at least as extreme in absolute value, so the exact two-sided p-value is $8/252 = 0.0317$.
`permutation_test(..., n_resamples=np.inf)` enumerates them all and returns the same number.

### Example 3: Mann-Whitney is not a test of medians

Group A is normal with median 0; group B is a shifted exponential, also with median exactly 0, but right-skewed.
With 1,000 per group:

- Mann-Whitney gives $p = 0.0046$ and $\hat P(B > A) = 0.537$.
- Mood's median test, which really tests medians, gives $p = 0.14$.

The medians are equal; the distributions are not, and Mann-Whitney correctly detects that B tends to be larger.
If the question is about medians, use a median test or a bootstrap interval for the difference of medians.

### Example 4: the Hodges-Lehmann shift

Two samples of 40 from a heavy-tailed Student-t with 2 degrees of freedom, true shift 2.

| Estimator | Estimate |
| :--- | :--- |
| Difference in means | 1.85 |
| Difference in medians | 2.43 |
| Hodges-Lehmann (median of pairwise differences) | 2.30 |

One sample proves nothing about efficiency, but the Hodges-Lehmann estimator is the one with theory behind it here: it inherits the rank test's robustness and is generally more efficient than the difference of medians (on normal data, 95 percent of the mean's efficiency against 64 percent).

### Example 5: an interval for p90 latency

200 request latencies (lognormal, true p90 227.8 ms); observed p90 234.4 ms.

| Method | 95 percent interval (ms) |
| :--- | :--- |
| Percentile | [189.8, 266.0] |
| Basic | [202.8, 279.0] |
| BCa | [194.1, 267.5] |

The intervals are asymmetric and their ends differ across methods by about 13 ms.
On 200 requests the percentile interval runs from 19.0 percent below to 13.5 percent above the observed p90, which matters before declaring an SLO breached.

### Example 6: the bootstrap does not create information

For samples of 30 from a lognormal (log-SD 1), 1,000 simulated datasets, nominal 95 percent intervals for the mean:

| Interval | Coverage |
| :--- | :--- |
| Student t | 0.905 |
| Bootstrap percentile | 0.901 |
| Bootstrap BCa | 0.909 |

All three undercover by 4.1 to 4.9 points (each coverage has a Monte Carlo SE of about 0.009, so they are indistinguishable).
With 30 observations of a skewed metric, the sample rarely contains the tail values that drive the mean, and no resampling scheme can invent them; see [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).

### Example 7: resample users, not sessions

300 users with 2,766 sessions; session length depends strongly on the user.

- Bootstrap SE of mean session length, resampling sessions: 0.185.
- Resampling whole users (ratio of summed length to summed count within each resample): 0.345.

The session-level bootstrap is 1.87 times too optimistic, because sessions of the same user are not independent.
The same logic applies to permutation tests: if treatment was assigned per user, permute user labels.

## Pitfalls

- **Permuting the wrong unit.**
  Permute or resample at the level treatment was assigned or the sample was drawn (users, stores, days), not the row level.
- **Reading Mann-Whitney as a median test.**
  It detects any tendency for one group to be larger; report $\hat P(X > Y)$ or the Hodges-Lehmann shift with it.
- **Reporting $p = 0$ from a permutation test.**
  Use $(1 + \text{count})/(B + 1)$; the smallest attainable p is $1/(B+1)$.
- **Too few bootstrap resamples for an interval.**
  Endpoints are tail quantiles; use thousands of resamples, not 100.
- **Expecting the bootstrap to fix tiny samples.**
  It approximates the sampling distribution from the sample; if the sample misses the tail, so does the bootstrap.
- **Bootstrapping extremes.**
  The maximum and extreme quantiles of small samples are not bootstrap-able; use a tail model ([QP Heavy Tails and EVT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md)).
- **Treating "nonparametric" as "assumption-free".**
  Rank and permutation tests still assume independence or exchangeability and test a specific hypothesis.

## Flashcards

#flashcards/ds/stat

How does a two-sample permutation test build its null distribution?
?
By recomputing the test statistic over all (or many random) reassignments of the group labels to the pooled observations.

Why add 1 to numerator and denominator of a Monte Carlo permutation p-value?
?
$p = (1 + \text{count})/(B + 1)$ counts the observed labeling as one permutation, which keeps the test exact and prevents $p = 0$.

What does Mann-Whitney U divided by $n_1 n_2$ estimate?
?
$P(X > Y)$ (plus half the ties): the probability a random draw from one group exceeds a random draw from the other, the same quantity as ROC AUC.

What is the Hodges-Lehmann estimator?
?
The median of all pairwise differences between the two groups: a robust shift estimate that goes with the Mann-Whitney test.

Which bootstrap interval should be your default, and why?
?
BCa: it corrects for bias and skewness of the bootstrap distribution and is second-order accurate; it is scipy's default.

How do you bootstrap data with many sessions per user?
?
Resample users with replacement and keep all their sessions; resampling sessions treats correlated rows as independent and understates the SE.

Name three situations where the bootstrap fails.
?
Extremes such as the maximum, parameters on a boundary, dependent data resampled as iid (also small skewed samples and infinite-variance data).

What is permuted in a paired permutation test?
?
The signs of the within-pair differences (or equivalently, the labels within each pair).

## Connections

- Before this: [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md) and [Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md).
- Next: [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md) for rank correlations, and [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md) for cluster-robust inference in models.
- Applied: [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md) (ratio metrics and their intervals), [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) (comparing models across folds), and [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) (permutation importance is a permutation idea).
- In The-Quant-Prep: [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) for the plug-in principle, interval accuracy, block bootstraps and permutation theory.
- Labs: [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) (bootstrap confidence intervals, permutation and hypothesis test examples).

## Further reading

- Efron and Tibshirani, *An Introduction to the Bootstrap* (1993): the standard reference, chapters 13 to 15 on permutation tests and intervals.
- Hesterberg, "What teachers should know about the bootstrap: resampling in the undergraduate statistics curriculum", *The American Statistician* 69(4) (2015): when the bootstrap works and when it is too narrow.
- Good, *Permutation, Parametric and Bootstrap Tests of Hypotheses*, 3rd ed. (2005).
- Hollander, Wolfe and Chicken, *Nonparametric Statistical Methods*, 3rd ed. (2014): rank tests and Hodges-Lehmann estimators.
- [scipy.stats.permutation_test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) and [scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
