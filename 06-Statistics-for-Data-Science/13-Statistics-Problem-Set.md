---
type: problem-set
level: core
track: [analyst, product, ml]
status: solid
prereqs: [descriptive-statistics-and-robust-summaries, choosing-and-running-statistical-tests, effect-sizes-and-practical-significance, regression-modeling-for-inference, generalized-linear-models, survival-analysis]
est_hours: 6
sources: [Wasserman - All of Statistics 2004, Gelman Hill and Vehtari - Regression and Other Stories 2020, Agresti - Categorical Data Analysis 3rd ed 2013, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments 2020]
---

# Statistics Problem Set

Twenty applied problems across the section, in roughly the order of the notes.
Try each before opening the solution; every number in a solution is computed and asserted in [code/statistics_problem_set.py](code/statistics_problem_set.py).

## TL;DR

- Most applied statistics questions reduce to four moves: pick the right summary or test for the data type and design, get the standard error right (pairing, clustering, overdispersion, weights), report an effect size with an interval, and translate it into the units of the decision.
- The problems below rehearse those moves on the situations that come up in practice and in interviews: outliers, weighting, overdispersed counts, sample size, clustered designs, unequal variances, A/B tests, sample ratio mismatch, small tables, risk measures, exact and resampling tests, correlations, regression and GLM interpretation, shrinkage, Bayesian updating, censoring and multiple testing.
- Where a solution has a trap, it is named; the traps are the point.

## Problems

### Problem 1: robust outlier flagging

Eight API latencies in milliseconds: 110, 115, 120, 118, 125, 122, 119, 5000.
Compute the mean, the median and the normal-consistent MAD, and flag outliers with the robust z-score $\lvert x - \text{median}\rvert / \text{MAD} > 3.5$.

> [!success]- Solution
> The mean is 728.6, which describes none of the requests; the median is 119.5.
> The normal-consistent MAD is 5.19 ms.
> The 5,000 ms request has a robust z of about 941, and it is the only point flagged.
> A mean-plus-3-SD rule cannot catch it: the outlier inflates the SD so much that its own z-score is only 2.47, and with 8 points no z-score can ever exceed $(n-1)/\sqrt n = 2.47$.
> The median and MAD do not move.
> See [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md).

### Problem 2: post-stratifying a survey

NPS by region is 42 (600 responses), 18 (300 responses) and 30 (100 responses).
The regions are 30, 50 and 20 percent of the customer base.
What is the unweighted NPS, and what is the NPS for the customer base?

> [!success]- Solution
> Unweighted (response-weighted): $(42 \cdot 600 + 18 \cdot 300 + 30 \cdot 100)/1000 = 33.6$.
> Post-stratified to the customer base: $0.3 \cdot 42 + 0.5 \cdot 18 + 0.2 \cdot 30 = 27.6$.
> The happy first region is over-represented among respondents; the six-point gap is pure weighting.
> See [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).

### Problem 3: how wrong is the Poisson tail?

Daily escalations have mean 3.0 and variance 7.5.
Fit a negative binomial by moments and compare $P(X \ge 10)$ under the Poisson and the negative binomial.

> [!success]- Solution
> The dispersion index is $7.5/3 = 2.5$, clearly overdispersed.
> For a negative binomial with mean $\mu$ and size $r$, variance is $\mu + \mu^2/r$, so $r = \mu^2/(\text{var} - \mu) = 9/4.5 = 2.0$.
> $P(X \ge 10)$ is 0.0011 under the Poisson and 0.0302 under the negative binomial: a 10-escalation day goes from about once every two and a half years to about once a month.
> See [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md).

### Problem 4: sample size for a margin of error

Order values have SD 40 dollars.
How many orders do you need for a 95 percent confidence interval of plus or minus 2 dollars on the mean?

> [!success]- Solution
> $n = (1.96 \cdot 40/2)^2 = 1536.6$, so 1,537 orders.
> Halving the margin to plus or minus 1 dollar would need four times as many.
> If order values are heavily skewed, check the CLT by simulation before trusting the normal interval ([Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md)).

### Problem 5: effective sample size of a clustered survey

You survey 20 employees in each of 100 offices; the intraclass correlation of the outcome is 0.05.
What is the design effect and the effective sample size?

> [!success]- Solution
> $\text{deff} = 1 + (20 - 1) \cdot 0.05 = 1.95$.
> The 2,000 responses are worth about $2000/1.95 = 1{,}026$ independent ones.
> A small ICC is not negligible when clusters are large.

### Problem 6: Welch from summary statistics

Group A: mean 52.1, SD 12.4, $n = 35$. Group B: mean 47.3, SD 6.1, $n = 120$.
Test for a difference in means.

> [!success]- Solution
> Welch's t-test (`ttest_ind_from_stats(..., equal_var=False)`): $t = 2.21$, $p = 0.033$.
> Student's pooled t-test gives $p = 0.002$, an order of magnitude more confident, because pooling lets the large, quiet group B understate A's noise.
> The small group has the large variance: the exact situation where Student's test is badly anti-conservative.
> See [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md).

### Problem 7: a borderline A/B test

Treatment converts 540 of 6,000 users, control 480 of 6,000.
Test the difference, give a 95 percent CI for the difference in rates, and the relative lift.

> [!success]- Solution
> Two-proportion z-test: $z = 1.964$, $p = 0.0495$.
> 95 percent CI for the difference: 0.00002 to 0.01998, so a lift anywhere from essentially zero to 2 percentage points.
> The relative lift is 12.5 percent.
> "Significant" here means the interval just excludes zero; the honest summary is the interval, and whether a lift that could be negligible justifies the change is a business question ([Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md)).

### Problem 8: sample ratio mismatch

A 50/50 experiment assigned 50,600 users to control and 49,400 to treatment.
Is the split consistent with the design?

> [!success]- Solution
> Chi-square goodness of fit against 50,000 each: $\chi^2 = 14.4$, $p = 0.00015$.
> A 50.6 to 49.4 split is decisive at this scale: something in assignment or logging is broken, and the experiment's results should not be trusted until it is found.
> See [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).

### Problem 9: a small 2x2 table

| | Resolved | Not resolved |
| :--- | :--- | :--- |
| New playbook | 9 | 1 |
| Old playbook | 3 | 7 |

Is the new playbook associated with resolution?

> [!success]- Solution
> Expected counts are as low as 4, so use Fisher's exact test: $p = 0.0198$, sample odds ratio 21.0.
> The odds ratio is huge but rests on single-digit cells; its confidence interval is very wide, so report the counts alongside it.

### Problem 10: risk difference, risk ratio, odds ratio, NNT

A reminder email: 90 of 1,500 subscribers lapsed with the email, 150 of 1,500 without.
Compute the risk difference, risk ratio with a 95 percent CI, odds ratio and number needed to treat.

> [!success]- Solution
> Risk difference $0.06 - 0.10 = -0.04$.
> Risk ratio 0.60, 95 percent CI [0.467, 0.771] (built on the log scale with SE $\sqrt{1/a - 1/n_1 + 1/c - 1/n_2}$).
> Odds ratio 0.574, close to the risk ratio because lapsing is fairly rare.
> NNT $= 1/0.04 = 25$: send the email to 25 subscribers to prevent one lapse.

### Problem 11: an exact paired permutation test

Eight paired differences (new minus old model error): 3.1, 1.4, -0.6, 2.2, 0.9, 1.8, -0.3, 2.5.
Compute the exact two-sided sign-flip permutation p-value for a mean difference of zero.

> [!success]- Solution
> Under the null each difference is equally likely to have either sign, giving $2^8 = 256$ equally likely sign patterns.
> The fraction with an absolute mean at least as large as observed is the exact p-value, 0.0391; `permutation_test(..., permutation_type="samples", n_resamples=np.inf)` agrees.
> The paired t-test gives 0.0209; with 8 pairs, the exact test makes no normality assumption and is the safer report.
> See [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md).

### Problem 12: a bootstrap interval for a median

Twelve session lengths (minutes): 3.2, 4.1, 4.4, 5.0, 5.3, 5.9, 6.4, 7.7, 9.8, 14.6, 21.0, 35.5.
Give the median and a 95 percent BCa bootstrap interval.

> [!success]- Solution
> The median is 6.15.
> `scipy.stats.bootstrap` with 9,999 resamples (BCa, seed 12) gives [4.7, 12.2].
> The interval is strongly asymmetric, as the skewed data demand; a symmetric "median plus or minus" interval would be wrong.
> With 12 points the bootstrap median takes a limited, lumpy set of values, so treat the endpoints as rough.

### Problem 13: a confidence interval for a correlation

$r = 0.45$ on $n = 40$ pairs.
Give the 95 percent CI and the p-value for $\rho = 0$.

> [!success]- Solution
> Fisher's $z = \operatorname{artanh}(0.45)$ with SE $1/\sqrt{37}$ gives the interval [0.161, 0.668].
> The t-test $t = r\sqrt{(n-2)/(1-r^2)}$ gives $p = 0.0036$.
> "Significant" and "anywhere from weak to strong" describe the same result.
> See [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md).

### Problem 14: interpreting log coefficients

(a) In a log-log demand model the coefficient on log advertising spend is 0.8.
What does a 10 percent increase in advertising do?
(b) In a log-salary model a degree dummy has coefficient 0.35.
What is the effect in percent, and how wrong is reading it as 35 percent?

> [!success]- Solution
> (a) $1.10^{0.8} - 1 = 7.92$ percent more demand; the "0.8 times 10 = 8 percent" shortcut is close for small changes.
> (b) $e^{0.35} - 1 = 41.9$ percent; reading the coefficient as 35 percent is off by 6.9 points.
> See [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md).

### Problem 15: from odds ratio to probability

Baseline churn probability is 0.20; a logistic model gives an odds ratio of 1.5 per extra support ticket.
What is the churn probability with one more ticket, and with three more?

> [!success]- Solution
> Odds $0.2/0.8 = 0.25$; times 1.5 gives 0.375, so $p = 0.375/1.375 = 0.2727$.
> With three more tickets the odds are $0.25 \cdot 1.5^3 = 0.84375$, so $p = 0.4576$.
> The same odds ratio adds 7.3 points for the first ticket and more for later ones: effects on the probability scale depend on where you start.
> See [Generalized Linear Models](09-Generalized-Linear-Models.md).

### Problem 16: a rate ratio with exposure

Fleet A had 18 incidents in 40 vehicle-years; fleet B had 30 in 120 vehicle-years.
Compare their incident rates with a 95 percent CI.

> [!success]- Solution
> Rates are 0.45 and 0.25 per vehicle-year; the rate ratio is 1.80.
> With $\text{SE}(\log RR) = \sqrt{1/18 + 1/30}$, the 95 percent CI is [1.003, 3.229].
> Comparing raw counts (18 versus 30) would have pointed the wrong way: exposure must enter as a denominator, or as an offset in a Poisson GLM.
> The interval barely excludes 1; with overdispersion it would not.

### Problem 17: shrinking a small store

Store means vary with $\tau = 0.5$ around a grand mean of 7.0; individual scores have $\sigma = 2$.
A store with 4 responses averages 8.2.
What is its partially pooled estimate, and how many responses would a store need to keep half its own mean?

> [!success]- Solution
> $\lambda = \tau^2/(\tau^2 + \sigma^2/n) = 0.25/(0.25 + 1) = 0.20$.
> Pooled estimate $7.0 + 0.2(8.2 - 7.0) = 7.24$.
> $\lambda = 0.5$ when $\sigma^2/n = \tau^2$, at $n = 16$ responses.
> See [Mixed Effects and Hierarchical Models](10-Mixed-Effects-and-Hierarchical-Models.md).

### Problem 18: a Beta-binomial update

Prior Beta(2, 48) for a click rate (mean 4 percent).
You observe 9 clicks in 120 impressions.
Give the posterior mean, a 95 percent credible interval and $P(p > 0.05)$.

> [!success]- Solution
> Posterior Beta(11, 159): mean 0.0647, 95 percent credible interval [0.0329, 0.1061], $P(p > 0.05) = 0.773$.
> The raw rate 0.075 is pulled toward the prior mean by the prior's 50 pseudo-impressions.
> See [Bayesian Data Analysis in Practice](11-Bayesian-Data-Analysis-in-Practice.md).

### Problem 19: Kaplan-Meier by hand

Eight customers with tenures in months, where * marks still active (censored): 2, 3, 3*, 5, 6*, 8, 9*, 12.
Compute $\hat S(t)$ at each churn time and the median tenure.

> [!success]- Solution
> | Churn time | At risk | Churned | $\hat S(t)$ |
> | :--- | :--- | :--- | :--- |
> | 2 | 8 | 1 | 0.875 |
> | 3 | 7 | 1 | 0.75 |
> | 5 | 5 | 1 | 0.60 |
> | 8 | 3 | 1 | 0.40 |
> | 12 | 1 | 1 | 0.00 |
>
> The censored customer at 3 is still at risk at time 3 (censoring after the event at the same time), then leaves the risk set.
> The median is 8 months, the first time $\hat S \le 0.5$.
> The mean of the five observed churn times (6.0) would ignore three loyal customers.
> See [Survival Analysis](12-Survival-Analysis.md).

### Problem 20: Holm versus Benjamini-Hochberg

Five metric tests give p-values 0.001, 0.012, 0.021, 0.04 and 0.30.
How many are significant at 5 percent under Holm and under Benjamini-Hochberg?

> [!success]- Solution
> Holm (family-wise error): compare sorted p-values with 0.05/5, 0.05/4, 0.05/3, ...; 0.001 and 0.012 pass, 0.021 fails against 0.0167, so 2 rejections.
> Benjamini-Hochberg (false discovery rate): the largest $k$ with $p_{(k)} \le 0.05k/5$ is $k = 4$ (0.04 equals 0.04), so 4 rejections.
> Use FWER control when any false positive is costly, FDR when screening; theory in [QP Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md).

## Flashcards

#flashcards/ds/stat

What robust rule flags outliers without being masked by them?
?
The robust z-score $\lvert x - \text{median}\rvert/\text{MAD}$ with the normal-consistent MAD, flagging values above about 3.5.

How do you get the negative binomial size from a mean and variance?
?
$r = \mu^2/(\sigma^2 - \mu)$, from $\sigma^2 = \mu + \mu^2/r$.

What sample size gives a margin of error E for a mean with SD sigma at 95 percent?
?
$n = (1.96\,\sigma/E)^2$.

What does a sample ratio mismatch mean for an experiment?
?
The assignment or logging is broken; a chi-square test against the designed split with a tiny p-value means the results cannot be trusted until the cause is found.

How many sign patterns does an exact paired permutation test on n pairs enumerate?
?
$2^n$; with 8 pairs, 256.

How do you convert an odds ratio into a new probability from a baseline p?
?
Multiply the baseline odds $p/(1-p)$ by the odds ratio, then convert back with $o/(1+o)$.

How do you build a CI for a ratio of two Poisson rates?
?
On the log scale: $\log RR \pm 1.96\sqrt{1/a + 1/b}$ with event counts $a$ and $b$, then exponentiate.

At what group size does a random-intercept model put half the weight on the group's own mean?
?
When $\sigma^2/n = \tau^2$, that is $n = \sigma^2/\tau^2$.

Holm versus Benjamini-Hochberg: which rejects more and why?
?
Benjamini-Hochberg, because it controls the expected share of false discoveries rather than the chance of any false discovery.

## Connections

- Notes rehearsed here: [Descriptive Statistics](01-Descriptive-Statistics-and-Robust-Summaries.md), [Distributions](02-Probability-Distributions-in-Practice.md), [Sampling](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md), [Tests](04-Choosing-and-Running-Statistical-Tests.md), [Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md), [Nonparametric](06-Nonparametric-Methods-and-Permutation-Tests.md), [Correlation](07-Correlation-Association-and-Contingency-Tables.md), [Regression](08-Regression-Modeling-for-Inference.md), [GLMs](09-Generalized-Linear-Models.md), [Mixed Effects](10-Mixed-Effects-and-Hierarchical-Models.md), [Bayesian](11-Bayesian-Data-Analysis-in-Practice.md), [Survival](12-Survival-Analysis.md).
- Next: [Experimentation Problem Set](../07-Experimentation-and-Causal-Inference/13-Experimentation-Problem-Set.md) and [Statistics and Probability Interview Questions](../18-Interview-Playbook/02-Statistics-and-Probability-Interview-Questions.md).
- In The-Quant-Prep: [Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md) for estimation and testing theory problems, and [Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md).
- Labs: [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) (a case study putting bootstrap, permutation and regression together).

## Further reading

- Wasserman, *All of Statistics* (2004): exercises at the end of every chapter, compact and rigorous.
- Gelman, Hill and Vehtari, *Regression and Other Stories* (2020): applied regression exercises with real data.
- Agresti, *Categorical Data Analysis*, 3rd ed. (2013): exercises on tables, odds ratios and GLMs.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020): the experimentation context of problems 7, 8 and 20.
