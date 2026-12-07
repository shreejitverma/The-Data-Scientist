---
type: problem-set
level: core
track: [analyst, product, ml]
status: solid
prereqs: [choosing-and-running-statistical-tests, ab-testing-fundamentals-and-design, power-sample-size-and-mde]
est_hours: 5
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge 2020, Wasserman - All of Statistics - Springer 2004, Gelman Hill and Vehtari - Regression and Other Stories - Cambridge 2020, Charig et al - Comparison of treatment of renal calculi - BMJ 1986, Huntington-Klein - The Effect - CRC 2021]
---

# Statistics and Probability Interview Questions

Data-science statistics rounds test whether you can turn a business question into the right test, compute it under pressure, and say what the number means and what it does not.
These 22 problems are the applied questions that come up again and again; classic probability puzzles (Monty Hall, boy-girl, coupon collector, gambler's ruin) live in The-Quant-Prep's [Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md), which you should work through as well.

## TL;DR

- Start every answer by naming the quantity, the unit of analysis and the assumption, then compute; interviewers grade the framing as much as the number.
- Know a handful of numbers cold: $z_{0.975} = 1.96$, $z_{0.8} = 0.84$, the rule $n \approx 16\,p(1-p)/\delta^2$ per arm, and $1 - 0.95^{20} \approx 0.64$.
- Low base rates dominate: a fraud model with 90 percent recall and a 2 percent false positive rate is right on only 18 percent of its flags when fraud is 0.5 percent of traffic.
- Peeking at an A/A test 10 times at $p < 0.05$ produced a false positive 18.5 percent of the time instead of 5 percent.
- For heavy-tailed revenue, a rank test had more than twice the power of a t-test (0.345 versus 0.146) for the same shift in the lognormal location; but it tests a different hypothesis, so say which one you need.
- Ratio metrics such as click-through rate need the delta method or a user-level bootstrap: the delta-method standard error was about 1.4 times the naive binomial one here.

## Problems

Each solution states the reasoning, gives the number, and links the note in this vault that teaches the method.
Every number is computed in [code/statistics_and_probability_interview_questions.py](code/statistics_and_probability_interview_questions.py).

### Problem 1: reading a p-value

An analyst reports $z = 2.1$ for a two-sided test of a conversion difference and says "there is a 96 percent chance the new page is better".
What is the p-value, and what is wrong with the statement?

> [!success]- Solution
> The two-sided p-value is $2(1 - \Phi(2.1)) = 0.0357$.
> It is the probability of a result at least this extreme **if the null hypothesis were true**; it is not the probability that the null is false, and $1 - p$ is not the probability that the page is better.
> That posterior probability needs a prior (see Problem 16).
> Say instead: "if there were no difference, a gap this large would appear about 3.6 percent of the time".
> Taught in [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md) and [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).

### Problem 2: a confidence interval for a conversion rate

120 of 1,000 visitors convert.
Give a 95 percent confidence interval and interpret it.

> [!success]- Solution
> $\hat p = 0.12$ and $\text{SE} = \sqrt{0.12 \times 0.88 / 1000} = 0.0103$.
> The Wald interval is $0.12 \pm 1.96 \times 0.0103 = (0.0999, 0.1401)$; the Wilson interval, better near 0 or 1 and for small $n$, is $(0.1013, 0.1416)$.
> Interpretation: the procedure captures the true rate in 95 percent of repeated samples; it is not a 95 percent probability statement about this particular interval.
> Taught in [Sampling and the CLT in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md); theory in The-Quant-Prep's [Confidence Intervals](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md).

### Problem 3: analyzing an A/B test on conversion

Control converts 200 of 2,000 users; treatment converts 250 of 2,000.
Is the difference significant, and how big is it?

> [!success]- Solution
> Pooled rate $= 450/4000 = 0.1125$; $z = (0.125 - 0.100)/\sqrt{0.1125 \times 0.8875 \times (2/2000)} = 2.502$, two-sided $p = 0.0124$.
> The unpooled 95 percent interval for the difference is $(0.0054, 0.0446)$, a relative lift of 25 percent.
> Report the interval, not only the p-value: the lift could be as small as half a point, which may or may not pay for the change.
> Also check the sample ratio (2,000 versus 2,000 here is fine) before trusting any of it.
> Taught in [A/B Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).

### Problem 4: sample size for a conversion test

Baseline conversion is 10 percent.
How many users per arm to detect an absolute lift to 11 percent with $\alpha = 0.05$ two-sided and 80 percent power?

> [!success]- Solution
> $$
> n = \frac{\left(z_{0.975}\sqrt{2\bar p(1-\bar p)} + z_{0.8}\sqrt{p_1(1-p_1) + p_2(1-p_2)}\right)^2}{(p_2 - p_1)^2} = 14{,}751 \text{ per arm.}
> $$
> The interview shortcut $n \approx 16\,\bar p(1-\bar p)/\delta^2 = 16 \times 0.105 \times 0.895 / 0.01^2 = 15{,}036$ is within 2 percent.
> Halving the detectable lift quadruples the sample size, which is the most useful fact to say out loud.
> Taught in [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).

### Problem 5: precision when the base rate is low

Fraud is 0.5 percent of transactions.
A model flags 90 percent of fraud (recall) and 2 percent of legitimate transactions (false positive rate).
What fraction of flags are fraud?

> [!success]- Solution
> Per 10,000 transactions: 50 frauds, of which 45 are flagged; 9,950 legitimate, of which 199 are flagged.
> Precision $= 45/(45 + 199) = 0.1844$.
> Bayes' rule in counts makes the point that this model, 98 percent accurate overall, is still wrong on about four of every five flags; ask about the review capacity and the cost of each error type.
> Taught in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md); the medical-test version is in The-Quant-Prep's [Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md).

### Problem 6: twenty metrics in one experiment

An experiment reports 20 independent metrics, each tested at 0.05.
With no real effects, how likely is at least one "significant" result, and what would you do?

> [!success]- Solution
> $1 - 0.95^{20} = 0.6415$: more likely than not.
> Options: pre-register one primary metric and treat the rest as guardrails or exploration; Bonferroni ($0.05/20 = 0.0025$ per test) controls the family-wise error rate but is conservative; Benjamini-Hochberg controls the false discovery rate and is the usual choice for many exploratory metrics.
> Taught in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md); theory in The-Quant-Prep's [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md).

### Problem 7: peeking

A product manager checks an A/B test every day and will stop as soon as $p < 0.05$.
Why is that a problem?

> [!success]- Solution
> Each look is another chance for noise to cross the line.
> In 4,000 simulated A/A tests with 10,000 users per arm and 10 equally spaced looks, stopping at the first $|z| > 1.96$ gave a false positive rate of 0.185; a single look at the end gave 0.049.
> Fixes: fix the sample size in advance and look once, or use a sequential design (alpha spending, always-valid p-values) that pays for each look.
> Taught in [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) and [Sequential Testing](../07-Experimentation-and-Causal-Inference/06-Sequential-Testing-and-Always-Valid-Inference.md).

### Problem 8: the CLT on a skewed variable

Session length is exponential with mean 5 minutes.
For a sample of 100 sessions, what is the standard error of the mean, and the probability that the sample mean exceeds 6 minutes?

> [!success]- Solution
> For an exponential, $\sigma = \mu = 5$, so $\text{SE} = 5/\sqrt{100} = 0.5$.
> Normal approximation: $P(\bar X > 6) = P(Z > 2) = 0.0228$.
> Exact: the sum of 100 exponentials is Gamma(100, 5), giving 0.0279.
> The CLT is close but understates the right tail because the exponential is skewed; with heavier skew (revenue) you need much larger $n$ or a bootstrap.
> Taught in [Sampling and the CLT in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md); theory in The-Quant-Prep's [Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md).

### Problem 9: Simpson's paradox

Treatment A succeeds in 81 of 87 small kidney stones and 192 of 263 large ones; treatment B in 234 of 270 small and 55 of 80 large (Charig et al., 1986).
Which treatment is better?

> [!success]- Solution
> Within each stratum A wins: 0.931 versus 0.867 for small stones, 0.730 versus 0.688 for large.
> Pooled, B wins: 0.826 versus 0.780.
> The reversal happens because A was used mostly on large stones, which are harder; stone size confounds the comparison.
> A is better: compare within strata (or adjust), because stone size causes both the treatment choice and the outcome.
> The interview point is to ask how treatment was assigned before pooling anything.
> Taught in [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) and [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).

### Problem 10: regression to the mean

The top 10 percent of sales reps last quarter get a coaching program, and their sales fall this quarter.
Quarter-to-quarter performance has correlation 0.5.
What would you expect even if coaching does nothing?

> [!success]- Solution
> For standardized performance, the top decile averages $\phi(z_{0.9})/0.1 = 1.755$ standard deviations above the mean; next quarter's expected value is $\rho \times 1.755 = 0.877$.
> A simulation of 200,000 reps gives 1.751 and 0.879.
> Half the advantage evaporates with no intervention, so the drop says nothing about coaching.
> Fix: randomize coaching among the top decile and compare against the untreated top performers.
> Taught in [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md).

### Problem 11: power of a t-test

You compare a continuous metric between two groups of 200 with a true standardized effect $d = 0.2$.
What is the power at $\alpha = 0.05$, and what $n$ gives 80 percent?

> [!success]- Solution
> The test statistic has noncentrality $d\sqrt{n/2} = 2.0$; with 398 degrees of freedom the power is 0.514, a coin flip.
> For 80 percent: $n = 2(z_{0.975} + z_{0.8})^2/d^2 = 393$ per group.
> An underpowered test that "finds nothing" is not evidence of no effect; quote the minimum detectable effect instead.
> Taught in [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).

### Problem 12: which test for revenue per user?

Revenue per user is heavily right-skewed.
Would you use a t-test or a Mann-Whitney test to compare two arms of 500 users?

> [!success]- Solution
> They test different things.
> Welch's t-test compares **means**, which is what revenue decisions usually need, and is valid for large $n$ by the CLT, but outliers inflate its variance.
> Mann-Whitney tests whether one arm tends to have larger values (stochastic dominance), not the mean.
> In 1,000 simulations with lognormal revenue ($\sigma = 1.5$) and a 0.15 shift in log-location, Welch had power 0.146 and Mann-Whitney 0.345.
> A good answer: if the decision is about total revenue, test the mean but reduce variance (winsorize or cap, CUPED, or a log transform with care about what it estimates), or bootstrap the mean difference; use a rank test when "typical user" is the question.
> Taught in [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md) and [Variance Reduction and CUPED](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md).

### Problem 13: the standard error of click-through rate

An experiment randomizes users but measures click-through rate as total clicks over total views.
Why is $\sqrt{\hat p(1-\hat p)/\text{views}}$ the wrong standard error, and what is the right one?

> [!success]- Solution
> Views from the same user are correlated, so they are not independent Bernoulli trials; the unit of randomization is the user.
> Treat CTR as a ratio of user-level means $\bar Y / \bar X$ and use the delta method:
> $$
> \operatorname{Var}\left(\frac{\bar Y}{\bar X}\right) \approx \frac{1}{n}\left(\frac{\sigma_Y^2}{\mu_X^2} - \frac{2\mu_Y \sigma_{XY}}{\mu_X^3} + \frac{\mu_Y^2 \sigma_X^2}{\mu_X^4}\right).
> $$
> On 5,000 simulated users (CTR 0.0624), the naive SE is 0.00074, the delta-method SE 0.00102 and a user-level bootstrap 0.00104: the naive SE is about 1.4 times too small, so its tests are overconfident.
> Taught in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Problem 14: waiting for a conversion

Each visit converts independently with probability 0.02.
What is the expected number of visits until the first conversion, and the chance of none in 100 visits?

> [!success]- Solution
> The count is geometric with mean $1/p = 50$.
> $P(\text{none in } 100) = 0.98^{100} = 0.1326$.
> In practice, conversion probability varies across users, so pooled geometric reasoning overstates how predictable an individual is.
> Taught in [Probability Distributions in Practice](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md).

### Problem 15: alerting on support tickets

Support tickets arrive at 3 per hour on average.
An alert fires at 6 or more in an hour.
How often does it fire by chance?

> [!success]- Solution
> With a Poisson(3) count, $P(N \ge 6) = 0.0839$, about two false alerts a day over 24 hourly checks.
> Raise the threshold, alert on several consecutive hours, or model time-of-day and overdispersion (a negative binomial fits real ticket counts better).
> Taught in [Probability Distributions in Practice](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md) and [Time-Series Anomaly Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).

### Problem 16: a Bayesian read of an A/B test

A converts 40 of 500, B converts 55 of 500.
With uniform priors, what is the probability B has the higher rate?

> [!success]- Solution
> Posteriors are Beta(41, 461) and Beta(56, 446).
> By Monte Carlo with 400,000 draws, $P(p_B > p_A) = 0.947$; the median relative lift is 0.369 with a 95 percent credible interval of $(-0.064, 1.022)$.
> This answers the question the analyst in Problem 1 was really asking, but it is not a free pass: the interval is wide, the prior matters at small $n$, and a decision rule (expected loss) is still needed.
> Taught in [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md).

### Problem 17: is the coin fair?

60 heads in 100 flips.
Is the coin biased?

> [!success]- Solution
> The exact two-sided binomial test gives $p = 0.0569$: not significant at 0.05, but not evidence of fairness either.
> The exact (Clopper-Pearson) 95 percent interval for the heads rate is $(0.497, 0.697)$; with $n = 100$ you cannot distinguish a fair coin from a 55 percent coin.
> Taught in [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).

### Problem 18: independence in a contingency table

Plan choice (basic, plus, pro) by acquisition channel: paid search 120, 90, 40; organic 80, 110, 60.
Is plan choice independent of channel?

> [!success]- Solution
> Pearson's chi-square test gives $\chi^2 = 14.00$ on 2 degrees of freedom, $p = 0.0009$.
> Report the strength too: Cramer's $V = \sqrt{\chi^2/(n(k-1))} = 0.167$, a weak association.
> Then look at the residuals: paid search over-indexes on basic, organic on plus and pro.
> Taught in [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md).

### Problem 19: a confidence interval for a median difference

How would you put an interval on the difference in median order value between two cohorts of 400?

> [!success]- Solution
> There is no simple closed-form standard error for a median difference, so bootstrap: resample each cohort with replacement, recompute the difference, repeat 5,000 times, and take the 2.5th and 97.5th percentiles.
> On the simulated cohorts the observed difference is 7.78 with interval $(5.04, 11.01)$.
> Use BCa intervals when the bootstrap distribution is skewed, and resample at the unit of randomization.
> Taught in [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md); theory in The-Quant-Prep's [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md).

### Problem 20: variance of a sum

Two metrics have standard deviations 3 and 4 and correlation 0.5.
What is the standard deviation of their sum and of their difference?

> [!success]- Solution
> $\operatorname{Var}(X \pm Y) = \sigma_X^2 + \sigma_Y^2 \pm 2\rho\sigma_X\sigma_Y = 9 + 16 \pm 12$.
> So $\text{sd}(X+Y) = \sqrt{37} = 6.083$ and $\text{sd}(X-Y) = \sqrt{13} = 3.606$.
> Positive correlation makes differences less noisy, which is why paired designs and CUPED work.
> Taught in [Variance Reduction and CUPED](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md); theory in The-Quant-Prep's [Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md).

### Problem 21: is a coupon worth it?

10,000 users, 5 percent buy at a margin of 40 dollars.
A 10-dollar coupon is expected to raise the buying rate by 3 points.
Should you send it, and what lift breaks even?

> [!success]- Solution
> Without: $10{,}000 \times 0.05 \times 40 = 20{,}000$.
> With: $10{,}000 \times 0.08 \times 30 = 24{,}000$, so yes, if the 3-point lift is real.
> Break-even: $0.05 \times 40 / 30 - 0.05 = 0.0167$, a lift of 1.67 points, because the coupon also goes to people who would have bought anyway.
> The follow-up: run a holdout test to measure the lift, and consider targeting users whose purchase the coupon actually changes (uplift modeling).
> Taught in [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) and [Heterogeneous Treatment Effects and Uplift Modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md).

### Problem 22: mean or median for income?

Household income is roughly lognormal with $\sigma = 1$ on the log scale.
Which summary should a dashboard show?

> [!success]- Solution
> For a lognormal, mean $= e^{\mu + \sigma^2/2}$ and median $= e^\mu$, so the mean is $e^{0.5} = 1.649$ times the median.
> In 100,000 simulated households the mean is 59,870 and the median 36,181, a ratio of 1.655.
> Show the median for "a typical household" and the mean when totals matter (tax revenue, market size); show both, plus percentiles, when the audience is mixed.
> Taught in [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md).

## Flashcards

#flashcards/ds/int

What does a p-value of 0.036 mean?
?
If the null hypothesis were true, a result at least this extreme would occur 3.6 percent of the time; it is not the probability that the null is true.

Give the per-arm sample size rule of thumb for 80 percent power at alpha 0.05.
?
$n \approx 16\,\bar p(1-\bar p)/\delta^2$ for proportions, or $16\sigma^2/\delta^2$ for means.

How does sample size scale with the minimum detectable effect?
?
As $1/\delta^2$: halving the detectable effect needs four times the users.

Probability of at least one false positive among 20 independent tests at 0.05?
?
$1 - 0.95^{20} \approx 0.64$.

Why is peeking at an A/B test a problem?
?
Every look is another chance to cross the threshold by noise; 10 looks at 0.05 gave an 18.5 percent false positive rate.

Why is the binomial standard error wrong for click-through rate in a user-randomized test?
?
Views within a user are correlated, so the effective sample size is smaller; use the delta method on user-level ratios or a user-level bootstrap.

What causes Simpson's paradox?
?
A confounder that affects both group membership and the outcome, so the pooled comparison mixes different case mixes.

Why do top performers usually decline next period?
?
Regression to the mean: with imperfect correlation $\rho$, the expected next-period standardized score is only $\rho$ times this period's.

When does a rank test beat a t-test, and what is the catch?
?
On heavy-tailed data a rank test often has more power, but it tests stochastic dominance, not a difference in means.

## Connections

- Before this: [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) and [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).
- More practice in this vault: [Statistics Problem Set](../06-Statistics-for-Data-Science/13-Statistics-Problem-Set.md) and [Experimentation Problem Set](../07-Experimentation-and-Causal-Inference/13-Experimentation-Problem-Set.md).
- Next: [Machine Learning Interview Questions](03-Machine-Learning-Interview-Questions.md) and [Product and Case Interview Questions](04-Product-and-Case-Interview-Questions.md).
- In The-Quant-Prep: the [Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md) for puzzle-style probability, the [Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md) for estimation and inference theory, and [Brainteasers and Puzzles](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/03-Brainteasers-and-Puzzles.md).
- Labs: [Hypothesis Testing in the Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing) and [Statistical Thinking in Python](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020): the reference for experiment questions.
- Wasserman, *All of Statistics* (Springer, 2004): compact coverage of tests, intervals and the bootstrap.
- Gelman, Hill and Vehtari, *Regression and Other Stories* (Cambridge, 2020): applied inference with honest interpretation.
- Charig, Webb, Payne and Wickham, "Comparison of treatment of renal calculi by open surgery, percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy", *BMJ* 292 (1986): the source of the kidney-stone numbers.
- Huntington-Klein, *The Effect* (CRC, 2021): causal reasoning for the "why did it change" follow-ups.
