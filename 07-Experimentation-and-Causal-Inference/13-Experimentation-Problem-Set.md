---
type: problem-set
level: core
track: [product, analyst]
status: solid
prereqs: [ab-testing-fundamentals-and-design, power-sample-size-and-mde, variance-reduction-cuped-and-stratification, experiment-pitfalls-srm-peeking-novelty-and-interference, difference-in-differences-and-synthetic-control]
est_hours: 5
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020, Angrist and Pischke - Mostly Harmless Econometrics 2009, Deng Xu Kohavi and Walker - Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data - WSDM 2013]
---

# Experimentation Problem Set

Nineteen problems in the style of product data science interviews and real experiment reviews, from planning a test to interpreting a messy result.
Try each one on paper before opening the solution; every number is computed in [code/experimentation_problem_set.py](code/experimentation_problem_set.py).

## TL;DR

- Planning: per-arm $n \approx 16\sigma^2/\delta^2$; for proportions use $\sigma^2 = p(1-p)$; turn $n$ into whole weeks of eligible traffic.
- Health checks first: a sample ratio mismatch or a pipeline bug invalidates everything downstream, however small the imbalance looks in percent.
- Interpretation: report the interval, not just the p-value; "not significant" with a wide interval means "inconclusive", not "no effect".
- Variance reduction and design: CUPED cuts variance by $\rho^2$; clustering inflates it by the design effect $1 + (m-1)\rho_{ICC}$.
- Observational designs: DiD removes level differences but not differential trends, and pooling across days with a changing split can reverse the sign of an effect.

## Problems

### Problem 1: read a conversion test

Control converts 4,800 of 60,000 users; treatment converts 5,040 of 60,000.
Is the difference significant at 5 percent, and what is the 95 percent interval for the difference and the relative lift?

> [!success]- Solution
> Rates are 8.00 and 8.40 percent, a difference of 0.40 points and a relative lift of 5.0 percent.
> The pooled rate is 8.2 percent, so $z = 0.004/\sqrt{0.082 \cdot 0.918 \cdot 2/60{,}000} = 2.53$ and the two-sided $p = 0.0116$.
> The unpooled 95 percent interval for the difference is $[0.0009, 0.0071]$, from 0.09 to 0.71 points.
> Significant, but the lower end is a tenth of a point; whether to ship depends on the cost and the smallest lift worth having.

### Problem 2: sample size for a low baseline

Baseline conversion is 3 percent and the team wants to detect a 10 percent relative lift (to 3.3 percent) with a two-sided 5 percent test.
How many users per arm for 80 percent power, and for 90 percent?

> [!success]- Solution
> The proportions formula gives 53,211 per arm at 80 percent power and 71,233 at 90 percent, 1.34 times as many.
> The rule of 16, $16 \times 0.03 \times 0.97/0.003^2$, gives 51,733, close to the exact answer.
> Low baselines are expensive: the variance $p(1-p)$ shrinks with $p$, but the absolute effect shrinks faster.

### Problem 3: the MDE for revenue

Revenue per user has mean 2 dollars and standard deviation 15 dollars.
You have 200,000 users per week and can run for 2 weeks, split 50/50.
What is the minimum detectable effect at 5 percent significance and 80 percent power?

> [!success]- Solution
> 200,000 users per arm, so $\text{MDE} = 2.80 \times 15 \times \sqrt{2/200{,}000} = 0.133$ dollars, or 6.64 percent of the mean.
> If plausible effects are 1 to 2 percent, the test cannot detect them; cap revenue, use CUPED, or test conversion instead.

### Problem 4: duration with partial eligibility

A checkout change affects only users who reach checkout: 30 percent of 40,000 daily visitors.
Baseline checkout conversion is 10 percent and the target is a 4 percent relative lift.
How long should the test run?

> [!success]- Solution
> The formula gives 89,865 users per arm, 179,730 in total.
> At 12,000 eligible users per day that is 15.0 days, which rounds up to 3 weeks.
> Triggering on checkout visitors matters: diluting with the 70 percent who never reach checkout would leave the absolute effect unchanged for the affected users but add noise from everyone else.

### Problem 5: a small but certain SRM

A 50/50 test logs 505,000 control and 495,000 treatment users.
The split is 50.5 to 49.5.
Is that a problem?

> [!success]- Solution
> Yes.
> The chi-square statistic is $2 \times 5{,}000^2/500{,}000 = 100.0$, $p \approx 1.5 \times 10^{-23}$.
> With a million users, chance imbalance is about $\sqrt{10^6}/2 = 500$ users per arm, so a 5,000-user gap is ten standard deviations.
> Find the cause (logging, redirects, bot filtering) before reading any metric.

### Problem 6: SRM with three arms

A three-arm test with equal planned splits logs 33,600, 33,200 and 32,400 users.
Test for SRM.

> [!success]- Solution
> Expected 33,066.7 per arm; $\chi^2 = 22.58$ on 2 degrees of freedom, $p \approx 0.00001$.
> Below the 0.001 alarm threshold: the third arm is losing users, so investigate it before comparing arms.

### Problem 7: daily peeking

An analyst checks a 14-day A/A test every day and stops at the first $p < 0.05$.
What false positive rate does this procedure have?

> [!success]- Solution
> Simulating 50,000 such tests gives 22 percent, more than four times the nominal 5 percent.
> Use a fixed horizon, an O'Brien-Fleming design with a few planned looks, or an always-valid method; see [Sequential Testing](06-Sequential-Testing-and-Always-Valid-Inference.md).

### Problem 8: many metrics

A readout tracks 20 independent metrics, none of which the treatment affects.
How many significant results do you expect at 5 percent, and how likely is at least one?
Then, for seven metrics with p-values 0.001, 0.004, 0.012, 0.03, 0.04, 0.2 and 0.5, how many survive Bonferroni, Holm and Benjamini-Hochberg at 0.05?

> [!success]- Solution
> Expected false positives: $20 \times 0.05 = 1.0$; at least one with probability $1 - 0.95^{20} = 0.642$.
> Bonferroni ($0.05/7 = 0.0071$) keeps 2, Holm keeps 2 (0.012 fails its threshold of 0.01), and Benjamini-Hochberg keeps 3 (0.012 is below $3 \times 0.05/7 = 0.021$).
> Use FWER control for launch-blocking guardrails and FDR control for exploratory metric sweeps; the theory is in [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md).

### Problem 9: how much time does CUPED save?

A test needs 4 weeks without variance reduction.
The pre-period metric correlates 0.6 with the experiment metric.
How long does it need with CUPED?

> [!success]- Solution
> Variance falls to $1 - 0.6^2 = 0.64$ of the original, so the same power needs $4 \times 0.64 = 2.56$ weeks, which rounds up to 3 whole weeks.

### Problem 10: compute a CUPED estimate

The covariance of the experiment metric with its pre-period value is 30 and the pre-period variance is 25.
Treatment minus control is 0.80 on the experiment metric and 0.30 on the pre-period metric.
What is the CUPED estimate, and why did it move?

> [!success]- Solution
> $\theta = 30/25 = 1.2$, so the adjusted effect is $0.80 - 1.2 \times 0.30 = 0.44$.
> Treatment happened to receive heavier users (higher pre-period values); CUPED removes the part of the raw difference that this chance imbalance predicts.

### Problem 11: standard error of a ratio metric

10,000 users are randomized; the metric is clicks per pageview.
Per user, clicks have mean 1.2 and variance 4, pageviews have mean 10 and variance 64, and their covariance is 12.
What is the delta-method standard error of the click-through rate, and how does it compare with the binomial formula over pageviews?

> [!success]- Solution
> $R = 1.2/10 = 0.12$.
> $\operatorname{Var}(R) \approx (4 - 2 \times 0.12 \times 12 + 0.12^2 \times 64)/(10{,}000 \times 10^2)$, so the standard error is 0.00143.
> The binomial formula over 100,000 pageviews gives 0.00103, 1.39 times too small, because one user's pageviews are not independent.
> See [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Problem 12: a 2x2 difference-in-differences

A loyalty program launches in one region.
Average weekly orders per store: treated region 50 before and 58 after; control region 40 before and 45 after.
Estimate the effect.

> [!success]- Solution
> $(58 - 50) - (45 - 40) = 3.0$ orders per store per week.
> The 10-order level gap between regions is irrelevant; what matters is whether the regions would have grown in parallel.

### Problem 13: a pre-trend

In Problem 12, the pre-period is weeks 1 to 4 and the post-period weeks 7 to 10.
An event study shows the treated region was already growing 0.5 orders per week faster than control before launch.
If that trend continued, what is the bias, and what is the corrected estimate?

> [!success]- Solution
> The period midpoints are 2.5 and 8.5, six weeks apart, so the differential trend alone adds $0.5 \times 6 = 3.0$ to the DiD.
> The corrected estimate is $3.0 - 3.0 = 0.0$: the "effect" is entirely the pre-existing trend.
> Find a control region with parallel pre-trends, use a synthetic control, or report the result as uninformative.

### Problem 14: a decaying effect

Daily lifts (percent) over a 14-day test were 3.0, 2.6, 2.2, 1.9, 1.6, 1.4, 1.2, 1.1, 1.0, 0.9, 0.9, 0.8, 0.8 and 0.8.
What should you report?

> [!success]- Solution
> The week-1 average is 1.99 percent, week 2 is 0.90 percent, and the 14-day average is 1.44 percent.
> The trend is a novelty effect: the long-run lift is probably near 0.8 percent, not 1.44.
> Report the week-2 estimate as the best guide, check new-user cohorts, and consider a longer test or a holdout before projecting annual impact.

### Problem 15: "not significant"

A test planned to detect a 1.5-point lift reports a difference of 1.0 point with standard error 0.55 points.
The product manager says "no significant effect, so the feature does nothing".
How do you respond?

> [!success]- Solution
> $p = 0.069$ and the 95 percent interval is $[-0.08, 2.08]$ points.
> The data are consistent with no effect and with an effect larger than the planned MDE, so the result is inconclusive, not negative.
> Options: extend the test (the interval shrinks with $\sqrt n$), apply CUPED, or decide on cost and strategy while saying clearly that the effect is uncertain.

### Problem 16: a ramp that reverses the sign

On day 1 (a weekend, baseline conversion 20 percent) 10 percent of 100,000 users are in treatment.
On day 2 (a weekday, baseline 10 percent) the ramp is at 50 percent of 100,000 users.
The treatment adds exactly 1 point on both days.
What does pooling both days give, and what is the right analysis?

> [!success]- Solution
> Pooled, treatment converts at 12.67 percent and control at 16.43 percent: a difference of $-3.76$ points.
> Treatment users are concentrated on the low-converting weekday, so the pooled comparison mixes day with treatment (Simpson's paradox).
> Comparing within each day and averaging gives $+1.00$ point, the true effect.
> Analyze ramps by period (or only after the final split is reached), never by pooling across different splits.

### Problem 17: an offer most users ignore

A test offers a premium trial to treatment users; 30 percent accept and nobody in control can get it.
Retention is 0.6 points higher in treatment overall.
What is the effect of taking the trial?

> [!success]- Solution
> The intention-to-treat effect is 0.6 points; dividing by the 30-point difference in take-up gives a complier average causal effect of 2.0 points.
> It assumes the offer does nothing for those who decline (exclusion); see [Regression Discontinuity and IV](11-Regression-Discontinuity-and-Instrumental-Variables.md).
> Comparing acceptors with control directly would be biased, because those who accept are more engaged.

### Problem 18: clustered randomization

To avoid interference, 400 stores are randomized instead of users; each store has 50 users and the intra-cluster correlation of the outcome is 0.02.
What is the effective sample size?

> [!success]- Solution
> The design effect is $1 + (50 - 1) \times 0.02 = 1.98$, so 20,000 users carry the information of $20{,}000/1.98 = 10{,}101$ independent users.
> Plan power on the effective sample size and analyze with cluster-robust standard errors.

### Problem 19: the cost of learning

Two checkout flows convert at 5.0 and 5.5 percent.
A 50/50 test runs on 200,000 users.
How many conversions does the test cost compared with always using the better flow, and when would a bandit be worth it?

> [!success]- Solution
> Half the users see the worse flow, losing $100{,}000 \times 0.005 = 500$ conversions.
> If the decision is permanent, 500 conversions is a cheap price for an unbiased estimate; a bandit pays off when the decision is short-lived or there are many arms; see [Multi-Armed Bandits](07-Multi-Armed-Bandits.md).

## Flashcards

#flashcards/ds/exp

What is the first thing to check in any experiment readout?
?
Sample ratio mismatch and data health; if the split is off, no metric result can be trusted.

Why can a 50.5/49.5 split be alarming?
?
With large samples, chance imbalance is about $\sqrt N/2$ per arm, so a 1-point gap among a million users is about ten standard deviations.

How do you respond to "not significant, so no effect"?
?
Show the confidence interval: if it includes both zero and effects that matter, the test is inconclusive and needs more data or less variance.

What does a ramp from 10 to 50 percent do to a pooled analysis?
?
It confounds treatment with time, which can reverse the sign of the effect (Simpson's paradox); analyze within periods or after the ramp completes.

How do you get the effect of taking an offer that only some treated users accept?
?
Divide the intention-to-treat effect by the difference in take-up between arms; this is the complier average causal effect.

What is the design effect for cluster randomization?
?
$1 + (m - 1)\rho$, where $m$ is the cluster size and $\rho$ the intra-cluster correlation; divide the sample size by it to get the effective sample size.

How much does a CUPED covariate with correlation 0.6 shorten a 4-week test?
?
Variance factor $1 - 0.36 = 0.64$, so 2.56 weeks, rounded up to 3.

How does a pre-existing trend bias a DiD estimate?
?
It adds the differential trend times the distance between the pre- and post-period midpoints.

## Connections

- Notes behind these problems: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md), [Power and MDE](02-Power-Sample-Size-and-MDE.md), [Metrics](03-Metrics-for-Experiments-Guardrails-and-OEC.md), [CUPED](04-Variance-Reduction-CUPED-and-Stratification.md), [Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md), [Sequential Testing](06-Sequential-Testing-and-Always-Valid-Inference.md), [Bandits](07-Multi-Armed-Bandits.md), [DiD](10-Difference-in-Differences-and-Synthetic-Control.md) and [RD and IV](11-Regression-Discontinuity-and-Instrumental-Variables.md).
- Next: [Case Study: A/B Test Analysis](../19-Projects-and-Case-Studies/03-Case-Study-AB-Test-Analysis.md) for an end-to-end analysis, and [Product and Case Interview Questions](../18-Interview-Playbook/04-Product-and-Case-Interview-Questions.md).
- Related: [Statistics Problem Set](../06-Statistics-for-Data-Science/13-Statistics-Problem-Set.md).
- In The-Quant-Prep: [Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md) for more testing and estimation drills.
- Labs: [Experimental Design exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020): most problems here mirror examples in chapters 2, 3, 17, 18 and 21.
- Deng, Xu, Kohavi and Walker, "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data", WSDM (2013).
- Angrist and Pischke, *Mostly Harmless Econometrics* (2009), chapters 4 and 5, for the IV and DiD problems.
- Huntington-Klein, *The Effect* (CRC Press, 2021): many more worked causal design questions.
