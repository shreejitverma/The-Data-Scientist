---
type: concept
level: core
track: [product, analyst]
status: solid
prereqs: [ab-testing-fundamentals-and-design, power-sample-size-and-mde]
est_hours: 3
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 6 7 and 21, Deng Knoblich and Lu - Applying the Delta Method in Metric Analytics - KDD 2018, Deng and Shi - Data-Driven Metric Development for Online Controlled Experiments - KDD 2016, Dmitriev Gupta Kim and Vaz - A Dirty Dozen - Twelve Common Metric Interpretation Pitfalls in Online Controlled Experiments - KDD 2017]
---

# Metrics for Experiments: Guardrails and the OEC

An experiment is only as good as what it measures.
This note covers how to choose the metrics an experiment is judged on, how to protect what must not break, and how to compute correct standard errors for the ratio metrics that dominate product analytics.

## TL;DR

- The overall evaluation criterion (OEC) is the one metric, or fixed combination, that decides launches; it must be measurable in the test window and predictive of long-term value.
- Separate metrics into primary (the decision), secondary (explain the mechanism) and guardrails (must not get worse), and fix the roles before launch.
- A good experiment metric is both sensitive (moves detectably when something real changes) and directional (moves the way long-term value moves).
- A ratio metric such as clicks per pageview with user randomization needs the delta method: the naive binomial standard error was 1.61 times too small in our simulation and its 95 percent intervals covered only 77.6 percent of the time.
- Heavy-tailed metrics such as revenue need about 4 times the sample of conversion for the same relative change; capping at the purchaser 99th percentile saved 31 percent of the sample.
- Ten guardrails at 5 percent each raise at least one false alarm 40 percent of the time on a harmless change; plan for it.

## Learning objectives

- Define an OEC and explain the trade-offs between short-term measurability and long-term value.
- Classify metrics as primary, secondary, guardrail or diagnostic, and write a decision rule over them.
- Derive and apply the delta-method variance of a ratio metric.
- Compare metric sensitivity through the coefficient of variation and improve it by capping or transformation.
- Validate a new metric with A/A tests, known-outcome experiments and historical corpora.

## Core concepts

### The overall evaluation criterion

The OEC is the quantitative statement of what the organization is trying to improve, in a form an experiment of a few weeks can measure.
Revenue today is a poor OEC: raising prices or showing more ads raises it in the test window while eroding the user base.
Good OECs are proxies for long-term value that users control: sessions per user, days active, tasks completed, successful searches.

Kohavi and colleagues (2012) describe a Bing ranking bug that showed users worse results: queries per user and revenue per user both went up, because users had to search more to find what they wanted.
A metric that rewards that change is not directional.
Bing's OEC uses sessions per user instead, which falls when users give up and rises when they come back.

> [!tip] Intuition
> The OEC answers "if this number goes up, is the product better?" without any extra story.
> If you need a story to explain why up is good, it is not an OEC.

The upstream design of north-star metrics and metric trees is in [Metrics Design](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md); this note is about using metrics inside experiments.

### Metric roles

| Role | Purpose | Example for a checkout redesign | Decision use |
| :--- | :--- | :--- | :--- |
| Primary (OEC) | Decides the launch | Orders per user | Must improve, or be flat at low cost |
| Secondary | Explains the mechanism | Checkout start rate, payment error rate | Interpret; do not decide on them |
| Guardrail (business) | Must not get worse | Revenue per user, refunds, support contacts | Block launch if significantly worse |
| Guardrail (trust) | Validate the experiment | Sample ratio, logging volume, latency | Invalidate the result if broken |
| Diagnostic | Debugging only | Clicks on each button | Never decide on them |

Write the decision rule over these roles before launch.
Afterwards, every metric that moved is tempting; pre-registration is what keeps the analysis honest.

### Sensitivity and directionality

- **Sensitivity** is the probability that the metric detects a real change.
  It depends on how much the change moves the metric (movement) and how noisy the metric is (the coefficient of variation $\sigma/\mu$), since the sample size for a relative lift $\ell$ is $n \approx 16\,(\sigma/\mu)^2/\ell^2$ per arm.
- **Directionality** is agreement in sign with long-term value.
  A metric can be very sensitive and wrong in direction (queries per user above), or perfectly directional and so insensitive that it never moves (yearly retention in a two-week test).

Ways to increase sensitivity without breaking directionality:

1. **Trigger** the analysis on users who could be affected.
2. **Cap** or winsorize heavy-tailed metrics at a fixed percentile computed before the test.
3. **Binarize**: "did the user purchase" is far less noisy than "how much did they spend".
4. **Reduce variance** with pre-period covariates; see [CUPED](04-Variance-Reduction-CUPED-and-Stratification.md).
5. **Use leading indicators** validated against long-term outcomes on past experiments.

### Ratio metrics and the delta method

Many product metrics are ratios of sums whose denominator is random: click-through rate (clicks over pageviews), revenue per session, latency per request.
When the randomization unit is the user, the observations that are independent are the users, and each user contributes a pair $(X_i, Y_i)$, for example clicks and pageviews.
The metric is

$$
R = \frac{\sum_i X_i}{\sum_i Y_i} = \frac{\bar X}{\bar Y} .
$$

Linearize around $(\mu_X, \mu_Y)$:
$R \approx \frac{\mu_X}{\mu_Y} + \frac{1}{\mu_Y}(\bar X - \mu_X) - \frac{\mu_X}{\mu_Y^2}(\bar Y - \mu_Y)$, so

$$
\operatorname{Var}(R) \approx \frac{1}{n\,\mu_Y^2}\left(\sigma_X^2 - 2R\,\sigma_{XY} + R^2 \sigma_Y^2\right),
$$

with the moments estimated by their sample versions over users.
For the difference between arms, add the two independent variances.
The general delta method and its asymptotics are derived in [The-Quant-Prep: Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md); Deng, Knoblich and Lu (2018) is the practical guide for experiments.

> [!warning] The binomial formula is wrong here
> Treating each pageview as a Bernoulli trial gives $\sqrt{R(1-R)/\sum Y_i}$.
> It assumes pageviews are independent, but one user's pageviews share that user's propensity to click.
> The error is not small: see Example 2.

Two equivalent alternatives: bootstrap by resampling users (never pageviews), or regress the per-user ratio components with cluster-robust standard errors at the user level.
All three agree when the number of users is large.

```mermaid
flowchart TD
    A[New metric] --> B{Is it a mean over randomization units?}
    B -- yes --> C[Welch t or z test on unit-level values]
    B -- no --> D{Ratio of two unit-level sums?}
    D -- yes --> E[Delta method or unit-level bootstrap]
    D -- no --> F[Quantile or other functional: bootstrap over units]
    C --> G[Validate with A/A tests]
    E --> G
    F --> G
```

### Guardrails and multiple metrics

Every extra metric is another chance for a false alarm.
With $k$ independent guardrails each at level $\alpha$, the chance at least one fires on a harmless change is $1 - (1-\alpha)^k$.
Options, in order of preference:

- **Few, meaningful guardrails**, each with a pre-stated tolerance ("revenue per user must not drop by more than 0.5 percent").
- **Non-inferiority tests** for guardrails: test $H_0\colon \Delta \le -m$ against $H_1\colon \Delta > -m$ for a margin $m$, so "no evidence of harm" becomes a positive claim with its own power.
- **Correct for multiplicity** with Bonferroni or Holm when guardrails are many; the theory is in [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md).

### Validating a metric

Before a metric decides launches:

1. **A/A tests**: its false positive rate is close to $\alpha$ and its intervals cover at the nominal rate.
2. **Known-outcome experiments**: deliberate degradations (added latency, worse ranking) move it in the expected direction.
3. **Historical corpus**: across past experiments, it moves when long-term outcomes moved, and it is sensitive enough to detect typical effects.
4. **Goodhart check**: ask how a team could move the metric without helping users, and add a guardrail against exactly that.

## Worked examples

All numbers below are computed in [code/metrics_for_experiments_guardrails_and_oec.py](code/metrics_for_experiments_guardrails_and_oec.py).
The simulated users see $1 + \text{Poisson}(9)$ pageviews and click each with their own probability from $\text{Beta}(0.5, 4.5)$ (mean 0.10), the same generator as the A/A tests in [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md).

### Example 1: the standard error of click-through rate

One arm has 5,000 users and 49,668 pageviews; the click-through rate is 0.1002.

| Method | Standard error |
| :--- | :--- |
| Naive binomial over pageviews | 0.00135 |
| Delta method over users | 0.00217 |
| Bootstrap over users (2,000 resamples) | 0.00216 |
| Truth: spread across 2,000 fresh experiments | 0.00221 |

The delta method and the user bootstrap agree with the truth to within 3 percent.
The naive standard error is too small by a factor of 1.61, so every interval built on it is 38 percent too narrow.

### Example 2: does the interval cover?

Over 2,000 A/A tests with 2,000 users per arm, 95 percent intervals for the CTR difference contain the true difference of zero:

- 95.45 percent of the time with the delta method;
- 77.55 percent of the time with the naive binomial formula.

A 77.6 percent "95 percent interval" means about 22 percent of harmless changes would look significant.

### Example 3: sensitivity of conversion versus revenue

One million simulated users: 3 percent buy, and purchase amounts are lognormal ($\mu = 3.5$, $\sigma = 1.2$ on the log scale).

- Coefficient of variation of conversion per user: 5.69.
- Coefficient of variation of revenue per user: 11.74.
- Detecting the same relative lift in revenue therefore needs $(11.74/5.69)^2 = 4.3$ times as many users.
- Capping revenue at the 99th percentile of purchase amounts (523) lowers the coefficient of variation to 9.74 and cuts the required sample by 31 percent.

The cap is set from pre-experiment data and applied identically to both arms, so the comparison stays fair; it changes the estimand to "capped revenue", which you should say in the readout.

### Example 4: false alarms from guardrails

A harmless change is checked against 10 independent guardrails, each tested at 5 percent.

- At least one fires with probability $1 - 0.95^{10} = 0.401$; a simulation of 100,000 such experiments agrees.
- At the Bonferroni level $0.05/10$ the probability falls to 0.049.

Without a plan, four in ten harmless launches would be blocked or argued about.

## Pitfalls

- **Revenue or engagement as the OEC without a long-term check.**
  Short-term revenue rewards annoying users; use a metric users control and guard revenue separately.
- **Binomial standard errors for per-event ratios.**
  Use the delta method or bootstrap over randomization units, and confirm coverage with A/A tests.
- **Averaging per-user ratios when the business cares about the global ratio.**
  The mean of per-user CTRs weights a one-view user like a 100-view user; decide which estimand you mean and be consistent.
- **Choosing the cap or transformation after seeing results.**
  Fix capping thresholds from pre-period data before launch.
- **Promoting a secondary metric to primary because it moved.**
  That is a garden of forking paths; report it as exploratory and confirm in a follow-up test.
- **Treating "guardrail not significant" as "no harm".**
  Absence of evidence is not evidence of absence; use a non-inferiority margin with enough power.
- **Metrics that can be gamed.**
  Any target becomes a goal (Goodhart's law); pair each primary metric with a counter-metric.

## Flashcards

#flashcards/ds/exp

What is an overall evaluation criterion (OEC)?
?
The single metric, or fixed combination, that decides launches.
It must be measurable within the test and predictive of long-term value.

Why is short-term revenue a poor OEC?
?
Changes that annoy users, such as more ads or higher prices, raise it in the test window while eroding long-term usage.

Distinguish metric sensitivity from directionality.
?
Sensitivity: the metric detectably moves when something real changes.
Directionality: it moves in the same direction as long-term value.

Give the delta-method variance of a ratio metric $\bar X/\bar Y$ over $n$ iid units.
?
$\frac{1}{n\mu_Y^2}(\sigma_X^2 - 2R\sigma_{XY} + R^2\sigma_Y^2)$ with $R = \mu_X/\mu_Y$.

Why is the binomial standard error wrong for CTR with user randomization?
?
Pageviews of one user are correlated through the user's click propensity, so they are not independent trials.
In the simulation the naive standard error was 1.61 times too small and its 95 percent intervals covered 77.6 percent of the time.

Name two alternatives to the delta method for ratio metrics.
?
Bootstrap resampling of randomization units, and regression with cluster-robust standard errors at the unit level.

How does the coefficient of variation determine metric sensitivity?
?
Per-arm sample size for a relative lift $\ell$ is about $16(\sigma/\mu)^2/\ell^2$, so a metric with twice the CV needs four times the users.

With 10 independent guardrails at 5 percent, how often does a harmless change trip at least one?
?
$1 - 0.95^{10} \approx 40$ percent.

What does a non-inferiority test add to a guardrail?
?
It tests whether the metric is no worse than a stated margin, turning "no significant harm" into a positive claim with its own power.

Name three ways to validate a new experiment metric.
?
A/A tests for false positive rate and coverage, known-outcome degradation experiments, and a historical corpus of past experiments to check sensitivity and agreement with long-term outcomes.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md).
- Next: [Variance Reduction with CUPED](04-Variance-Reduction-CUPED-and-Stratification.md) and [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- Upstream metric design: [Metrics Design, North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md) and [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md).
- Model metrics that feed product metrics: [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- In The-Quant-Prep: [the delta method](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md), [clustered standard errors](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) and [the bootstrap](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md).
- Labs: [Experimental Design exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020), chapters 6 and 7 on metrics and the OEC, and chapter 21 on guardrail metrics.
- Deng, Knoblich and Lu, "Applying the Delta Method in Metric Analytics: A Practical Guide with Novel Ideas", KDD (2018).
- Deng and Shi, "Data-Driven Metric Development for Online Controlled Experiments: Seven Lessons Learned", KDD (2016): sensitivity and directionality.
- Kohavi, Deng, Frasca, Longbotham, Walker and Xu, "Trustworthy Online Controlled Experiments: Five Puzzling Outcomes Explained", KDD (2012): the Bing ranking bug and other cautionary tales.
- Dmitriev, Gupta, Kim and Vaz, "A Dirty Dozen: Twelve Common Metric Interpretation Pitfalls in Online Controlled Experiments", KDD (2017).
