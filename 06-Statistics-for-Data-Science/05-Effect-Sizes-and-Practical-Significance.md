---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [choosing-and-running-statistical-tests]
est_hours: 3
sources: [Wasserstein and Lazar - The ASA statement on p-values - The American Statistician 2016, Cohen - Statistical Power Analysis for the Behavioral Sciences 2nd ed 1988, Lakens - Calculating and reporting effect sizes to facilitate cumulative science - Frontiers in Psychology 2013, Lakens - Equivalence tests - Social Psychological and Personality Science 2017, Cumming - The new statistics why and how - Psychological Science 2014]
---

# Effect Sizes and Practical Significance

A p-value answers "is there any effect at all?"; the business almost always asks "how big is it, and is that big enough to matter?".
The effect size with its confidence interval answers the second question, and it is what you should lead with.

## TL;DR

- Report the effect size and its confidence interval first, the p-value second: "lift 7.3 percent, 95 percent CI 2.2 to 12.5 percent" says everything "$p < 0.01$" says, and much more.
- Statistical significance is not importance: 2 million users per arm make a 0.06 percentage-point difference significant, and 20 per arm leave a large effect non-significant.
- Choose the effect measure for the outcome: raw difference or relative lift for business metrics, Cohen's d for unitless comparisons, risk difference, risk ratio and odds ratio for binary outcomes.
- Odds ratios are not risk ratios: they agree for rare outcomes (1.52 vs 1.50 at a 2 percent base rate) and diverge for common ones (1.50 vs 1.20 at 50 percent).
- "Not significant" is not "no effect"; to show that a change is harmless, run an equivalence test (TOST) against a pre-stated margin.

## Learning objectives

- Compute and interpret Cohen's d, Hedges' g, risk difference, risk ratio, odds ratio, number needed to treat, relative lift, and eta and omega squared.
- Attach a confidence interval to each effect size.
- Distinguish statistical significance from practical significance, and decide using a pre-stated minimum effect of interest.
- Run and interpret an equivalence test.
- Apply the six principles of the ASA statement on p-values when reporting results.

## Core concepts

### Why the p-value is not enough

The p-value mixes two things, the effect size and the sample size:

$$
z \approx \frac{\text{effect}}{\text{SE}} = \frac{\text{effect}}{\sigma\sqrt{2/n}}.
$$

Any nonzero effect becomes "significant" with enough data, and any effect becomes "non-significant" with too little.
The American Statistical Association's 2016 statement (Wasserstein and Lazar) put the consensus in six principles:

1. P-values can indicate how incompatible the data are with a specified statistical model.
2. P-values do not measure the probability that the studied hypothesis is true, or the probability that the data were produced by random chance alone.
3. Scientific conclusions and business or policy decisions should not be based only on whether a p-value passes a specific threshold.
4. Proper inference requires full reporting and transparency.
5. A p-value, or statistical significance, does not measure the size of an effect or the importance of a result.
6. By itself, a p-value does not provide a good measure of evidence regarding a model or hypothesis.

The testing machinery itself is in [QP Hypothesis Testing](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md); this note is about what to report.

### Effect measures by outcome type

| Outcome | Measure | Formula | Read as |
| :--- | :--- | :--- | :--- |
| Continuous, natural units | Mean difference | $\bar x_1 - \bar x_2$ | "3.4 seconds faster" |
| Continuous, business metric | Relative lift | $\bar x_T/\bar x_C - 1$ | "revenue per user up 7 percent" |
| Continuous, no natural unit | Cohen's d | $(\bar x_1 - \bar x_2)/s_p$ | Difference in pooled-SD units |
| Continuous, small samples | Hedges' g | $J \cdot d$, $J = 1 - \frac{3}{4(n_1+n_2)-9}$ | d with small-sample bias removed |
| Continuous, ranking view | Probability of superiority | $P(X_1 > X_2)$; for normals $\Phi(d/\sqrt2)$ | Population ROC AUC |
| Binary | Risk difference | $p_1 - p_2$ | "10 points fewer churners" |
| Binary | Risk ratio | $p_1/p_2$ | "a third less churn" |
| Binary | Odds ratio | $\frac{p_1/(1-p_1)}{p_2/(1-p_2)}$ | What logistic regression reports |
| Binary, intervention | Number needed to treat | $1/\lvert p_1 - p_2 \rvert$ | "retain one customer per 10 offers" |
| Several groups | $\eta^2$, $\omega^2$ | $SS_B/SS_T$; less biased $\omega^2$ | Share of variance explained by group |
| Association | Correlation $r$, Cramer's V | see [Correlation](07-Correlation-Association-and-Contingency-Tables.md) | Strength of association |

> [!tip] Intuition
> Lead with natural units whenever they exist: a product manager can act on "3 seconds faster" or "7 percent more revenue", not on "$d = 0.4$".
> Standardized effects are for comparing across metrics or studies with different units.

Cohen's benchmarks (d of 0.2 small, 0.5 medium, 0.8 large) were offered as a last resort for behavioral science when nothing better is known.
In product work a d of 0.02 on revenue can be worth millions and a d of 0.5 on an internal latency metric can be irrelevant: judge effects in money, users or time.

### Confidence intervals for effects

Every effect needs an interval.
Common constructions:

- **Mean difference**: Welch's t-interval.
- **Cohen's d**: approximately $d \pm 1.96\sqrt{\frac{n_1+n_2}{n_1 n_2} + \frac{d^2}{2(n_1+n_2)}}$; exact intervals invert the noncentral t.
- **Risk ratio and odds ratio**: build the interval on the log scale and exponentiate, for example $\log \widehat{OR} \pm 1.96\sqrt{1/a + 1/b + 1/c + 1/d}$ (Woolf); statsmodels' `Table2x2` does both.
- **Relative lift** $\bar x_T/\bar x_C - 1$: the delta method gives

$$
\operatorname{Var}\left(\frac{\bar x_T}{\bar x_C}\right) \approx \frac{\operatorname{Var}(\bar x_T)}{\bar x_C^2} + \frac{\bar x_T^2 \operatorname{Var}(\bar x_C)}{\bar x_C^4}
$$

  for independent groups (derivation in [QP Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md), applied to ratio metrics in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md)); Fieller's method or the bootstrap are alternatives when $\bar x_C$ is noisy.
- **Anything else**: the bootstrap ([Nonparametric Methods](06-Nonparametric-Methods-and-Permutation-Tests.md)).

### Statistical versus practical significance

Fix before the analysis a **smallest effect size of interest** (SESOI) $\Delta$: the effect below which you would not act (because of cost, risk or engineering effort).
Then the interval, not the p-value, decides:

```mermaid
flowchart TD
    A[Effect estimate with 95 percent CI, and a pre-stated margin Delta] --> B{CI excludes 0?}
    B -- yes --> C{CI entirely beyond Delta?}
    C -- yes --> D[Significant and important: act]
    C -- no --> E{CI entirely inside -Delta to Delta?}
    E -- yes --> F[Significant but negligible: do not act on size alone]
    E -- no --> G[Significant, importance uncertain: more data or judgment]
    B -- no --> H{CI entirely inside -Delta to Delta?}
    H -- yes --> I[Equivalent: no meaningful effect]
    H -- no --> J[Inconclusive: underpowered, not evidence of no effect]
```

### Equivalence testing

To claim "no meaningful difference" (a refactor did not slow the model, a cheaper vendor is as good), test that the effect lies inside $(-\Delta, \Delta)$.
**TOST** (two one-sided tests) rejects both $H_{01}: \mu_1 - \mu_2 \le -\Delta$ and $H_{02}: \mu_1 - \mu_2 \ge \Delta$ at level $\alpha$; equivalently, the $1 - 2\alpha$ (90 percent) confidence interval lies entirely inside the margin.
In statsmodels: `ttost_ind(x1, x2, low, upp)` and `ttost_paired`.
The margin must be fixed in advance; choosing it after seeing the interval is the same sin as choosing $\alpha$ after seeing the p-value.

### A reporting template

> [!example] Reporting standard
> "The new onboarding flow reduced mean task time from 59.8 to 50.8 seconds (difference $-9.0$ s, 95 percent CI $-13.6$ to $-4.4$; Welch $t = -3.91$, $p = 0.00025$, $n = 30$ per arm).
> The pre-registered threshold for rollout was 2 seconds, which the whole interval exceeds."
>
> These are the numbers of Example 1 below.
>
> Estimate, interval, test, sample size and the decision threshold, in one sentence each.

## Worked examples

All numbers below are computed in [code/effect_sizes_and_practical_significance.py](code/effect_sizes_and_practical_significance.py).

### Example 1: Cohen's d for a new onboarding flow

Thirty users per arm, task time with SD about 10 seconds; mean task time fell from 59.8 to 50.8 seconds.

- Cohen's $d = -1.01$; Hedges' $g = -1.00$ (the small-sample correction barely matters at 60 users).
- Approximate 95 percent CI for $d$: $[-1.55, -0.47]$; $p = 0.00025$.
- Probability of superiority: a random new-flow user is faster than a random old-flow user with probability $\Phi(1.01/\sqrt 2) = 0.76$ under the normal model, the population ROC AUC of "task time" as a classifier of the arm; the empirical AUC on these 60 users is 0.743 (see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).

The interval is wide: with 30 per arm the data are consistent with anything from a modest to a very large effect.

### Example 2: significant but tiny, large but not significant

| | Big test | Small test |
| :--- | :--- | :--- |
| Sample | 2,000,000 per arm | 20 per arm |
| Effect | 10.06 vs 10.00 percent conversion (lift 0.6 percent) | 105 vs 100 (d = 0.50) |
| Test | $z = 2.00$, $p = 0.046$ | $p = 0.122$ |
| 95 percent CI | 0.001 to 0.119 percentage points | $-1.40$ to 11.40 |
| Verdict | Significant; whether 0.06 points pays for the change is a business question | Not significant, yet consistent with a large effect: inconclusive |

The small test is not evidence of no effect; its interval includes effects twice as large as the one observed.

### Example 3: churn under a new plan

1,000 customers per plan; 200 churn on the new plan and 300 on the old.

| Measure | Estimate | 95 percent CI |
| :--- | :--- | :--- |
| Risk difference | $-0.10$ | $[-0.138, -0.062]$ |
| Risk ratio | 0.667 | $[0.570, 0.779]$ |
| Odds ratio | 0.583 | $[0.475, 0.717]$ |
| Number needed to treat | 10 | - |

"Moving 10 customers to the new plan keeps one more customer" is the sentence a stakeholder will remember.

How far the odds ratio drifts from the risk ratio depends on the base rate:

| Base rate to treated rate | Risk ratio | Odds ratio |
| :--- | :--- | :--- |
| 2 to 3 percent | 1.50 | 1.52 |
| 50 to 60 percent | 1.20 | 1.50 |

Calling an odds ratio of 1.5 "50 percent more likely" is right for rare outcomes and a large overstatement for common ones.

### Example 4: relative lift in revenue per user

5,000 users per arm, lognormal revenue, true lift 5 percent.

- Observed lift 7.32 percent, delta-method 95 percent CI [2.16, 12.48] percent.
- Over 2,000 repeated experiments the delta-method interval covers the true 5 percent 94.5 percent of the time.

The interval is honest: this experiment cannot distinguish a 2 percent lift from a 12 percent one.

### Example 5: proving a refactor is harmless

A refactored model should not change latency by more than 2 ms (the pre-stated margin).
400 requests on each version:

- Difference 0.97 ms; ordinary t-test $p = 0.08$ ("not significant", which proves nothing).
- TOST with margin $\pm 2$ ms: $p = 0.0332$; the 90 percent CI [0.06, 1.89] lies inside $(-2, 2)$.

Equivalence is established at the 5 percent level; the ordinary test alone could never have shown it.

### Example 6: variance explained by page layout

For the three layouts of [example 6 in Choosing Tests](04-Choosing-and-Running-Statistical-Tests.md#example-6-three-page-layouts), $\eta^2 = 0.114$ and $\omega^2 = 0.098$: layout explains about a tenth of the variation in time on page, the rest is between users.
$\eta^2$ is biased upward in small samples; $\omega^2$ corrects for that and is the better report.

## Pitfalls

- **Reporting only "p < 0.05".**
  Report the estimate, its interval and the sample size; the p-value is a footnote.
- **Treating non-significance as evidence of no effect.**
  Look at the interval; to claim no effect, run an equivalence test with a margin fixed in advance.
- **Using Cohen's benchmarks as business thresholds.**
  Translate effects into money, users or time and compare against the cost of acting.
- **Reading an odds ratio as a risk ratio.**
  They diverge when the outcome is common; convert to risks for communication.
- **Relative lift without the baseline.**
  "Doubled" from 0.1 to 0.2 percent and from 20 to 40 percent are different decisions; report absolute and relative effects together.
- **Choosing the margin or the metric after seeing results.**
  It invalidates the error rates; pre-register the SESOI and the primary metric.
- **Interpreting a p-value as the probability the null is true.**
  It is the probability of data this extreme if the null were true; turning it into a probability of the hypothesis needs a prior (see [Bayesian Data Analysis](11-Bayesian-Data-Analysis-in-Practice.md)).

## Flashcards

#flashcards/ds/stat

Why is a p-value not a measure of effect size?
?
It depends on both the effect and the sample size ($z \approx$ effect over SE), so a tiny effect is significant with huge $n$ and a large one is not with small $n$.

Define Cohen's d and Hedges' g.
?
$d = (\bar x_1 - \bar x_2)/s_p$ with the pooled SD.
Hedges' $g = J d$ with $J = 1 - 3/(4(n_1+n_2) - 9)$, removing small-sample upward bias.

How does Cohen's d relate to ROC AUC?
?
For two normal groups with equal variance, the probability of superiority $P(X_1 > X_2) = \Phi(d/\sqrt 2)$, which is the AUC of the outcome as a group classifier.

When do the odds ratio and the risk ratio agree?
?
When the outcome is rare (a few percent); for common outcomes the odds ratio is further from 1 than the risk ratio.

What is the number needed to treat?
?
$1/\lvert\text{risk difference}\rvert$: how many units must receive the intervention for one additional good outcome.

How do you build a CI for a risk ratio or odds ratio?
?
On the log scale (log estimate plus or minus 1.96 SE), then exponentiate; the interval is asymmetric on the original scale.

What does TOST test, and how does it relate to a confidence interval?
?
That the effect lies inside a pre-stated margin $(-\Delta, \Delta)$; it rejects at level $\alpha$ exactly when the $1 - 2\alpha$ CI lies inside the margin.

A non-significant result with a wide CI: what can you conclude?
?
Only that the study is inconclusive; the CI shows which effects remain plausible, possibly including large ones.

Name three of the ASA's six principles on p-values.
?
A p-value does not measure the probability the hypothesis is true; it does not measure effect size or importance; decisions should not rest only on passing a threshold.
(Also: it indicates incompatibility with a model; full reporting is required; alone it is not a good measure of evidence.)

## Connections

- Before this: [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md).
- Next: [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md) for bootstrap intervals of any effect, and [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md), where the smallest effect of interest becomes the minimum detectable effect.
- Applied: [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Data Storytelling and Communicating Results](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) for communicating uncertainty.
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for power and base rates of true effects, and [Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md).
- Labs: [SciPy effect size notebook](../90-Archive/06-Statistics/SciPy/effect_size.ipynb) (Cohen's d and overlap on NSFG birth weights).

## Further reading

- Wasserstein and Lazar, "The ASA's statement on p-values: context, process, and purpose", *The American Statistician* 70(2) (2016).
- Cumming, "The new statistics: why and how", *Psychological Science* 25 (2014): estimation and intervals over testing.
- Lakens, "Calculating and reporting effect sizes to facilitate cumulative science", *Frontiers in Psychology* 4 (2013).
- Lakens, "Equivalence tests: a practical primer for t tests, correlations, and meta-analyses", *Social Psychological and Personality Science* 8 (2017).
- Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. (1988): origin of the d benchmarks, and the warning against using them mechanically.
