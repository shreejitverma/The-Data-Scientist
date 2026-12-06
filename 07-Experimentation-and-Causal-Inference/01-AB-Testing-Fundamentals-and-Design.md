---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [choosing-and-running-statistical-tests, sampling-and-the-central-limit-theorem-in-practice]
est_hours: 3
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020, Kohavi Longbotham Sommerfield and Henne - Controlled experiments on the web - survey and practical guide - Data Mining and Knowledge Discovery 2009, Gerber and Green - Field Experiments - Design Analysis and Interpretation 2012, Fisher - The Design of Experiments 1935, https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportions_ztest.html]
---

# A/B Testing Fundamentals and Design

An A/B test randomly splits units between a control and a treatment and compares an outcome, so that any difference beyond chance is caused by the treatment.
It is the only routine tool a data scientist has that answers "what happens if we ship this?" without assumptions about confounders.

## TL;DR

- Randomization makes the two groups identical in expectation on everything, observed or not, so the difference in means estimates the causal effect.
- Decide the randomization unit, the primary metric, the minimum detectable effect, the sample size and the decision rule before launch, and write them down.
- For a conversion rate, test with the pooled two-proportion $z$ statistic and report the unpooled confidence interval for the difference, plus the relative lift.
- Analyze at the randomization unit: treating correlated pageviews of one user as independent trials made 22.7 percent of A/A tests "significant" in our simulation instead of 5 percent.
- Run A/A tests to validate the pipeline: their p-values must be uniform, and about 5 percent fall below 0.05.
- A significant result with a confidence interval from 0.05 to 1.75 points is a much weaker claim than "+0.9 points"; always report the interval.

## Learning objectives

- Lay out the end-to-end process of an online controlled experiment, from hypothesis to decision.
- Choose a randomization unit and explain how it constrains the analysis.
- Run and interpret a two-proportion $z$ test, its confidence interval and the relative lift with its own interval.
- Design deterministic hash-based assignment and explain why it is salted per experiment.
- Use A/A tests to detect a broken analysis before it misleads a real decision.

## Core concepts

### Why randomize

Comparing users who adopted a feature with users who did not mixes the feature's effect with everything that made them adopt it.
Randomization breaks that link: a coin decides treatment, so treatment is independent of every user characteristic, measured or not.
Formally, with potential outcomes $Y(1)$ and $Y(0)$ and random assignment $T \perp (Y(0), Y(1))$,

$$
E[Y \mid T=1] - E[Y \mid T=0] = E[Y(1)] - E[Y(0)] = \text{ATE},
$$

so the plain difference in group means is unbiased for the average treatment effect.
[Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) develops the potential outcomes notation; here we only need that randomization makes the naive comparison correct.

> [!tip] Intuition
> Randomization does not make the groups identical; it makes their differences pure chance.
> Statistics then tells you how large a chance difference can plausibly be.

### The end-to-end process

```mermaid
flowchart LR
    A[Hypothesis and decision] --> B[Design: unit, metrics, MDE, sample size]
    B --> C[Instrument and run A/A]
    C --> D[Launch and ramp]
    D --> E[Health checks: SRM, guardrails]
    E --> F[Analyze at the planned horizon]
    F --> G{Decision rule}
    G -- ship --> H[Launch and monitor holdout]
    G -- iterate --> A
    G -- kill --> I[Write up learnings]
```

- **Hypothesis**: "Showing delivery dates on the product page raises checkout conversion because uncertainty about arrival causes abandonment."
  A good hypothesis names the mechanism, which tells you what secondary metrics should move.
- **Design**: the randomization unit, the primary metric, guardrails, the minimum detectable effect, the sample size and the duration; [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) and [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) cover these.
- **Ramp**: start at 1 to 5 percent of traffic to catch bugs, then move to the full planned split.
- **Health checks**: sample ratio mismatch and guardrail metrics, covered in [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Analysis and decision**: at the pre-registered horizon, not when the p-value first dips below 0.05.

### Hypotheses and the decision rule

The null hypothesis is "no effect", $H_0\colon p_T = p_C$; the alternative is usually two-sided, $H_1\colon p_T \ne p_C$.
A two-sided test at $\alpha = 0.05$ is the default even when you only care about improvement, because a harmful change is something you want to detect too.
The testing framework itself (type I and II errors, p-values, power) is developed in [The-Quant-Prep: Hypothesis Testing](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md); this note applies it.

Write the decision rule before launch, for example:

| Outcome | Decision |
| :--- | :--- |
| Primary metric significant and positive, no guardrail significantly worse | Ship |
| Primary metric flat, guardrails fine, cost of shipping low | Ship only if there is a strategic reason; otherwise keep control |
| Any guardrail significantly worse | Do not ship; investigate the trade-off |
| Sample ratio mismatch or broken logging | Discard the result and fix the pipeline |

### The randomization unit

The unit is the thing the coin is flipped for: a user, a device, a session, a pageview, a city, a seller.

| Unit | Pros | Cons |
| :--- | :--- | :--- |
| User (logged-in id) | Consistent experience; measures long-term behavior | Fewer units than events; needs an id |
| Cookie or device | Works for logged-out traffic | One person on two devices sees both arms |
| Session or pageview | Many units, high power | Inconsistent experience; cannot measure learning or retention |
| Cluster (city, seller, ad campaign) | Contains interference between units | Few units, low power; needs cluster-level analysis |

Two rules follow:

1. The unit must be at least as coarse as the level at which users would notice inconsistency or interact; see interference in [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
2. The analysis must respect the unit: observations are independent only across randomization units, never within them.

When the metric is defined per event (click-through rate per pageview) but the unit is the user, the metric is a ratio of user-level sums, and its variance needs the delta method from [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) or a user-level analysis.

### Analyzing a conversion test

Let $x_C$ of $n_C$ control users and $x_T$ of $n_T$ treatment users convert, with rates $\hat p_C$ and $\hat p_T$.
Under $H_0$ both arms share one rate, estimated by pooling, $\hat p = (x_C + x_T)/(n_C + n_T)$, which gives the test statistic

$$
z = \frac{\hat p_T - \hat p_C}{\sqrt{\hat p (1-\hat p)\left(\frac{1}{n_C} + \frac{1}{n_T}\right)}} .
$$

The confidence interval does not assume $H_0$, so it uses the unpooled standard error:

$$
(\hat p_T - \hat p_C) \pm z_{1-\alpha/2} \sqrt{\frac{\hat p_T(1-\hat p_T)}{n_T} + \frac{\hat p_C(1-\hat p_C)}{n_C}} .
$$

Stakeholders usually ask for the relative lift $\hat p_T/\hat p_C - 1$.
Its interval is not the difference interval divided by $\hat p_C$, because $\hat p_C$ is itself noisy.
Build it on the log scale with the delta method,

$$
\operatorname{Var}\!\left(\log \frac{\hat p_T}{\hat p_C}\right) \approx \frac{1-\hat p_T}{n_T \hat p_T} + \frac{1-\hat p_C}{n_C \hat p_C},
$$

then exponentiate the endpoints and subtract one.
The delta method itself is derived in [The-Quant-Prep: Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md).

> [!info] Which test for which metric
> Conversion rates use the two-proportion $z$ test (or chi-square, which is the same test squared).
> Continuous per-user metrics such as revenue use Welch's $t$ test, valid for skewed data at the sample sizes online experiments have.
> [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md) has the full decision table.

### Assignment by hashing

Production systems do not store a coin flip per user; they compute it:

$$
\text{bucket}(u) = \operatorname{hash}(\text{experiment salt} \,\|\, u) \bmod 10{,}000, \qquad \text{treatment if bucket} < 10{,}000 \cdot f .
$$

- **Deterministic**: the same user always gets the same arm, across servers and sessions, with no lookup table.
- **Salted per experiment**: without the salt, user 17 would be in treatment of every experiment, and experiments would be perfectly correlated.
  With different salts, assignments in two concurrent experiments are independent, which is what lets large companies run hundreds of overlapping experiments.
- **Ramp-friendly**: raising $f$ from 5 to 50 percent only adds users, so nobody flips from treatment back to control.

The feature-flag machinery that serves these assignments is covered in [The-Distinguished-Engineer: Progressive Delivery and Feature Flags](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Progressive-Delivery-Rollbacks-and-Feature-Flags.md).

### A/A tests

An A/A test splits traffic but gives both arms the control experience.
Every null hypothesis is true, so a correct pipeline produces p-values that are uniform on $[0, 1]$, and about $\alpha$ of them fall below $\alpha$.
Running many A/A tests (or re-randomizing historical data offline into many fake splits) catches:

- a variance formula that ignores the randomization unit;
- assignment bugs, caching or bot traffic that creates sample ratio mismatch;
- metrics with heavy tails whose normal approximation is not yet valid.

![P-value histograms of 4,000 A/A tests analyzed per user and per pageview](assets/aa-test-pvalue-histograms.png)

> [!warning] A single A/A test proves little
> One A/A test "passing" at $p = 0.4$ says nothing; the check is the distribution of many p-values.
> Offline, resample your historical logs into hundreds of random splits and test the uniformity of the resulting p-values.

## Worked examples

All numbers below are computed in [code/ab_testing_fundamentals_and_design.py](code/ab_testing_fundamentals_and_design.py).

### Example 1: a checkout conversion test

A checkout redesign is shown to 10,000 users; 10,000 others see the current page.
Control converts 1,000 users (10.00 percent) and treatment 1,090 (10.90 percent).

- Difference: $0.1090 - 0.1000 = 0.0090$, or 0.9 percentage points.
- Pooled rate $\hat p = 2{,}090/20{,}000 = 0.1045$, so $z = 0.009 / \sqrt{0.1045 \cdot 0.8955 \cdot 2/10{,}000} = 2.0804$.
- Two-sided p-value $= 2\,(1 - \Phi(2.0804)) = 0.037$.
- 95 percent interval for the difference: $[0.0005, 0.0175]$, from 0.05 to 1.75 percentage points.
- Relative lift: $+9.0$ percent, with a 95 percent interval from $+0.5$ to $+18.2$ percent.

The test is significant at 5 percent, so we reject "no effect".
But the data are consistent with anything from a negligible 0.5 percent lift to a large 18 percent one.
If the redesign costs engineering time to maintain and the business needs at least a 5 percent lift to justify it, this result is not yet decisive; a longer test, or variance reduction from [CUPED](04-Variance-Reduction-CUPED-and-Stratification.md), would narrow the interval.
`statsmodels.stats.proportion.proportions_ztest` and `confint_proportions_2indep(method="wald")` reproduce both numbers exactly.

### Example 2: A/A tests catch a unit mismatch

Simulate 4,000 A/A tests with 1,000 users per arm.
Each user sees $1 + \text{Poisson}(9)$ pageviews (10 on average) and clicks each with their own probability drawn from $\text{Beta}(0.5, 4.5)$, mean 0.10.
Users differ a lot, so the pageviews of one user are correlated.

| Analysis | Share of A/A tests with $p < 0.05$ | Kolmogorov-Smirnov test of uniform p-values |
| :--- | :--- | :--- |
| Per user: clicks per user, Welch $t$ test | 4.7 percent | $p = 0.605$, consistent with uniform |
| Per pageview: two-proportion $z$ on clicks over views | 22.7 percent | $p \approx 10^{-202}$, clearly not uniform |

With 4,000 tests the Monte Carlo standard error of a 5 percent rate is 0.34 points, so 4.7 percent is exactly what a valid test should produce.
The pageview analysis pretends to have about 10,000 independent trials per arm when it really has 1,000 independent users, so its standard error is far too small and it "finds" an effect in almost one A/A test in four.
Every real experiment analyzed this way would be equally overconfident.

### Example 3: salted hash assignment

Hash 100,000 user ids with SHA-256 under the salt `checkout_v2` and put buckets below 5,000 of 10,000 in treatment.

- Assignment is a pure function of salt and user id, so it is the same on every machine and every run: users 0 to 7 always land in buckets 9,361, 7,072, 4,360, 5,199, 4,147, 9,270, 2,410 and 1,593.
- Treatment share: 49.67 percent.
  A chi-square test against 50/50 gives $p = 0.036$.
  The hash is fine; this is the 1-in-20 chance imbalance a 5 percent threshold produces, which is why sample ratio mismatch alarms use a strict threshold such as $p < 0.001$.
- Hashing the same users under a second salt, `search_ranker`, gives the four overlap cells 24,862, 24,806, 25,266 and 25,066, each within half a point of 25 percent.
  A chi-square test of independence gives $p = 0.66$: the two experiments' assignments are independent, so each experiment's comparison is balanced on the other's treatment.

## Pitfalls

- **Analyzing below the randomization unit.**
  Pageviews, sessions or orders from one user are not independent; aggregate to the unit or use the delta method, and confirm with A/A tests.
- **Changing the plan after seeing data.**
  Switching the primary metric, the segment or the end date because the current one is not significant is p-hacking; pre-register the plan and treat everything else as exploratory.
- **Stopping as soon as $p < 0.05$.**
  Repeated looks inflate the false positive rate far above 5 percent; see [peeking](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) and [sequential testing](06-Sequential-Testing-and-Always-Valid-Inference.md).
- **Reporting the point estimate without the interval.**
  "+9 percent" and "+0.5 to +18 percent" lead to very different launch decisions.
- **Dividing the difference interval by the control rate to get a lift interval.**
  It ignores the noise in the control rate; use the log-ratio delta method or a bootstrap.
- **Triggering mistakes.**
  If only users who reach the checkout page can be affected, analyze those users, but the trigger condition must be identical in both arms (log the counterfactual trigger in control), or you compare different populations.
- **Unsalted or reused hashing.**
  Reusing one hash across experiments couples them, and a user's whole experience is decided by one bucket number.
- **Running one A/A test and calling the pipeline validated.**
  The check is the distribution of p-values over many splits.

## Flashcards

#flashcards/ds/exp

Why does randomization make the difference in means a causal estimate?
?
Random assignment makes treatment independent of the potential outcomes, so $E[Y \mid T=1] - E[Y \mid T=0] = E[Y(1)] - E[Y(0)]$, the average treatment effect.

Why does the two-proportion $z$ test pool the rates but the confidence interval does not?
?
The test computes the standard error under $H_0$, where both arms share one rate.
The interval describes the difference without assuming it is zero, so it uses each arm's own rate.

How should you get a confidence interval for relative lift?
?
Use the delta method on $\log(\hat p_T/\hat p_C)$, with variance $\frac{1-p_T}{n_T p_T} + \frac{1-p_C}{n_C p_C}$, then exponentiate the endpoints and subtract one.
Dividing the difference interval by $\hat p_C$ ignores the noise in the control rate.

What goes wrong if you randomize users but analyze pageviews as independent trials?
?
Pageviews from one user are correlated, so the standard error is too small.
In a simulation with ten views per user, 22.7 percent of A/A tests came out significant instead of 5 percent.

What does a healthy batch of A/A tests look like?
?
Uniformly distributed p-values, with about 5 percent below 0.05.

Why is hash-based assignment salted with the experiment id?
?
Without a salt, the same users land in treatment of every experiment, so experiments are perfectly correlated.
Salting makes assignments in different experiments independent.

Name four design decisions to fix before launching an A/B test.
?
Randomization unit, primary metric (with guardrails), minimum detectable effect with the resulting sample size and duration, and the decision rule.

A result is significant with a 95 percent lift interval of +0.5 to +18 percent.
Is it a clear win?
?
Not necessarily: the effect is probably positive, but it could be negligible.
Compare the lower bound with the lift the business needs, and extend the test or reduce variance if the interval straddles it.

What is a triggered analysis and its main trap?
?
Analyzing only units that could be affected, such as users who reach checkout.
The trigger must be logged identically in both arms, including the counterfactual trigger in control, or the groups are no longer comparable.

## Connections

- Before this: [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md) and [Sampling and the CLT in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).
- Next: [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md), then [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) and [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- Reporting effects: [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).
- Applied end to end: [Case Study: A/B Test Analysis](../19-Projects-and-Case-Studies/03-Case-Study-AB-Test-Analysis.md) and [Product and Case Interview Questions](../18-Interview-Playbook/04-Product-and-Case-Interview-Questions.md).
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for the testing framework and [Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md) for interval construction.
- In The-Distinguished-Engineer: [Progressive Delivery and Feature Flags](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Progressive-Delivery-Rollbacks-and-Feature-Flags.md) for how assignment is served in production.
- Labs: [Experimental Design exercises (baseline, MDE, simulation)](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design) and [Statistical Thinking in Python, Part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) for permutation-based A/B tests.

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing* (Cambridge University Press, 2020): the practitioner's reference; chapters 1 to 3 cover this note.
- Kohavi, Longbotham, Sommerfield and Henne, "Controlled experiments on the web: survey and practical guide", *Data Mining and Knowledge Discovery* 18 (2009).
- Gerber and Green, *Field Experiments: Design, Analysis, and Interpretation* (Norton, 2012): randomization inference and design outside tech.
- Fisher, *The Design of Experiments* (1935): where randomization as the basis of inference starts.
- [statsmodels: proportions_ztest](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportions_ztest.html) and the rest of `statsmodels.stats.proportion`.
