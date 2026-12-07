---
type: case-study
level: core
track: [product, analyst]
status: solid
prereqs: [ab-testing-fundamentals-and-design, variance-reduction-cuped-and-stratification, experiment-pitfalls-srm-peeking-novelty-and-interference]
est_hours: 4
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments 2020, Deng Xu Kohavi and Walker - Improving the sensitivity of online controlled experiments by utilizing pre-experiment data - WSDM 2013, Fabijan et al - Diagnosing sample ratio mismatch in online controlled experiments - KDD 2019, Holm - A simple sequentially rejective multiple test procedure - Scandinavian Journal of Statistics 1979]
---

# Case Study: A/B Test Analysis

An experiment readout is a chain of checks: is the data trustworthy, what moved, how sure are we, did anything break, and for whom does it work.
This case study analyzes a simulated checkout redesign end to end, finds a sample ratio mismatch that would have inflated the result twofold, and ends with a decision memo.

## TL;DR

- Check the sample ratio first: the logged split was 49.11 percent treatment against a designed 50 percent, a chi-square p-value of $7.6 \times 10^{-10}$.
- The cause was asymmetric bot filtering; with bots left in control only, revenue lift reads 6.52 percent instead of the true-data 3.36 percent.
- On clean data, revenue per user rises 3.36 percent (95 percent CI 0.88 to 5.85 percent, p = 0.008); CUPED with pre-period revenue removes 26.2 percent of the variance and gives 3.00 percent (0.87 to 5.14 percent, p = 0.006).
- The effect sits in returning users (+5.38 percent, Holm-adjusted p < 0.0001); no platform difference survives multiple-testing correction.
- The checkout-error guardrail shows no significant change but cannot rule out the 0.3-point margin, so the memo ships with a monitored ramp.

## Problem

An e-commerce team redesigned checkout (saved payment methods, one fewer page) and ran a 4-week A/B test with a 50/50 split by user.
The pre-registered plan, written before launch as [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) recommends:

| Item | Plan |
| :--- | :--- |
| Randomization unit | User, by hashed user id |
| Primary metric | Revenue per user over the 4 weeks |
| Secondary metric | Conversion (at least one order) |
| Guardrail | Checkout error rate among buyers may not rise by more than 0.3 percentage points |
| Variance reduction | CUPED with revenue in the 12 weeks before the test |
| Pre-registered segments | User type (new, returning) and platform (web, iOS, Android) |
| Decision rule | Ship if the primary metric improves at the 5 percent level and the guardrail holds |

The question for the readout: ship the redesign, and to whom?

## Data

The simulation in [code/case_study_ab_test_analysis.py](code/case_study_ab_test_analysis.py) generates 120,000 users with a known truth, so every analysis step can be checked against it:

- Each user has a latent order rate drawn from a gamma distribution (heavy right tail) and a personal average order value (lognormal around $40).
- Returning users (70 percent of humans) have a 12-week pre-period history; new users have none.
- Treatment raises the order rate of returning users by 4 percent and leaves new users unchanged, so the true lift in revenue per user is $0.04 \times 0.7 = 2.80$ percent.
- Three percent of traffic is bots, which never order.
- A bug: the new checkout code path drops bot sessions before logging, and the old one does not.
- The checkout error rate is 1.0 percent in both arms: the truth is "no change".

The logged table has one row per user: arm, platform, user type, bot flag, pre-period revenue, revenue, converted and checkout-error flags.

> [!info] Why simulate
> With real data you never learn whether the analysis recovered the truth.
> A simulation with a known effect lets you check each estimator, and the same code runs unchanged on a real export.

## Approach

```mermaid
flowchart TD
    A[Logged user table] --> B{SRM check}
    B -- fails --> C[Find root cause: bots, platforms, dates]
    C --> D[Apply the same filter to both arms]
    D --> B
    B -- passes --> E[Primary metric: Welch t-test]
    E --> F[CUPED with pre-period revenue]
    F --> G[Secondary and guardrail metrics]
    G --> H[Pre-registered segments with Holm correction]
    H --> I[Power check by re-simulation]
    I --> J[Decision memo]
```

1. **Sample ratio mismatch (SRM).** A chi-square goodness-of-fit test of arm counts against the designed 50/50 split ([Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md)).
   If it fails, nothing downstream is trustworthy until the cause is found.
2. **Primary metric** with Welch's unequal-variance test, reporting the difference, the relative lift and their confidence intervals.
3. **CUPED** ([Variance Reduction](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md)): replace $Y$ with $Y - \theta (X - \bar X)$, where $X$ is pre-period revenue and $\theta = \operatorname{cov}(Y, X) / \operatorname{var}(X)$ is estimated on both arms pooled.
   Randomization makes $X$ independent of the arm, so the estimate stays unbiased while the variance shrinks by the factor $1 - \rho^2$.
4. **Guardrail** as a non-inferiority check: the upper end of the 95 percent CI for the increase must sit below the margin.
5. **Segments** pre-registered, each analyzed with CUPED, p-values corrected with Holm's step-down method ([Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md)).
6. **Power check:** re-run the whole experiment 200 times with fresh randomness and count how often each analysis detects the true effect.

## Results

### Step 1: the sample ratio check fails

| | Control | Treatment | Treatment share | SRM p-value |
| :--- | :--- | :--- | :--- | :--- |
| Logged users | 60,185 | 58,069 | 0.4911 | $7.6 \times 10^{-10}$ |
| Bots | 1,783 | 0 | | |
| Humans only | 58,402 | 58,069 | 0.4986 | 0.33 |

A shortfall of under one percentage point looks harmless and is not: with 118,254 logged users the treatment count sits 6.2 standard errors below its expected value, overwhelming evidence that the arms were not populated by the same process.
Slicing by platform shows every platform leaning the same way (treatment share 0.4954 on Android, 0.4910 on iOS, 0.4894 on web), so it is not a platform bug.
Slicing by the bot flag finds the cause: 1,783 bots in control and none in treatment.

The bias is not academic.
Bots never buy, so leaving them in control drags its mean down:

- Revenue lift with bots in control only: **6.52 percent**.
- Revenue lift after applying the same bot filter to both arms: **3.36 percent**.

The bug nearly doubled the apparent effect.

> [!warning] Fix the filter, not the ratio
> Never "rebalance" by dropping random control users to restore 50/50.
> Find the mechanism and apply the identical filter to both arms; if the mechanism is unknown, the experiment is not readable.

### Step 2: the primary metric

On the 116,471 human users:

| Analysis | Difference per user | Lift | 95 percent CI for lift | p-value |
| :--- | :--- | :--- | :--- | :--- |
| Welch t-test on revenue | $0.91 (SE 0.344) | 3.36 percent | 0.88 to 5.85 percent | 0.008 |
| CUPED-adjusted revenue | | 3.00 percent | 0.87 to 5.14 percent | 0.006 |

- Control revenue per user is $27.15.
- The correlation between pre-period and experiment revenue is 0.512, so $\rho^2 = 0.262$, and CUPED's variance reduction is exactly that: 26.2 percent, a standard error 0.859 times the raw one.
- $\theta = 0.236$: a dollar of pre-period revenue (over 12 weeks) predicts 24 cents of experiment-period revenue (over 4 weeks).
- Both analyses are significant; the CUPED estimate (3.00 percent) also lands closer to the true 2.80 percent, because it removes the chance imbalance in pre-period spend between the arms.

The lift CI divides the difference CI by the control mean and ignores the control mean's own uncertainty; for a ratio metric with real stakes, use the delta method from [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

Conversion, the secondary metric, rises from a 34.11 percent base by 1.66 percent relative (p = 0.041), consistent with the redesign making checkout easier rather than raising basket size.

### Step 3: the guardrail is inconclusive

Among buyers, the checkout error rate is 0.95 percent in control; treatment is 0.129 percentage points higher, p = 0.20.
The 95 percent upper bound of the increase is 0.33 points, just above the 0.3-point margin.

The truth in the simulation is "no change", yet the test cannot prove non-inferiority.
With roughly 40,000 buyers, the 95 percent interval reaches about 0.20 points above the estimate, so a chance difference of 0.129 points is enough to carry its upper end past the 0.3-point margin.
This is a design lesson: size the experiment for the guardrail too, not just for the primary metric ([Power and Sample Size](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md)).

### Step 4: segments, corrected for multiple testing

| Segment | Users | CUPED lift | Raw p | Holm-adjusted p |
| :--- | :--- | :--- | :--- | :--- |
| Returning users | 81,187 | +5.38 percent | < 0.0001 | < 0.0001 |
| New users | 35,284 | -2.10 percent | 0.353 | 0.625 |
| Web | 58,062 | +3.03 percent | 0.048 | 0.193 |
| iOS | 35,281 | +3.25 percent | 0.097 | 0.291 |
| Android | 23,128 | +2.53 percent | 0.312 | 0.625 |

- The returning-user effect is strong and survives correction, matching the mechanism: saved payment methods only help users who have saved one.
- The new-user estimate is negative but indistinguishable from zero; its CI is wide, so "no effect" and "small harm" both remain possible.
- Web looks significant at a raw 0.048, but five segment tests make a raw 0.05 meaningless; after Holm's correction no platform differs, which matches the truth (the simulation has no platform effect).

> [!tip] Intuition
> Run five segment tests on a null effect and the chance that at least one shows p < 0.05 is about $1 - 0.95^5 \approx 23$ percent.
> Pre-register segments, correct for multiplicity, and treat surprises as hypotheses for the next test.

### Step 5: would we have caught it?

Re-running the clean experiment 200 times with fresh randomness:

| Analysis | Share of runs with p < 0.05 (power) |
| :--- | :--- |
| Welch t-test on raw revenue | 0.62 |
| CUPED | 0.76 |

The true 2.8 percent lift is near the edge of what 116,000 users can detect: the raw analysis misses it in 38 percent of runs.
CUPED raises power by 14 points for free, the equivalent of running the raw test with about $1/0.738 \approx 1.35$ times as many users, since the variance falls to 73.8 percent of the original.

### The decision memo

> **Recommendation: ship the new checkout to all users with a monitored ramp.**
>
> - Revenue per user rose 3.0 percent (95 percent CI 0.9 to 5.1 percent) over 4 weeks, driven by returning users (+5.4 percent).
> - Conversion rose 1.7 percent relative.
> - Checkout errors showed no significant change (+0.13 points, p = 0.20), but the test could not rule out an increase up to 0.33 points; ramp to 100 percent over two weeks with an alert at +0.3 points.
> - New users showed no detectable effect (-2.1 percent, not significant); a follow-up test targeted at new users, sized for a 2 percent effect, will settle whether the flow needs a first-purchase variant.
> - Data note: the first readout was invalid because the new code path dropped bot sessions; the logging fix is merged, and an automated SRM check now runs daily on every experiment.

## Lessons

- **SRM first, always.** A 0.9-point imbalance invalidated the naive readout and doubled the apparent lift.
- **Find the mechanism behind an SRM.** Slice by every attribute you log (bot flag, platform, browser, date) until one slice explains the gap.
- **CUPED is free power.** With a pre-period correlation of 0.51 it cut variance by 26 percent and raised power from 0.62 to 0.76; longer pre-periods and better covariates do more.
- **Guardrails need power too.** An inconclusive guardrail is not a pass; size for it or accept a monitored ramp.
- **Correct for multiple segments.** A raw p of 0.048 in one of five segments is not a finding.
- **Write the memo for the decision maker.** Lead with the recommendation, give intervals rather than p-values alone, and state what is still unknown.

> [!question]- Check yourself
> Why is CUPED unbiased even though $\theta$ is estimated from the experiment data?
> $X$ is measured before randomization, so its mean is the same in both arms in expectation and subtracting $\theta(X - \bar X)$ changes each arm's mean by the same amount on average; using one pooled $\theta$ keeps the adjustment identical across arms.

## Flashcards

#flashcards/ds/proj

What is the first check in any A/B test readout, and how is it computed?
?
The sample ratio mismatch check: a chi-square goodness-of-fit test of the arm counts against the designed split.
A tiny p-value means the arms were not filled by the same process and the readout is untrustworthy.

In the case study, why did dropping bots from treatment only inflate the revenue lift?
?
Bots never buy, so keeping them in control only lowers the control mean; the lift read 6.52 percent instead of 3.36 percent.

How do you correct an SRM caused by asymmetric filtering?
?
Find the mechanism and apply the identical filter to both arms, then re-check the ratio.
Never drop random users to force the ratio back.

What variance reduction does CUPED deliver with a pre-period correlation of rho?
?
The variance falls by the factor $1 - \rho^2$; here $\rho = 0.512$ gave a 26.2 percent reduction and a standard error 0.859 times the raw one.

How is a non-inferiority guardrail judged?
?
The upper end of the confidence interval for the harmful change must lie below the pre-set margin; a non-significant increase whose interval crosses the margin is inconclusive, not a pass.

Why is a raw p-value of 0.048 in one of five segments not a finding?
?
Testing five segments inflates the chance of a false positive to about 23 percent; after Holm's correction the web segment's p-value was 0.193.

What did re-simulating the experiment 200 times show?
?
Raw analysis detected the true 2.8 percent lift 62 percent of the time and CUPED 76 percent of the time, so the test was underpowered without CUPED.

What belongs in the first lines of a decision memo?
?
The recommendation and the key effect with its confidence interval, followed by guardrail status, open risks and the follow-up plan.

## Connections

- Before this: [A/B Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Variance Reduction: CUPED and Stratification](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md) and [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- Related: [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md), [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md) and [Heterogeneous Treatment Effects](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) for principled segment effects.
- Next: [Product and Case Interview Questions](../18-Interview-Playbook/04-Product-and-Case-Interview-Questions.md) and [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) for the memo.
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for the theory of tests, power and Holm's procedure.
- Labs: [Statistical Thinking in Python, Part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) for hypothesis tests and bootstrap intervals, and the [hypothesis-testing chapter of the career path](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020): chapters on SRM, guardrails, variance reduction and Twyman's law.
- Deng, Xu, Kohavi and Walker, "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data", WSDM (2013): the CUPED paper.
- Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer and Dmitriev, "Diagnosing sample ratio mismatch in online controlled experiments: A taxonomy and rules of thumb for practitioners", KDD (2019).
- Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* (1979).
