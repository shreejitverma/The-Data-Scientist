---
type: concept
level: core
track: [product, analyst, ml]
status: solid
prereqs: [ab-testing-fundamentals-and-design, power-sample-size-and-mde]
est_hours: 4
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 3 21 22 and 23, Fabijan et al - Diagnosing Sample Ratio Mismatch in Online Controlled Experiments - KDD 2019, Johari Koomen Pekelis and Walsh - Peeking at A/B Tests - KDD 2017, Armitage McPherson and Rowe - Repeated significance tests on accumulating data - JRSS A 1969, Blake and Coey - Why marketplace experimentation is harder than it seems - EC 2014, Hohnhold O'Brien and Tang - Focusing on the Long-term - KDD 2015]
---

# Experiment Pitfalls: SRM, Peeking, Novelty and Interference

Most wrong experiment conclusions do not come from the wrong test statistic; they come from a broken assumption the statistic silently relies on.
This note covers the failures that working experimenters hit most often, how to detect each one, and what design or analysis fixes it.

## TL;DR

- **Sample ratio mismatch (SRM)**: if the observed split differs from the planned one (chi-square $p < 0.001$), something removed users non-randomly and the result is untrustworthy; a logging bug that dropped 4 percent of treatment users produced a spurious 3.8 percent lift with $z = 8.4$ in our simulation.
- **Peeking**: stopping the first time $p < 0.05$ inflates the false positive rate to 19 percent with 10 looks and 38 percent with 100; use a fixed horizon or a sequential design.
- **Novelty and primacy**: effects change as users get used to a change; a one-week readout of a decaying novelty effect overstated the long-run lift by more than two times.
- **Interference**: when treated and control units compete for the same supply or influence each other, user-level tests are biased; in a simulated marketplace the user-level test reported 29 percent against a true 4.3 percent, and market-level randomization recovered it.
- **Twyman's law**: any figure that looks interesting or different is usually wrong; check the pipeline before celebrating a surprising win.

## Learning objectives

- Run an SRM check and explain why a mismatch invalidates the comparison even when the metric looks fine.
- Quantify how repeated significance testing inflates the false positive rate.
- Detect novelty and primacy effects with time-sliced and cohort analyses.
- Recognize interference in marketplaces and social networks and choose a cluster or switchback design.
- Apply Twyman's law as a structured checklist rather than a slogan.

## Core concepts

### Sample ratio mismatch

An experiment planned at 50/50 that logs 50,000 control and 48,800 treatment users has a problem.
Random assignment produces chance imbalances of about $\sqrt{N}/2$ users; a goodness-of-fit chi-square test against the planned ratio tells whether the observed gap is that small:

$$
\chi^2 = \sum_{\text{arms}} \frac{(O - E)^2}{E}, \qquad \text{1 degree of freedom for two arms} .
$$

Use a strict threshold such as $p < 0.001$: SRM checks run on every experiment, so a 5 percent threshold would fire on one healthy experiment in twenty.

> [!warning] Why SRM invalidates the result
> Randomization guarantees comparable groups only for the users it assigned.
> If the treatment changes who gets logged (it crashes on old phones, it redirects slowly so impatient users leave before the logging fires, bots react to it), the logged groups are no longer comparable, and the difference in metrics mixes the treatment effect with a selection effect.
> Do not "correct" the ratio by reweighting; find the cause.

Common causes (Fabijan et al. 2019):

| Stage | Example |
| :--- | :--- |
| Assignment | Hashing bug, a user id reused across arms, ramp changed mid-test |
| Execution | Treatment is slower, so fewer users reach the logging point |
| Log processing | Bot filter keyed on behavior the treatment changes |
| Analysis | Triggering condition evaluated differently in the two arms |
| Interference | Treatment users share devices or accounts with control users |

### Peeking

A fixed-horizon test controls the false positive rate at 5 percent only if it is analyzed once.
Checking a dashboard daily and stopping at the first significant result gives the null hypothesis many chances to produce $|z| > 1.96$.
The $z$ statistic under the null wanders like a random walk scaled by $\sqrt n$; by the law of the iterated logarithm it eventually crosses any fixed boundary with probability one (Armitage, McPherson and Rowe 1969).

![False positive rate of A/A tests against the number of interim looks](assets/peeking-false-positive-rate.png)

Three valid alternatives:

1. **Fixed horizon**: compute the sample size, look at health metrics only, and analyze once.
2. **Group sequential designs** with alpha spending (O'Brien-Fleming, Pocock) allow a few planned looks.
3. **Always-valid inference** (mSPRT, confidence sequences) allows continuous monitoring.

[Sequential Testing](06-Sequential-Testing-and-Always-Valid-Inference.md) covers the last two.
Peeking at guardrails to stop a harmful experiment early is fine; the asymmetry is in stopping early to declare a win.

### Novelty and primacy effects

The effect measured in the first days is not always the effect that persists.

- **Novelty effect**: users click a new button because it is new; the lift decays as curiosity fades.
- **Primacy (change aversion)**: experienced users resist a changed layout; the effect starts negative and improves as they learn.

Diagnostics:

- Plot the daily treatment effect; a trend is a warning, a flat line is reassuring.
- Split by user cohort: users who first saw the product during the experiment have no old habits, so their effect approximates the long-run effect.
- Run longer, or keep a long-term holdout after launch (Hohnhold, O'Brien and Tang 2015 used long-running holdouts at Google to measure ad-load learning effects that took months to settle).

### Interference

The standard analysis assumes SUTVA: one unit's outcome depends only on its own assignment (see [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md)).
Interference violates it in two common ways:

- **Shared resources (marketplaces)**: treated buyers who book faster take inventory that control buyers would have booked.
  The test compares a treatment group with an advantage against a control group with a handicap; the global effect of launching to everyone can be much smaller, even zero (Blake and Coey 2014).
- **Network effects (social products)**: a treated user's new sharing feature changes what their control-group friends see, contaminating the control.

Designs that contain interference:

| Design | Randomize | Use when | Cost |
| :--- | :--- | :--- | :--- |
| Cluster randomization | Markets, cities, graph clusters | Interference stays within clusters | Few units; analyze at cluster level |
| Switchback | Time slots within a market (treatment on, off, on) | Interference is within a market but short-lived | Carryover between slots; needs washout periods |
| Budget or inventory split | Partition the supply itself | Ads budgets, inventory pools | Needs a separable resource |
| Ego-network or graph cluster | Groups of connected users | Social spillovers | Complex design and variance estimation |

```mermaid
flowchart TD
    A[Plan the unit of randomization] --> B{Do units compete for a shared resource?}
    B -- yes --> C{Is the effect short-lived?}
    C -- yes --> D[Switchback by market and time slot]
    C -- no --> E[Cluster randomization by market]
    B -- no --> F{Do units influence each other through a network?}
    F -- yes --> G[Graph-cluster or ego-network randomization]
    F -- no --> H[User-level randomization is fine]
```

Cluster designs analyze cluster-level outcomes, so their effective sample size is the number of clusters, not users; plan power accordingly and use cluster-robust standard errors ([The-Quant-Prep: Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) covers clustered errors).

### Twyman's law

"Any figure that looks interesting or different is usually wrong."
A 30 percent lift from a button color change is far more likely to be an instrumentation bug, an SRM, a bot surge or a peeked result than a discovery.
Before believing a surprising result:

1. Check SRM and the logging volume per arm.
2. Check that the effect is consistent across days, platforms and browsers; a lift confined to one browser points at a bug.
3. Compare with the distribution of past effects on this metric; a result far outside it needs extraordinary evidence.
4. Replicate: rerun the experiment with a fresh salt.

The third step is Bayesian shrinkage: with a prior centered on zero whose spread is the spread of past experiment effects, an implausible estimate is pulled hard toward zero (Example 6).
The applied Bayesian workflow is in [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md).

## Worked examples

All numbers below are computed in [code/experiment_pitfalls_srm_peeking_novelty_and_interference.py](code/experiment_pitfalls_srm_peeking_novelty_and_interference.py).

### Example 1: an SRM check

Planned 50/50; observed 50,000 control and 48,800 treatment users, a 49.39 percent treatment share.
$\chi^2 = 14.57$ on 1 degree of freedom, $p = 1.35 \times 10^{-4}$, below the 0.001 threshold.
The experiment is flagged; nothing about its metrics should be read until the cause is found.

### Example 2: how an SRM manufactures a lift

Both arms have identical engagement distributions, so the true effect is zero.
A treatment bug stops logging for 40 percent of users in the lightest decile, so treatment logs 96,017 users against control's 100,000.

- SRM test: $p$ of order $10^{-19}$.
- Engagement per logged user is 3.79 percent higher in treatment, with $z = 8.4$.

The lift is pure selection: treatment lost its least engaged users.
Without the SRM check, this would ship as a highly significant win.

### Example 3: the price of peeking

20,000 A/A tests are each checked after every one of $k$ equal batches and stopped at the first $|z| > 1.96$:

| Looks | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| False positive rate | 0.049 | 0.080 | 0.144 | 0.194 | 0.248 | 0.319 | 0.378 |

A daily check over a three-week test (about 20 looks) turns a 5 percent error rate into 25 percent.

### Example 4: a novelty effect

The daily lift starts at 2 percent and decays toward a long-run 0.5 percent as $0.5 + 1.5\,e^{-d/3}$ percent on day $d$.
A one-week test averages 1.18 percent, more than twice the long-run effect.
Weeks 3 and 4 average 0.50 percent.
A daily-effect plot showing a downward trend is the signal to extend the test or analyze only later days.

### Example 5: interference in a marketplace

200 markets each have 500 buyers and between 150 and 250 items.
Treatment raises the share of interested buyers from 40 to 44 percent and lets them act sooner, and items go first come, first served.

- **Truth**, everyone treated against nobody treated: a market then books min(supply, interested buyers), so the expected lift follows exactly from the binomial and uniform draws: bookings rise 4.29 percent, limited by supply.
- **User-level A/B test** within every market: treated buyers book 28.95 percent more than control buyers, because they win items that control buyers would have booked.
- **Market-level randomization** (100 markets each way, analyzed on market booking rates): 95 percent interval $4.48 \pm 3.17$ percent, consistent with the truth.

The cluster design is unbiased but much noisier: its interval is wider than the effect itself, which is the price of having 200 units instead of 100,000.

### Example 6: Twyman's law as shrinkage

Past experiments on a metric have effects with standard deviation 1 percent around zero.
A new test reports $+6$ percent with standard error 2.5 percent.
With a normal prior and likelihood, the shrinkage factor is $1^2/(1^2 + 2.5^2) = 0.138$, so the posterior mean is 0.83 percent with posterior standard deviation 0.93 percent.
The posterior probability that the true lift exceeds 3 percent is under 1 percent: the surprising part of the estimate is almost certainly noise.

## Pitfalls

- **Ignoring an SRM because the metric result looks plausible.**
  A selection effect can create or hide any result; fix the cause and rerun.
- **Reweighting arms to "fix" an SRM.**
  The missing users are not missing at random, so reweighting the ones you have cannot restore comparability.
- **Peeking at the primary metric and stopping on success.**
  Pre-register the horizon or use a sequential method; monitoring guardrails for harm is fine.
- **Reading the first week as the long-run effect.**
  Plot daily effects and new-user cohorts; extend or hold out when the effect trends.
- **User-level tests in two-sided marketplaces.**
  When supply or demand is shared, randomize markets or time slots, and analyze at that level.
- **Cluster designs analyzed at the user level.**
  Users within a cluster are correlated, so user-level standard errors are far too small.
- **Celebrating outliers.**
  Apply Twyman's law: check SRM, segments, the distribution of past effects, and replicate.

## Flashcards

#flashcards/ds/exp

What is a sample ratio mismatch and how do you test for it?
?
The observed split of units between arms differs from the planned split.
Test with a chi-square goodness-of-fit test against the planned ratio, flagging at a strict threshold such as $p < 0.001$.

Why does an SRM invalidate an experiment even when its metrics look sensible?
?
Something removed units non-randomly, so the logged arms are no longer comparable and metric differences mix the treatment effect with a selection effect.

How bad is peeking with 10 or 100 looks?
?
Stopping at the first $p < 0.05$ gives about a 19 percent false positive rate with 10 looks and 38 percent with 100, instead of 5 percent.

Distinguish a novelty effect from a primacy effect.
?
Novelty: an initial lift from curiosity that decays.
Primacy (change aversion): an initial drop from disrupted habits that recovers as users learn.

How can you detect a novelty effect?
?
Plot the daily treatment effect for a trend, and compare users who were new during the experiment with experienced users.

Why can a user-level A/B test overstate the effect in a marketplace?
?
Treated users take scarce supply from control users, so the comparison measures a competitive advantage, not the global effect of launching to everyone.

What is a switchback experiment?
?
Randomizing treatment over time slots within each market (on, off, on), so all units in a market share one condition at a time; it suits short-lived interference.

What is the effective sample size of a cluster-randomized experiment?
?
Roughly the number of clusters, not the number of users, because users within a cluster are correlated.

State Twyman's law and the first two checks it prompts.
?
Any figure that looks interesting or different is usually wrong.
Check SRM and logging volumes, then check whether the effect is consistent across days and segments.

Why does Bayesian shrinkage formalize Twyman's law?
?
With a prior based on past effects, an estimate far outside that range is pulled strongly toward zero; a $+6 \pm 2.5$ percent result with past effects of spread 1 percent has posterior mean 0.83 percent.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md).
- Next: [Sequential Testing and Always-Valid Inference](06-Sequential-Testing-and-Always-Valid-Inference.md) for the fix to peeking, and [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) for SUTVA.
- Related: [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) for trust guardrails and [Marketing Analytics](../15-Applied-Domains/08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md) for geo experiments, a cluster design.
- Practice: [Case Study: A/B Test Analysis](../19-Projects-and-Case-Studies/03-Case-Study-AB-Test-Analysis.md) and the [Experimentation Problem Set](13-Experimentation-Problem-Set.md).
- In The-Quant-Prep: [Martingales and Optional Stopping](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/12-Martingales-and-Optional-Stopping.md) for why stopping rules matter, and [Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) for normal-normal shrinkage.
- In The-Distinguished-Engineer: [Progressive Delivery and Feature Flags](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Progressive-Delivery-Rollbacks-and-Feature-Flags.md), where assignment and ramp bugs that cause SRM originate.
- Labs: [Experimental Design simulation exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020): chapter 3 (Twyman's law), 21 (SRM and trust guardrails), 22 (leakage and interference) and 23 (long-term effects).
- Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer and Dmitriev, "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners", KDD (2019).
- Johari, Koomen, Pekelis and Walsh, "Peeking at A/B Tests: Why it matters, and what to do about it", KDD (2017).
- Armitage, McPherson and Rowe, "Repeated significance tests on accumulating data", *Journal of the Royal Statistical Society A* 132 (1969).
- Blake and Coey, "Why marketplace experimentation is harder than it seems: the role of test-control interference", ACM EC (2014).
- Hohnhold, O'Brien and Tang, "Focusing on the Long-term: It's Good for Users and Business", KDD (2015).
- Bojinov, Simchi-Levi and Zhao, "Design and Analysis of Switchback Experiments", *Management Science* (2023).
