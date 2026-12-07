---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [ab-testing-fundamentals-and-design]
est_hours: 3
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 17, van Belle - Statistical Rules of Thumb 2nd ed 2008 ch 2, Cohen - Statistical Power Analysis for the Behavioral Sciences 2nd ed 1988, Fleiss Levin and Paik - Statistical Methods for Rates and Proportions 3rd ed 2003 ch 4, https://www.statsmodels.org/stable/stats.html#power-and-sample-size-calculations]
---

# Power, Sample Size and MDE

Power is the probability that an experiment detects an effect of a given size, and the sample size is what buys it.
Planning power before launch is what separates an experiment that can answer its question from one that can only produce noise.

## TL;DR

- Per-arm sample size for a two-sided test is $n = 2\sigma^2 (z_{1-\alpha/2} + z_{1-\beta})^2 / \delta^2$; at 5 percent significance and 80 percent power this is about $16\sigma^2/\delta^2$.
- For a conversion rate, $\sigma^2 = p(1-p)$: detecting a 5 percent relative lift on a 10 percent baseline needs 57,763 users per arm.
- Sample size scales with $1/\delta^2$: halving the minimum detectable effect (MDE) roughly quadruples the sample.
- With fixed traffic, the MDE shrinks only with the square root of duration: 6.4 percent after one week, 3.2 percent after four in our example.
- Unequal splits waste power: a 90/10 split needs 2.78 times the total traffic of a 50/50 split for the same power.
- Check any power calculation by simulation; it also handles skewed metrics, clustering and custom analyses that formulas do not.

## Learning objectives

- Derive the sample-size formula for a difference in means and in proportions from the sampling distribution under $H_0$ and $H_1$.
- Compute the sample size, the MDE and the experiment duration for a planned test.
- Verify a power calculation by Monte Carlo simulation.
- Quantify the cost of unequal allocation and choose a split for several treatments sharing one control.
- Explain why an underpowered experiment is worse than no experiment.

## Core concepts

### What power is

Fix a significance level $\alpha$ (the false positive rate under no effect).
Power is the probability of rejecting $H_0$ when the true effect is $\delta$:

$$
\text{power}(\delta) = P(\text{reject } H_0 \mid \text{true effect} = \delta) = 1 - \beta .
$$

It is a function of the effect, not a single number; "80 percent power" always means "at the MDE".
The minimum detectable effect is the smallest true effect the experiment detects with the planned power, usually 80 percent.

> [!tip] Intuition
> The test draws a line at $z_{1-\alpha/2}$ standard errors from zero.
> Power is the share of the sampling distribution under the alternative that lands beyond that line.
> To get 80 percent of it beyond the line, the alternative must sit $z_{1-\alpha/2} + z_{0.8} = 1.96 + 0.84 = 2.80$ standard errors from zero.

The general testing framework (type I and II errors, the Neyman-Pearson view) is in [The-Quant-Prep: Hypothesis Testing](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md); here we turn it into a planning tool.

### Deriving the sample size

Compare two arms with $n$ units each and per-unit standard deviation $\sigma$.
The estimate $\hat\delta = \bar Y_T - \bar Y_C$ is approximately normal with standard error $\text{SE} = \sigma\sqrt{2/n}$.

1. A two-sided test rejects when $|\hat\delta| > z_{1-\alpha/2}\,\text{SE}$.
2. Under the alternative, $\hat\delta \sim N(\delta, \text{SE}^2)$, so ignoring the negligible far tail,
   $\text{power} = \Phi\!\left(\frac{\delta}{\text{SE}} - z_{1-\alpha/2}\right)$.
3. Setting this to $1-\beta$ gives $\delta / \text{SE} = z_{1-\alpha/2} + z_{1-\beta}$.
4. Substituting $\text{SE} = \sigma\sqrt{2/n}$ and solving:

$$
n = \frac{2\sigma^2 (z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} .
$$

With $\alpha = 0.05$ and power 0.8, $2(1.96 + 0.84)^2 = 15.7$, which gives the rule of thumb $n \approx 16\sigma^2/\delta^2$ per arm (van Belle).
Read it as: the sample size depends only on the signal-to-noise ratio $\delta/\sigma$, squared.

For proportions, the variance differs under the null and the alternative, so the more exact version uses the pooled rate $\bar p$ for the critical value and the two arm rates for the power:

$$
n = \frac{\left(z_{1-\alpha/2}\sqrt{2\bar p(1-\bar p)} + z_{1-\beta}\sqrt{p_1(1-p_1) + p_2(1-p_2)}\right)^2}{(p_2 - p_1)^2} .
$$

### The MDE for a fixed sample

Product teams usually know how much traffic they have, not the effect.
Inverting the formula gives the MDE:

$$
\text{MDE} = (z_{1-\alpha/2} + z_{1-\beta})\,\sigma\sqrt{\frac{1}{n_T} + \frac{1}{n_C}} .
$$

Compare it with the effect the change can plausibly have and the effect that would matter to the business.
If the MDE is a 10 percent lift and good changes typically move the metric 1 to 2 percent, the experiment cannot answer the question; change the metric, the population or the variance before running it.

### Levers that change the sample size

| Lever | Effect on $n$ | Cost |
| :--- | :--- | :--- |
| Larger MDE | $n \propto 1/\delta^2$ | Miss smaller real effects |
| Lower variance (CUPED, trimming, a more sensitive metric) | $n \propto \sigma^2$ | Analysis complexity; see [CUPED](04-Variance-Reduction-CUPED-and-Stratification.md) |
| Higher $\alpha$ or lower power | Smaller $z$ terms | More false positives or misses |
| Balanced split | Minimizes $1/n_T + 1/n_C$ for fixed total | Exposes more users to an untested change |
| Triggered analysis (only users who could be affected) | Larger effect per analyzed unit | Must log the trigger in both arms |

### Duration planning

Turn the sample size into days with the eligible daily traffic, then round up to whole weeks.

- **Whole weeks** average over day-of-week cycles; a Tuesday-to-Thursday test describes weekday users only.
- **Novelty and learning effects** need time to wash out; see [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Returning users** make user counts grow sublinearly with days: week two adds fewer new users than week one, so estimate unique users from historical logs, not $\text{days} \times \text{daily users}$.
- **Diminishing returns**: since $\text{MDE} \propto 1/\sqrt{\text{days}}$, doubling duration only cuts the MDE by 29 percent.

### Unequal allocation

For a fixed total $N$ with a share $k$ in treatment, the variance of the difference is proportional to

$$
\frac{1}{kN} + \frac{1}{(1-k)N} = \frac{1}{N\,k(1-k)},
$$

which is smallest at $k = 1/2$.
A 90/10 split has $k(1-k) = 0.09$ against $0.25$, so it needs $0.25/0.09 = 2.78$ times as many users.
Unequal splits are still useful for risky launches (keep exposure small) or holdouts (keep a small control after launch), but budget the extra time.

With $K$ treatments sharing one control, each treatment-control comparison is most precise when the control gets $\sqrt{K}$ times as many units as each treatment.

```mermaid
flowchart TD
    A[Planning an experiment] --> B{Do you know the traffic or the target effect?}
    B -- target effect --> C[Compute n per arm from MDE, sigma, alpha, power]
    C --> D[Convert n to days using unique eligible users]
    B -- traffic --> E[Compute the MDE for the available n]
    E --> F{Is the MDE smaller than plausible effects?}
    F -- no --> G[Reduce variance, change metric or population, or do not run]
    F -- yes --> D
    D --> H[Round up to whole weeks; check novelty window]
    H --> I[Verify by simulation if the metric is skewed or clustered]
```

### Why underpowered experiments are harmful

- **Missed effects**: at 30 percent power, a real improvement is missed (the null is not rejected) seven times in ten and the idea is dropped.
- **Exaggerated winners**: when an underpowered test does reach significance, its estimate must be large to clear the bar, so significant results overstate the effect (the "winner's curse", or type M error in Gelman and Carlin's terms).
- **Wrong signs**: with very low power, a significant estimate can even have the wrong sign (type S error).

Post-hoc "observed power" computed from the observed effect adds nothing: it is a one-to-one function of the p-value.

## Worked examples

All numbers below are computed in [code/power_sample_size_and_mde.py](code/power_sample_size_and_mde.py).

### Example 1: a conversion test

Baseline conversion is 10 percent; the team wants to detect a 5 percent relative lift (to 10.5 percent, $\delta = 0.005$) at $\alpha = 0.05$ two-sided with 80 percent power.

- The proportions formula gives **57,763 users per arm**.
- The rule of 16 with $\sigma^2 = 0.1 \times 0.9$ gives 57,600, within 0.3 percent.
- statsmodels `NormalIndPower` with Cohen's $h$ (an arcsine effect size) gives about 57,756.
- Simulating 20,000 experiments at $n = 57{,}763$ with the pooled $z$ test rejects in 79.8 percent of them, within Monte Carlo error (0.28 points) of the planned 80 percent.
- Detecting a 2.5 percent lift instead needs 228,555 per arm, 3.96 times as many.

![Power as a function of the true lift for three sample sizes](assets/power-curves.png)

### Example 2: a skewed continuous metric

Minutes of use per user have mean 10 and standard deviation 8, and are right-skewed.
To detect a $+0.2$ minute shift (2 percent), the formula gives $n = 2 \cdot 8^2 (1.95996 + 0.84162)^2 / 0.2^2 = $ **25,117 per arm**, and `tt_ind_solve_power` agrees.
Rounding the multiplier to 2.80 first would give 25,088, so keep the unrounded quantiles when computing $n$.
Simulating 1,000 experiments with gamma-distributed minutes and a $z$ test on the Welch (unequal-variance) statistic gives 79.5 percent power.
At this sample size the central limit theorem has made the mean nearly normal, so the formula holds despite the skew; for much heavier tails (revenue with whales), check by simulation and consider capping or a log transform.

### Example 3: duration and the MDE

10,000 eligible users arrive per day, split 50/50.

- Example 1 needs $2 \times 57{,}763 = 115{,}526$ users, or 11.6 days, which rounds up to **2 weeks**, giving 70,000 users per arm.
- At 70,000 per arm, the MDE is 0.0045 absolute, a 4.5 percent relative lift.
- The relative MDE by duration: 6.4 percent after 1 week, 4.5 percent after 2, 3.2 percent after 4 and 2.2 percent after 8.
  Going from 4 weeks to 8 buys little and delays every downstream decision; it would be better to find a lower-variance metric.

### Example 4: the price of a 90/10 split

The same 140,000 users split 50/50 give 87.0 percent power at a 5 percent lift.
Split 90/10 (14,000 in treatment), the power falls to 46.4 percent.
To reach the planned 80 percent power instead, the 90/10 design needs $25/9 \approx 2.78$ times the 115,526 users of Example 1's 50/50 design, 320,906 users after rounding up.
At that size the 90/10 split has 80.3 percent power, so the variance ratio is a good guide even though the two arms' variances differ slightly.
With four treatments sharing one control, the square-root rule gives the control a third of the traffic and each treatment a sixth.

## Pitfalls

- **Computing power from the hoped-for effect instead of a realistic one.**
  Base the MDE on the distribution of past experiment results and on what is worth shipping, not on optimism.
- **Using the wrong variance.**
  For ratio metrics, clustered units or per-session metrics with user randomization, the naive variance is too small; use the delta method from [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) or simulate from historical data.
- **Ignoring multiple arms and metrics.**
  A Bonferroni-corrected $\alpha$ for several comparisons raises the sample size; plan with the corrected level.
- **Counting user-days as users.**
  Returning users make the number of unique units grow slower than the calendar; estimate it from logs.
- **Post-hoc power.**
  "The test had 20 percent observed power" restates the p-value; report the confidence interval instead.
- **Stopping early when the sample size looks "enough".**
  The plan fixes the horizon; looking repeatedly needs a [sequential design](06-Sequential-Testing-and-Always-Valid-Inference.md).

## Flashcards

#flashcards/ds/exp

State the per-arm sample size formula for comparing two means.
?
$n = 2\sigma^2 (z_{1-\alpha/2} + z_{1-\beta})^2/\delta^2$, about $16\sigma^2/\delta^2$ at 5 percent significance and 80 percent power.

Where does the rule of 16 come from?
?
$2(z_{0.975} + z_{0.8})^2 = 2(1.96 + 0.84)^2 = 15.7 \approx 16$.

How does the sample size change if you halve the MDE?
?
It roughly quadruples, because $n \propto 1/\delta^2$.

How does the MDE change if you double the duration of a test?
?
It falls by a factor of $\sqrt 2$, about 29 percent, because the MDE scales with $1/\sqrt n$.

Why does a 90/10 split need more traffic than 50/50?
?
The variance of the difference is proportional to $1/(k(1-k))$, which is 11.1 at $k = 0.1$ and 4 at $k = 0.5$, so it needs 2.78 times the total.

With $K$ treatments sharing a control, how big should the control be?
?
$\sqrt K$ times each treatment arm, so with four treatments the control gets a third of the traffic.

Why is a significant result from an underpowered test likely exaggerated?
?
Only estimates far from zero clear the significance bar when the standard error is large, so the significant ones overstate the true effect (the winner's curse or type M error).

What is wrong with post-hoc observed power?
?
It is a one-to-one function of the p-value, so it adds no information; report the confidence interval instead.

Why should test durations be whole weeks?
?
Behavior differs by day of week, so partial weeks over-represent some days and the estimate does not describe the average user.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md).
- Next: [Metrics for Experiments](03-Metrics-for-Experiments-Guardrails-and-OEC.md) for the variance of ratio metrics and [Variance Reduction with CUPED](04-Variance-Reduction-CUPED-and-Stratification.md) to shrink the required sample.
- Related: [Sequential Testing](06-Sequential-Testing-and-Always-Valid-Inference.md) when the horizon cannot be fixed, and [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md) for choosing a meaningful MDE.
- Practice: [Experimentation Problem Set](13-Experimentation-Problem-Set.md).
- In The-Quant-Prep: [Hypothesis Testing](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for power theory and [Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md) for the same calculation applied to proving a trading edge.
- Labs: [Experimental Design exercises: baseline, minimum detectable effect and simulation](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020), chapter 17 on the statistics behind experiments, including power.
- van Belle, *Statistical Rules of Thumb*, 2nd ed. (Wiley, 2008), chapter 2: the rule of 16 and its relatives.
- Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. (1988): effect sizes and power tables, including the arcsine $h$.
- Gelman and Carlin, "Beyond power calculations: assessing type S (sign) and type M (magnitude) errors", *Perspectives on Psychological Science* 9 (2014).
- Fleiss, Levin and Paik, *Statistical Methods for Rates and Proportions*, 3rd ed. (Wiley, 2003), chapter 4: sample sizes for comparing proportions.
- [statsmodels: power and sample size calculations](https://www.statsmodels.org/stable/stats.html#power-and-sample-size-calculations).
