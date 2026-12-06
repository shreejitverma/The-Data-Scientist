---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [power-sample-size-and-mde, experiment-pitfalls-srm-peeking-novelty-and-interference]
est_hours: 4
sources: [Jennison and Turnbull - Group Sequential Methods with Applications to Clinical Trials - Chapman and Hall 2000, Pocock - Group sequential methods in the design and analysis of clinical trials - Biometrika 1977, O'Brien and Fleming - A multiple testing procedure for clinical trials - Biometrics 1979, Lan and DeMets - Discrete sequential boundaries for clinical trials - Biometrika 1983, Johari Koomen Pekelis and Walsh - Always valid inference - continuous monitoring of A/B tests - Operations Research 2022, Howard Ramdas McAuliffe and Sekhon - Time-uniform nonparametric nonasymptotic confidence sequences - Annals of Statistics 2021]
---

# Sequential Testing and Always-Valid Inference

Teams want to look at experiments while they run: to stop a harmful change early, to ship a clear win sooner, or simply because the dashboard is there.
Sequential methods make looking legitimate by spending the false positive budget across looks, instead of pretending each look is the only one.

## TL;DR

- Group sequential designs fix a few interim looks in advance and use stricter thresholds at each one; with five looks, Pocock uses $|z| \ge 2.413$ every time and O'Brien-Fleming uses 4.56, 3.23, 2.63, 2.28 and 2.04.
- O'Brien-Fleming barely costs anything at the end (final threshold 2.04 against 1.96; 2.8 percent more maximum sample) while stopping early when the effect is large.
- Alpha-spending functions (Lan and DeMets) let the number and timing of looks be flexible: you spend a pre-chosen cumulative share of $\alpha$ by each information fraction.
- Always-valid inference (mSPRT, confidence sequences) allows monitoring after every observation: false positive rate 1.65 percent in our simulation, against 47.5 percent for naive continuous peeking.
- The price of continuous monitoring is power at a fixed sample size (52.6 percent against 79.9 percent at the fixed-horizon size); the payoff is early stopping when the effect is large (median stop at 28 percent of the sample for twice the planned effect).

## Learning objectives

- Explain why repeated looks need adjusted thresholds and what "spending alpha" means.
- Compute Pocock and O'Brien-Fleming boundaries and their nominal p-value thresholds.
- Compare designs by size, power, maximum sample size and expected sample size.
- Use the Lan-DeMets alpha-spending approach when look times are not fixed.
- Explain the mixture sequential probability ratio test and why its p-values are valid at any stopping time.

## Core concepts

### The problem: one budget, many looks

A fixed-horizon test spends its whole 5 percent false positive budget at the single planned analysis.
Each extra look is another chance to cross 1.96 by luck; [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) shows 10 looks give 19 percent.
Sequential designs keep the total at 5 percent by raising the bar at each look:

$$
P_{H_0}\left(\bigcup_{k=1}^{K} \{|Z_k| \ge b_k\}\right) = \alpha .
$$

The look statistics are strongly correlated: with equally spaced looks, $\operatorname{corr}(Z_j, Z_k) = \sqrt{t_j/t_k}$ for $j \le k$, where $t_k$ is the information fraction (the share of the maximum sample observed so far).
That correlation is why the adjustment is milder than Bonferroni's $\alpha/K$.

> [!tip] Intuition
> Think of the $z$ statistic as a random walk scaled by $\sqrt n$.
> Under the null it wanders; a sequential boundary is a fence placed far enough out that the walk escapes only 5 percent of the time over the whole journey.

### Group sequential boundaries

| Design | Boundary shape | Character |
| :--- | :--- | :--- |
| Pocock (1977) | Constant $b_k = c_P$ | Easy to stop early; pays at the end with a stricter final threshold |
| O'Brien-Fleming (1979) | $b_k = c_{OF}/\sqrt{t_k}$ | Nearly impossible to stop very early; final threshold close to 1.96 |

O'Brien-Fleming is the default in practice: an early stop needs overwhelming evidence (protecting against early noise and novelty effects), and if the experiment runs to the end, its analysis is almost the same as the fixed-horizon one.

The boundaries come from the joint normal distribution of $(Z_1, \dots, Z_K)$.
They are computed by recursive numerical integration of the score process (Armitage, McPherson and Rowe), which is what the example code does; in production use a validated package (R `gsDesign` or `rpact`).

```mermaid
flowchart TD
    A[Need to look before the end?] -- no --> B[Fixed-horizon test, analyze once]
    A -- yes --> C{Can you fix the number and timing of looks?}
    C -- yes --> D[Group sequential: O'Brien-Fleming boundaries]
    C -- roughly --> E[Lan-DeMets alpha spending, OBF-type]
    C -- no, monitor continuously --> F[mSPRT or confidence sequences]
    D --> G[Inflate max sample slightly to keep power]
    E --> G
    F --> H[Accept lower power at a fixed n, earlier stops for big effects]
```

### Alpha spending

Group sequential designs need the looks fixed in advance.
Lan and DeMets (1983) generalized them: choose a spending function $\alpha(t)$, increasing from $\alpha(0) = 0$ to $\alpha(1) = \alpha$, and at each look, whenever it happens, set the boundary so that the cumulative probability of having crossed equals $\alpha(t_k)$.

- **O'Brien-Fleming type**: $\alpha(t) = 2 - 2\Phi(z_{1-\alpha/2}/\sqrt t)$, which spends almost nothing early.
- **Pocock type**: $\alpha(t) = \alpha \ln(1 + (e-1)t)$, which spends roughly evenly.

Here $\alpha(t)$ is the total two-sided alpha, shared by the upper and lower boundaries of a symmetric test.
Packages such as `gsDesign` and `rpact` instead apply the spending function to the one-sided $\alpha/2$ on each side, replacing $z_{1-\alpha/2}$ with $z_{1-\alpha/4}$; for the O'Brien-Fleming type this spends less early and more at the last look, so the boundaries differ, as Example 3 shows.

You may add or move looks, as long as the decision to look does not depend on the data seen so far.

### Always-valid inference

Group sequential methods still assume a planned maximum and a handful of looks.
For dashboards that update continuously, we need p-values that remain valid at any data-dependent stopping time.

The sequential probability ratio test (Wald 1945) compares the likelihood under an alternative $\delta$ with the null.
The likelihood ratio $\Lambda_n$ is a nonnegative martingale with mean 1 under $H_0$, so by Ville's inequality

$$
P_{H_0}\left(\sup_n \Lambda_n \ge 1/\alpha\right) \le \alpha .
$$

Rejecting the first time $\Lambda_n \ge 1/\alpha$ therefore controls the false positive rate no matter how often you look or when you stop.
Optional stopping and maximal inequalities for martingales are developed in [The-Quant-Prep: Martingales and Optional Stopping](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/12-Martingales-and-Optional-Stopping.md).

The plain SPRT needs a single alternative $\delta$, which we do not know.
The **mixture SPRT** (mSPRT; Robbins 1970, applied to A/B testing by Johari, Koomen, Pekelis and Walsh) averages the likelihood ratio over a prior $\delta \sim N(0, \tau^2)$.
For paired differences with variance $V$ and running mean $\bar d_n$:

$$
\Lambda_n = \sqrt{\frac{V}{V + n\tau^2}} \exp\left(\frac{n^2 \tau^2 \bar d_n^2}{2V(V + n\tau^2)}\right) .
$$

The always-valid p-value is $p_n = \min(1, 1/\max_{m \le n}\Lambda_m)$, which can only decrease over time.
Inverting the test gives a **confidence sequence**: intervals that contain the true effect at all times simultaneously with probability $1-\alpha$ (Howard, Ramdas, McAuliffe and Sekhon 2021).
The mixing scale $\tau$ should match the effects you expect; a badly chosen $\tau$ costs power but never validity.

> [!warning] What sequential methods do not fix
> They control the false positive rate across looks; they do not fix novelty effects, day-of-week cycles or sample ratio mismatch.
> A test that stops on day two has seen two days of behavior; many teams therefore impose a minimum duration of one week even with always-valid inference.

### Choosing an approach

| Approach | Looks | Power at the fixed-horizon $n$ | Early stopping | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| Fixed horizon | 1 | Full | None | Most product tests |
| O'Brien-Fleming | A few, planned | Nearly full | For large effects | Long or costly tests |
| Pocock | A few, planned | Noticeably lower | Often | When early stops matter most |
| mSPRT or confidence sequences | Any time | Much lower | For large effects | Continuous dashboards, guardrails |

## Worked examples

All numbers below are computed in [code/sequential_testing_and_always_valid_inference.py](code/sequential_testing_and_always_valid_inference.py), by recursive numerical integration checked against simulation.

### Example 1: boundaries for five equally spaced looks

At two-sided $\alpha = 0.05$:

| Look | 1 | 2 | 3 | 4 | 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pocock $\lvert z \rvert$ boundary | 2.413 | 2.413 | 2.413 | 2.413 | 2.413 |
| O'Brien-Fleming $\lvert z \rvert$ boundary | 4.562 | 3.226 | 2.634 | 2.281 | 2.040 |
| O'Brien-Fleming nominal p-value threshold | 0.0000 | 0.0013 | 0.0084 | 0.0226 | 0.0413 |

Pocock's constant corresponds to a nominal $p < 0.0158$ at every look.
These match the published constants (2.413 and 2.040) in Jennison and Turnbull's tables.

### Example 2: size, power and sample size

Take the effect that gives a fixed-horizon test 80 percent power at sample size $n$, and run each design with the same maximum $n$:

| Design | Size | Power | $E[n]/n$ under $H_0$ | $E[n]/n$ under $H_1$ |
| :--- | :--- | :--- | :--- | :--- |
| Fixed horizon | 0.0500 | 0.800 | 1.000 | 1.000 |
| Pocock | 0.0500 | 0.709 | 0.975 | 0.707 |
| O'Brien-Fleming | 0.0500 | 0.789 | 0.993 | 0.801 |

Both sequential designs hold the 5 percent size exactly.
To restore 80 percent power, the maximum sample must grow: by 2.8 percent for O'Brien-Fleming and 22.8 percent for Pocock.
After that inflation, the expected sample under the alternative is 0.818 of the fixed-horizon size for O'Brien-Fleming and 0.799 for Pocock.
Simulating 200,000 O'Brien-Fleming experiments gives rejection rates of 0.0504 under the null and 0.7874 under the alternative, against exact values of 0.0500 and 0.7888.

### Example 3: alpha spending

Cumulative alpha spent by each of five equally spaced looks:

| Look | 1 | 2 | 3 | 4 | 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| O'Brien-Fleming type | 0.00001 | 0.00194 | 0.0114 | 0.02843 | 0.05 |
| Pocock type | 0.0148 | 0.0262 | 0.0354 | 0.0432 | 0.05 |

The table spends the total two-sided $\alpha$, split equally between the two boundaries.
With that convention the OBF-type spending function gives boundaries of about 4.383, 3.100, 2.553, 2.254 and 2.064: close to the classical O'Brien-Fleming ones, but computable for any look schedule.
Spending $\alpha/2$ per side with the same function, the convention of `gsDesign` and `rpact`, gives about 4.877, 3.357, 2.680, 2.290 and 2.031 instead; both designs have size 5 percent.

### Example 4: continuous monitoring with mSPRT

Units arrive in treatment-control pairs, each difference with variance 2.
The planned effect $\delta = 0.0396$ gives a fixed-horizon test with 10,000 pairs 80 percent power; the mSPRT uses $\tau = \delta$.
Each of 2,000 simulated experiments is checked after every pair.

- **Under the null**: the mSPRT rejects in 1.65 percent of experiments (33 of 2,000), below its 5 percent guarantee; a naive $z$ test checked after every pair from the 100th onward rejects in 47.5 percent.
- **Under the planned effect**: by 10,000 pairs, the mSPRT has rejected in 52.6 percent of experiments against 79.9 percent for the fixed-horizon test; the experiments that do reject stop at a median of 59 percent of the 10,000.
- **Under twice the planned effect**: the mSPRT rejects in 99.45 percent of experiments, at a median of 28 percent of the fixed-horizon sample.

The guarantee is conservative (1.65 percent, not 5), which is part of why power suffers; continuous monitoring is most valuable when effects are often much larger than planned, or for guardrails where early detection of harm matters more than power.

## Pitfalls

- **Calling any look-adjusted dashboard "sequential".**
  The thresholds must come from a design (boundaries or a spending function) fixed before the data, or from an always-valid statistic.
- **Choosing look times based on the data.**
  Alpha spending allows flexible timing only if the decision to look is not driven by how the results look.
- **Ignoring the power cost.**
  Plan the maximum sample with the inflation factor; a Pocock design run at the fixed-horizon sample loses about 9 points of power.
- **Reporting the naive estimate after an early stop.**
  Stopping when the estimate is large biases it upward; report a bias-adjusted estimate or the confidence sequence, and expect shrinkage on replication.
- **Stopping on day two with an always-valid p-value.**
  Validity is about chance, not about representativeness; keep a minimum duration that covers weekly cycles.
- **A mixing scale far from realistic effects.**
  It does not break validity, but it can make the mSPRT very slow to reject; set $\tau$ from the distribution of past effects.

## Flashcards

#flashcards/ds/exp

Why do repeated looks need stricter thresholds?
?
Each look is another chance for the null to cross the boundary by luck; with 10 looks at 1.96 the false positive rate is about 19 percent.

State the Pocock and O'Brien-Fleming boundaries for five looks at alpha 0.05.
?
Pocock: $|z| \ge 2.413$ at every look.
O'Brien-Fleming: 4.56, 3.23, 2.63, 2.28 and 2.04.

Why is O'Brien-Fleming the usual default?
?
It almost never stops on early noise, and its final threshold (2.04) is close to the fixed-horizon 1.96, so it needs only about 3 percent more maximum sample.

What does an alpha-spending function do?
?
It fixes the cumulative share of alpha spent by each information fraction, so boundaries can be computed for looks at any times, provided the timing does not depend on the data.

What is the correlation between look statistics $Z_j$ and $Z_k$?
?
$\sqrt{t_j/t_k}$ for $j \le k$, where $t$ is the information fraction; the high correlation is why sequential corrections are milder than Bonferroni.

What makes an mSPRT p-value valid at any stopping time?
?
The mixture likelihood ratio is a nonnegative martingale with mean 1 under the null, so Ville's inequality bounds the probability it ever exceeds $1/\alpha$ by $\alpha$.

What is a confidence sequence?
?
A sequence of intervals that covers the true effect at all times simultaneously with probability $1-\alpha$, obtained by inverting an always-valid test.

What is the main cost of always-valid inference?
?
Lower power at a fixed sample size; in the example, 52.6 percent against 79.9 percent for the fixed-horizon test at the same 10,000 pairs.

Why is an estimate from an experiment that stopped early biased?
?
Stopping happens when the estimate is unusually large, so conditional on stopping, estimates overstate the effect.

## Connections

- Before this: [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) and [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) for peeking.
- Next: [Multi-Armed Bandits](07-Multi-Armed-Bandits.md), which trade inference for reward when stopping and allocation are adaptive.
- Related: [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md) for Bayesian monitoring, and [Time Series Anomaly and Change Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md) for CUSUM, a close cousin of the SPRT.
- In The-Quant-Prep: [Martingales and Optional Stopping](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/12-Martingales-and-Optional-Stopping.md) for the theory behind always-valid tests, and [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for family-wise error.
- Labs: [Experimental Design simulation exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Jennison and Turnbull, *Group Sequential Methods with Applications to Clinical Trials* (Chapman and Hall/CRC, 2000): the standard reference, with tables of constants and inflation factors.
- Pocock, "Group sequential methods in the design and analysis of clinical trials", *Biometrika* 64 (1977).
- O'Brien and Fleming, "A multiple testing procedure for clinical trials", *Biometrics* 35 (1979).
- Lan and DeMets, "Discrete sequential boundaries for clinical trials", *Biometrika* 70 (1983).
- Johari, Koomen, Pekelis and Walsh, "Always Valid Inference: Continuous Monitoring of A/B Tests", *Operations Research* 70 (2022), and the KDD 2017 paper "Peeking at A/B Tests".
- Howard, Ramdas, McAuliffe and Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences", *Annals of Statistics* 49 (2021).
- Wald, "Sequential tests of statistical hypotheses", *Annals of Mathematical Statistics* 16 (1945).
