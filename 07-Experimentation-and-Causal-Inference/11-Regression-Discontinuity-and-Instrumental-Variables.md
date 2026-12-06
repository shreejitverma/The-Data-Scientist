---
type: concept
level: advanced
track: [product, analyst]
status: solid
prereqs: [causal-inference-foundations-potential-outcomes-and-dags, difference-in-differences-and-synthetic-control]
est_hours: 5
sources: [Imbens and Lemieux - Regression discontinuity designs - a guide to practice - Journal of Econometrics 2008, Lee and Lemieux - Regression discontinuity designs in economics - Journal of Economic Literature 2010, Cattaneo Idrobo and Titiunik - A Practical Introduction to Regression Discontinuity Designs - Cambridge Elements 2020, Gelman and Imbens - Why high-order polynomials should not be used in regression discontinuity designs - JBES 2019, Angrist Imbens and Rubin - Identification of causal effects using instrumental variables - JASA 1996, Staiger and Stock - Instrumental variables regression with weak instruments - Econometrica 1997, Angrist and Pischke - Mostly Harmless Econometrics 2009 ch 4 and 6]
---

# Regression Discontinuity and Instrumental Variables

Regression discontinuity and instrumental variables find randomness hidden inside non-random processes.
A threshold rule (free shipping above 50 dollars, a credit score cutoff) or a random nudge (an email that encourages a feature) creates comparisons that are as good as an experiment for a specific group of units.

## TL;DR

- Sharp regression discontinuity (RD): when treatment switches on at a cutoff of a running variable, the jump in the outcome at the cutoff is the causal effect for units at the cutoff.
- Estimate it with local linear regression on each side within a bandwidth $h$: small $h$ has little bias and much variance; in our simulation $h = 1$ was biased by 0.16 and its 95 percent intervals covered only 39 percent of the time.
- Fuzzy RD and instrumental variables (IV) divide the jump in the outcome by the jump in treatment take-up; the result is the local average treatment effect (LATE) for compliers.
- With an encouragement design, OLS of the outcome on usage gave 6.76 (confounded), 2SLS gave 2.04, the compliers' true effect was 2.00, and the population ATE was 2.35: IV answers a narrower question.
- Weak instruments bias 2SLS toward OLS and break its confidence intervals; check the first-stage F statistic (at least 10, ideally much higher).

## Learning objectives

- Recognize sharp and fuzzy RD designs in product and policy settings.
- Estimate an RD effect with local linear regression and explain the bandwidth trade-off.
- Test for manipulation of the running variable and for covariate balance at the cutoff.
- State the IV assumptions (relevance, independence, exclusion, monotonicity) and compute the Wald and 2SLS estimators.
- Interpret LATE, and diagnose weak instruments.

## Core concepts

### Sharp regression discontinuity

A running variable $X$ (a score, a distance, a date) determines treatment by a rule $T = \mathbb{1}[X \ge c]$.
Units just above and just below the cutoff are nearly identical, except that one group is treated.
If the potential outcomes are continuous in $X$ at $c$, any jump in $E[Y \mid X = x]$ at $c$ is the treatment:

$$
\tau_{RD} = \lim_{x \downarrow c} E[Y \mid X = x] - \lim_{x \uparrow c} E[Y \mid X = x] = E[Y(1) - Y(0) \mid X = c] .
$$

It is a local effect, for units at the cutoff, which is often exactly the policy question: "should we move the free-shipping threshold?"

![Binned means and local linear fits around a sharp discontinuity](assets/regression-discontinuity.png)

> [!tip] Intuition
> Students who scored 79.9 and 80.1 on an entrance exam are equally able; only one of them got into the program.
> Compare them, and you have a tiny randomized experiment at the cutoff.

### Estimation: local linear regression

Fit a separate linear regression on each side of the cutoff using only observations within a bandwidth $h$, usually with a triangular kernel that weights points near the cutoff more, and take the difference of the two intercepts at $c$.

- **Bandwidth**: wider uses more data (lower variance) but relies on the linear approximation farther from the cutoff (higher bias).
  Data-driven choices (Imbens-Kalyanaraman, Calonico-Cattaneo-Titiunik) balance the two; report results for several bandwidths.
- **Not global polynomials**: high-order polynomials fit over the whole range give noisy, misleading estimates at the boundary (Gelman and Imbens 2019).
- **Robust inference**: MSE-optimal bandwidths leave bias of the same order as the standard error; Calonico, Cattaneo and Titiunik (2014) correct for it.
  In practice use `rdrobust` (R, Stata, Python), which is not installed here.

### Validity checks

1. **No manipulation**: if units can push themselves over the cutoff, those just above differ from those just below.
   Test for a jump in the density of $X$ at $c$ (McCrary 2008; Cattaneo, Jansson and Ma's `rddensity`).
2. **Covariate balance**: pre-treatment covariates should not jump at the cutoff.
3. **Placebo cutoffs**: estimating at fake cutoffs should give zero.
4. **No other treatment at the same cutoff**: if 65 triggers both a pension and a discount, RD cannot separate them.

### Fuzzy regression discontinuity

Often crossing the cutoff only changes the probability of treatment: above a credit score, a loan offer becomes likely but not certain.
The jump in the outcome is then diluted by the jump in take-up, and the effect of treatment itself is the ratio:

$$
\tau_{FRD} = \frac{\text{jump in } E[Y \mid X] \text{ at } c}{\text{jump in } E[T \mid X] \text{ at } c} .
$$

This is an instrumental variables estimator with "above the cutoff" as the instrument.

### Instrumental variables

An instrument $Z$ shifts treatment $T$ but affects the outcome only through $T$.
With confounding between $T$ and $Y$, $Z$ isolates the part of the variation in $T$ that is as good as random.

```mermaid
flowchart LR
    Z[Instrument Z: random email] --> T[Treatment T: feature use]
    U[Unobserved U: motivation] --> T
    U --> Y[Outcome Y: retention]
    T --> Y
```

Assumptions for a binary instrument (Angrist, Imbens and Rubin 1996):

| Assumption | Meaning | Testable? |
| :--- | :--- | :--- |
| Relevance | $Z$ changes $T$ | Yes: the first stage |
| Independence | $Z$ is as good as randomly assigned | Partly: balance on covariates |
| Exclusion | $Z$ affects $Y$ only through $T$ | No: argued from the design |
| Monotonicity | No defiers: nobody takes treatment because they were not encouraged | No: argued from the design |

Under these, the **Wald estimator**

$$
\hat\tau_{IV} = \frac{E[Y \mid Z=1] - E[Y \mid Z=0]}{E[T \mid Z=1] - E[T \mid Z=0]} = \frac{\text{ITT}}{\text{first stage}}
$$

identifies the local average treatment effect for **compliers**, the units whose treatment the instrument changes.
Always-takers and never-takers are not moved by the instrument, so the data say nothing about their effects.
With covariates or several instruments, the same estimator is two-stage least squares (2SLS): regress $T$ on $Z$ (first stage), then $Y$ on the fitted $\hat T$.
The second-stage OLS standard errors are wrong; use 2SLS standard errors from proper software.

> [!info] Randomized experiments with non-compliance are IV
> When an A/B test offers a feature but only some treated users adopt it, the intention-to-treat effect is the effect of the offer.
> Dividing it by the adoption gap gives the effect of adoption on compliers, assuming the offer does nothing for those who ignore it.

### Weak instruments

When the first stage is weak, the denominator of the Wald ratio is close to zero and noisy:

- 2SLS is biased toward OLS, and the bias grows as the first-stage F statistic falls.
- Its sampling distribution is far from normal, so Wald confidence intervals have the wrong coverage.

The classic rule is first-stage $F > 10$ (Staiger and Stock 1997); Lee, McCrary, Moreira and Porter (2022) show that a conventional 5 percent t-test needs $F > 104.7$ to have its nominal size.
With weak instruments, use the Anderson-Rubin test, which stays valid however weak the instrument.

```mermaid
flowchart TD
    A[Is there a threshold rule on a running variable?] -- yes --> B{Does crossing it fully determine treatment?}
    B -- yes --> C[Sharp RD: local linear, check density and covariates]
    B -- no --> D[Fuzzy RD: jump in outcome over jump in take-up]
    A -- no --> E{Is there a variable that shifts treatment as if at random?}
    E -- yes --> F{Exclusion plausible?}
    F -- yes --> G[IV or 2SLS, report first-stage F and LATE]
    F -- no --> H[Not a valid instrument]
    E -- no --> I[DiD, synthetic control or adjustment designs]
```

## Worked examples

All numbers below are computed in [code/regression_discontinuity_and_instrumental_variables.py](code/regression_discontinuity_and_instrumental_variables.py).

### Example 1: a sharp RD

4,000 users have a loyalty score uniformly spread on $[-1, 1]$; those at 0 or above get free shipping, which raises spend by 2.
Spend also depends on the score through a smooth cubic curve.

- Comparing everyone above with everyone below gives 3.12: it mixes the effect with the slope of the curve.
- A single global linear fit with a jump gives 2.33: the curve is not linear.
- Local linear regression within $h = 0.3$ gives 1.97 with standard error 0.13.

### Example 2: the bandwidth trade-off

500 samples of 4,000 users, local linear with a triangular kernel:

| Bandwidth $h$ | Bias | Standard deviation | 95 percent interval coverage |
| :--- | :--- | :--- | :--- |
| 0.1 | about $-0.006$ | about 0.233 | about 0.920 |
| 0.25 | about $+0.003$ | about 0.146 | about 0.926 |
| 0.5 | about $+0.020$ | about 0.103 | about 0.926 |
| 1.0 | about $+0.160$ | about 0.069 | about 0.392 |

Narrow bandwidths are nearly unbiased but noisy: the standard deviation at $h = 0.1$ is 2.26 times that at $h = 0.5$.
At $h = 1$ the linear fit spans the whole curve, the bias is more than twice the standard deviation, and nominal 95 percent intervals cover the truth 39 percent of the time.
Even the good bandwidths cover slightly less than 95 percent, and the small leftover bias is not why.
The heteroskedasticity-robust (HC0 sandwich) standard error averages 5 to 7 percent below the spread of the 500 estimates.
Only a small part of that gap is real: HC0 is biased downward in finite samples, but with hundreds of observations in each window the bias is small.
Most of it is Monte Carlo noise, because a standard deviation estimated from 500 samples is itself uncertain by about 3 percent, and a coverage rate by about 0.01.
Every bandwidth reuses the same seed, so the rows share their draws and their errors point the same way instead of averaging out.

### Example 3: manipulation at the threshold

Among 20,000 users, half of those within 0.05 below the threshold push themselves over it (for example, by adding a cheap item to reach free shipping).
Within 0.05 of the cutoff there are 272 users below and 761 above, where about equal counts are expected; a binomial test gives $p$ of order $10^{-54}$.
Those who moved are the most motivated users, so an RD on these data would confuse motivation with the effect of free shipping.

### Example 4: a fuzzy RD

Above the cutoff, take-up of an offer rises from 20 to 80 percent; taking it raises the outcome by 2.
Local linear estimates at $h = 0.3$ give a jump of 1.186 in the outcome and 0.606 in take-up.
Their ratio, 1.957, recovers the effect of taking the offer; the raw outcome jump alone understates it by about 40 percent because it averages over users who did not change behavior.

### Example 5: an encouragement design and LATE

50,000 users are randomly emailed about a feature.
20 percent always use it, 30 percent never do, and 50 percent (compliers) use it only if emailed.
Motivation drives both use and the outcome; the feature's effect is 6 for always-takers, 2 for compliers and 0.5 for never-takers.

- OLS of the outcome on use: 6.761, inflated by motivation.
- Intention to treat (effect of the email): 1.021; first stage (effect of the email on use): 0.501.
- Wald and 2SLS: $1.0210/0.5012 = 2.037$, standard error 0.084.
- True effects: compliers 2.00, ATE 2.345, ATT 3.786.

IV recovers the compliers' effect, not the ATE or the ATT.
If the business question is "what if we made everyone use the feature?", the IV answer is only a partial one.

### Example 6: weak instruments

True effect 1, strong confounding, $n = 1{,}000$, 2,000 simulations; OLS converges to 2.77 with the strong instrument and 2.92 with the weak one.

| First stage | Median first-stage F | Median 2SLS | Interquartile range | 95 percent coverage |
| :--- | :--- | :--- | :--- | :--- |
| Strong ($\pi = 0.3$) | about 86.5 | about 1.004 | about 0.84 to 1.13 | about 0.949 |
| Weak ($\pi = 0.05$) | about 2.4 | about 1.197 | about 0.13 to 1.74 | about 0.874 |

With a weak instrument, the median estimate is pulled toward OLS, the interquartile range is more than five times wider, and the nominal 95 percent interval covers 87 percent of the time.

## Pitfalls

- **Global high-order polynomials in RD.**
  They overfit far from the cutoff and produce erratic boundary estimates; use local linear regression with a sensible bandwidth.
- **Reporting one bandwidth.**
  Show estimates over a range of bandwidths; a result that exists at only one bandwidth is fragile.
- **Ignoring manipulation.**
  Plot the histogram of the running variable around the cutoff and test the density before trusting an RD.
- **Extrapolating the RD effect.**
  It applies at the cutoff; users far from the threshold may respond differently.
- **Exclusion violations.**
  An email that encourages a feature may also remind users of the product; that direct effect is attributed to the feature.
- **Reading LATE as ATE.**
  IV estimates the effect for compliers; say so, and describe who the compliers are.
- **Weak first stages.**
  Report the first-stage F; with weak instruments, use Anderson-Rubin inference or find a stronger instrument.
- **Manual two-stage regressions.**
  Plugging fitted values into a second OLS gives wrong standard errors; use a 2SLS routine.

## Flashcards

#flashcards/ds/exp

What does a sharp RD estimate?
?
The average treatment effect for units at the cutoff, $E[Y(1) - Y(0) \mid X = c]$, from the jump in the outcome there.

What is the key identifying assumption of RD?
?
Potential outcomes are continuous in the running variable at the cutoff, so nothing but treatment changes discontinuously there; manipulation of the running variable breaks it.

Describe the bandwidth trade-off in RD.
?
A narrow bandwidth uses only units close to the cutoff, so bias is small but variance is large; a wide one reduces variance but relies on the linear approximation far from the cutoff.

Why should global high-order polynomials be avoided in RD?
?
They give noisy, erratic estimates at the boundary and put large weight on points far from the cutoff (Gelman and Imbens 2019).

How do you estimate a fuzzy RD?
?
Divide the jump in the outcome at the cutoff by the jump in treatment take-up; it is IV with "above the cutoff" as the instrument.

State the four IV assumptions for a binary instrument.
?
Relevance, independence (as-if random assignment), exclusion (affects the outcome only through treatment) and monotonicity (no defiers).

What is the Wald estimator?
?
ITT divided by the first stage: $(E[Y \mid Z=1] - E[Y \mid Z=0])/(E[T \mid Z=1] - E[T \mid Z=0])$.

For whom does IV estimate an effect?
?
Compliers, the units whose treatment status the instrument changes; this is the local average treatment effect.

What do weak instruments do to 2SLS?
?
They bias it toward OLS and make its confidence intervals unreliable; check the first-stage F and use Anderson-Rubin inference when it is small.

How is an A/B test with partial adoption an IV problem?
?
Assignment is the instrument and adoption the treatment; ITT divided by the adoption gap estimates the effect of adoption on compliers.

## Connections

- Before this: [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) and [Difference-in-Differences](10-Difference-in-Differences-and-Synthetic-Control.md).
- Next: [Heterogeneous Treatment Effects and Uplift](12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md), and the [Experimentation Problem Set](13-Experimentation-Problem-Set.md).
- Related: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) for intention to treat and triggering, and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- In The-Quant-Prep: [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for the endogeneity that IV solves, and [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) for the sandwich standard errors used by local linear RD and 2SLS.
- Labs: [Statistical Thinking in Python, Part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) for resampling-based inference you can apply to RD estimates.

## Further reading

- Cattaneo, Idrobo and Titiunik, *A Practical Introduction to Regression Discontinuity Designs: Foundations* (Cambridge Elements, 2020): the modern practitioner's guide.
- Imbens and Lemieux, "Regression discontinuity designs: a guide to practice", *Journal of Econometrics* 142 (2008).
- Lee and Lemieux, "Regression discontinuity designs in economics", *Journal of Economic Literature* 48 (2010).
- Gelman and Imbens, "Why high-order polynomials should not be used in regression discontinuity designs", *Journal of Business and Economic Statistics* 37 (2019).
- McCrary, "Manipulation of the running variable in the regression discontinuity design: a density test", *Journal of Econometrics* 142 (2008).
- Angrist, Imbens and Rubin, "Identification of causal effects using instrumental variables", *Journal of the American Statistical Association* 91 (1996).
- Angrist and Pischke, *Mostly Harmless Econometrics* (2009), chapters 4 (IV) and 6 (RD).
- Staiger and Stock, "Instrumental variables regression with weak instruments", *Econometrica* 65 (1997), and Lee, McCrary, Moreira and Porter, "Valid t-ratio inference for IV", *American Economic Review* 112 (2022).
