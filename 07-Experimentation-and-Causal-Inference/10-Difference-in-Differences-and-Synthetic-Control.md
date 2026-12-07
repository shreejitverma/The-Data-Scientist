---
type: concept
level: advanced
track: [product, analyst]
status: solid
prereqs: [causal-inference-foundations-potential-outcomes-and-dags, regression-modeling-for-inference]
est_hours: 5
sources: [Angrist and Pischke - Mostly Harmless Econometrics - Princeton University Press 2009 ch 5, Card and Krueger - Minimum wages and employment - American Economic Review 1994, Bertrand Duflo and Mullainathan - How much should we trust differences-in-differences estimates - QJE 2004, Goodman-Bacon - Difference-in-differences with variation in treatment timing - Journal of Econometrics 2021, Callaway and Sant'Anna - Difference-in-differences with multiple time periods - Journal of Econometrics 2021, Abadie Diamond and Hainmueller - Synthetic control methods for comparative case studies - JASA 2010, Abadie - Using synthetic controls - Journal of Economic Literature 2021]
---

# Difference-in-Differences and Synthetic Control

Many product and policy changes cannot be randomized: a feature launches in one country, a price changes in one region, a law passes in one state.
Difference-in-differences and synthetic control estimate the effect by comparing how the treated unit changed with how comparable untreated units changed over the same period.

## TL;DR

- Difference-in-differences (DiD) subtracts the control group's change from the treated group's change, removing fixed differences between groups and shocks common to both.
- Its key assumption is parallel trends: without treatment, the treated group would have moved like the control group; it cannot be tested after treatment, but an event study shows whether it held before.
- With a diverging pre-trend of 0.8 per week, the 2x2 DiD reported 9.08 for a true effect of 5, and the event study's leads exposed it.
- With staggered adoption and effects that grow over time, the two-way fixed effects regression is biased (3.99 against a true 7.67 in our simulation); cohort-by-period comparisons against never-treated units recover it.
- Synthetic control builds the counterfactual for a single treated unit as a weighted average of donors that matches its pre-period path; it recovered about 3.19 for a true 3 where DiD against the donor average gave 4.48, and a placebo test ranked the treated unit first of 21.

## Learning objectives

- Compute a 2x2 DiD from cell means and as a regression with an interaction, with clustered standard errors.
- State the parallel trends assumption and diagnose it with an event study.
- Explain why two-way fixed effects fails with staggered adoption and heterogeneous effects, and name the fixes.
- Construct a synthetic control, assess its pre-period fit and run placebo inference.
- Choose between DiD, synthetic control and other designs for a given rollout.

## Core concepts

### The 2x2 design

Two groups (treated and control) and two periods (before and after).
With group means $\bar Y_{g,p}$:

$$
\hat\tau_{DiD} = (\bar Y_{T,\text{post}} - \bar Y_{T,\text{pre}}) - (\bar Y_{C,\text{post}} - \bar Y_{C,\text{pre}}) .
$$

The first difference (before versus after, within each group) removes everything constant about the group.
The second difference (treated versus control) removes everything that changed for both groups, such as seasonality or a market-wide trend.
What remains is the effect, plus any change that hit only the treated group.

The same number comes from the regression

$$
Y_{it} = \alpha + \beta\,\text{Treated}_i + \gamma\,\text{Post}_t + \tau\,(\text{Treated}_i \times \text{Post}_t) + \varepsilon_{it},
$$

or, with many units and periods, from two-way fixed effects, $Y_{it} = \alpha_i + \lambda_t + \tau D_{it} + \varepsilon_{it}$.
Outcomes of one unit are correlated over time, so cluster standard errors by unit; Bertrand, Duflo and Mullainathan (2004) showed that ignoring this over-rejects badly.
Clustered errors are covered in [The-Quant-Prep: Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md).

> [!tip] Intuition
> The control group is a forecast of what the treated group would have done.
> DiD does not need the two groups to be at the same level, only to move together.

### Parallel trends

In potential outcomes,

$$
E[Y_{\text{post}}(0) - Y_{\text{pre}}(0) \mid \text{treated}] = E[Y_{\text{post}}(0) - Y_{\text{pre}}(0) \mid \text{control}] .
$$

It is an assumption about the untreated path of the treated group after treatment, which is never observed.
It is more plausible when groups are similar, when the pre-period is long and the trends match there, and when nothing else changed for the treated group at the same time.
It depends on the scale: parallel in levels is not parallel in logs when the groups differ in size.

```mermaid
flowchart TD
    A[A change hit some units and not others] --> B{How many treated units?}
    B -- one or a few --> C{Good pre-period fit from a weighted donor pool?}
    C -- yes --> D[Synthetic control with placebo inference]
    C -- no --> E[Reconsider: interrupted time series with strong caveats]
    B -- many --> F{Did all start at the same time?}
    F -- yes --> G[2x2 DiD or TWFE plus event study]
    F -- no, staggered --> H[Callaway-Sant'Anna or Sun-Abraham, not plain TWFE]
    G --> I{Pre-period leads near zero?}
    H --> I
    I -- no --> J[Parallel trends fails: find better controls or another design]
    I -- yes --> K[Report effect with clustered SEs]
```

### Event studies

Replace the single interaction with one coefficient per period relative to the start of treatment:

$$
Y_{it} = \alpha_i + \lambda_t + \sum_{k \ne -1} \tau_k\,\mathbb{1}[t - t_0 = k]\,\text{Treated}_i + \varepsilon_{it} .
$$

The coefficients before treatment ("leads") should be near zero: a trend in the leads is direct evidence against parallel trends.
The coefficients after treatment ("lags") trace the effect over time, revealing ramp-up or decay.
Every coefficient is measured relative to the omitted period $k = -1$, so the noise in that one period moves all of them.

> [!warning] Flat leads are necessary, not sufficient
> A pre-test that fails to reject is weak evidence when the pre-period is short or noisy, and conditioning the analysis on passing it distorts inference (Roth 2022).
> Look at the magnitude of the leads, not just their p-values, and argue parallel trends from the setting.

### Staggered adoption

When units adopt at different times, two-way fixed effects (TWFE) compares not only treated with never-treated units, but also late adopters with early adopters who are already treated.
Goodman-Bacon (2021) showed that the TWFE coefficient is a weighted average of all these 2x2 comparisons, and the "early adopters as controls" comparisons subtract the early adopters' still-growing effect.
When effects change over time since adoption, TWFE is biased and can even have the wrong sign.

Fixes estimate clean group-time effects $\text{ATT}(g, t)$, the effect at time $t$ for the cohort first treated at $g$, using only never-treated or not-yet-treated units as controls, and then aggregate them:

- Callaway and Sant'Anna (2021): ATT(g, t) by 2x2 DiDs with base period $g-1$, with optional covariates and doubly robust estimation.
- Sun and Abraham (2021): an event study with cohort-by-relative-time interactions.
- de Chaisemartin and D'Haultfoeuille (2020) and Borusyak, Jaravel and Spiess (2024): related estimators.

These are implemented in R (`did`, `fixest`) and Python (`differences`, `pyfixest`); the example code builds the simple never-treated version by hand.

### Synthetic control

With one treated unit (a country, a state, a large customer), no single control unit is comparable.
Synthetic control (Abadie, Diamond and Hainmueller 2010) builds one from a donor pool:

$$
\hat Y_{1t}(0) = \sum_{j=2}^{J+1} w_j Y_{jt}, \qquad w_j \ge 0, \quad \sum_j w_j = 1,
$$

with weights chosen so the synthetic unit tracks the treated unit before treatment (often also matching pre-period covariates).
The effect at each post-period is the gap $Y_{1t} - \hat Y_{1t}(0)$.
Non-negative weights that sum to one keep the counterfactual an interpolation of real units rather than an extrapolation.

Unlike DiD, synthetic control does not need the treated unit to move like the average donor; it needs a weighted combination that moves like it, which holds when outcomes follow a factor model and the treated unit's loadings lie in the donors' convex hull.

**Inference by placebos.**
Re-run the method pretending each donor was treated.
If the treated unit's post-to-pre ratio of root mean squared prediction error (RMSPE) is the largest, the permutation p-value is $1/(J+1)$.

**Requirements.**
A long pre-period with a close fit, donors not affected by the treatment (no spillovers), and no other shocks hitting only the treated unit.
Synthetic difference-in-differences (Arkhangelsky et al. 2021) combines unit weights with time weights and DiD-style intercepts, and is often more robust.

## Worked examples

All numbers below are computed in [code/difference_in_differences_and_synthetic_control.py](code/difference_in_differences_and_synthetic_control.py).

### Example 1: a regional policy, 2x2

500 stores in a treated region and 500 in a control region are observed for 10 weeks; the policy starts in week 5 in the treated region.
Treated stores are larger (by about 20), both regions share seasonality, and the true effect is 5.

| | Pre (weeks 0-4) | Post (weeks 5-9) | Change |
| :--- | :--- | :--- | :--- |
| Control | 102.72 | 105.08 | 2.361 |
| Treated | 122.21 | 129.60 | 7.395 |

- Comparing regions after the policy gives 24.53: mostly the size gap.
- Comparing the treated region before and after gives 7.395: the effect plus seasonality.
- DiD gives $7.395 - 2.361 = 5.034$, with a store-clustered standard error of about 0.059.
- The regression with an interaction and the two-way fixed effects regression give the identical 5.034.

### Example 2: an event study, with and without parallel trends

On the same design with fresh noise, the event study relative to week 4:

- **Parallel trends hold**: the four leads are all within 0.115 of zero, and the five lags lie between about 4.98 and 5.21.
- **Treated stores were already growing 0.8 per week faster**: the leads are about $-3.1$, $-2.3$, $-1.6$ and $-0.9$, a straight line into the treatment date.
  The 2x2 DiD on these data reports 9.08 for a true effect of 5, because it attributes five weeks of differential growth to the policy.

![Event study leads and lags under parallel and diverging trends, and a synthetic control fit](assets/event-study-and-synthetic-control.png)

### Example 3: staggered adoption breaks two-way fixed effects

Three cohorts of 60 units over 10 periods: one adopts in period 2, one in period 6, one never.
The effect grows by 2 for every period since adoption, so the true ATT over treated unit-periods is 7.67.

Over 200 simulated panels:

| Estimator | Mean | Standard deviation |
| :--- | :--- | :--- |
| Two-way fixed effects | 3.99 | 0.08 |
| Clean cohort-by-period DiD against never-treated units | 7.67 | 0.14 |

TWFE comes in below the clean estimator in every one of the 200 panels and captures about half the effect.
The bias does not shrink with more data: it comes from the late cohort being compared with early adopters whose effect keeps growing.

### Example 4: synthetic control for one region

One treated region and 20 donor regions are observed for 30 weeks before and 10 after a change with true effect 3.
Regions follow a common nonlinear trend with region-specific loadings, and the treated region trends like the three steepest donors, so it does not move like the average donor.

- Weights fit on the pre-period put about 0.70 of the total weight on the three donors that actually generated the treated region, and the pre-period RMSPE is about 0.33.
- The average post-period gap is about 3.19, against the true 3.
- DiD against the average donor gives 4.48, because the treated region trends more steeply than the average.
- Placebo test: the treated region's post-to-pre RMSPE ratio is about 9.6, against at most about 2.0 for any donor; it ranks first of 21, a permutation p-value of $1/21 = 0.048$.

## Pitfalls

- **Assuming parallel trends without looking.**
  Always plot the raw group means over time and run an event study; argue the assumption from how treatment was assigned.
- **Treating flat but noisy leads as proof.**
  Check magnitudes and confidence intervals of the leads; consider sensitivity analysis for modest violations.
- **Plain TWFE with staggered rollouts.**
  Use Callaway-Sant'Anna, Sun-Abraham or a stacked design whenever adoption is staggered and effects may change over time.
- **Unclustered standard errors.**
  Serial correlation within units makes naive errors far too small; cluster by unit (or by the level of treatment assignment).
- **Anticipation.**
  If users change behavior when a change is announced, the "pre" period is already treated; move the reference period earlier.
- **Compositional change.**
  If the set of units changes over time (new stores open after the policy), DiD on repeated cross-sections mixes composition with effect.
- **Synthetic control with a poor pre-period fit.**
  If the treated unit lies outside the donors' range, the weights cannot reproduce it; report the pre-period RMSPE and do not interpret a poorly fitting synthetic control.
- **Contaminated donors.**
  Donors affected by spillovers from the treatment bias the counterfactual; exclude neighbors and close competitors.

## Flashcards

#flashcards/ds/exp

Write the 2x2 DiD estimator.
?
$(\bar Y_{T,\text{post}} - \bar Y_{T,\text{pre}}) - (\bar Y_{C,\text{post}} - \bar Y_{C,\text{pre}})$, equal to the interaction coefficient in $Y \sim \text{Treated} \times \text{Post}$.

State the parallel trends assumption.
?
Without treatment, the treated group's average outcome would have changed by the same amount as the control group's.

What does an event study add to a DiD?
?
Separate coefficients for each period relative to treatment: leads test for pre-trends and lags show how the effect evolves.

Why must DiD standard errors be clustered?
?
Outcomes of one unit are serially correlated, so treating unit-periods as independent overstates precision.

Why is two-way fixed effects biased with staggered adoption?
?
It uses already-treated early adopters as controls for late adopters; when effects grow over time, their growing effect is subtracted, so TWFE can be far off or even the wrong sign.

What is ATT(g, t)?
?
The average effect at time $t$ for the cohort first treated at time $g$, estimated by a clean 2x2 comparison against never- or not-yet-treated units.

How does synthetic control build the counterfactual?
?
As a weighted average of donor units with non-negative weights summing to one, chosen to match the treated unit's pre-treatment path.

How is inference done for synthetic control?
?
Placebo tests: refit pretending each donor was treated and rank the treated unit's post-to-pre RMSPE ratio; the rank divided by $J+1$ is a permutation p-value.

When does DiD fail but synthetic control succeed?
?
When the treated unit does not trend like the average control but does trend like a weighted combination of controls, as in a factor model.

What is anticipation in DiD, and how do you handle it?
?
Units reacting before the official start, for example after an announcement; move the reference period before the announcement.

## Connections

- Before this: [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- Next: [Regression Discontinuity and Instrumental Variables](11-Regression-Discontinuity-and-Instrumental-Variables.md), the other main quasi-experimental designs.
- Related: [Marketing Analytics, Attribution and MMM](../15-Applied-Domains/08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md) for geo experiments analyzed with DiD and synthetic control, [Mixed Effects and Hierarchical Models](../06-Statistics-for-Data-Science/10-Mixed-Effects-and-Hierarchical-Models.md) for panel structure, and [Root Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md).
- Practice: [Experimentation Problem Set](13-Experimentation-Problem-Set.md).
- In The-Quant-Prep: [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) for clustered standard errors in panels, and [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for Frisch-Waugh-Lovell, which is how the code removes the unit fixed effects.
- Labs: [Dr. Semmelweis and the Discovery of Handwashing](../90-Archive/19-Projects/DataCamp-Projects/Dr.%20Semmelweis%20and%20the%20Discovery%20of%20Handwashing): two clinics observed before and after handwashing, a natural setting for a before-after and DiD comparison.

## Further reading

- Angrist and Pischke, *Mostly Harmless Econometrics* (Princeton University Press, 2009), chapter 5.
- Card and Krueger, "Minimum wages and employment: a case study of the fast-food industry in New Jersey and Pennsylvania", *American Economic Review* 84 (1994): the classic DiD.
- Goodman-Bacon, "Difference-in-differences with variation in treatment timing", *Journal of Econometrics* 225 (2021).
- Callaway and Sant'Anna, "Difference-in-differences with multiple time periods", *Journal of Econometrics* 225 (2021).
- Roth, Sant'Anna, Bilinski and Poe, "What's trending in difference-in-differences? A synthesis of the recent econometrics literature", *Journal of Econometrics* 235 (2023).
- Abadie, Diamond and Hainmueller, "Synthetic control methods for comparative case studies: estimating the effect of California's tobacco control program", *Journal of the American Statistical Association* 105 (2010).
- Abadie, "Using synthetic controls: feasibility, data requirements, and methodological aspects", *Journal of Economic Literature* 59 (2021).
- Arkhangelsky, Athey, Hirshberg, Imbens and Wager, "Synthetic difference-in-differences", *American Economic Review* 111 (2021).
- Bertrand, Duflo and Mullainathan, "How much should we trust differences-in-differences estimates?", *Quarterly Journal of Economics* 119 (2004).
