---
type: concept
level: advanced
track: [analyst, product, ml]
status: solid
prereqs: [probability-distributions-in-practice, generalized-linear-models]
est_hours: 5
sources: [Kleinbaum and Klein - Survival Analysis A Self-Learning Text 3rd ed 2012, Klein and Moeschberger - Survival Analysis Techniques for Censored and Truncated Data 2nd ed 2003, Kaplan and Meier - Nonparametric estimation from incomplete observations - JASA 1958, Cox - Regression models and life-tables - JRSS B 1972, Royston and Parmar - Restricted mean survival time - BMC Medical Research Methodology 2013]
---

# Survival Analysis

"How long until a customer churns?" looks like a regression on durations, until you notice that most customers have not churned yet.
Survival analysis is the toolkit for time-to-event data where many events are still in the future: it uses every customer's information, including the ones still subscribed.

## TL;DR

- Censoring is the defining feature: for a still-active customer you know only that churn time exceeds the observed time.
  Dropping them or treating them as churned biases everything (median 3.23 or 4.95 months instead of the true 8.85).
- The Kaplan-Meier estimator multiplies conditional survival probabilities at each event time, $\hat S(t) = \prod_{t_i \le t}(1 - d_i/n_i)$; it is ten lines of numpy and matches statsmodels exactly.
- Compare groups with the log-rank test, and summarize with survival at a horizon, the median, or the restricted mean survival time (RMST), which is "expected subscribed months in the first 18".
- The Cox model estimates hazard ratios without specifying the baseline hazard; here it recovers the true 0.6 for annual plans (0.593, CI 0.533 to 0.660).
- Check proportional hazards: when hazards cross, a single hazard ratio (1.22) averages an early benefit (0.51) and a late harm (1.88) into a misleading number.

## Learning objectives

- Recognize censoring and truncation, and define the event, time origin and censoring rule for a business problem such as churn.
- Compute Kaplan-Meier curves with Greenwood confidence bands, medians and RMST, by hand and with statsmodels.
- Compare survival between groups with the log-rank test.
- Fit and interpret a Cox proportional hazards model, and check the proportional hazards assumption.
- Explain why naive approaches to durations are biased.

## Core concepts

### Survival, hazard and censoring

For a time-to-event $T$:

| Function | Definition | Reading |
| :--- | :--- | :--- |
| Survival $S(t)$ | $P(T > t)$ | Share still active at $t$ |
| Hazard $h(t)$ | $\lim_{\Delta \to 0} P(t \le T < t + \Delta \mid T \ge t)/\Delta$ | Instantaneous churn rate among those still active |
| Cumulative hazard $H(t)$ | $\int_0^t h(u)\,du$ | $S(t) = e^{-H(t)}$ |

A constant hazard gives the exponential distribution; a Weibull with shape below 1 has a falling hazard (customers who survive the first months become loyal), above 1 a rising one (wear-out).
These distributions and memorylessness are in [QP Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md).

**Censoring** means the event time is only partly known:

- **Right censoring**: the event has not happened by the end of observation (still subscribed at the analysis date, lost to follow-up).
  The common case.
- **Left censoring**: the event happened before observation began, at an unknown time.
- **Interval censoring**: the event happened between two checks (monthly billing reveals churn only at renewal).

**Left truncation** (delayed entry) is different: customers who churned before data collection started never appear, so those who do appear are survivors; handle it by entering each customer into the risk set only from their entry time (`entry=` in statsmodels).

All standard methods assume **non-informative censoring**: being censored says nothing about the risk of the event.
Customers who stop logging in and are then dropped from tracking violate it.

### Churn as a survival problem

Before any model, write down three definitions:

1. **Event**: what counts as churn (cancellation, 30 days without activity, non-renewal).
2. **Time origin**: signup, first purchase, start of the current plan.
3. **Censoring**: the analysis date for everyone still active; any other exits (account merged, moved to another product) as competing events or censoring.

Customers who joined last week contribute one week of survival information; survival analysis uses it, a "churned within 12 months" classifier discards them.
For prediction at scale, discrete-time survival (a logistic model on person-period rows, a [GLM](09-Generalized-Linear-Models.md)) and survival forests are common; the applied churn and CLV workflow is in [Customer Analytics](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md).

### Kaplan-Meier

At each distinct event time $t_i$, with $n_i$ customers still at risk and $d_i$ events,

$$
\hat S(t) = \prod_{t_i \le t}\left(1 - \frac{d_i}{n_i}\right), \qquad
\widehat{\operatorname{Var}}\,\hat S(t) = \hat S(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i(n_i - d_i)} \ \text{(Greenwood)}.
$$

Censored customers count in $n_i$ until they leave the risk set, so they contribute exactly what is known.
The estimate is unreliable where few remain at risk; stop the curve, or at least the interpretation, when the risk set gets small.

Summaries:

- **Survival at a horizon**: $\hat S(12)$, "share still subscribed after a year".
- **Median survival**: first $t$ with $\hat S(t) \le 0.5$; undefined if the curve never reaches 0.5.
- **Restricted mean survival time**: $\text{RMST}(\tau) = \int_0^\tau \hat S(t)\,dt$, the expected time subscribed within the first $\tau$ months.
  Unlike the mean, it is always estimable, and unlike the hazard ratio, it does not need proportional hazards.
  It is a natural input to customer lifetime value.

### Comparing groups: the log-rank test

At each event time the log-rank test compares observed events in each group with those expected if all groups shared one hazard, and sums over time into a $\chi^2$ statistic.
It is most powerful when hazards are proportional and can miss crossing curves.
In statsmodels: `survdiff(time, status, group)`.

### The Cox proportional hazards model

$$
h(t \mid x) = h_0(t)\, e^{x^\top\beta}.
$$

The baseline hazard $h_0(t)$ is left unspecified; the partial likelihood estimates $\beta$ from the order of events alone.
$e^{\beta_j}$ is a **hazard ratio**: the multiplicative effect of $x_j$ on the instantaneous event rate, at every $t$.
In statsmodels: `smf.phreg("duration ~ annual + tenure_band", df, status=df["churned"]).fit()`.

The model assumes hazard ratios constant over time.
Check by:

- plotting $\log(-\log \hat S(t))$ against $\log t$ for each group: parallel curves mean proportional hazards;
- testing Schoenfeld residuals for a trend in time;
- splitting follow-up into windows and estimating the hazard ratio in each, as in example 5.

When hazards are not proportional, report RMST differences or survival at fixed horizons, stratify the Cox model on the offending variable, or let effects vary over time.

```mermaid
flowchart TD
    A[Time-to-event data] --> B{Many units still without the event?}
    B -- no, all events observed --> C[Ordinary regression or GLM on durations is possible]
    B -- yes --> D[Survival analysis]
    D --> E[Kaplan-Meier curves by group]
    E --> F{Need covariate adjustment?}
    F -- no --> G[Log-rank test, S at horizon, median, RMST]
    F -- yes --> H[Cox model]
    H --> I{Proportional hazards hold?}
    I -- yes --> J[Report hazard ratios with CIs]
    I -- no --> K[Stratify, time-varying effects, or RMST and horizon contrasts]
```

> [!info] Libraries
> statsmodels covers Kaplan-Meier (`SurvfuncRight`), the log-rank test (`survdiff`) and the Cox model (`PHReg`), which is all this note runs.
> The `lifelines` and `scikit-survival` packages add parametric models, survival forests and plotting helpers; they are not installed here.

## Worked examples

All numbers below are computed in [code/survival_analysis.py](code/survival_analysis.py).
The data are 3,000 subscribers who signed up uniformly over 24 months and are analyzed at month 24, so later signups are censored sooner.
True churn times are Weibull with shape 0.8 (falling hazard) and an annual-plan hazard ratio of 0.6.

### Example 1: Kaplan-Meier by hand

Monthly-plan customers: 1,435, of whom 47 percent are censored (still subscribed at the analysis date).

- The numpy Kaplan-Meier and its Greenwood SEs match `statsmodels` `SurvfuncRight` to rounding error: the example asserts a relative difference below $10^{-12}$.
- $\hat S(12) = 0.421$ (SE 0.015); the true value is 0.413.
- Median survival 8.46 months; the true median is 8.85.

![Kaplan-Meier survival curves for monthly and annual plans with Greenwood bands](assets/kaplan-meier-by-plan.png)

### Example 2: the shortcuts are badly biased

Estimating the median time to churn for the monthly plan:

| Method | Median (months) |
| :--- | :--- |
| Only customers who churned | 3.23 |
| Censored customers treated as churning at the analysis date | 4.95 |
| Kaplan-Meier | 8.46 |
| Truth | 8.85 |

Using only churners keeps the customers who left fast; treating censoring as churn counts loyal customers as lost.
They understate the median lifetime by 64 and 44 percent, which flows directly into an understated customer lifetime value.

### Example 3: annual versus monthly plans

- Log-rank $\chi^2 = 93.9$ on 1 degree of freedom, $p < 10^{-20}$.
- Survival at 12 months: 0.421 monthly, 0.579 annual.
- RMST over the first 18 months: 9.55 months monthly versus 12.22 annual; an annual subscriber stays 2.7 months longer on average in the first year and a half.

The RMST difference is the number a finance team can multiply by monthly revenue.

### Example 4: the Cox model recovers the hazard ratio

`smf.phreg("duration ~ annual", ...)` with Efron ties gives a hazard ratio of 0.593, 95 percent CI [0.533, 0.660], against the true 0.6.
At every moment, an annual subscriber churns at about 59 percent of the rate of a comparable monthly subscriber.

### Example 5: when proportional hazards fail

Two groups with crossing hazards: group 0 has a constant hazard, group 1 a hazard that starts low and rises (Weibull shape 2), followed for 24 months, 4,000 customers.

| Window | Hazard ratio, group 1 vs 0 |
| :--- | :--- |
| Whole follow-up (one Cox model) | 1.22 |
| Months 0 to 6 | 0.51 |
| After month 6 (entry at 6) | 1.88 |

The single number says "group 1 churns 22 percent faster"; the truth is "group 1 churns half as fast early and almost twice as fast later".
Any intervention timed to the first months would be judged wrongly from the pooled hazard ratio.

## Pitfalls

- **Dropping censored observations or treating them as events.**
  Both bias durations downward; use Kaplan-Meier or a survival model.
- **Comparing raw churn rates across cohorts of different ages.**
  Older cohorts have had more time to churn; compare survival curves at the same tenure.
- **Reading the tail of a Kaplan-Meier curve.**
  With few customers at risk the curve jumps; show the number at risk or stop the curve.
- **Informative censoring.**
  If customers are censored because they went quiet, the censored are at higher risk and survival is overestimated; define the event to include it.
- **Ignoring left truncation.**
  Customers entering the data after signup must enter the risk set at their entry time, or early churn is underestimated.
- **Reporting a hazard ratio without checking proportional hazards.**
  Split follow-up or check Schoenfeld residuals; report RMST or horizon contrasts when hazards cross.
- **Using a hazard ratio as a probability.**
  A hazard ratio of 0.6 does not mean 40 percent fewer customers churn by any given date; compute $S(t)$ for that.

## Flashcards

#flashcards/ds/stat

What is right censoring?
?
The event has not happened by the end of observation, so you only know the event time exceeds the observed time (for example, customers still subscribed).

Write the Kaplan-Meier estimator.
?
$\hat S(t) = \prod_{t_i \le t}(1 - d_i/n_i)$ over event times, with $d_i$ events among $n_i$ at risk.

Why is the median duration among churned customers a biased estimate of median lifetime?
?
It selects customers who churned within the observation window, who are by construction the short-lived ones; long-lived customers are censored and excluded.

What does the log-rank test compare?
?
Observed versus expected events in each group at every event time, under the null of a common hazard; it is most powerful under proportional hazards.

What is a hazard ratio in a Cox model?
?
$e^{\beta}$: the multiplicative effect of a covariate on the instantaneous event rate, assumed constant over time; the baseline hazard is left unspecified.

How can you check the proportional hazards assumption?
?
Parallel $\log(-\log S)$ curves against $\log t$, Schoenfeld residual tests, or estimating the hazard ratio in separate time windows.

What is restricted mean survival time?
?
$\int_0^\tau S(t)\,dt$: the expected time event-free up to horizon $\tau$; always estimable and valid without proportional hazards.

How do survival and hazard relate?
?
$S(t) = \exp(-H(t))$ with $H(t) = \int_0^t h(u)\,du$, the cumulative hazard.

What is left truncation and how is it handled?
?
Units enter observation only after surviving for a while (delayed entry); include each unit in risk sets only from its entry time.

## Connections

- Before this: [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) (exponential and Weibull waiting times) and [Generalized Linear Models](09-Generalized-Linear-Models.md).
- Next: [Statistics Problem Set](13-Statistics-Problem-Set.md).
- Applied: [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md), [Funnels, Cohorts and Retention](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md), and the [Churn Prediction case study](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md).
- In The-Quant-Prep: [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) for memorylessness and the exponential, and [Poisson Processes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/13-Poisson-Processes.md) for constant-hazard arrivals.
- Labs: the [Think Stats SciPy folder](../90-Archive/06-Statistics/SciPy) has the NSFG pregnancy data; treat pregnancy length in weeks as a time-to-event variable to practice Kaplan-Meier.

## Further reading

- Kleinbaum and Klein, *Survival Analysis: A Self-Learning Text*, 3rd ed. (2012): the gentlest complete introduction.
- Klein and Moeschberger, *Survival Analysis: Techniques for Censored and Truncated Data*, 2nd ed. (2003): truncation, competing risks and diagnostics.
- Kaplan and Meier, "Nonparametric estimation from incomplete observations", *JASA* 53 (1958).
- Cox, "Regression models and life-tables", *JRSS Series B* 34 (1972).
- Royston and Parmar, "Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome", *BMC Medical Research Methodology* 13 (2013).
- [statsmodels duration (survival) documentation](https://www.statsmodels.org/stable/duration.html).
