---
type: concept
level: core
track: [product, analyst]
status: solid
prereqs: [metrics-design-north-star-and-metric-trees, pandas-groupby-aggregation-and-window-operations]
est_hours: 4
sources: [Croll and Yoskovitz - Lean Analytics - O'Reilly 2013, Fader and Hardie - How to project customer retention - Journal of Interactive Marketing 2007, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 7, https://pandas.pydata.org/docs/user_guide/reshaping.html]
---

# Funnels, Cohorts and Retention Analysis

Funnels show where users drop out of a single journey; cohorts show whether users keep coming back over time.
Together with growth accounting, they answer the three questions every product review asks: are people getting through, are they staying, and where is growth coming from?

## TL;DR

- A **funnel** counts users who complete ordered steps within a time window; step conversion is the share of the previous step that continues; ordering and windowing change the numbers a lot.
- A **cohort table** groups users by start period (rows) and shows the share active $k$ periods later (columns); read down a column to compare cohorts, along a row to see decay.
- Healthy retention curves **flatten** to a plateau; the plateau level, not week-1 retention, determines long-run value.
- Retention has several definitions (classic day-$N$, window, unbounded); they can differ by a factor of almost 4 on the same data, so name the one you use.
- **Growth accounting** splits each period's actives into new, retained and resurrected, minus churned; the quick ratio $(\text{new} + \text{resurrected})/\text{churned}$ says how efficiently the product grows.

## Learning objectives

- Build an ordered, time-windowed funnel from an event log and compute step and overall conversion.
- Build a cohort retention table in pandas, handle incomplete cells, and read it.
- Compute DAU, WAU, MAU and stickiness, and explain what they hide.
- Compute growth accounting and verify its identities.
- Pick and state a retention definition appropriate to the product's natural usage frequency.

## Core concepts

### Funnels

A funnel is an ordered list of steps (visit, sign up, activate, purchase).
A user "reaches" step $k$ if they completed steps $1..k$ in order within a window measured from step 1.

| Quantity | Definition |
| :--- | :--- |
| Step conversion | $n_k / n_{k-1}$ |
| Overall conversion | $n_k / n_1$ |
| Drop-off at step $k$ | $1 - n_k/n_{k-1}$ |
| Time to convert | Distribution (median, p90) of $t_k - t_1$ among converters |

Design choices that change the answer:

- **Ordered or unordered.** A purchase without a signup (guest checkout) is not a funnel completion in an ordered funnel; decide whether such paths count.
- **Window.** Purchases a week after the visit may belong to a different intent; a 1-day and a 30-day window are different metrics.
- **Unit.** Users, sessions or visits; mixing them (session-level step 1, user-level step 4) inflates conversion.
- **Entry definition.** Funnels starting at "visited pricing page" select high-intent users; compare like with like.

```mermaid
flowchart LR
    A[Visit: 8] -->|75%| B[Sign up: 6]
    B -->|67%| C[Activate: 4]
    C -->|50%| D[Purchase within 3 days: 2]
    A -.->|guest purchase, not ordered| X[Excluded: 1]
    C -.->|purchase after 6 days| Y[Outside window: 1]
```

The largest absolute drop is not always the best place to invest: compare each step against benchmarks, segment it (platform, channel, new versus returning), and estimate how much the final conversion moves if that step improves.

### Cohort tables

A cohort is a group of users who share a start event in the same period (signup week, first purchase month, install day).
The cohort table has cohorts as rows and periods since start as columns; each cell is the share of the cohort active in that period.

```python
log["cohort"] = log["signup_day"] // 7
log["age_w"] = (log["day"] - log["signup_day"]) // 7
sizes = log.groupby("cohort")["user"].nunique()
table = log.groupby(["cohort", "age_w"])["user"].nunique().unstack().div(sizes, axis=0)
```

How to read it:

- **Along a row**: the decay of one cohort; it should flatten to a plateau.
- **Down a column**: the same age across cohorts; rising values mean the product retains new users better than it used to.
- **Along a diagonal**: the same calendar period across cohorts; a dip on a diagonal is a calendar event (an outage, a holiday), not a cohort property.

> [!warning] Incomplete cells
> The newest cohorts have not yet lived through the later columns, and the last calendar period is usually partial.
> A cell is complete only when every member of the cohort has been observed for the whole period; mask the rest, or the right edge of the triangle shows a fake collapse.

### Retention definitions

| Definition | Day-7 version | Typical use |
| :--- | :--- | :--- |
| Classic (bounded) | Active exactly on day 7 | Daily-use products (messaging, games) |
| Window | Active at least once on days 7 to 13 | Weekly-use products |
| Unbounded (rolling) | Active on day 7 or any later day | Lower bound on churn; often reported because it is largest |

Match the period to the product's natural frequency: a tax app should not be judged on day-7 retention, and a messaging app should not be judged on monthly retention.

### Retention curves and lifetime value

If a curve flattens at level $r_\infty$, a fraction $r_\infty$ of every cohort is a durable user base, so expected lifetime is unbounded for any $r_\infty > 0$ and value over a fixed horizon rises with the plateau.
If it keeps decaying to zero, every cohort eventually disappears and growth depends entirely on acquisition.
Fader and Hardie (2007) show why a constant-churn extrapolation underestimates long-run retention: cohorts are heterogeneous, the high-churn users leave first, and the survivors churn less, which is exactly why curves flatten.
Survival methods handle censoring properly ([Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md)); customer lifetime value models build on them ([Customer Analytics](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md)).

### Active users and stickiness

- DAU, WAU, MAU: distinct users active in the last 1, 7 or 28 (or 30) days.
- Stickiness $= \text{DAU}/\text{MAU}$: the average fraction of the month a monthly user is active; often averaged over the month's days to remove day-of-week noise.

Active-user counts mix new and old users; a flat MAU can hide heavy churn offset by heavy acquisition, which is what growth accounting exposes.

### Growth accounting

For consecutive periods $t-1$ and $t$, every user active in $t$ is exactly one of:

- **New**: first active (signed up) in $t$.
- **Retained**: active in $t-1$ and $t$.
- **Resurrected**: active in $t$, not in $t-1$, but active at some earlier time.

and **churned** users were active in $t-1$ but not in $t$.
Two identities hold by construction and make good data tests:

$$
A_t = N_t + R_t + S_t, \qquad A_t = A_{t-1} + N_t + S_t - C_t,
$$

with $A$ active, $N$ new, $R$ retained, $S$ resurrected and $C$ churned.
The **quick ratio** $(N_t + S_t)/C_t$ measures how many users arrive for every one lost: above 1 the base grows, and a high ratio with low retention means growth is bought with acquisition.

## Worked examples

All numbers below are computed in [code/funnels_cohorts_and_retention_analysis.py](code/funnels_cohorts_and_retention_analysis.py).

### Example 1: an ordered, windowed funnel

Eight users visit; the event log is small enough to check by hand.
With an ordered funnel and a 3-day window from the visit:

| Step | Users | Step conversion | Overall |
| :--- | ---: | ---: | ---: |
| Visit | 8 | | 1.000 |
| Sign up | 6 | 0.75 | 0.750 |
| Activate | 4 | 0.67 | 0.500 |
| Purchase | 2 | 0.50 | 0.250 |

Counting "users with any purchase event" gives 4, twice the funnel's 2: one user bought as a guest without signing up and one bought six days later.
Both may be fine business outcomes, but they are not completions of this funnel; report them separately rather than silently mixing definitions.

### Example 2: a cohort table with a product improvement

Simulated: 16,575 users sign up over 26 weeks with growing acquisition.
Each cohort has a share of "core" users active on 30 percent of days; the rest fade out within a few weeks.
An onboarding change in week 13 raises the core share from 25 to 35 percent.

| Cohort (signup week) | Week-1 retention | Week-4 retention |
| :--- | ---: | ---: |
| 0 | 0.537 | 0.216 |
| 6 | 0.522 | 0.210 |
| 14 | 0.573 | 0.323 |
| 20 | 0.582 | 0.320 |

- Read down the week-4 column: cohorts 0 to 11 average 0.240, cohorts 14 to 20 average 0.318, the onboarding effect.
- Read along the rows: the first six cohorts average 0.544, 0.333, 0.259, 0.246 by weeks 1 to 4, then stay between 0.237 and 0.243 through week 12.
  The plateau is close to the simulation's truth, $0.25 \times (1 - 0.7^7) = 0.23$: the core share times the chance a core user is active in a given week.
- The raw cell for cohort 0 at week 25 is 0.149 against 0.236 a week earlier; that "collapse" is only an incomplete week, and masking it removes it.

![Weekly retention curves for four cohorts: they flatten, and post-launch cohorts settle higher](assets/cohort-retention-curves.png)

Week-1 retention barely moved (0.52 to 0.58) while the plateau moved by about a third; judging the launch by week-1 retention would have undersold it.

### Example 3: three retention numbers from the same users

For the 3,158 users who signed up before day 60:

- Classic day-7 retention (active on day 7): 0.169.
- Window retention (active on any of days 7 to 13): 0.545.
- Unbounded retention (active on day 7 or later): 0.635.

A factor of almost 4 separates the definitions; a slide saying "retention is 63 percent" needs the definition next to it.

### Example 4: stickiness

On the last day: DAU 1,953, WAU 6,206, 28-day MAU 8,679.
Stickiness is $1953/8679 = 0.225$ for that day and 0.197 using the average DAU over the 28 days; the average is the more stable number to track.

### Example 5: growth accounting

Weekly actives decompose exactly into new, retained and resurrected users, and both identities hold for every week.

| Week | Active | New | Retained | Resurrected | Churned | Quick ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 875 | 361 | 467 | 47 | 315 | 1.30 |
| 12 | 2,087 | 544 | 1,405 | 138 | 507 | 1.35 |
| 24 | 5,832 | 1,096 | 4,367 | 369 | 1,056 | 1.39 |

- Resurrected users are 6.6 percent of weekly actives in weeks 20 to 25: occasional users matter, and re-engagement campaigns target them.
- The quick ratio rose from 1.30 in week 4 to 1.35 in week 12, before the onboarding change, and to 1.39 in week 24.
  Acquisition grew the whole time, so the ratio mixes acquisition with retention and cannot credit the onboarding change on its own; the cohort table in Example 2 isolates that effect.
- In week 24, 1,056 users churned while 1,096 new ones arrived; an active-user chart alone would hide that churn.

## Pitfalls

- **Unordered or unwindowed funnels presented as ordered ones.**
  State the order, window and unit; show out-of-funnel conversions separately.
- **Comparing funnels with different entry definitions.**
  A funnel starting at the pricing page converts better than one starting at the homepage; do not compare them as "funnel A versus funnel B".
- **Reading the incomplete right edge of a cohort table.**
  Mask cells whose period has not been fully observed for the whole cohort.
- **Averaging retention across cohorts without weights.**
  Small cohorts are noisy; weight by cohort size or show confidence intervals.
- **Mixing up calendar effects and cohort effects.**
  A diagonal dip is a calendar event; a row-level shift is a cohort difference.
- **Undeclared retention definitions.**
  Classic, window and unbounded differ by multiples; pick one aligned with usage frequency.
- **Celebrating MAU growth while retention is falling.**
  Use growth accounting; growth bought with acquisition stops when the budget does.
- **Counting resurrected users as new.**
  Identity resolution across devices and reinstalls matters; inflated "new" users flatter acquisition and hide churn.

## Flashcards

#flashcards/ds/prod

What are step conversion and overall conversion in a funnel?
?
Step conversion is the share of users at the previous step who complete this one; overall conversion is the share of funnel entrants who complete this step.

Name three design choices that change funnel numbers.
?
Whether steps must be ordered, the time window from entry, and the unit (users, sessions or visits); the entry definition also matters.

In a cohort table, what does reading down a column tell you?
?
How retention at the same age changes across cohorts, for example whether newer users retain better than older ones.

What does a dip along a diagonal of a cohort table indicate?
?
A calendar event affecting all cohorts at the same time, such as an outage or a holiday.

Why must you mask some cells of a cohort table?
?
Recent cohorts have not been observed for the whole period yet, so their latest cells understate retention.

Why do retention curves flatten?
?
Users are heterogeneous: high-churn users leave first, and the remaining users churn less, leaving a durable base.

Contrast classic, window and unbounded day-7 retention.
?
Classic: active exactly on day 7.
Window: active at least once in days 7 to 13.
Unbounded: active on day 7 or any later day.

State the two growth accounting identities.
?
Active = new + retained + resurrected, and active this period = active last period + new + resurrected - churned.

What is the quick ratio and what does a value above 1 mean?
?
(new + resurrected) / churned; above 1 the active base is growing.

What does DAU/MAU measure?
?
Stickiness: the average fraction of days in the month that a monthly active user is active.

## Connections

- Before this: [Metrics Design](01-Metrics-Design-North-Star-and-Metric-Trees.md) and [pandas GroupBy and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md); the SQL versions of cohort queries are in [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md).
- Next: [Root-Cause Analysis of Metric Changes](04-Root-Cause-Analysis-of-Metric-Changes.md), which uses these tables to localize a drop.
- Related: [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md) for censoring-aware retention, [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) and [Churn Prediction case study](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md).
- In The-Data-Engineer: [warehouse modeling and event pipelines](https://github.com/shreejitverma/The-Data-Engineer) that produce the event and session tables these analyses query.
- Labs: [The Android App Market on Google Play](../90-Archive/19-Projects/DataCamp-Projects/The%20Android%20App%20Market%20on%20Google%20Play) and the reshaping material in [Data Wrangling](../90-Archive/04-Data-Wrangling).

## Further reading

- Croll and Yoskovitz, *Lean Analytics*, O'Reilly (2013): funnels, cohorts and stage-appropriate metrics.
- Fader and Hardie, "How to project customer retention", *Journal of Interactive Marketing* 21 (2007): why heterogeneity makes retention curves flatten.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020), chapter 7: metrics for experiments, including retention.
- [pandas user guide: reshaping and pivot tables](https://pandas.pydata.org/docs/user_guide/reshaping.html) for cohort tables.
