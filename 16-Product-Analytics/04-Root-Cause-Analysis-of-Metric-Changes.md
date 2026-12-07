---
type: concept
level: core
track: [product, analyst]
status: solid
prereqs: [metrics-design-north-star-and-metric-trees, funnels-cohorts-and-retention-analysis]
est_hours: 3
sources: [Kitagawa - Components of a difference between two rates - JASA 1955, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 3 and 21, Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 3, Bickel Hammel and O'Connell - Sex bias in graduate admissions - data from Berkeley - Science 1975]
---

# Root-Cause Analysis of Metric Changes

"Daily orders are down 10 percent: what happened?" is the most common analytics fire drill and a classic interview question.
A good answer follows a fixed order: confirm the drop is real, compare it with what the calendar predicts, localize it by segment and by metric component, separate mix from rate, then match it to a cause.

## TL;DR

- **Validate first**: logging changes, pipeline delays, definition changes, bot filtering and time-zone shifts cause a large share of "drops"; check data freshness and a second source before anything else.
- **Compare against the right baseline**: week-over-week changes around holidays and month ends are routinely large; compare with the same period last year, or with a seasonal forecast and its interval.
- **Localize**: decompose the metric along its tree (traffic x conversion x order value) and drill down by segment (platform, app version, country, channel, new versus returning); rank segments by their share of the change.
- **Separate mix from rate**: an overall rate is a weighted average of segment rates; the change splits exactly into a mix term (segment shares moved) and a rate term (rates within segments moved), and the overall rate can fall while every segment rises.
- **Internal before external**: launches, experiments, outages, pricing and marketing changes are checked against the timeline first; then holidays, competitors, news and platform changes.

## Learning objectives

- Run the metric-change playbook in order and explain why the order matters.
- Distinguish data issues from real changes, and real changes from seasonal ones.
- Decompose a change in a ratio metric into mix and rate components exactly.
- Rank segments by contribution to a change and recognize when a drop is concentrated versus diffuse.
- Present a root cause with evidence, size and confidence.

## Core concepts

### The playbook

```mermaid
flowchart TD
    A[Metric moved] --> B{Is the data right?}
    B -- no --> B1[Pipeline delay, logging bug, definition change, bot filter, timezone: fix data, annotate dashboard]
    B -- yes --> C{Unusual given the calendar?}
    C -- no --> C1[Seasonal or holiday effect: compare YoY or to the forecast interval, communicate]
    C -- yes --> D[Decompose along the metric tree: which component moved?]
    D --> E[Drill down by segment: platform, version, country, channel, user type]
    E --> F{Concentrated in one segment?}
    F -- yes --> G[Internal cause likely: release, experiment, outage, config]
    F -- no --> H{Mix shift or rate change?}
    H -- mix --> I[Traffic composition changed: marketing, SEO, partner, new market]
    H -- rate --> J[Broad behavior change: pricing, competitor, seasonality not modeled, macro]
    G --> K[Confirm with timeline and a targeted check, size it, recommend]
    I --> K
    J --> K
```

### Step 1: is the data right?

| Check | What to look for |
| :--- | :--- |
| Freshness | Is today's partition complete? Late-arriving data make the latest day look low |
| Second source | Does the payments system, the backend database or a third-party tool show the same drop? |
| Definitions | Did a metric definition, filter or bot rule change? Check the metric's version history |
| Instrumentation | New app version, SDK upgrade, consent banner or ad blocker changes |
| Joins and time zones | A changed join key or a UTC-versus-local switch moves events between days |
| Component sanity | Does the drop appear in the numerator, the denominator, or both? |

Kohavi, Tang and Xu (2020) call the instinct behind this step Twyman's law: any figure that looks interesting or different is usually wrong.

### Step 2: is it unusual?

A change is only meaningful relative to what you expected.
Compare with:

- The same period last year (year-over-year), aligned by weekday.
- A seasonal forecast with a prediction interval ([Probabilistic Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md)); a value outside the 95 percent interval is a real surprise.
- The distribution of past changes at the same point in the calendar.

A naive z-score of this week's change against all past weeks ignores the calendar, and holiday weeks will always look extreme.
Automated alerting on metrics is the time-series anomaly detection problem of [Time-Series Anomaly and Change-Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).

### Step 3: decompose along the metric tree

Write the metric as a product or sum of components ([Metrics Design](01-Metrics-Design-North-Star-and-Metric-Trees.md)):

$$
\text{orders} = \text{sessions} \times \text{conversion}, \qquad \text{revenue} = \text{orders} \times \text{average order value}.
$$

Log changes of the factors add to the log change of the total, which tells you whether to look at acquisition (sessions), the product (conversion) or pricing and mix (order value).

### Step 4: drill down by segment

For an additive metric (orders, revenue, active users), each segment's change divided by the total change is its share of the change; shares sum to 1 within a dimension and can exceed 1 when other segments moved the other way.
Rank all segment values across all dimensions by absolute share:

- One segment explaining most of the change (one app version, one country, one partner) points to a concentrated cause, usually internal.
- Shares spread proportionally to segment size point to a broad cause (seasonality, pricing, competition, macro).

Cross dimensions (platform by version) when a single dimension shows a partial concentration.

### Step 5: mix versus rate

An overall rate is a weighted average of segment rates, $c = \sum_s w_s r_s$, where $w_s$ is segment $s$'s share of the denominator.
The change between two periods splits exactly into two parts (Kitagawa 1955):

$$
\Delta c = \underbrace{\sum_s \Delta w_s\, \frac{r_{s,0} + r_{s,1}}{2}}_{\text{mix}} + \underbrace{\sum_s \Delta r_s\, \frac{w_{s,0} + w_{s,1}}{2}}_{\text{rate}} .
$$

Using the averages of the two periods as weights makes the split symmetric with no interaction term left over.

- A **mix** effect means the composition of traffic changed: more mobile, more new users, a new low-intent marketing channel.
  Nothing is broken; the overall rate is now comparing different populations.
- A **rate** effect means behavior changed within comparable segments, which is what usually needs fixing.

When the mix effect is large enough, the overall rate can move opposite to every segment's rate: Simpson's paradox (Bickel, Hammel and O'Connell 1975 is the classic admissions example; see [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md)).

> [!tip] Intuition
> If conversion fell because a campaign doubled the number of casual mobile visitors, every visitor who would have bought still bought.
> The rate fell because the denominator got easier to enter, not because the product got worse.

### Step 6: internal versus external causes

| Internal | External |
| :--- | :--- |
| App or web release, feature flag, config change | Holidays, school calendars, weather |
| Experiments ramping up or ending | Competitor launches, promotions or outages |
| Outages, latency regressions, payment failures | News, regulation, macroeconomic shifts |
| Pricing, fees, shipping thresholds | App-store, browser or OS policy changes (tracking, cookies) |
| Marketing spend, channel mix, SEO changes | Platform algorithm changes (search ranking, social feeds) |

Line the change up against a timeline of internal events (deploy logs, experiment logs, incident reports) before reaching for external explanations; internal causes are more common and more actionable.

### Communicating the result

State the conclusion first, with size and confidence: "Orders fell 9 percent on 3 March; essentially all of it is Android 5.2, where checkout events stopped firing after the release; backend payments are flat, so revenue is unaffected; the fix ships Thursday and we will backfill the dashboard."

## Worked examples

All numbers below are computed in [code/root_cause_analysis_of_metric_changes.py](code/root_cause_analysis_of_metric_changes.py).

### Example 1: conversion fell, yet rose on every platform

| Platform | Session share before | after | Conversion before | after |
| :--- | ---: | ---: | ---: | ---: |
| Desktop | 0.400 | 0.292 | 0.0500 | 0.0510 |
| Mobile web | 0.400 | 0.554 | 0.0200 | 0.0210 |
| App | 0.200 | 0.154 | 0.0600 | 0.0610 |

- Overall conversion fell from 0.0400 to 0.0359, a 10.2 percent drop, while every platform improved by 0.1 points.
- Decomposition: total change $-0.00408$ = mix $-0.00508$ + rate $+0.00100$.
- Mobile web sessions jumped (a campaign or a search change), and mobile web converts at less than half the other platforms' rate.

The right headline is "a traffic mix shift to mobile web; within-platform conversion improved", and the follow-up is whether the new mobile traffic is worth its cost.

### Example 2: a "big drop" that is just the calendar

Daily orders over two years with weekly and yearly seasonality and a pre-holiday surge (14 to 24 December).
For the week ending Sunday 28 December 2025:

- Week-over-week: $-12.0$ percent.
  A naive z-score against all past weekly changes is $-3.4$, which looks alarming.
- The same week last year fell 13.5 percent week-over-week.
- Year-over-year the week is up 15.3 percent, close to the 16.7 percent the noise-free model expects.
  Without the surge the model expects 13.1 percent; the rest is a calendar effect: this week holds three pre-holiday surge days (22 to 24 December) against two a year earlier.

Nothing is wrong: the previous week contained the holiday surge.
Alert on deviations from a seasonal expectation, not on raw week-over-week changes.

### Example 3: a release bug found by drill-down

Orders are recorded by platform (iOS, Android, web), country (four markets) and app version.
Total orders fall 9.1 percent.
Ranking segment values by their share of the drop:

| Dimension | Value | Share of the drop |
| :--- | :--- | ---: |
| Platform | Android | 105% |
| Version | 5.2 | 100% |
| Country | BR | 37% |
| Country | IN | 28% |

- Crossing platform with version, Android 5.2 explains 102 percent of the drop (other segments drifted slightly up).
- No country explains more than 37 percent: the drop is spread across markets roughly in proportion to Android 5.2's footprint, which rules out a market-level event.
- The next checks are the release notes for Android 5.2 and a second source: if backend payments are flat, the orders are happening but not being logged, and this is an instrumentation bug, not a business problem.

## Pitfalls

- **Skipping data validation.**
  Many "drops" are pipeline delays or logging changes; check freshness and a second source first.
- **Week-over-week comparisons across holidays.**
  Compare year-over-year or against a seasonal forecast interval.
- **Stopping at the first segment that moved.**
  Every segment moves a little; rank by share of the change and look for concentration.
- **Reading a mix shift as a product problem.**
  Decompose rate changes into mix and rate before escalating.
- **Too many slices.**
  With dozens of dimensions some segment will look anomalous by chance; start with dimensions tied to plausible causes (platform, version, channel, country) and confirm with a second period.
- **Confusing correlation with the timeline for causation.**
  A release on the same day is a hypothesis; confirm with a targeted check (version split, rollback, holdout).
- **Reporting without size and confidence.**
  Say how much of the change the cause explains and how sure you are.

## Flashcards

#flashcards/ds/prod

What is the first step when a key metric drops?
?
Validate the data: pipeline freshness, a second source, definition and instrumentation changes, bot filters and time zones.

Why is week-over-week a poor baseline around holidays?
?
The calendar alone produces large changes; compare year-over-year aligned by weekday or against a seasonal forecast interval.

Write the symmetric mix-rate decomposition of a change in a weighted average.
?
$\Delta c = \sum \Delta w_s (r_{s,0}+r_{s,1})/2 + \sum \Delta r_s (w_{s,0}+w_{s,1})/2$: mix plus rate, exact with no interaction term.

How can overall conversion fall while every segment's conversion rises?
?
A mix shift toward low-converting segments: the weighted average moves with the weights (Simpson's paradox).

What does a drop concentrated in one app version suggest?
?
An internal cause tied to that release, often an instrumentation or checkout bug; confirm with release notes and a second data source.

What does a drop spread proportionally across segments suggest?
?
A broad cause: seasonality, pricing, competition or macro conditions, rather than a single broken component.

Name three internal and three external causes of a metric change.
?
Internal: releases, experiments, outages, pricing or marketing changes.
External: holidays, competitors, news or regulation, platform policy changes.

What is Twyman's law?
?
Any figure that looks interesting or different is usually wrong: check the data before explaining the change.

## Connections

- Before this: [Metrics Design](01-Metrics-Design-North-Star-and-Metric-Trees.md) and [Funnels, Cohorts and Retention](02-Funnels-Cohorts-and-Retention-Analysis.md).
- Related: [Product Sense and the Analytical Case Framework](03-Product-Sense-and-Analytical-Case-Framework.md), [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) for Simpson's paradox, and [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) for Twyman's law in experiments.
- Forecasting baselines: [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md) and [Time-Series Anomaly and Change-Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).
- Interviews: [Product and Case Interview Questions](../18-Interview-Playbook/04-Product-and-Case-Interview-Questions.md).
- In The-Distinguished-Engineer: [Incident Response, Blameless Postmortems and RCA](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_07_Reliability_and_SRE/Chapter_06_Incident_Response_Blameless_Postmortems_and_RCA.md) for the engineering side of root-cause analysis.
- In The-Data-Engineer: [data quality and pipeline monitoring](https://github.com/shreejitverma/The-Data-Engineer), where many "metric drops" originate.
- Labs: [Analyzing Police Activity with pandas](../90-Archive/03-Python/Analyzing-Police-Activity-with-pandas) for segment-level drill-downs on real data.

## Further reading

- Kitagawa, "Components of a difference between two rates", *JASA* 50 (1955): the symmetric rate decomposition.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*, Cambridge University Press (2020), chapter 3 (Twyman's law and trustworthiness) and chapter 21 (sample ratio mismatch and guardrails).
- Bickel, Hammel and O'Connell, "Sex bias in graduate admissions: data from Berkeley", *Science* 187 (1975).
- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., chapter 3, for seasonal baselines; free at [otexts.com/fpp3](https://otexts.com/fpp3/).
