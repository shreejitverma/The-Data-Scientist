---
type: concept
level: core
track: [analyst, product]
status: solid
prereqs: [principles-of-effective-visualization, interactive-visualization-plotly-and-altair]
est_hours: 3
sources: [Few - Information Dashboard Design 2nd ed - Analytics Press 2013, Wexler Shaffer and Cotgreave - The Big Book of Dashboards - Wiley 2017, Kandel Paepcke Hellerstein and Heer - Enterprise data analysis and visualization an interview study - IEEE TVCG 2012, https://docs.streamlit.io/develop/concepts/architecture/caching, https://dash.plotly.com/, https://panel.holoviz.org/]
---

# Dashboards and Data Apps

A dashboard is a standing answer to a recurring question: "how are we doing, and where should I look?".
A data app goes further and lets the user run an analysis (a forecast, a what-if, a model score) without asking an analyst.
Both fail in the same predictable ways: undefined metrics, too many charts, stale or slow data, and nobody who owns them.

## TL;DR

- Start from the decisions and the audience, not the data: a dashboard should answer three to five recurring questions for one audience, each with a defined action when the number moves.
- Define every metric once, in one place (a semantic or metrics layer, or one documented query); "monthly active users" summed from daily counts was 5.3 times the true number in our example.
- Lay out for scanning: headline KPIs with context (target, previous period) on top, the main trend in the largest panel, breakdowns and filters below or beside it.
- Choose BI tools (Tableau, Power BI, Looker, Superset, Metabase) for governed, self-serve reporting on warehouse tables; choose code apps (Streamlit, Dash, Panel) for custom logic, models and what-ifs.
- Make it fast and fresh on purpose: pre-aggregate additive metrics into rollups, cache queries with a time-to-live that matches the decision cadence, and show the data's freshness on the page.
- Fight sprawl: every dashboard needs an owner, a purpose and a usage check; retire what nobody opens.

## Learning objectives

- Turn a stakeholder request into a dashboard brief: audience, decisions, questions, metrics and refresh cadence.
- Design a dashboard layout with a clear visual hierarchy, appropriate KPIs and useful filters.
- Choose between a BI tool and a code-based data app, and between Streamlit, Dash and Panel.
- Explain which metrics can be pre-aggregated and which (distinct counts, ratios, percentiles) cannot be summed.
- Reason about caching, refresh schedules, latency and staleness.
- Prevent and clean up dashboard sprawl.

## Core concepts

### Kinds of dashboard

| Kind | Audience | Question | Refresh | Design emphasis |
| :--- | :--- | :--- | :--- | :--- |
| Strategic (executive) | Leadership | Are we on track against goals? | Daily to monthly | Few KPIs, targets, trends; no clutter |
| Operational | Teams running a process | Is anything broken right now? | Minutes to hourly | Alerts, thresholds, current state |
| Analytical (exploratory) | Analysts, product managers | Why did this move? | Daily | Filters, drill-downs, segment breakdowns |
| Data app | Anyone running an analysis | What happens if...? What does the model say for this case? | On demand | Inputs, model outputs, explanations |

Mixing kinds is the most common design failure: an executive page with 40 filters, or an operational page that refreshes weekly.

### Start with a brief

Before opening any tool, write one page:

1. **Audience**: who will open this, how often, on what device.
2. **Decisions**: what they will do differently depending on what they see.
3. **Questions**: three to five, each tied to a decision.
4. **Metrics**: exact definitions (numerator, denominator, filters, time window, grain), with an owner; see [Metrics Design](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md).
5. **Comparisons**: target, previous period, same period last year, or a peer group; a number without a comparison cannot be judged.
6. **Freshness**: how stale the data may be for the decision, which sets the refresh and cache policy.

### Layout and visual hierarchy

Readers scan a dashboard top-left to bottom-right, so put the most important information where the eye lands first.

```mermaid
flowchart TB
    subgraph Top[Top row: headline KPIs with comparison]
        K1[MAU vs target]
        K2[Revenue vs last month]
        K3[Conversion vs last year]
    end
    subgraph Middle[Largest panel: the main trend]
        T[Daily metric with target band and annotations]
    end
    subgraph Bottom[Breakdowns and diagnostics]
        B1[By segment or platform]
        B2[By region]
        B3[Detail table on demand]
    end
    Top --> Middle --> Bottom
```

![A dashboard layout: KPI row on top, the main trend in the largest panel, a breakdown beside it](assets/dashboard-layout-example.png)

Design rules:

- **KPI tiles carry context**: the value, its comparison (delta against target or last period) and, ideally, a sparkline; a bare number cannot be judged.
- **Use few chart types**: lines for trends, sorted bars for breakdowns, tables for lookups; avoid gauges, 3-D and pies with many slices (see [Principles](04-Principles-of-Effective-Visualization.md)).
- **Keep scales consistent** across panels showing the same metric, and start bar axes at zero.
- **Color means something**: one accent for the focus, red and green (or better, colorblind-safe orange and blue) only for good and bad against a target.
- **Filters apply globally and visibly**: show the active date range and segment filters at the top; hidden filters cause misread numbers.
- **Show freshness**: "data as of 06:00 UTC" on every page.
- **Fit one screen** for strategic and operational dashboards; scrolling hides what matters.

### Metric definitions and additivity

Most dashboard disagreements are definition disagreements.
Two tiles labeled "active users" that compute different things will both be "right" and will destroy trust in both.

Whether a metric can be rolled up decides how you can store and filter it:

| Metric type | Example | Can you sum pre-aggregated rows? | How to store |
| :--- | :--- | :--- | :--- |
| Additive | Revenue, orders, sessions | Yes, across every dimension | Rollup tables by day and segment |
| Semi-additive | Account balance, inventory, headcount | Across segments yes, across time no (take the last value) | Snapshots per period |
| Non-additive: distinct counts | DAU, MAU, unique buyers | No: a user active on two days or two platforms is counted twice | Recompute from raw, or store mergeable sketches (HyperLogLog) |
| Non-additive: ratios | Conversion rate, average order value | No: average of ratios is not the ratio of sums | Store numerator and denominator, divide at query time |
| Non-additive: quantiles | Median order value, p95 latency | No | Recompute, or store mergeable sketches (t-digest) |

> [!warning] Common mistake
> Summing daily active users over a month, or adding per-platform MAU, double-counts every user who appears more than once.
> Store numerators and denominators, recompute distinct counts from raw data, and define each metric once in a semantic layer that every dashboard queries.

### BI tools versus code-based data apps

| | BI tools (Tableau, Power BI, Looker, Superset, Metabase) | Code apps (Streamlit, Dash, Panel) |
| :--- | :--- | :--- |
| Built by | Analysts, often self-serve | Data scientists and engineers |
| Strength | Governed metrics, permissions, scheduling, drag-and-drop exploration on warehouse tables | Arbitrary Python: models, simulations, what-if inputs, custom visuals |
| Data | Warehouse queries, extracts, semantic layers (for example LookML) | Anything Python can read |
| Weakness | Custom logic and models are awkward | You own hosting, auth, testing and maintenance |
| Use for | Recurring business reporting | Model demos, scenario tools, internal analytical apps |

Among the code frameworks:

| Framework | Model | Good for |
| :--- | :--- | :--- |
| Streamlit | The script reruns top to bottom on every interaction; widgets are function calls | The fastest path from notebook to app; prototypes and internal tools |
| Dash | Plotly figures plus explicit callbacks from inputs to outputs | Production apps with complex interactions and fine control |
| Panel | HoloViz ecosystem; reactive functions and widgets; works in notebooks and as a server | Apps that mix many plotting libraries, large data with Datashader |

The snippets below are not executed here; Streamlit and Dash are not installed in this vault's environment.

```python
import streamlit as st  # the script reruns on every widget change, so cache expensive work

@st.cache_data(ttl=900)                       # recompute at most every 15 minutes per argument set
def load_daily(platform: str) -> pd.DataFrame:
    return run_query("select day, dau from daily where platform = ?", platform)

platform = st.selectbox("Platform", ["ios", "android", "web"])
df = load_daily(platform)
st.metric("Average DAU", f"{df['dau'].mean():,.0f}")
st.line_chart(df, x="day", y="dau")
```

```python
from dash import Dash, Input, Output, dcc, html, callback  # explicit callbacks map inputs to outputs
import plotly.express as px

app = Dash(__name__)
app.layout = html.Div([dcc.Dropdown(["ios", "android", "web"], "ios", id="platform"),
                       dcc.Graph(id="trend")])

@callback(Output("trend", "figure"), Input("platform", "value"))
def update(platform):
    return px.line(load_daily(platform), x="day", y="dau")
```

### Speed and freshness

Dashboard latency is dominated by the queries behind it.
In order of impact:

1. **Pre-aggregate** additive metrics into rollup tables at the grain the dashboard needs (day by segment), built by the data pipeline; see [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) for warehouse modeling.
2. **Cache** query results with a time-to-live (TTL) matched to the decision cadence; a daily-decision dashboard does not need second-fresh data.
3. **Limit filter combinations** to those people use; every new combination is a cache miss.
4. **Push computation to the warehouse** rather than pulling raw rows into Python (see [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md)).

Every cache trades latency for staleness: with a 15-minute TTL, a reader may see numbers up to 15 minutes old.
State it on the page.

### Avoiding dashboard sprawl

Dashboards are cheap to create and expensive to maintain, so organizations accumulate hundreds that disagree with each other.
Kandel and colleagues' interview study of enterprise analysts found that discovering, wrangling and profiling data were among their biggest pain points, and sprawl makes all three worse.

- Give each dashboard an owner, a purpose statement and a review date.
- Track usage (views, unique viewers) and archive what nobody opened in 90 days.
- Build on certified, shared metric definitions rather than custom SQL per page.
- Prefer improving an existing dashboard to creating a near-duplicate.
- Retire a dashboard when its decision no longer exists.

## Worked examples

All numbers below are computed in [code/dashboards_and_data_apps.py](code/dashboards_and_data_apps.py) on simulated activity for 20,000 users over 30 days; the layout figure comes from the same file run with `--figures`.

### Example 1: three "active user" numbers

| Definition | Value |
| :--- | ---: |
| Average daily active users (DAU) | 2,604 |
| Monthly active users (MAU): distinct users active at least once in 30 days | 14,668 |
| Sum of the 30 daily DAU values | 78,127 (5.3 times MAU) |
| Sum of per-platform MAU (android 5,868 + iOS 5,085 + web 9,002) | 19,955 (36 percent above MAU) |

Only the second row is MAU.
The third counts a user once per active day; the fourth counts a user once per platform used.
Stickiness, DAU divided by MAU, is 17.8 percent: the average user is active on about one day in six.

### Example 2: what a cache buys

A dashboard is loaded 2,000 times in an 8-hour day, across 40 filter combinations whose popularity follows a Zipf law (the most popular combination is chosen twice as often as the second).
Each uncached query takes 2 seconds.

- With a 15-minute TTL cache, the warehouse runs 592 queries instead of 2,000: a 70 percent hit rate.
- The average wait falls from 2.0 to 0.59 seconds.
- The price is that numbers can be up to 15 minutes stale.

Popular combinations are almost always cached; the long tail of rare filters still pays full price, which is the argument for limiting filter combinations.

### Example 3: rollups are exact for sums, wrong for distinct counts

The raw activity table has 86,737 rows; a daily rollup by platform has 90 rows, 964 times fewer.

- Revenue summed from the rollup equals revenue from the raw table exactly (20,175.65), because revenue is additive.
- Summing the rollup's daily distinct-user counts gives 86,737 "users", against 14,668 distinct users in the raw data.

So the dashboard can read revenue from the small rollup, but MAU must be recomputed from raw rows (or from mergeable sketches).

## Pitfalls

- **Building before writing the brief.**
  Without named decisions the dashboard becomes a data dump; write audience, decisions, questions and definitions first.
- **Numbers without comparisons.**
  Show the target, previous period or same period last year next to every KPI.
- **Inconsistent metric definitions.**
  Define each metric once in a semantic layer or shared query and reference it everywhere.
- **Summing non-additive metrics.**
  Distinct counts, ratios and quantiles cannot be summed across time or segments; store numerators, denominators or sketches.
- **Too many charts and filters.**
  Cap a page at the questions in the brief; move exploration to a separate analytical page.
- **Silent staleness.**
  Show the data's as-of time on the page and alert when a refresh fails.
- **Streamlit apps without caching.**
  The whole script reruns on every click; cache loads and model calls with `st.cache_data` and `st.cache_resource`.
- **No owner.**
  Unowned dashboards rot and contradict newer ones; assign an owner and review usage.

## Flashcards

#flashcards/ds/viz

What four things should a dashboard brief state before any building starts?
?
The audience, the decisions it supports, the three to five questions it answers, and exact metric definitions with comparisons and freshness requirements.

Why can you not sum daily active users to get monthly active users?
?
DAU is a distinct count; a user active on several days is counted once per day, so the sum overstates MAU (5.3 times in the example).

Which metrics are safe to pre-aggregate and sum from rollup tables?
?
Additive metrics such as revenue, orders and sessions; distinct counts, ratios and quantiles are not additive.

How should a ratio metric such as conversion rate be stored for dashboards?
?
Store the numerator and denominator separately and divide after summing; the average of ratios is not the ratio of sums.

What trade-off does a dashboard cache with a TTL make?
?
Lower latency and warehouse load in exchange for staleness up to the TTL; in the example a 15-minute TTL gave a 70 percent hit rate.

When do you choose a code-based data app over a BI tool?
?
When you need custom Python logic such as models, simulations or what-if inputs; BI tools are better for governed, recurring reporting on warehouse tables.

What is Streamlit's execution model and its main performance trap?
?
The script reruns top to bottom on every interaction, so uncached data loads and model calls rerun on every click; cache them.

What belongs in the top row of a strategic dashboard?
?
A few headline KPIs, each with a comparison (target or previous period) and ideally a sparkline.

Name three practices that prevent dashboard sprawl.
?
An owner and purpose per dashboard, usage tracking with archiving of unused pages, and shared certified metric definitions.

## Connections

- Before this: [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md) and [Interactive Visualization](07-Interactive-Visualization-Plotly-and-Altair.md).
- Next: [Data Storytelling and Communicating Results](09-Data-Storytelling-and-Communicating-Results.md), for the one-off analyses dashboards cannot replace.
- Metrics: [Metrics Design, North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md) and [Root Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md), the playbook for when a dashboard number moves.
- Data plumbing: [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md) and [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md).
- Model monitoring dashboards: [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- In The-Data-Engineer: [warehouses, rollups and semantic layers](https://github.com/shreejitverma/The-Data-Engineer) that dashboards should query.
- In The-Distinguished-Engineer: [USE and RED methodologies](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/USE-RED-and-Systems-Performance-Methodologies.md) for operational dashboard design and alerting on symptoms, and [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) for ML monitoring dashboards.
- Labs: [Plotly notebooks](../90-Archive/05-EDA-and-Visualization/Data-Visualization/Plotly) for the chart components and [churn measurements](../90-Archive/05-EDA-and-Visualization/Data-Analysis/churn_measurements.py) for metric definitions in code.

## Further reading

- Few, *Information Dashboard Design*, 2nd ed., Analytics Press (2013): the classic on at-a-glance monitoring displays.
- Wexler, Shaffer and Cotgreave, *The Big Book of Dashboards*, Wiley (2017): real dashboards with critiques, organized by business scenario.
- Kandel, Paepcke, Hellerstein and Heer, "Enterprise data analysis and visualization: an interview study", *IEEE TVCG* 18(12) (2012).
- [Streamlit documentation on caching](https://docs.streamlit.io/develop/concepts/architecture/caching), [Dash documentation](https://dash.plotly.com/) and [Panel documentation](https://panel.holoviz.org/).
