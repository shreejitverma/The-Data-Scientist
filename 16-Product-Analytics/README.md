---
type: moc
status: solid
sources: []
---

# Product Analytics

This section teaches the analytics that run a product: choosing a north star and the input metrics behind it, measuring funnels, cohorts and retention, structuring open-ended product questions, and explaining why a metric moved.
These are the daily tools of product and decision scientists and the core of product-sense interviews.
Experimentation and causal inference, which product analytics relies on, live in [07 Experimentation and Causal Inference](../07-Experimentation-and-Causal-Inference/README.md).

## How to study this section

Start with 01, because every later note decomposes a metric along the tree it introduces.
Read 02 next for the measurement toolkit (funnels, cohort tables, growth accounting).
Read 03 and 04 in either order: 03 for launch decisions and open-ended cases, 04 for the "metric dropped" playbook.
On a first pass you can skip the Goodhart taxonomy in 01 and the retention-definition comparison in 02.

```mermaid
flowchart TD
    N01[01 Metrics design: north star and metric trees] --> N02[02 Funnels, cohorts and retention]
    N01 --> N03[03 Product sense and case framework]
    N02 --> N03
    N01 --> N04[04 Root-cause analysis of metric changes]
    N02 --> N04
    EXP[07 Experimentation section] -.-> N03
    TS[14 Forecasting and anomaly detection] -.-> N04
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Metrics Design: North Star and Metric Trees](01-Metrics-Design-North-Star-and-Metric-Trees.md) | concept | core | solid | 3 | [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| 02 | [Funnels, Cohorts and Retention Analysis](02-Funnels-Cohorts-and-Retention-Analysis.md) | concept | core | solid | 4 | [Metrics Design: North Star and Metric Trees](01-Metrics-Design-North-Star-and-Metric-Trees.md), [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md) |
| 03 | [Product Sense and the Analytical Case Framework](03-Product-Sense-and-Analytical-Case-Framework.md) | concept | core | solid | 3 | [Metrics Design: North Star and Metric Trees](01-Metrics-Design-North-Star-and-Metric-Trees.md), [Funnels, Cohorts and Retention Analysis](02-Funnels-Cohorts-and-Retention-Analysis.md) |
| 04 | [Root-Cause Analysis of Metric Changes](04-Root-Cause-Analysis-of-Metric-Changes.md) | concept | core | solid | 3 | [Metrics Design: North Star and Metric Trees](01-Metrics-Design-North-Star-and-Metric-Trees.md), [Funnels, Cohorts and Retention Analysis](02-Funnels-Cohorts-and-Retention-Analysis.md) |

4 notes, about 13 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [QP Estimation and Fermi Problems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/04-Estimation-and-Fermi-Problems.md): decomposition, log-space error arithmetic and interval answers for estimation questions.
- [QP Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md): the testing theory behind metric comparisons and alert thresholds.
- [TDE SLIs, SLOs and Error Budgets](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_07_Reliability_and_SRE/Chapter_01_SLIs_SLOs_and_Error_Budget_Engineering.md): reliability metrics, the usual guardrails on product launches.
- [TDE Incident Response, Blameless Postmortems and RCA](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_07_Reliability_and_SRE/Chapter_06_Incident_Response_Blameless_Postmortems_and_RCA.md): the engineering side of root-cause analysis.
- [TDE Interview Prep](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md): behavioral interviews that accompany product-sense rounds.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer): event pipelines, warehouse modeling and SQL that produce the tables these analyses query.

## Labs

- [DataCamp-Projects](../90-Archive/19-Projects/DataCamp-Projects): short guided projects (for example the Google Play app market) to practice defining and comparing engagement metrics.
- [Analyzing-Police-Activity-with-pandas](../90-Archive/03-Python/Analyzing-Police-Activity-with-pandas): segment-level drill-downs and time-based grouping on real records.
- [Exploratory-Data-Analysis-in-Python](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python): EDA habits that underpin funnel and cohort work.
- [Data-Scientist-Career-Path](../90-Archive/18-Career/Data-Scientist-Career-Path): a career-track course whose hypothesis-testing, summary-statistics and SQL-interview modules support metric work.
