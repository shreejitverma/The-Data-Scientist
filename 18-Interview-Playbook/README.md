---
type: moc
status: solid
sources: []
---

# Interview Playbook

This section turns the rest of the vault into interview performance: how data-science loops differ by role, a 6- and 12-week preparation plan, and problem sets for each technical round with answers linked back to the notes that teach them.
Every numeric answer is computed and asserted in this section's `code/` folder, so you can trust the arithmetic and rerun it.
Behavioral and resume preparation, quant interviews and algorithm rounds have homes in the sibling vaults, linked below.

## How to study this section

Start with 01 to identify your role variant and pick a plan.
Then work the problem sets for the rounds your target loop includes: 05 (SQL) for everyone, 02 (statistics) and 04 (product) for analytics and product roles, 03 (ML) and 07 (system design) for ML roles.
Attempt each problem before opening its solution, and add every miss to an error log.
Read 06 before your first take-home, and come back to it before the presentation.
Review the flashcard deck `#flashcards/ds/int` daily during the plan.

```mermaid
flowchart TD
    N01[01 Loop and preparation plan] --> N05[05 SQL and data manipulation]
    N01 --> N02[02 Statistics and probability]
    N01 --> N03[03 Machine learning]
    N02 --> N04[04 Product and case]
    N03 --> N07[07 ML system design]
    N04 --> N06[06 Take-home and presentation]
    N05 --> N06
    N07 --> N06
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Data Science Interview Loop and Preparation Plan](01-Data-Science-Interview-Loop-and-Preparation-Plan.md) | concept | foundation | solid | 2 | [What Data Science Is and the Role Landscape](../01-Foundations-and-Workflow/01-What-Data-Science-Is-and-the-Role-Landscape.md) |
| 02 | [Statistics and Probability Interview Questions](02-Statistics-and-Probability-Interview-Questions.md) | problem-set | core | solid | 5 | [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [A/B Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md) |
| 03 | [Machine Learning Interview Questions](03-Machine-Learning-Interview-Questions.md) | problem-set | core | solid | 6 | [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md), [Train, Validation and Test Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 04 | [Product and Case Interview Questions](04-Product-and-Case-Interview-Questions.md) | problem-set | core | solid | 5 | [Product Sense and the Analytical Case Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md), [Metrics Design: North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md), [A/B Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Root-Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md) |
| 05 | [SQL and Data Manipulation Interview Prep](05-SQL-and-Data-Manipulation-Interview-Prep.md) | problem-set | core | solid | 6 | [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md), [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md), [pandas Joins, Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md) |
| 06 | [Take-Home Assignments and Presentations](06-Take-Home-Assignments-and-Presentations.md) | concept | core | solid | 3 | [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Data Storytelling and Communicating Results](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) |
| 07 | [ML System Design Interviews](07-ML-System-Design-Interviews.md) | concept | advanced | solid | 5 | [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md), [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md), [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |

7 notes, about 32 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Distinguished-Engineer: Interview Prep](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md) - behavioral answers in STAR form, resume guidance and mock interview transcripts.
- [The-Distinguished-Engineer: Data Structures and Algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/README.md) - algorithm and coding rounds.
- [The-Distinguished-Engineer: System Design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/README.md) - infrastructure behind ML system design answers.
- [The-Distinguished-Engineer: Interview Command Center](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/16-Interview-Command-Center/00-Dashboard.md) - tracking roles, companies and a pipeline of applications.
- [The-Quant-Prep: Interview Playbook](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/README.md) - quant research and trading loops, mental math, brainteasers, offers and negotiation.
- [The-Quant-Prep: Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md) - classic probability puzzles, complementary to the applied statistics questions here.
- [The-Quant-Prep: Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md) - estimation and inference theory questions.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) - SQL depth, query performance and schema design.

## Labs

- [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path) - a full curriculum that ends with SQL interview drills on aggregates, joins and window functions.
- [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap) - a topic-by-topic checklist of the field, useful for spotting gaps.
- [Statistical Thinking in Python](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) - bootstrap and hypothesis-testing exercises.
- [DataCamp projects](../90-Archive/19-Projects/DataCamp-Projects) - small end-to-end analyses to practice take-home structure.
- [Case Study: School Budgeting with Machine Learning](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python) - a take-home-sized ML problem.
