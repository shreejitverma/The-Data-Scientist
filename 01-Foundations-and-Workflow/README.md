---
type: moc
status: solid
sources: []
---

# Foundations and Workflow

This section teaches what data science is for and how a project runs before any modeling starts: the roles, the lifecycle, framing a question as a decision with a measurable value, understanding what the data measure and how good they are, keeping work reproducible, and handling data about people responsibly.
These are the skills that decide whether a technically sound analysis changes anything, and they are where most failed projects actually fail.

## How to study this section

Read the notes in order on a first pass; each one assumes the previous.
If you already work as a data scientist, skim notes 01 and 02 and spend your time on 03 (expected-value framing), 04 (data quality and selection bias) and 05 (reproducibility).
Note 06 is required before you work with personal data, and it is the entry point to fairness and privacy in section 17.
Run each note's example script and change one input (a cost, a pass rate, a seed) to see how the conclusion moves.

```mermaid
flowchart LR
    N01[01 Roles] --> N02[02 Lifecycle]
    N02 --> N03[03 Framing and metrics]
    N03 --> N04[04 Data types and quality]
    N02 --> N05[05 Reproducibility]
    N04 --> N06[06 Ethics and privacy]
    N03 --> ML[08 ML foundations]
    N04 --> WR[04 Wrangling]
    N06 --> OPS[17 Fairness and privacy]
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [What Data Science Is and the Role Landscape](01-What-Data-Science-Is-and-the-Role-Landscape.md) | concept | foundation | solid | 1.5 |  |
| 02 | [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md) | concept | foundation | solid | 2 | [What Data Science Is and the Role Landscape](01-What-Data-Science-Is-and-the-Role-Landscape.md) |
| 03 | [Problem Framing and Success Metrics](03-Problem-Framing-and-Success-Metrics.md) | concept | foundation | solid | 2.5 | [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md) |
| 04 | [Data Types, Measurement and Data Quality](04-Data-Types-Measurement-and-Data-Quality.md) | concept | foundation | solid | 2.5 | [Problem Framing and Success Metrics](03-Problem-Framing-and-Success-Metrics.md) |
| 05 | [Reproducible Data Science Projects](05-Reproducible-Data-Science-Projects.md) | concept | foundation | solid | 3 | [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md) |
| 06 | [Ethics, Privacy and Responsible Data Science](06-Ethics-Privacy-and-Responsible-Data-Science.md) | concept | foundation | solid | 2.5 | [Data Types, Measurement and Data Quality](04-Data-Types-Measurement-and-Data-Quality.md) |

6 notes, about 14 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep interview playbook](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/README.md): the quant researcher path and how its interviews differ.
- [The-Distinguished-Engineer interview prep](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md): behavioral interviews and resumes for every data role.
- [The-Distinguished-Engineer Python packaging](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/README.md): dependency resolution, lockfiles and environments in depth.
- [The-Distinguished-Engineer version control](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/02-Version-Control/README.md): git internals and workflows.
- [The-Distinguished-Engineer MLOps and data platforms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/README.md): the platform side of deployment, monitoring and AI governance.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer): pipelines, warehouses and pipeline-level data quality.

## Labs

- [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap): a topic-by-topic roadmap from fundamentals to big data, with short Python scripts.
- [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path): a full course outline from Python fundamentals through statistics, machine learning and SQL interview prep.
- [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python): lesson and project notebooks that walk the workflow end to end, from a first project to web scraping and databases.
