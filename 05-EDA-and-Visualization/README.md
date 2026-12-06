---
type: moc
status: solid
sources: []
---

# EDA and Visualization

This section teaches how to look at data before modeling it and how to show it to others once you understand it.
The first three notes are the exploratory toolkit: a question-driven workflow, then one variable at a time, then relationships.
The rest are about seeing and showing: perception-backed design principles, the Python plotting stack (Matplotlib, seaborn, Plotly and Altair), dashboards and data apps, and turning an analysis into a story someone acts on.
Most modeling mistakes and most ignored analyses trace back to skipping one of these steps.

## How to study this section

Read 01 to 04 in order: they are the core of the analyst track and the foundation for every later section.
Study 05 and 06 next, with a notebook open, because every figure in this vault is drawn with Matplotlib and seaborn.
On a first pass you can skim 07 (interactive tools) and 08 (dashboards) unless you build reports or apps for others.
Read 09 before any project write-up, take-home assignment or stakeholder presentation.

```mermaid
flowchart LR
    N01[01 EDA workflow] --> N02[02 Univariate]
    N02 --> N03[03 Bivariate and multivariate]
    N01 --> N04[04 Principles of visualization]
    N03 --> N04
    N04 --> N05[05 Matplotlib]
    N05 --> N06[06 seaborn]
    N06 --> N07[07 Plotly and Altair]
    N04 --> N07
    N07 --> N08[08 Dashboards and data apps]
    N04 --> N08
    N04 --> N09[09 Data storytelling]
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md) | concept | foundation | solid | 3 | [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md), [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md) |
| 02 | [Univariate Analysis and Distributions](02-Univariate-Analysis-and-Distributions.md) | concept | foundation | solid | 3 | [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md) |
| 03 | [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) | concept | foundation | solid | 4 | [Univariate Analysis and Distributions](02-Univariate-Analysis-and-Distributions.md) |
| 04 | [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md) | concept | core | solid | 4 | [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md), [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) |
| 05 | [Matplotlib Anatomy and Customization](05-Matplotlib-Anatomy-and-Customization.md) | concept | core | solid | 3 | [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md), [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md) |
| 06 | [Seaborn Statistical Visualization](06-Seaborn-Statistical-Visualization.md) | concept | core | solid | 3 | [Matplotlib Anatomy and Customization](05-Matplotlib-Anatomy-and-Customization.md), [pandas Reshaping: Pivot, Melt and Tidy Data](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md) |
| 07 | [Interactive Visualization with Plotly and Altair](07-Interactive-Visualization-Plotly-and-Altair.md) | concept | core | solid | 3 | [Seaborn Statistical Visualization](06-Seaborn-Statistical-Visualization.md), [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md) |
| 08 | [Dashboards and Data Apps](08-Dashboards-and-Data-Apps.md) | concept | core | solid | 3 | [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md), [Interactive Visualization with Plotly and Altair](07-Interactive-Visualization-Plotly-and-Altair.md) |
| 09 | [Data Storytelling and Communicating Results](09-Data-Storytelling-and-Communicating-Results.md) | concept | core | solid | 3 | [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md) |

9 notes, about 29 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep: Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) - the distribution families whose shapes univariate EDA looks for.
- [The-Quant-Prep: Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) - formal tail diagnostics (QQ, mean excess and Hill plots) behind the QQ-plot reading here.
- [The-Quant-Prep: Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) - the law of total probability behind Simpson's paradox and base-rate communication.
- [The-Quant-Prep: Joint Distributions and Transformations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/05-Joint-Distributions-and-Transformations.md) - correlation versus dependence.
- [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) - why many exploratory looks inflate false discoveries.
- [The-Quant-Prep: Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) - the theory behind seaborn's default error bars.
- [The-Distinguished-Engineer: Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) - the language features the plotting APIs rely on.
- [The-Distinguished-Engineer: USE and RED methodologies](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/USE-RED-and-Systems-Performance-Methodologies.md) - operational dashboard design and alerting.
- [The-Distinguished-Engineer: Statistics for Benchmarks and HDR Histograms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/Statistics-for-Benchmarks-Coordinated-Omission-and-HDR-Histograms.md) - reporting quantiles of skewed latency distributions.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) - warehouses, rollups and SQL profiling that feed dashboards and large-scale EDA.

## Labs

- [Exploratory Data Analysis in Python](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python) - read, clean and validate; distributions; relationships; multivariate thinking, with survey datasets.
- [Data Analysis](../90-Archive/05-EDA-and-Visualization/Data-Analysis) - a churn analysis notebook and measurement script.
- [Python Data Science Handbook Matplotlib notebooks](../90-Archive/05-EDA-and-Visualization/MatPlotLib) - line, scatter, histogram, legend, colorbar, subplot, annotation and style notebooks.
- [Introduction to Data Visualization with Matplotlib](../90-Archive/05-EDA-and-Visualization/Introduction-to-Data-Visualization-with-Matplotlib) and [Data Visualization with Matplotlib](../90-Archive/05-EDA-and-Visualization/Data-Visualization-with-Matplotlib) - course slides, datasets and scripts.
- [Introduction to Data Visualization with Seaborn](../90-Archive/05-EDA-and-Visualization/Introduction-to-Data-Visualization-with-Seaborn), [Intermediate Data Visualization with Seaborn](../90-Archive/05-EDA-and-Visualization/Intermediate-Data-Visualization-with-Seaborn) and [Data Visualization with Seaborn](../90-Archive/05-EDA-and-Visualization/Data-Visualization-with-Seaborn) - seaborn course material from basics to data-aware grids.
- [Data Visualization notebooks](../90-Archive/05-EDA-and-Visualization/Data-Visualization) - Matplotlib, seaborn and Plotly chart-type notebooks.
- [Data Visualization for Everyone](../90-Archive/05-EDA-and-Visualization/Data-Visualization-for-Everyone) - an introductory course chapter on chart design.
