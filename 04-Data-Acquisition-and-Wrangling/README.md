---
type: moc
status: solid
sources: []
---

# Data Acquisition and Wrangling

This section covers everything between "the data exists somewhere" and "the data is ready to analyze": reading files, calling APIs, querying databases, and then cleaning, repairing and validating what arrives.
It matters because most analysis errors are born here, silently, and because wrangling is where most of a working data scientist's hours go.
Every note pairs the concepts with a runnable example whose numbers are asserted, so each claim about pandas 3, DuckDB or a cleaning technique is checked against real output.

## How to study this section

Start with the three acquisition notes (01 to 03), then read the Data Cleaning Workflow (04), which is the spine the remaining notes hang from.
Notes 05 to 09 each deepen one item of the cleaning checklist and can be read in any order after 04.
Finish with Data Validation and Contracts (10), which turns the earlier checks into automated gates.
On a first pass, skim the web-scraping legality discussion in 02, the Little's test and multiple-imputation material in 05, and the Fellegi-Sunter weights in 09; return to them when a project needs them.
Analysts should prioritize 01, 03, 04, 07 and 08; ML practitioners should add 05 and 10 early, because imputation leakage and unvalidated inputs are common causes of models that look good offline and fail in production.

```mermaid
flowchart TD
    N01[01 Reading and Writing Data Files] --> N04[04 Data Cleaning Workflow]
    N02[02 APIs and Web Scraping] --> N04
    N03[03 SQL for Data Scientists] --> N04
    N01 --> N02
    N01 --> N07[07 Dates, Times and Time Zones]
    N04 --> N05[05 Missing Data]
    N04 --> N06[06 Outliers]
    N04 --> N07
    N04 --> N08[08 Text Cleaning and Regex]
    N08 --> N09[09 Deduplication and Entity Resolution]
    N05 --> N10[10 Data Validation and Contracts]
    N06 --> N10
    N09 --> N10
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md) | concept | foundation | solid | 3 | [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md), [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) |
| 02 | [APIs and Web Scraping](02-APIs-and-Web-Scraping.md) | concept | core | solid | 3 | [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md), [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md) |
| 03 | [SQL for Data Scientists](03-SQL-for-Data-Scientists.md) | concept | foundation | solid | 3 | [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md), [pandas Joins, Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md) |
| 04 | [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) | concept | foundation | solid | 3 | [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md), [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) |
| 05 | [Missing Data: Mechanisms and Imputation](05-Missing-Data-Mechanisms-and-Imputation.md) | concept | core | solid | 4 | [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md), [Train, Validation and Test Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 06 | [Outliers and Anomalous Values](06-Outliers-and-Anomalous-Values.md) | concept | core | solid | 3 | [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md), [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md) |
| 07 | [Dates, Times and Time Zones](07-Dates-Times-and-Time-Zones.md) | concept | core | solid | 3 | [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md), [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md) |
| 08 | [Text Cleaning and Regular Expressions](08-Text-Cleaning-and-Regular-Expressions.md) | concept | core | solid | 3 | [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md), [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md) |
| 09 | [Deduplication and Entity Resolution](09-Deduplication-and-Entity-Resolution.md) | concept | core | solid | 4 | [Text Cleaning and Regular Expressions](08-Text-Cleaning-and-Regular-Expressions.md), [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) |
| 10 | [Data Validation and Contracts](10-Data-Validation-and-Contracts.md) | concept | core | solid | 3 | [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md), [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) |

10 notes, about 32 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer): SQL in depth, schema design, query tuning, ingestion pipelines, warehouses, lakehouses and pipeline-level data quality.
- [TDE API Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/README.md): HTTP semantics, authentication, pagination, rate limiting, retries and caching from the server and client side.
- [TDE retries with backoff and jitter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/16-Resilience-Rate-Limiting-and-Idempotency/Retries-Exponential-Backoff-Full-vs-Decorrelated-Jitter-and-Stamina.md): the retry policy a data-collection client needs.
- [TDE Python csv module](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_40_Delimited_and_Configuration_Files_csv_configparser.md): CSV dialects and quoting in the standard library.
- [TDE datetime and zoneinfo](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_35_The_Anatomy_of_Time_datetime_zoneinfo.md): Python's date, time and time-zone machinery.
- [TDE regular expression engine internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_31_Regular_Expressions_Engine_Internals_re_sre_compil.md): how Python's backtracking regex engine works.
- [TDE Pydantic v2 validation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/09-Pydantic-v2-Internals-and-Validation/README.md): record-level validation at API boundaries.
- [TDE Dremel paper chapter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_13_Seminal_Papers_and_Case_Studies/Chapter_10_Dremel_Interactive_Analysis.md): the nested columnar design behind Parquet.
- [QP Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md): robust regression, influence and winsorisation.
- [QP Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md): when extreme values are the signal rather than an error.
- [QP Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md): the likelihood theory behind EM and Little's test.

## Labs

- [Introduction to Importing Data in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Importing-Data-in-Python): flat files, other file types and relational databases.
- [Intermediate Importing Data in Python](../90-Archive/04-Data-Wrangling/Intermediate-Importing-Data-in-Python): importing from the web and from APIs.
- [Streamlined Data Ingestion with pandas](../90-Archive/04-Data-Wrangling/Streamlined-Data-Ingestion-with-pandas): CSV, Excel, databases and JSON into pandas, with slides and datasets.
- [Introduction to Databases in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Databases-in-Python): SQL from Python, with slides and datasets.
- [Cleaning Data in Python](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python): common, text, categorical and advanced data problems, and record linkage.
- [Data Cleaning in Python](../90-Archive/04-Data-Wrangling/Data-Cleaning-in-Python): slides and datasets for a second cleaning course.
- [Working with Dates and Times in Python](../90-Archive/04-Data-Wrangling/Working-with-Dates-and-Times-in-Python): dates, calendars, time zones and daylight saving in Python and pandas.
- [RegEx](../90-Archive/04-Data-Wrangling/RegEx): a regular-expressions notebook.
- [pandas missing-data notebooks](../90-Archive/03-Python/Pandas/5_handling_missing_data_fillna_dropna_interpolate): `fillna`, `dropna` and `interpolate` in practice.
- [Outlier feature-engineering notebooks](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering): percentile, z-score and IQR outlier removal.
