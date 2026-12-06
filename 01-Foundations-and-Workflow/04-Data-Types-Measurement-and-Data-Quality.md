---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [problem-framing-and-success-metrics]
est_hours: 2.5
sources: [Stevens - On the Theory of Scales of Measurement - Science 1946, Velleman and Wilkinson - Nominal Ordinal Interval and Ratio Typologies Are Misleading - The American Statistician 1993, Wang and Strong - Beyond Accuracy - What Data Quality Means to Data Consumers - JMIS 1996, Batini and Scannapieco - Data and Information Quality 2016, Mangel and Samaniego - Abraham Wald's Work on Aircraft Survivability - JASA 1984]
---

# Data Types, Measurement and Data Quality

Before any model, you must know what each column measures, which operations are meaningful on it, how good it is, and how the rows came to be in your table.
Most analytical errors are not modeling errors; they are measurement and selection errors that no algorithm can undo.

## TL;DR

- Stevens' levels of measurement: nominal (labels), ordinal (order), interval (differences, arbitrary zero), ratio (true zero); each level allows the statistics of the levels below it plus its own.
- Means of ordinal codes depend on an arbitrary coding: a monotone recoding can reverse which group has the higher mean, while medians stay put.
- Data quality has six standard dimensions: accuracy, completeness, consistency, timeliness, validity and uniqueness; measure each as a rate, not an impression.
- Ask how the data were generated: who or what produced each row, and who is missing; a perfect table of the wrong population is useless.
- Selection and survivorship bias are data-quality problems: in the worked examples, dropping closed funds adds 1 point a year to mean returns, and training only on approved loans hides most of the score's signal.

## Learning objectives

- Classify a variable by level of measurement and by structure, and choose the statistics and encodings it allows.
- Show by example why averaging ordinal codes can mislead.
- Define and compute the six data-quality dimensions on a real table.
- Describe the data generating process of a dataset and identify selection, survivorship and measurement problems in it.
- Write data-quality checks that run on every refresh.

## Core concepts

### Levels of measurement

Stevens (1946) classified scales by the transformations that leave their meaning unchanged.

| Level | Meaning preserved | Examples | Meaningful operations | Typical summary | Typical encoding for ML |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Nominal | Identity only | Country, product ID, blood type | $=$, $\ne$, counts | Mode, frequency table | One-hot, target or hashing encoding |
| Ordinal | Order | Likert ratings, T-shirt size, education level | $<$, $>$, ranks | Median, percentiles | Ordinal integers, or one-hot if few levels |
| Interval | Differences | Temperature in Celsius, calendar dates, IQ | $+$, $-$ of differences | Mean, standard deviation | Numeric, often centered |
| Ratio | Ratios, true zero | Revenue, weight, duration, counts, Kelvin | $\times$, $\div$, logs | Geometric mean, coefficient of variation | Numeric, log for skewed positives |

> [!tip] Intuition
> Ask what you can do to the numbers without changing the information.
> Relabel countries any way you like (nominal), stretch the gaps between Likert codes (ordinal), shift the zero of temperature (interval), or only change units (ratio).
> A statistic is meaningful if its conclusion survives those changes.

Two traps follow from this table.
On an interval scale, ratios are meaningless: 20 C is not "twice as warm" as 10 C.
On an ordinal scale, means are coding-dependent: the distance between "agree" and "strongly agree" is not defined, so neither is their average.

Velleman and Wilkinson (1993) warn against applying the typology mechanically: the level depends on the question, counts can be treated as ratio data or as categories, and an ordinal score with many levels is often analyzed as interval with no harm.
Use the levels as a check on whether a conclusion depends on an arbitrary choice, not as a rulebook.

### Other ways to type data

| Axis | Categories | Why it matters |
| :--- | :--- | :--- |
| Structure | Structured (tables), semi-structured (JSON, logs, XML), unstructured (text, images, audio) | Determines storage, parsing and which models apply |
| Discrete or continuous | Counts and categories versus measurements | Choice of distribution (Poisson versus normal) and of plots |
| Cross-sectional, time series, panel | One time point, one unit over time, many units over time | Validation design and leakage risk |
| Grain | One row per event, per user, per user-day | Joins and aggregations silently change it |
| Machine type | int, float, string, bool, datetime, categorical | Wrong dtypes waste memory and break comparisons |

The **grain** deserves emphasis: always be able to say in one sentence what one row is.
Most join bugs are grain bugs, such as joining a per-order table to a per-user table and double-counting revenue (see [pandas joins](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md)).

> [!info] pandas 3 dtypes
> pandas 3 infers text columns as the new `str` dtype (Arrow-backed when pyarrow is installed), with missing values as `NaN` rather than mixed Python objects.
> Nullable integer and boolean dtypes keep integers integral when values are missing.
> See [the pandas data model](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md).

### The six data-quality dimensions

Wang and Strong (1996) showed that data consumers judge quality along many dimensions beyond accuracy; practice has settled on six measurable ones.

| Dimension | Question | Rule written as a rate | Example check |
| :--- | :--- | :--- | :--- |
| Accuracy | Does the value match reality? | Share of audited values equal to the trusted source | Compare a sample with the source system or a manual audit |
| Completeness | Is the value present? | Share of non-missing values in required fields | `df[col].notna().mean()` |
| Consistency | Do related values agree, within and across tables? | Share of rows passing cross-field rules | `ship_ts >= order_ts`, `total == qty * price` |
| Timeliness | Is the value available when needed? | Share of rows loaded within the latency target | `loaded_ts - event_ts <= 24h` |
| Validity | Does the value conform to type, format and domain? | Share of values inside the allowed domain | ISO country codes, email pattern, `qty > 0` |
| Uniqueness | Is each entity recorded once? | 1 minus the duplicate rate on the key | `1 - df[key].duplicated().mean()` |

Accuracy is the hardest: every other dimension can be checked from the table itself, but accuracy needs an external reference.
A value can be complete, valid, consistent and unique and still be wrong.

```mermaid
flowchart TD
    A[New or refreshed table] --> B{Grain and key unique?}
    B -- no --> B1[Deduplicate or fix the grain, log the rule]
    B -- yes --> C{Types and domains valid?}
    C -- no --> C1[Coerce, flag or quarantine invalid rows]
    C -- yes --> D{Required fields complete?}
    D -- no --> D1[Investigate the missingness mechanism]
    D -- yes --> E{Cross-field and cross-table rules consistent?}
    E -- no --> E1[Trace to the source system, fix upstream]
    E -- yes --> F{Fresh enough for the decision?}
    F -- no --> F1[Alert the pipeline owner]
    F -- yes --> G{Sample audit against a trusted source accurate?}
    G -- no --> G1[Quantify the error, decide if usable]
    G -- yes --> H[Use the data, keep the checks running on every refresh]
```

### The data generating process

Every dataset is the output of a process: people, sensors, software and policies decided which rows exist and what values they hold.
Writing that process down is the single most useful thing to do before analysis.

- **Who or what creates a row?** A user action, a batch job, a sensor reading, a human entering a form.
- **Who is missing?** Users who churned before logging was added, customers who were never approved, sensors that failed.
- **How was each value measured?** Self-reported, inferred, defaulted, imputed upstream, rounded.
- **What changed over time?** Definitions, logging code, product flows, policies; a "drop" in a metric is often a logging change.

> [!warning] Measurement validity
> A field can be accurate and still not measure what you think.
> "Time on page" includes tabs left open; "number of support tickets" measures both problems and willingness to complain.
> Ask what the field measures, not what its name says.

### Selection bias and survivorship bias

Selection bias occurs when the rows you observe are chosen by a process related to the outcome you study.
It is a data-quality problem because no amount of cleaning fixes it; only knowing the selection process does.

- **Survivorship bias**: only units that survived a filter remain.
  Abraham Wald's analysis of returning WWII bombers (described in Mangel and Samaniego 1984) recommended armoring where the returning planes had **no** holes, because planes hit there did not return.
  Fund databases that drop closed funds, startup studies that sample unicorns, and churn analyses that include only current customers all have it.
- **Selection on the outcome or on a correlate**: a lender observes repayment only for approved applicants; a survey hears only from people who chose to respond; a recommender logs clicks only on items it chose to show.
- **Consequences**: averages are biased, and relationships are attenuated or even reversed inside the selected sample.

Fixes depend on the mechanism: recover the missing units (closed funds, rejected applicants), randomize a small exploration slice, model the selection (inverse probability weights, Heckman-type corrections), or restrict the claim to the selected population.

## Worked examples

All numbers below are computed in [code/data_types_measurement_and_data_quality.py](code/data_types_measurement_and_data_quality.py).

### Example 1: interval scales have no meaningful ratios

20 C and 10 C have a Celsius ratio of 2, but the physical ratio (in Kelvin, which has a true zero) is $293.15/283.15 = 1.0353$, and in Fahrenheit it is $68/50 = 1.36$.
The ratio depends on the arbitrary zero, so it is meaningless.
The difference is meaningful: 10 C apart is 18 F apart whichever pair you pick.

### Example 2: averaging ordinal codes

One hundred respondents in group A all answer 4 on a 1 to 5 scale; in group B, 40 answer 1 and 60 answer 5.

- With codes 1 to 5, the means are A 4.0 and B 3.4: A looks more satisfied.
- Recode "5" as 10, an equally valid order-preserving coding, and the means become A 4.0 and B 6.4: B looks more satisfied.
- The medians are A 4 and B 5 under the first coding, and B is ahead under every order-preserving coding.

The ordering of the means was an artifact of the coding; report the median or the full distribution, and notice that B is polarized, which no single number shows.

### Example 3: measuring the six dimensions

An orders extract of 10,200 rows had problems injected at known rates; the checks recover them:

| Dimension | Check | Rate passing |
| :--- | :--- | --: |
| Completeness | email present | 0.9706 |
| Uniqueness | `order_id` not repeated | 0.9804 |
| Validity | email matches a pattern (among present) | 0.9899 |
| Validity | country is an ISO code ("UK" is not; "GB" is) | 0.9951 |
| Validity | quantity positive | 0.9951 |
| Consistency | shipped after ordered | 0.9902 |
| Consistency | total equals quantity times price | 0.9853 |
| Timeliness | loaded within 24 hours | 0.9810 |

Every dimension passes above 97 percent, which sounds fine, until you see the impact:

- 100 totals recorded in cents instead of dollars (1 percent of rows) inflate total revenue by 98 percent.
- 200 duplicated rows (2 percent) inflate revenue by another 2.1 percent.

Quality rates must be read with the impact of the failures on the metric you report, not as a percentage of rows.

### Example 4: survivorship bias in fund returns

2,000 funds draw annual returns with mean 5 percent and standard deviation 15 percent for 10 years.
A fund whose cumulative value falls below 70 percent of its start is closed and drops out of the database: 14.2 percent of funds.

- Mean annual return over all funds: 4.83 percent.
- Mean annual return over surviving funds: 5.84 percent.

Studying only survivors overstates returns by about 1.0 percentage point a year, with no error in any recorded value.

### Example 5: selection on approval

200,000 applicants have a risk score; default probability falls with the score, and only applicants with a score above 0.5 are approved (30.7 percent).

- Default rate over all applicants is 19.04 percent; over approved applicants it is 2.86 percent.
- The correlation between score and default is $-0.45$ over all applicants but only $-0.086$ among the approved.

A model trained on approved loans alone sees a weak relationship and a low base rate, and it will be badly miscalibrated if the approval policy is loosened.
This is the reject inference problem; the cure is outcome data on a randomized slice of otherwise-rejected applicants.

## Pitfalls

- **Treating ID-like numbers as numeric.**
  ZIP codes, product IDs and phone numbers are nominal; averaging or scaling them is meaningless, and reading them as integers drops leading zeros.
- **Averaging Likert scores without a check.**
  Report medians and distributions, or test whether the conclusion survives a different coding.
- **Reporting quality as row percentages only.**
  A 1 percent unit error can double a revenue total; weigh each failure by its impact on the metric.
- **Checking quality once.**
  Quality decays with every upstream change; run the checks on every refresh and alert on drops (see [data validation and contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md)).
- **Analyzing survivors as if they were the population.**
  Ask who left the data and why before computing any average.
- **Training on data selected by the previous model.**
  The next model learns the old policy's blind spots; keep a randomized exploration slice.
- **Not knowing the grain.**
  Write down what one row is before every join and every aggregate.

## Flashcards

#flashcards/ds/found

Name Stevens' four levels of measurement and what each preserves.
?
Nominal preserves identity, ordinal preserves order, interval preserves differences (arbitrary zero), ratio preserves ratios (true zero).

Why is "20 C is twice as warm as 10 C" wrong?
?
Celsius is an interval scale with an arbitrary zero; in Kelvin the ratio is 1.035, so the factor of 2 is an artifact of where zero was put.

Why can the mean of Likert codes mislead?
?
The gaps between ordinal codes are undefined; an order-preserving recoding can reverse which group has the higher mean, while medians keep their order.

List the six standard data-quality dimensions.
?
Accuracy, completeness, consistency, timeliness, validity, uniqueness.

Which data-quality dimension cannot be checked from the table alone, and why?
?
Accuracy: it needs comparison with an external trusted source, since a value can be complete, valid, consistent and unique and still be wrong.

What is the grain of a table, and why does it matter?
?
What one row represents (per order, per user, per user-day).
Joining tables of different grain without aggregating first duplicates rows and inflates totals.

What is survivorship bias?
?
Analyzing only units that passed a filter (surviving funds, returning planes, current customers), which biases averages because the filtered-out units differ systematically.

Why does training only on approved loans mislead a credit model?
?
Outcomes are observed only above the approval cutoff, so the base rate is too low and the score-default relationship is attenuated; the model fails when the policy changes.

What questions describe a data generating process?
?
Who or what creates each row, who is missing, how each value is measured, and what changed over time in definitions, logging and policy.

## Connections

- Before this: [Problem Framing and Success Metrics](03-Problem-Framing-and-Success-Metrics.md).
- Next: [Reproducible Data Science Projects](05-Reproducible-Data-Science-Projects.md), then the cleaning workflow in [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md) and [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md).
- Related: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for encodings by level, [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md) for summaries by level, and [Matching, Propensity Scores and Weighting](../07-Experimentation-and-Causal-Inference/09-Matching-Propensity-Scores-and-Weighting.md) for correcting selection.
- In The-Quant-Prep: [order statistics and extremes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/08-Order-Statistics-and-Extremes.md) for the mathematics of truncation and selection on extremes.
- In The-Data-Engineer: [data platforms and pipelines](https://github.com/shreejitverma/The-Data-Engineer) for pipeline-level quality monitoring and data contracts.
- Labs: [Data Scientist Roadmap, data munging](../90-Archive/18-Career/Data-Scientist-Roadmap/09_Data-Munging) and [Data Scientist Career Path, data wrangling and tidying](../90-Archive/18-Career/Data-Scientist-Career-Path/6.%20Data%20Wrangling%20and%20Tidying).

## Further reading

- Stevens, "On the Theory of Scales of Measurement", *Science* 103 (1946): the original typology.
- Velleman and Wilkinson, "Nominal, Ordinal, Interval, and Ratio Typologies Are Misleading", *The American Statistician* 47 (1993): when and why not to apply the typology rigidly.
- Wang and Strong, "Beyond Accuracy: What Data Quality Means to Data Consumers", *Journal of Management Information Systems* 12 (1996): the empirical basis of the quality dimensions.
- Batini and Scannapieco, *Data and Information Quality* (Springer, 2016): dimensions, metrics and methods in depth.
- Mangel and Samaniego, "Abraham Wald's Work on Aircraft Survivability", *Journal of the American Statistical Association* 79 (1984): the survivorship-bias story told accurately.
- Hand, *Measurement Theory and Practice* (Arnold, 2004): measurement scales for statisticians.
