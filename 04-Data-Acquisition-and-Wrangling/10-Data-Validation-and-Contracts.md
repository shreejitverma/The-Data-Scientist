---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [data-cleaning-workflow, data-types-measurement-and-data-quality]
est_hours: 3
sources: [Breck et al - Data Validation for Machine Learning - MLSys 2019, Schelter et al - Automating Large-Scale Data Quality Verification - VLDB 2018, Jones - Driving Data Quality with Data Contracts - Packt 2023, Siddiqi - Credit Risk Scorecards - Wiley 2006, https://pandera.readthedocs.io/en/stable/, https://docs.greatexpectations.io/docs/, https://bitol-io.github.io/open-data-contract-standard/]
---

# Data Validation and Contracts

Data breaks silently.
An upstream team renames a column, switches dollars to cents, or starts sending a new country code, and every downstream table, dashboard and model keeps running on wrong numbers.
Validation turns your assumptions about data into executable checks, and a data contract makes the producer agree to them.

## TL;DR

- Validate at every boundary where data enters your control: after ingestion, before training, before scoring, before publishing.
- Check three layers: **schema** (columns, types, nullability), **values** (ranges, allowed sets, formats, uniqueness, cross-field rules), and **batch statistics** (row counts, freshness, null rates, distribution shift).
- Row-level rules catch gross errors only: of 40 amounts silently switched to cents, a 10,000 cap caught 14, while the batch mean jumped sixfold.
- A batch can pass every schema rule and still have changed: the country mix shifted with a population stability index of 0.38, well above the 0.25 "investigate" level.
- Give checks severities: errors stop the pipeline, warnings alert a person; fail loudly and early rather than coercing.
- A **data contract** is the producer's versioned promise about schema, semantics, freshness and change process; validation is how the consumer enforces it.

## Learning objectives

- Express assumptions about a dataset as schema, value and batch-level checks.
- Decide where in a pipeline to validate and what to do on failure.
- Detect schema drift, unit changes and distribution shift in an incoming batch.
- Compute a population stability index and interpret it.
- Write a data contract and explain how it differs from a schema.
- Use pandera or Great Expectations style APIs, and know what they add over hand-written asserts.

## Core concepts

### Why validate

Code has tests because it changes; data changes far more often than code, and nobody reviews it.
Common silent failures:

| Failure | Typical cause | Symptom if unchecked |
| :--- | :--- | :--- |
| Column renamed or dropped | Upstream refactor | KeyError at best, a column of NaN after a join at worst |
| Type change | int ids become strings | Joins silently match nothing |
| Unit change | Cents instead of dollars, ms instead of s | Revenue 100 times too high in some rows |
| New category | `UK` appears beside `GB` | Unknown category one-hot encoded to all zeros |
| Duplicates | Retried batch | Double counting |
| Stale data | Upstream job failed, old file reused | Dashboard flat-lines, model scores yesterday's world |
| Distribution shift | New market, bot traffic, logging bug | Model performance decays with no error |

### Three layers of checks

```mermaid
flowchart TD
    A[Incoming batch] --> B["Schema: required columns present,<br/>dtypes, nullability, no unexpected columns"]
    B --> C["Values: ranges, allowed sets, regex formats,<br/>uniqueness, cross-field rules"]
    C --> D["Batch: row count band, freshness,<br/>null rates, distribution vs reference"]
    D --> E{Any error-level failure?}
    E -- yes --> F["Stop: quarantine batch,<br/>alert owner, keep last good output"]
    E -- no --> G{Warnings?}
    G -- yes --> H[Proceed and notify]
    G -- no --> I[Proceed]
```

- **Schema checks** are cheap and catch structural breaks; run them first and skip value checks on columns with the wrong type, which would only add noise.
- **Value checks** encode domain knowledge: `amount >= 0`, `country in {...}`, `end >= start`, `email` matches a pattern, `order_id` unique.
- **Batch checks** look at the batch as a whole: is it the expected size, is it fresh, has the null rate jumped, has a distribution moved relative to a reference batch?
  These catch problems no single row reveals.

### Where to validate

Validate at boundaries, where responsibility changes hands:

- **On ingestion**, so bad data never reaches your tables (fail fast, quarantine the batch).
- **Before training**, so a model is never fit on a broken snapshot.
- **Before scoring**, so production inputs match what the model was trained on (training-serving skew).
- **Before publishing**, so a downstream consumer never sees a broken output; keep serving the last good version.

Validating everywhere inside the pipeline is noise; validating nowhere is hope.

### Severity and failure handling

Each check gets a severity.
**Errors** mean the data cannot be trusted (missing column, duplicate keys, impossible values): stop, quarantine, alert.
**Warnings** mean something changed that a person should look at (null rate up, a mild distribution shift, an unexpected extra column): continue and notify.
Make thresholds explicit and reviewable, and record every validation result, so you can see when a metric started drifting.

> [!warning] Coercion is not validation
> `pd.to_numeric(errors="coerce")`, `fillna(0)` and `astype` with silent truncation make data look valid by destroying the evidence.
> Validate first, then transform deliberately.

### Distribution checks

For numeric columns compare summary statistics (mean, quantiles, null rate) with a reference batch or a rolling history, or use a two-sample test (Kolmogorov-Smirnov) with care: on large batches every tiny shift is "significant", so use effect-size measures.
For categorical columns, a common effect size is the **population stability index**:

$$
\text{PSI} = \sum_{k} (a_k - e_k)\,\ln\frac{a_k}{e_k},
$$

where $e_k$ and $a_k$ are the reference and actual shares of category (or bin) $k$, floored at a small value to avoid division by zero.
It is a symmetrized KL divergence (see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md)).
The credit-scoring rule of thumb reads below 0.1 as stable, 0.1 to 0.25 as a moderate shift, and above 0.25 as a major shift; these are conventions, not statistical tests.
Monitoring drift for deployed models is covered in [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).

### Tools

**pandera** declares a schema for pandas or Polars DataFrames and validates it, raising with a report of failing rows.
**Great Expectations** expresses checks as "expectations" grouped in suites, runs them against batches, and renders data docs.
**Deequ** and **TFDV** do the same at Spark and TensorFlow scale; **dbt tests** do it in SQL inside the warehouse.
None is installed in this vault's environment, so these snippets are not executed:

*Not executed: requires pandera.*

```python
import pandera.pandas as pa

orders_schema = pa.DataFrameSchema(
    {
        "order_id": pa.Column(int, unique=True),
        "country": pa.Column(str, pa.Check.isin(["US", "GB", "DE", "FR"])),
        "amount_usd": pa.Column(float, pa.Check.in_range(0, 10_000)),
        "email": pa.Column(str, pa.Check.str_matches(r"[^@\s]+@[^@\s]+\.[a-z]{2,}"), nullable=True),
    },
    strict=True,  # unexpected columns are errors
)
orders_schema.validate(df, lazy=True)  # lazy=True collects all failures before raising
```

*Not executed: requires great_expectations (API shown for GX 1.x).*

```python
import great_expectations as gx

suite = gx.ExpectationSuite(name="orders")
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="order_id"))
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToBeBetween(
        column="amount_usd", min_value=0, max_value=10_000
    )
)
suite.add_expectation(gx.expectations.ExpectTableRowCountToBeBetween(min_value=900, max_value=1200))
```

What the libraries add over hand-written asserts: declarative schemas that double as documentation, complete failure reports instead of the first failing assert, reusable checks, and result history.
For schemas of individual records at an API boundary, Pydantic and JSON Schema fill the same role; see [TDE on Pydantic v2](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/09-Pydantic-v2-Internals-and-Validation/README.md) and [JSON Schema](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/08-OpenAPI-JSON-Schema-and-Contracts/JSON-Schema-2020-12-Core-and-Validation-Vocabularies.md).

### Data contracts

A schema describes data; a **contract** is an agreement between the producer and its consumers.
A useful contract states:

- **Schema**: columns, types, nullability, keys.
- **Semantics**: units, currencies, time zones, the meaning of each status code, how deletes are represented.
- **Quality**: the checks above, with thresholds.
- **Service levels**: delivery time, freshness, completeness, retention.
- **Ownership and change process**: who owns it, how breaking changes are announced, versioning (a renamed column is a new major version), and a deprecation window.

*An abridged contract in the spirit of the Open Data Contract Standard.*

```yaml
dataset: orders
version: 2.1.0
owner: checkout-team
schema:
  - {name: order_id, type: int64, required: true, unique: true}
  - {name: amount_usd, type: float64, required: true, description: "Order total in US dollars, tax included"}
  - {name: created_at, type: timestamp, timezone: UTC, required: true}
quality:
  - {rule: row_count_between, min: 900, max: 1200, per: daily_batch}
  - {rule: freshness, max_delay: 24h}
change_policy: breaking changes need a new major version and 30 days notice
```

The consumer runs the contract's checks on every batch; the producer runs them in CI before shipping a change, so breaks are caught before they reach anyone (the data analogue of consumer-driven contract tests; see [TDE on contract testing](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/08-OpenAPI-JSON-Schema-and-Contracts/Consumer-Driven-Contract-Testing-vs-Bi-Directional-Contract-Verification.md)).
Pipeline-level data quality and contract enforcement in orchestration tools belong to [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).

> [!tip] Intuition
> A schema says "this column is a float".
> A contract says "this column is the order total in US dollars including tax, it arrives by 6 a.m. UTC, and we will tell you 30 days before we change it".

## Worked examples

All numbers below are computed in [code/data_validation_and_contracts.py](code/data_validation_and_contracts.py), using a short pandas-only validator that implements the contract above.

### Example 1: a clean batch and a broken one

A clean batch of 1,000 orders passes every check.
A second batch has five injected problems: two rows re-sent with a duplicate `order_id`, five rows with the new code `UK`, forty rows switched to cents, three malformed emails, and one timestamp two days in the future.
The validator reports:

| Check | Column | Rows failed | Severity |
| :--- | :--- | ---: | :--- |
| unique | order_id | 3 | error |
| allowed values | country | 5 | error |
| range | amount_usd | 14 | error |
| regex | email | 3 | error |
| created_at in the future | created_at | 1 | error |

The uniqueness check reports 3 rows because all three copies of the key fail it.
Only 14 of the 40 rows in cents exceed the 10,000 cap; the other 26 are wrong but plausible-looking amounts.
A batch statistic sees them all: the batch's mean amount is 6.0 times the reference mean.
Row rules catch gross errors; batch statistics catch systematic ones.

### Example 2: schema drift

The producer renames `amount_usd` to `amount`, starts sending `customer_id` as strings, and the job that produces the batch stalls for three days.
The validator returns three errors (missing column `amount_usd`, dtype `str` instead of `int64` for `customer_id`, newest row 72 hours old) and one warning (unexpected column `amount`).
Without the type check, a join on `customer_id` against an integer key would silently match nothing.

### Example 3: distribution checks

- Two batches from the same process have a country PSI of 0.0013.
- A batch whose country mix changed from (50, 20, 20, 10) percent to equal shares passes every schema and value rule, but its PSI is 0.383, a major shift by the usual convention.
- Raising the email null rate from about 5 to 31 percent trips the `max_null_rate` warning (`null rate 0.31 > 0.1`) while every row individually remains valid.

## Pitfalls

- **Validating only the schema.**
  Types and columns can be perfect while units, categories and distributions have changed; add value and batch checks.
- **Thresholds nobody owns.**
  A range like `amount <= 10,000` must come from the business, be documented in the contract, and be revisited.
- **Too many noisy checks.**
  Alerts that fire daily get ignored; tune warnings, and reserve errors for data that must not flow.
- **Statistical tests on huge batches.**
  With a million rows a KS test flags trivial shifts; use effect sizes such as PSI or quantile differences with practical thresholds.
- **Comparing with the wrong reference.**
  Seasonality makes this Monday differ from last Sunday; compare with a matching period or a rolling window.
- **Validating after transforming.**
  Coercion and imputation hide the evidence; validate raw inputs at the boundary, then validate outputs again.
- **Continuing on failure.**
  Quarantine the batch and keep serving the last good output, rather than publishing partial or wrong results.
- **Contracts without a change process.**
  A contract that can change without notice is only documentation; require versioning and notice for breaking changes.

## Flashcards

#flashcards/ds/wr

What are the three layers of data checks?
?
Schema (columns, types, nullability), values (ranges, allowed sets, formats, uniqueness, cross-field rules) and batch statistics (row counts, freshness, null rates, distribution shift).

Where should data be validated?
?
At boundaries: on ingestion, before training, before scoring and before publishing.

Why are batch-level checks needed in addition to row-level rules?
?
Systematic problems such as a partial unit change, a jump in null rate or a shifted category mix can leave every individual row valid.

What is the population stability index?
?
$\sum_k (a_k - e_k)\ln(a_k/e_k)$ over categories or bins, comparing actual and expected shares; by convention below 0.1 is stable and above 0.25 is a major shift.

Why avoid KS tests as drift alarms on very large batches?
?
With large samples tiny, irrelevant differences become statistically significant; effect-size measures with practical thresholds are more useful.

What is the difference between an error and a warning in validation?
?
An error means the data cannot be trusted and the pipeline stops; a warning flags a change a person should review while data continues to flow.

What does a data contract contain beyond a schema?
?
Semantics (units, time zones, meanings), quality rules, service levels such as freshness, ownership, and a versioned change process for breaking changes.

Why is `errors="coerce"` not a validation strategy?
?
It hides failures by turning them into missing values; validate and report first, then transform deliberately.

What does pandera's `lazy=True` do?
?
It runs all checks and raises one error listing every failure, instead of stopping at the first.

## Connections

- Before this: [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) and [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md).
- Next: [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md), [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md) and [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- Related: [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for the divergence behind PSI, and [APIs and Web Scraping](02-APIs-and-Web-Scraping.md), whose collected batches need these checks most.
- In The-Distinguished-Engineer: [Pydantic v2 validation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/09-Pydantic-v2-Internals-and-Validation/README.md), [contract testing](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering/08-OpenAPI-JSON-Schema-and-Contracts/Consumer-Driven-Contract-Testing-vs-Bi-Directional-Contract-Verification.md), [software testing practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) and [drift detection in ML platforms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md).
- In The-Data-Engineer: [pipeline-level data quality, dbt tests and orchestration](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: [Cleaning Data in Python: common data problems](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python/Common_data_problems.py) and [advanced data problems](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python/Advanced_data_problems.py), which cover uniformity and cross-field validation.

## Further reading

- Breck et al., "Data Validation for Machine Learning", MLSys (2019): Google's schema-plus-statistics approach (TFDV) and training-serving skew.
- Schelter et al., "Automating Large-Scale Data Quality Verification", VLDB (2018): Deequ, declarative unit tests for data.
- Jones, *Driving Data Quality with Data Contracts* (Packt, 2023).
- [pandera documentation](https://pandera.readthedocs.io/en/stable/), [Great Expectations documentation](https://docs.greatexpectations.io/docs/) and the [Open Data Contract Standard](https://bitol-io.github.io/open-data-contract-standard/).
- Siddiqi, *Credit Risk Scorecards* (Wiley, 2006): a standard reference for PSI and its conventional thresholds.
