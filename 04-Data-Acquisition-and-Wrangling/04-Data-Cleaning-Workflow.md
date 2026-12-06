---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [reading-and-writing-data-files, data-types-measurement-and-data-quality]
est_hours: 3
sources: [Wickham - Tidy Data - Journal of Statistical Software 2014, de Jonge and van der Loo - An introduction to data cleaning with R - Statistics Netherlands 2013, Broman and Woo - Data Organization in Spreadsheets - The American Statistician 2018, McKinney - Python for Data Analysis 3rd ed ch 7, https://pandas.pydata.org/docs/user_guide/missing_data.html]
---

# Data Cleaning Workflow

Cleaning is not a chore before the analysis; it is the part of the analysis where you decide what the data means.
Doing it as a repeatable, logged sequence of small steps turns hundreds of silent judgment calls into decisions you can review, rerun and defend.

## TL;DR

- Never edit raw data: keep it immutable (read-only, checksummed) and derive clean tables with code, so every cleaned value is reproducible from the raw bytes.
- Profile before you clean: dtypes, null counts, distinct counts, min and max, and the most common value expose most problems in one table.
- Work through a fixed checklist: structure, types, missing values, ranges, duplicates, consistency of labels, units, cross-field logic, then validation.
- Make each step a small function that logs how many rows it touched and why; fail loudly on surprises (an unmapped label, a parse error) instead of coercing them away.
- In the example, a 1,025-row extract hid seven kinds of problem; the log recovered every injected count exactly, and the raw file's checksum was unchanged afterwards.

## Learning objectives

- Set up a raw-to-clean layout that keeps raw data immutable and cleaning reproducible.
- Profile an unfamiliar table and turn each finding into a cleaning decision.
- Apply a standard checklist of cleaning steps in a sensible order.
- Write cleaning steps as small, logged, testable functions that fail on unexpected input.
- Document cleaning decisions so a reviewer can audit them.

## Core concepts

### Raw is sacred

Treat data in three layers:

| Layer | Contents | Rules |
| :--- | :--- | :--- |
| `raw/` | Exactly what the source delivered | Never edited; read-only; record source, date and checksum |
| `interim/` | Typed and cleaned tables | Produced only by code from `raw/`; disposable |
| `processed/` | Analysis-ready tables, features | Produced only by code; versioned with the code that made them |

If someone hand-fixes a value in Excel and saves over the source, the fix is invisible and the original is gone.
If the fix is a line of code, it is visible in review, reversible, and reapplied automatically when the source is refreshed.
This layout follows the cookiecutter-data-science convention described in [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md).

```mermaid
flowchart LR
    A[(raw/: immutable,<br/>checksummed)] --> B[profile]
    B --> C[clean: small logged steps]
    C --> D[validate: schema and rules]
    D -- pass --> E[(interim/ and processed/<br/>Parquet)]
    D -- fail --> F[stop and investigate]
    C --> G[cleaning log:<br/>step, rows, decision]
```

### Profile first

A profile is one row per column with a handful of statistics.
Each statistic answers a specific question:

| Statistic | What it catches |
| :--- | :--- |
| dtype | Numbers stored as text (`str` in pandas 3, `object` before), dates as strings |
| null count | Missing data, and columns that are almost all missing |
| distinct count | Spelling variants of a category, ids that are not unique, constant columns |
| min and max | Impossible values (age -1 or 999), unit mix-ups, sentinel codes such as 9999 |
| most common value | Sentinels (`N/A`, `0`, `1900-01-01`) masquerading as data |

Read the profile with the data dictionary or a domain expert next to you.
A profile cannot tell you that a height of 65 is inches; it can only tell you that 65 is suspicious next to a median of 170.

### The checklist

Work through the checks roughly in this order, because later checks depend on earlier ones (you cannot range-check a number stored as text):

1. **Structure**: one row per observation, one column per variable, one table per kind of entity (tidy data); headers in one row; no totals rows or notes inside the data.
2. **Types**: parse numbers, dates, booleans and categories explicitly; fail on values that do not parse rather than coercing them to missing.
3. **Missing values**: map sentinels (`N/A`, `-`, `999`, empty string) to real missing values; record how many; leave imputation to modeling (see [Missing Data](05-Missing-Data-Mechanisms-and-Imputation.md)).
4. **Ranges and domains**: values outside what is physically or logically possible; see [Outliers and Anomalous Values](06-Outliers-and-Anomalous-Values.md).
5. **Duplicates**: exact duplicate rows, and duplicate keys with conflicting values (see [Deduplication and Entity Resolution](09-Deduplication-and-Entity-Resolution.md)).
6. **Consistency**: category labels (`CA`, `ca`, `Calif.`), casing and whitespace (see [Text Cleaning](08-Text-Cleaning-and-Regular-Expressions.md)).
7. **Units and scales**: centimeters versus inches, cents versus dollars, percent versus fraction, local time versus UTC.
8. **Cross-field logic**: end after start, sum of parts equals total, age consistent with birth date.
9. **Validate**: assert the rules the clean table must satisfy, and fail the pipeline if they do not hold (see [Data Validation and Contracts](10-Data-Validation-and-Contracts.md)).

> [!tip] Intuition
> Cleaning is debugging someone else's data-entry process.
> Each anomaly is a bug report: find the mechanism (a re-sent batch, a form that accepts inches, a swapped field), then fix the class of error, not the single row.

### Decide, then log

Every step embodies a decision with alternatives: drop or keep, set to missing or cap, convert or flag.
Write each step as a pure function of its input that

- does one thing,
- counts the rows it changes,
- appends a line to a cleaning log (step, rows affected, decision and reason), and
- raises when it meets something it was not designed for.

```python
def map_states(df, log):
    key = df["state"].str.strip().str.upper()
    unknown = sorted(set(key) - set(STATE_MAP))
    assert not unknown, f"unmapped state labels: {unknown}"  # fail loudly
    out = df.assign(state=key.map(STATE_MAP))
    log.record("state labels", int((out["state"] != df["state"]).sum()), "explicit mapping")
    return out
```

The log is the reviewable record of the analysis's assumptions.
It also becomes a monitor: when a refresh suddenly changes 3,000 state labels instead of 30, something upstream changed.

> [!warning] `errors="coerce"` is a decision, not a default
> `pd.to_numeric(s, errors="coerce")` turns every unparseable value into missing without telling you which ones or how many.
> Parse with `errors="raise"` first, look at what fails, handle those cases explicitly, and only then coerce what is left, logging the count.

### Set to missing, flag, fix, or drop

| Situation | Usual action | Why |
| :--- | :--- | :--- |
| Value impossible and not recoverable (age 999) | Set to missing, keep a flag column | Keeps the row's other information; imputation can handle it later |
| Value recoverable by a known mechanism (inches) | Convert, and log the rule | The true value is known |
| Exact duplicate rows | Drop | They carry no new information |
| Conflicting records for one key | Choose a rule (latest, most complete, source priority) | Must be explicit and stable |
| Whole row unusable (no key, test account) | Drop, and count | Keep a list of dropped keys for audit |

Dropping rows silently is the most dangerous option, because it changes who is in the analysis; prefer setting values to missing and dropping late, on purpose.

### pandas 3 notes

- Text columns load as the `str` dtype, so a numeric column polluted with `$` or `N/A` shows up as `str` in the profile.
- Copy-on-write is always on: chained assignment (`df["age"][mask] = np.nan`) does nothing to `df`; use `df.loc[mask, "age"] = np.nan` or `df.assign(...)`.
- Start each cleaning function from its input and return a new frame; with copy-on-write this costs no extra memory until a column is actually modified.

## Worked examples

All numbers below are computed in [code/data_cleaning_workflow.py](code/data_cleaning_workflow.py).

### Example 1: profiling a messy customer extract

A customer extract of 1,025 rows arrives with seven kinds of injected problem.
It is saved as `raw/customers_raw.parquet` and its SHA-256 checksum recorded.
The profile shows:

- `customer_id`: 1,000 distinct values in 1,025 rows, so there are duplicate rows or duplicate keys.
- `state`: 11 distinct values for a column that should have 4.
- `age`: 25 missing, minimum -1 and maximum 999.
- `height_cm`: minimum 58.8 against a typical value near 170: a unit problem.
- `spend`: dtype `str`, and its most common value is `N/A`.

Every one of these is visible in a single table before a single value is changed.

### Example 2: the cleaning log

The cleaning pipeline runs seven steps; its log reads:

| Step | Rows affected | Decision |
| :--- | ---: | :--- |
| Exact duplicates | 20 | Dropped; identical re-sent rows |
| Spend to numeric | 12 | Stripped `$` and `,`; `N/A` kept as missing, not 0 |
| State labels | 30 | Mapped `ca`, `Calif.`, ` California`, `ny`, `New York ` with an explicit dictionary |
| Height units | 40 | Values under 100 treated as inches and multiplied by 2.54 |
| Age range | 8 | Ages outside 16 to 110 set to missing |
| Date order | 6 | `last_seen` before `signup`: fields were swapped at the source, swapped back |
| Conflicting ids | 5 | Kept the most recent record per `customer_id` |

The result has exactly 1,000 rows with unique ids, 4 states, heights between 130 and 210 cm, 33 missing ages (25 originally missing plus 8 invalid), 12 missing spends, and no `last_seen` before `signup`.
The raw file's checksum is unchanged.

Two decisions deserve a second look in review.
Setting spend `N/A` to 0 instead of missing would have lowered average spend by 1.2 percent (from 119.61 to 118.17) and claimed that 12 customers spent nothing.
Swapping the dates back assumes a known source bug; if the mechanism were unknown, setting both dates to missing and flagging the rows would be the safer choice.

> [!example] In code
> `clean(raw, log)` is a sequence of seven blocks, each a few lines; the final assertions are the validation step, and they double as tests for the pipeline.

## Pitfalls

- **Cleaning in place.**
  Editing the raw file or the raw DataFrame destroys the evidence; read raw, write clean, and checksum raw.
- **Cleaning by hand in a spreadsheet.**
  Manual edits are invisible, unrepeatable and lost on the next refresh; every change belongs in code.
- **Coercing errors away.**
  `errors="coerce"`, `dropna()` and broad `try/except` hide how much data you lost; count before and after every step.
- **Fixing rows instead of mechanisms.**
  Patching the 30 bad labels you saw today leaves tomorrow's new variant unhandled; use an explicit mapping that fails on unknown values.
- **Filling missing values with 0 or the mean during cleaning.**
  That is imputation, a modeling decision that belongs inside the validation pipeline; during cleaning, mark values missing.
- **Dropping rows early.**
  Dropping a row for one bad field throws away the good fields and can bias the sample; set fields missing and decide on rows at the end.
- **Order-dependent steps without tests.**
  Converting units before parsing numbers, or deduplicating before normalizing labels, gives different answers; fix the order and assert the counts.
- **No record of decisions.**
  Six months later nobody remembers why heights under 100 were multiplied by 2.54; the log and the code comments are the memory.

## Flashcards

#flashcards/ds/wr

Why must raw data be immutable?
?
So every cleaned value can be regenerated from the original by code, mistakes can be undone, and refreshes reapply the same fixes.
Make it read-only and record a checksum.

What five statistics make up a quick column profile, and what does each catch?
?
dtype (numbers as text), null count (missingness), distinct count (label variants, non-unique ids), min and max (impossible values, unit mix-ups), most common value (sentinels).

Give the cleaning checklist in order.
?
Structure, types, missing values, ranges, duplicates, label consistency, units, cross-field logic, then validation.

Why is `errors="coerce"` dangerous as a default?
?
It silently converts every unparseable value to missing, hiding how many values were lost and why.
Parse strictly first, inspect failures, then coerce deliberately and log the count.

What should a cleaning step record in its log?
?
The step name, the number of rows it changed, and the decision with its reason.

Why map category variants with an explicit dictionary that fails on unknown labels?
?
A new variant in a later refresh raises instead of passing through as an extra category, so the mapping stays complete and reviewed.

An age of 999 appears in a customer table: what is the usual cleaning action?
?
Set it to missing and keep a flag, rather than dropping the row or capping it, because the true value is unknown and the row's other fields are still useful.

Why does chained assignment fail in pandas 3?
?
Copy-on-write is always on, so `df["col"][mask] = value` writes to a temporary copy; use `df.loc[mask, "col"] = value`.

## Connections

- Before this: [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md) and [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md).
- Next, one note per checklist item: [Missing Data](05-Missing-Data-Mechanisms-and-Imputation.md), [Outliers](06-Outliers-and-Anomalous-Values.md), [Dates and Time Zones](07-Dates-Times-and-Time-Zones.md), [Text Cleaning](08-Text-Cleaning-and-Regular-Expressions.md), [Deduplication](09-Deduplication-and-Entity-Resolution.md) and [Validation](10-Data-Validation-and-Contracts.md).
- Then: [Exploratory Data Analysis Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md), which overlaps with profiling but asks questions of the data rather than repairing it, and [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md) for testing the cleaning functions.
- In The-Data-Engineer: [data-quality checks in pipelines](https://github.com/shreejitverma/The-Data-Engineer), where the same steps run on every load.
- Labs: [Cleaning Data in Python](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python), [Data Cleaning in Python](../90-Archive/04-Data-Wrangling/Data-Cleaning-in-Python) and [Analyzing Police Activity with pandas](../90-Archive/03-Python/Analyzing-Police-Activity-with-pandas).

## Further reading

- Wickham, "Tidy Data", *Journal of Statistical Software* 59 (2014): the structural target of cleaning.
- de Jonge and van der Loo, *An Introduction to Data Cleaning with R*, Statistics Netherlands (2013): the statistical-office view of a cleaning pipeline, from raw to valid to statistical output.
- Broman and Woo, "Data Organization in Spreadsheets", *The American Statistician* 72 (2018): how to stop creating dirty data at the source.
- McKinney, *Python for Data Analysis*, 3rd edition, chapter 7: data cleaning and preparation in pandas.
- [pandas user guide: working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).
