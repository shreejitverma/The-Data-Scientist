---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection, pandas-groupby-aggregation-and-window-operations]
est_hours: 3
sources: [Wickham - Tidy Data - Journal of Statistical Software 59(10) 2014, Wickham Cetinkaya-Rundel and Grolemund - R for Data Science 2nd ed ch 5, McKinney - Python for Data Analysis 3rd ed ch 8, https://pandas.pydata.org/docs/user_guide/reshaping.html]
---

# pandas Reshaping: Pivot, Melt and Tidy Data

The same numbers can be laid out many ways, and each tool wants a particular layout: plotting libraries and models want long tables, humans and spreadsheets want wide ones.
Reshaping is the translation between them, and tidy data is the layout to translate through.

## TL;DR

- Tidy data: each variable is a column, each observation is a row, each type of observational unit is a table (Wickham 2014).
- `melt` goes wide to long (column headers become values); `pivot` goes long to wide and refuses duplicate index-column pairs; `pivot_table` aggregates duplicates (default `mean`).
- `stack` and `unstack` move levels between the row `MultiIndex` and the columns; `unstack` exposes missing combinations as `NaN`, and in pandas 3 `stack` keeps them.
- `explode` turns a list-valued column into one row per element; `crosstab` counts combinations of two categoricals, optionally normalized.
- Do computation in long form (groupby, joins, modeling) and widen only at the end for presentation.

## Learning objectives

- State the three tidy-data rules and diagnose which one a messy table breaks.
- Convert between wide and long with `melt`, `pivot`, `pivot_table`, `stack`, `unstack` and `wide_to_long`.
- Explain why `pivot` raises on duplicates and choose an aggregation in `pivot_table`.
- Split list-valued and multi-variable columns with `explode` and `str.extract`.
- Build counts and conditional rates with `crosstab`.

## Core concepts

### Tidy data

Wickham defines a dataset as a collection of values, each belonging to a **variable** (a quantity measured, like population) and an **observation** (the unit it was measured on, like Brazil in 2024).
A table is tidy when:

1. each variable forms a column,
2. each observation forms a row,
3. each type of observational unit forms a table.

> [!tip] Intuition
> If a column header looks like data (a year, a sex and age band, a product name), the table is wide and should be melted.
> If one column holds several kinds of measurement distinguished by another column ("metric" = "height" or "weight"), it is too long and should be pivoted.

Wickham catalogs the common ways real tables are messy:

| Messy pattern | Example | Fix |
| :--- | :--- | :--- |
| Column headers are values | `country, 2023, 2024, 2025` | `melt` |
| Several variables in one header | `m_0_14, f_15_24` (sex and age band) | `melt`, then `str.extract` into columns |
| Variables stored in rows | a `metric` column with `tmax` and `tmin` | `pivot` (or `pivot_table`) |
| Several types of unit in one table | song facts repeated on every weekly chart row | Split into two tables joined by a key |
| One unit spread across tables | one file per year | `concat` (see [Joins and Merges](06-pandas-Joins-Merges-and-Concatenation.md)) |

Tidy is the right working layout because every pandas, seaborn, statsmodels and scikit-learn operation addresses variables by column name and observations by row.

### Wide versus long

| | Wide | Long |
| :--- | :--- | :--- |
| Shape | One row per entity, one column per period or category | One row per entity and period |
| Good for | Reading, reports, spreadsheets, correlation between series | groupby, joins, plotting with `hue`, modeling, storage |
| Adding a period | Adds a column (schema change) | Adds rows |
| Missing combinations | Visible as empty cells | Absent rows, unless filled explicitly |

### The reshaping verbs

```mermaid
flowchart LR
    W["Wide<br/>country | 2023 | 2024 | 2025"] -- "melt(id_vars='country')" --> L["Long<br/>country | year | population"]
    L -- "pivot(index='country', columns='year')" --> W
    L -- "pivot_table(..., aggfunc='sum')<br/>when pairs repeat" --> W
    M["Series with MultiIndex<br/>(store, month)"] -- "unstack('month')" --> WM["DataFrame<br/>store x month"]
    WM -- "stack()" --> M
```

| Verb | Direction | Notes |
| :--- | :--- | :--- |
| `df.melt(id_vars, value_vars, var_name, value_name)` | Wide to long | Unlisted columns other than `id_vars` are melted |
| `df.pivot(index, columns, values)` | Long to wide | Raises `ValueError` if an index-column pair repeats |
| `df.pivot_table(index, columns, values, aggfunc, fill_value, margins)` | Long to wide with aggregation | Default `aggfunc="mean"`; `margins=True` adds `All` totals |
| `s.unstack(level)` | Row index level to columns | Missing combinations become `NaN`; `fill_value=` to fill |
| `df.stack()` | Columns to the innermost row level | pandas 3 keeps missing combinations as `NaN`; chain `.dropna()` to drop them |
| `pd.wide_to_long(df, stubnames, i, j)` | Wide to long for `sales2023, sales2024` style headers | Parses the suffix into a column |
| `df.explode(column)` | List elements to rows | Other columns are repeated; `ignore_index=True` to renumber |
| `pd.crosstab(a, b, normalize=)` | Count table of two factors | `normalize="index"` gives row proportions |

A `pivot_table` is a `groupby` followed by an `unstack`:

```python
df.pivot_table(index="store", columns="month", values="revenue", aggfunc="sum")
df.groupby(["store", "month"])["revenue"].sum().unstack("month")   # same table
```

### Why `pivot` refuses duplicates

`pivot` places each value in exactly one cell.
If store A has two January rows, the cell `(A, Jan)` would need two values, so `pivot` raises `ValueError: Index contains duplicate entries`.
That error is a feature: it tells you the data has a grain you did not expect (several orders per store and month).
Decide the aggregation explicitly with `pivot_table(aggfunc="sum")` rather than letting the default `mean` choose for you.

> [!warning] `pivot_table`'s default is the mean
> Summing revenue but forgetting `aggfunc="sum"` gives average order value instead of total revenue, and nothing looks wrong.
> Always pass `aggfunc` explicitly.

### Order of the reshaped labels

Reshaped columns sort by label.
Month names sort alphabetically (`Feb` before `Jan`), and numeric strings sort lexically (`"10"` before `"9"`).
Convert the column to an ordered `Categorical` or to real dates before pivoting, or `reindex(columns=...)` afterwards.

## Worked examples

All numbers below are computed in [code/pandas_reshaping_pivot_melt_and_tidy_data.py](code/pandas_reshaping_pivot_melt_and_tidy_data.py).

### Example 1: melt, compute, pivot back

A wide table of populations (millions) for Brazil, China and India with year columns 2023, 2024 and 2025, one value missing, has shape 3 by 4.

- `melt(id_vars="country", var_name="year", value_name="population")` gives 9 rows by 3 columns, with one missing population.
- In long form, year-on-year growth is one grouped expression: `groupby("country")["population"].pct_change()`.
  India grows 0.91 percent then 0.90 percent.
- `pivot(index="country", columns="year", values="population")` restores a 3-by-3 table, and after renaming columns back to strings it equals the original exactly.

The growth calculation in wide form would need one hand-written expression per pair of year columns, and a new column whenever a year is added.

### Example 2: pivot versus pivot_table

Six sales rows where store A has two January rows:

- `pivot` raises `ValueError` because `(A, Jan)` repeats.
- `pivot_table(aggfunc="sum", margins=True)` gives A-January 150, B-February 100 and a grand total of 400 in the `All` cell.
- The same call without `aggfunc` gives A-January 75, the mean of 100 and 50.

### Example 3: unstack exposes missing combinations

Revenue indexed by `(store, month)` for A-Jan, A-Feb and B-Jan.
`unstack("month")` gives a 2-by-2 table with one `NaN` for B-February, and `fill_value=0` fills it.
The columns come out as `Feb, Jan` because labels sort alphabetically.
In pandas 3, `stack()` returns all 4 combinations including the missing one; `.dropna()` recovers the original 3 rows.

### Example 4: explode a list column

Three posts with tags `[python, pandas]`, `[sql]` and `[python, sql, duckdb]` explode into 6 rows, and `value_counts` shows `python` and `sql` twice each.
A delimited string column becomes a list first: `str.split(";")`, then `explode`.

### Example 5: crosstab for counts and rates

On 2,000 simulated users (80 percent on a free plan with a 30 percent true churn rate, 20 percent on pro with 10 percent), `crosstab(plan, churned, margins=True)` shows 1,602 free and 398 pro users.
`normalize="index"` turns counts into churn rates per plan: 0.311 for free and 0.098 for pro.
It equals `groupby(["plan", "churned"]).size().unstack()`.

### Example 6: several variables in a header

A table in the style of Wickham's WHO tuberculosis example has columns `m_0_14`, `m_15_24`, `f_0_14` and `f_15_24`, each a count for a sex and age band.
Melting gives a `key` column; `str.extract(r"(?P<sex>[mf])_(?P<age_lo>\d+)_(?P<age_hi>\d+)")` splits it into three proper variables.
The tidy result has 8 rows and columns `country, year, cases, sex, age_lo, age_hi`; total cases by sex are 27 female and 29 male.

## Pitfalls

- **Forgetting `aggfunc` in `pivot_table`.**
  The default mean silently changes the meaning of the table; always state the aggregation.
- **Silencing `pivot`'s duplicate error by deduplicating.**
  `drop_duplicates` picks rows arbitrarily; find out why the grain is finer than expected, then aggregate deliberately.
- **Assuming `stack` drops missing values.**
  It did in pandas 1 and 2; pandas 3 keeps them.
  Add `.dropna()` when you want the old behavior.
- **Melting too many columns.**
  Columns not in `id_vars` are melted into the value column, mixing dtypes; list `value_vars` explicitly on wide tables with extra columns.
- **Alphabetical period order.**
  Convert months and other ordered labels to ordered categoricals or dates before pivoting.
- **Missing rows in long data.**
  A long table has no row for a combination that never occurred, so counts and averages silently skip it; pivot with `fill_value=0` or `reindex` against the full product of keys when zero is meaningful.
- **Doing analysis in wide form.**
  Year-per-column tables make every computation a list of columns; melt first, compute, then widen for display.

## Flashcards

#flashcards/ds/py

State the three rules of tidy data.
?
Each variable is a column, each observation is a row, each type of observational unit is a table.

What does `melt` do?
?
Turns columns into rows: the chosen column headers become values of a new variable column, and their cells become a value column.

Why does `pivot` raise "Index contains duplicate entries"?
?
Some index-column pair occurs more than once, so a cell would need several values.
Use `pivot_table` with an explicit `aggfunc`.

What is the default `aggfunc` of `pivot_table`, and why is that dangerous?
?
The mean.
Forgetting `aggfunc="sum"` on revenue gives average order value instead of totals without any error.

How is `pivot_table` related to `groupby`?
?
It is a groupby on the index and column keys, an aggregation, and an unstack of the column key.

What does `unstack` do with combinations that do not occur?
?
Creates them as NaN cells (or `fill_value` if given).

How did `stack` change in pandas 3?
?
It keeps missing combinations as NaN instead of dropping them; chain `.dropna()` to drop them.

What does `explode` do?
?
Turns each element of a list-valued column into its own row, repeating the other columns.

What does `pd.crosstab(a, b, normalize="index")` return?
?
Row proportions: for each value of `a`, the share of rows taking each value of `b`.

When should data be wide?
?
At the end, for presentation, spreadsheets or correlation between series; compute in long form.

## Connections

- Before this: [pandas Data Model](03-pandas-Data-Model-Indexing-and-Selection.md) for `MultiIndex` and [GroupBy and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md).
- Next: [Joins, Merges and Concatenation](06-pandas-Joins-Merges-and-Concatenation.md), the other half of combining tables.
- Applied in: [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md), [Seaborn](../05-EDA-and-Visualization/06-Seaborn-Statistical-Visualization.md) (which expects long data for `hue`, `col` and `row`), and cohort tables in [Funnels, Cohorts and Retention](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).
- Contingency tables and their tests: [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md).
- Long versus wide storage at warehouse scale (star schemas, entity-attribute-value) is a data-modeling topic in [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: pandas [pivot](../90-Archive/03-Python/Pandas/10_pivot), [melt](../90-Archive/03-Python/Pandas/11_melt), [stack](../90-Archive/03-Python/Pandas/12_stack) and [crosstab](../90-Archive/03-Python/Pandas/13_crosstab) notebooks, and the [pivot tables notebook](../90-Archive/03-Python/Pandas/03.09-Pivot-Tables.ipynb).

## Further reading

- Wickham, "Tidy Data", *Journal of Statistical Software* 59(10) (2014): the definition and the catalog of messy patterns ([open access](https://www.jstatsoft.org/article/view/v059i10)).
- Wickham, Cetinkaya-Rundel and Grolemund, *R for Data Science* (2nd ed.), [the data tidying chapter](https://r4ds.hadley.nz/data-tidy.html): the same ideas with `pivot_longer` and `pivot_wider`, which map onto `melt` and `pivot`.
- McKinney, *Python for Data Analysis* (3rd ed.), chapter 8: hierarchical indexing, reshaping and pivoting.
- [pandas user guide: reshaping and pivot tables](https://pandas.pydata.org/docs/user_guide/reshaping.html).
