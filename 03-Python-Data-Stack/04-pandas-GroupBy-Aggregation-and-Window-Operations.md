---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection]
est_hours: 4
sources: [Wickham - The split-apply-combine strategy for data analysis - Journal of Statistical Software 40(1) 2011, McKinney - Python for Data Analysis 3rd ed ch 10 and 11, https://pandas.pydata.org/docs/user_guide/groupby.html, https://pandas.pydata.org/docs/user_guide/window.html]
---

# pandas GroupBy, Aggregation and Window Operations

Most analytical questions are "per something": revenue per region, churn per cohort, the previous order per customer, the 7-day average per store.
`groupby` and window functions answer them, and choosing between `agg`, `transform`, `filter` and `apply` decides whether the answer takes milliseconds or minutes, and whether a feature leaks information.

## TL;DR

- GroupBy is split-apply-combine: split rows by key, apply a function to each group, combine the results.
- `agg` returns one row per group; `transform` returns one value per original row (aligned to it); `filter` keeps or drops whole groups; `apply` is the slow, general fallback.
- Use named aggregation, `agg(total=("amount", "sum"))`, for readable flat output; know that `size` counts rows and `count` counts non-missing values.
- Group-wise features (lags, diffs, ranks, rolling means) must be computed **within** the group: `df.groupby("customer")["amount"].shift(1)`, never a plain `shift`.
- Windows: `rolling(3)` counts rows, `rolling("3D")` counts time; `expanding` accumulates, `ewm` weights recent rows more.
- Missing group keys are dropped by default (`dropna=True`), and categorical keys show only observed categories by default in pandas 3.

## Learning objectives

- Express a "per group" question as split-apply-combine and pick `agg`, `transform`, `filter` or `apply`.
- Write named aggregations and explain `size` versus `count` and how missing keys and values are treated.
- Compute group-relative features (shares, deviations from group mean, within-group z-scores) with `transform`.
- Build lag, difference and rank features within groups without leaking across entities.
- Choose between row-count and time-based rolling windows, expanding windows and exponentially weighted means.

## Core concepts

### Split, apply, combine

```mermaid
flowchart LR
    D[(DataFrame)] --> S{Split by key}
    S --> G1[group a]
    S --> G2[group b]
    S --> G3[group c]
    G1 --> A1[apply f]
    G2 --> A2[apply f]
    G3 --> A3[apply f]
    A1 --> C[Combine]
    A2 --> C
    A3 --> C
    C --> R1[agg: one row per group]
    C --> R2[transform: one value per input row]
    C --> R3[filter: subset of input rows]
```

Wickham (2011) named the pattern; SQL's `GROUP BY` is the aggregate case and SQL window functions (`OVER (PARTITION BY ...)`) are the transform case.
In pandas, `df.groupby(keys)` builds the split lazily; nothing is computed until you call a method on it.

### The four verbs

| Verb | Output shape | Typical use | Speed |
| :--- | :--- | :--- | :--- |
| `agg` / `sum`, `mean`, ... | One row per group | Summary tables, reports | Fast (compiled) for built-in names |
| `transform` | Same index as input | Group-relative features: share of total, deviation from mean, within-group z-score | Fast for built-in names |
| `filter` | Subset of input rows | Keep groups with enough data, drop tiny segments | Calls a Python function per group |
| `apply` | Whatever the function returns | Anything the others cannot express | Slow: a Python call per group, plus result inference |

> [!tip] Intuition
> Ask what shape you want back.
> A table with one row per customer is `agg`; a new column on the original rows is `transform`; fewer rows of the original is `filter`.
> Reach for `apply` only when none of these fits.

### Named aggregation

```python
summary = df.groupby("customer").agg(
    n_rows=("amount", "size"),      # rows, including missing amounts
    n_amounts=("amount", "count"),  # non-missing amounts only
    total=("amount", "sum"),        # missing values skipped
    mean=("amount", "mean"),
    largest=("amount", "max"),
)
```

The output has flat, meaningful column names, unlike `agg({"amount": ["sum", "mean"]})`, which produces a column `MultiIndex`.
Pass `as_index=False` (or call `reset_index()`) to keep the keys as ordinary columns.

Missing values follow two separate rules:

- **Missing values** inside a group are skipped by reductions (`sum`, `mean`, `count`); `size` still counts the row.
- **Missing keys** form no group at all unless you pass `dropna=False`, so rows silently vanish from the summary.

### Transform: group-relative features

`transform` broadcasts a group statistic back to every row, which makes group-relative features one line each:

$$
\text{share}_i = \frac{x_i}{\sum_{j \in g(i)} x_j}, \qquad
z_i = \frac{x_i - \bar{x}_{g(i)}}{s_{g(i)}} ,
$$

where $g(i)$ is the group of row $i$.

```python
g = df.groupby("customer")["amount"]
df = df.assign(
    share=df["amount"] / g.transform("sum"),
    z=(df["amount"] - g.transform("mean")) / g.transform("std"),
)
```

Passing a string such as `"mean"` uses pandas' compiled implementation; passing a `lambda` falls back to a Python call per group.

### Within-group order: shift, diff, cumsum and rank

Row-order operations become features only when computed inside each entity, in time order:

| Feature | Expression |
| :--- | :--- |
| Previous order amount | `df.groupby("customer")["amount"].shift(1)` |
| Days since previous order | `df.groupby("customer")["day"].diff().dt.days` |
| Running spend to date | `df.groupby("customer")["amount"].cumsum()` |
| Order number for the customer | `df.groupby("customer").cumcount() + 1` |
| Rank of the order within the customer | `df.groupby("customer")["amount"].rank(ascending=False)` |

Sort by entity and time first.
A plain `df["amount"].shift(1)` hands the first row of each customer the last value of the previous customer, a quiet form of [data leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

### Rank methods

Ties need a policy.
For scores `[90, 85, 90, 70, 85, 100]` ranked descending:

| Method | Ranks | Meaning |
| :--- | :--- | :--- |
| `average` (default) | 2.5, 4.5, 2.5, 6, 4.5, 1 | Tied values share the mean of their positions |
| `min` | 2, 4, 2, 6, 4, 1 | Sports-style: ties take the best position, next rank skipped |
| `dense` | 2, 3, 2, 4, 3, 1 | No gaps after ties |
| `first` | 2, 4, 3, 6, 5, 1 | Ties broken by order of appearance |

`rank(pct=True)` returns percentile ranks in $(0, 1]$, a robust way to put features on a common scale.

### Window operations

| Window | Expression | Each output uses |
| :--- | :--- | :--- |
| Rolling, row count | `s.rolling(7).mean()` | The last 7 rows, whatever dates they cover |
| Rolling, time span | `s.rolling("7D").mean()` | All rows in the last 7 days (needs a sorted `DatetimeIndex` or `on=`) |
| Expanding | `s.expanding().mean()` | Every row so far |
| Exponentially weighted | `s.ewm(halflife=7).mean()` | All rows so far, weight halving every 7 rows (or a time `halflife` with `times=`) |
| Per group | `df.groupby("store")["sales"].rolling(7).mean()` | The window restarted for each store |

The exponentially weighted mean with the default `adjust=True` is

$$
\hat{\mu}_t = \frac{\sum_{i=0}^{t} (1-\alpha)^i x_{t-i}}{\sum_{i=0}^{t} (1-\alpha)^i}, \qquad \alpha = 1 - \exp\!\left(\frac{\ln 0.5}{h}\right)
$$

for half-life $h$, so with $h = 1$ the weight halves at each step back.

> [!warning] Row windows on irregular data
> If days are missing, `rolling(7)` averages the last 7 *observations*, which may span a month.
> Use a time-based window (`"7D"`) or reindex to a complete calendar first.
> Resampling and calendar completion are covered in [Time-Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md).

`min_periods` controls how many observations a window needs before it emits a value; the default for a row window is the window size, so the first $w - 1$ outputs are `NaN`.
Rolling windows are trailing by default (they include the current row); `center=True` uses future rows and must never be used to build a predictive feature.

## Worked examples

All numbers below are computed in [code/pandas_groupby_aggregation_and_window_operations.py](code/pandas_groupby_aggregation_and_window_operations.py).

### Example 1: named aggregation and the missing-value rules

Ten orders across customers a, b, c and one order with no customer; customer b has one missing amount.

- The summary has rows a, b, c only: the order with a missing customer is dropped by default.
- For b, `size` is 2 but `count` is 1; `sum` and `mean` both skip the missing amount and equal 100.
- The three groups total 230; with `dropna=False` a fourth group appears and the total becomes 280, the 50 that the default silently dropped.

### Example 2: agg, transform and filter on the same data

After dropping the keyless order, `groupby("customer")["amount"].sum()` has 3 rows while `transform("sum")` has 9, one per order.
Each customer's shares of their own total sum to 1, and deviations from the group mean sum to 0 within each group.
`filter(lambda g: len(g) >= 3)` keeps customers a and c, 7 orders in all.

### Example 3: apply versus transform

A within-group z-score over 300,000 rows in 5,000 groups, written with `apply` and a lambda and with two compiled `transform` calls, gives identical values.
The `transform` version is typically two orders of magnitude faster; timings are machine-dependent, so the example asserts only that it is more than 5x faster.

### Example 4: a lag feature that leaks

Customer a orders on January 1, 5 and 9; customer b on January 2 and 3.
After sorting by customer and day, a plain `shift(1)` gives customer b's first order a "previous amount" of 15, which is customer a's last order.
`groupby("customer")["amount"].shift(1)` correctly gives `NaN`, and `groupby(...)["day"].diff()` gives 4 days between a's orders.

### Example 5: row windows versus time windows

Values 10, 20, 30, 40, 50 on March 1, 2, 3, 10 and 11:

- `rolling(3).mean()` gives `[NaN, NaN, 20, 30, 40]`; the value 30 on March 10 averages March 2, 3 and 10, a week-long span.
- `rolling("3D").mean()` gives `[10, 15, 20, 40, 45]`; March 10 has no other observation within 3 days, so its window contains only itself.
- `expanding().mean()` ends at 30; `ewm(halflife=1)` at the second point is $(0.5 \cdot 10 + 1 \cdot 20)/1.5 \approx 16.67$.

### Example 6: rank methods

The table in Core concepts is computed in the example for the scores `[90, 85, 90, 70, 85, 100]`.

### Example 7: categorical keys

Grouping a categorical `size` column with categories S, M, L and XL where only S and M occur: pandas 3 returns only observed categories, `{S: 4, M: 2}`.
`observed=False` adds the empty categories with sum 0, which is what you want for a report that must list every size.

## Pitfalls

- **Rows vanishing because of missing keys.**
  Check `df[key].isna().sum()` before grouping, or pass `dropna=False`.
- **Confusing `size` and `count`.**
  `size` counts rows; `count` counts non-missing values per column.
- **Using `apply` with a lambda for something built in.**
  `transform("mean")`, `agg("sum")`, `cumsum`, `shift` and `rank` are compiled; a Python lambda runs once per group.
- **Group features computed across entities.**
  Lags, diffs, cumulative sums and rolling means must be grouped by entity and sorted by time, or they leak between entities.
- **Centered or forward-looking windows in features.**
  `center=True` or a reversed sort uses future data; keep windows trailing for anything used at prediction time.
- **Row windows on irregular timestamps.**
  Use a time-based window or complete the calendar first.
- **Averaging averages.**
  The mean of per-group means is not the overall mean unless groups are equal size; aggregate sums and counts, then divide.
- **Column MultiIndex from dict-of-lists `agg`.**
  Use named aggregation for flat columns.

## Flashcards

#flashcards/ds/py

What are the three steps of split-apply-combine?
?
Split rows into groups by key, apply a function to each group independently, combine the results into one object.

What output shape do `agg`, `transform` and `filter` produce?
?
`agg`: one row per group. `transform`: one value per input row, aligned to the original index. `filter`: a subset of the original rows.

What is the difference between `size` and `count` in a groupby?
?
`size` counts rows in each group; `count` counts non-missing values in each column.

What happens to rows whose group key is missing?
?
They are dropped from the result by default; pass `dropna=False` to keep them as their own group.

Why is `groupby().apply(lambda ...)` slow?
?
It calls a Python function once per group and infers how to combine arbitrary results; built-in names in `agg` and `transform` run compiled code.

How do you compute each row's share of its group total?
?
`df["x"] / df.groupby("g")["x"].transform("sum")`.

Why must a lag feature use `groupby(entity).shift(1)` rather than `shift(1)`?
?
A plain shift gives each entity's first row the previous entity's last value, leaking information across entities.

How do `rolling(7)` and `rolling("7D")` differ?
?
`rolling(7)` uses the last 7 rows regardless of dates; `rolling("7D")` uses all rows within the last 7 days, so it handles gaps correctly.

What does `rank(method="dense")` do with ties?
?
Tied values share a rank and the next distinct value gets the next integer, with no gaps.

Why is the mean of group means usually not the overall mean?
?
Each group mean gets equal weight regardless of group size; compute total sum over total count instead.

## Connections

- Before this: [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md).
- Next: [Reshaping, Pivot, Melt and Tidy Data](05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md) (a pivot table is a groupby plus an unstack) and [pandas Performance and Memory](07-pandas-Performance-and-Memory.md).
- Applied in: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for aggregation features, [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) for the temporal traps, [Funnels, Cohorts and Retention](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md), and [Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md) for lag and rolling features.
- SQL equivalents: `GROUP BY` and window functions are bridged in [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md); query-engine depth is in [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: [pandas group-by notebook](../90-Archive/03-Python/Pandas/7_group_by), [aggregation and grouping](../90-Archive/03-Python/Pandas/03.08-Aggregation-and-Grouping.ipynb), [shift and lag](../90-Archive/03-Python/Pandas/20_shift_lag), and [Data Manipulation with pandas](../90-Archive/03-Python/Data-Manipulation-with-pandas) (aggregating data).

## Further reading

- Wickham, "The split-apply-combine strategy for data analysis", *Journal of Statistical Software* 40(1) (2011): the pattern that pandas, dplyr and SQL share.
- McKinney, *Python for Data Analysis* (3rd ed.), chapter 10 (aggregation and group operations) and chapter 11 (time series and moving windows).
- pandas user guide: [group by: split-apply-combine](https://pandas.pydata.org/docs/user_guide/groupby.html) and [windowing operations](https://pandas.pydata.org/docs/user_guide/window.html).
- [pandas `Series.rank` reference](https://pandas.pydata.org/docs/reference/api/pandas.Series.rank.html) for the tie methods.
