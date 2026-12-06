---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection]
est_hours: 3
sources: [McKinney - Python for Data Analysis 3rd ed ch 8, Kimball and Ross - The Data Warehouse Toolkit 3rd ed ch 1 and 2, https://pandas.pydata.org/docs/user_guide/merging.html, https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html]
---

# pandas Joins, Merges and Concatenation

Almost every analysis combines tables: orders with customers, events with prices, this month's file with last month's.
A join that silently drops rows or multiplies them is one of the most common sources of wrong numbers in data science, and it never raises an error by itself.

## TL;DR

- `merge` is SQL's `JOIN`: `how="inner" | "left" | "right" | "outer" | "cross"`, matched on key columns (`on=`, `left_on=`/`right_on=`) or on the index.
- Before merging, know each table's **grain** (what one row means) and whether the key is unique on each side; after merging, check the row count.
- `validate="one_to_one" | "one_to_many" | "many_to_one"` turns a silent many-to-many explosion into a `MergeError`; `indicator=True` labels each row `both`, `left_only` or `right_only`.
- pandas matches missing keys to each other (`NaN` joins `NaN`), unlike SQL where `NULL` never equals `NULL`.
- `merge_asof` is the point-in-time join: attach the latest row at or before each timestamp, optionally per group and within a tolerance.
- `concat` stacks tables vertically (union of columns) or aligns them side by side on the index; `combine_first` fills gaps from a backup source.

## Learning objectives

- Choose the join type that matches the question and predict the result's row count.
- Detect and prevent many-to-many explosions with `validate=` and grain checks.
- Diagnose key problems: dtype mismatch, whitespace and case, missing keys.
- Write anti-joins and audit merges with `indicator=True`.
- Use `merge_asof` for point-in-time correct features.
- Combine files and sources with `concat` and `combine_first`.

## Core concepts

### Join types

| `how=` | Keeps | SQL equivalent | Typical use |
| :--- | :--- | :--- | :--- |
| `inner` | Rows whose key appears in both tables | `INNER JOIN` | Analysis limited to matched records |
| `left` | Every left row; right columns `NaN` when unmatched | `LEFT JOIN` | Enrich a fact table with attributes: the default choice |
| `right` | Every right row | `RIGHT JOIN` | Rarely needed; swap and use `left` |
| `outer` | Every row from both | `FULL OUTER JOIN` | Reconciling two sources |
| `cross` | Every pair | `CROSS JOIN` | Building a grid of all combinations |

```mermaid
flowchart TD
    A[Two tables to combine] --> B{Same columns,<br/>more rows?}
    B -- yes --> C[pd.concat]
    B -- no --> D{Match on exact key<br/>or nearest earlier time?}
    D -- nearest time --> E[pd.merge_asof]
    D -- exact key --> F{Must every row of the<br/>main table survive?}
    F -- yes --> G["merge(how='left', validate='many_to_one')"]
    F -- only matches --> H["merge(how='inner')"]
    F -- both sides fully --> I["merge(how='outer', indicator=True)"]
```

SQL semantics, join algorithms and query planning are covered in [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer); this note covers the pandas side and the analytical traps.

### Grain and cardinality

The **grain** of a table is what one row represents: one order, one customer, one customer per day.
Kimball's data-warehouse rule applies to every analysis: state the grain before joining.

| Left key | Right key | Relationship | Result rows |
| :--- | :--- | :--- | :--- |
| unique | unique | one-to-one | at most $\max(n_L, n_R)$ for an outer join |
| repeated | unique | many-to-one (fact to lookup) | exactly $n_L$ for a left join |
| unique | repeated | one-to-many | grows with the right side's duplicates |
| repeated | repeated | many-to-many | $\sum_k n_L(k)\, n_R(k)$: can explode |

For a key value $k$ appearing $n_L(k)$ times on the left and $n_R(k)$ times on the right, an inner join produces $n_L(k) \cdot n_R(k)$ rows for that key.
A lookup table that unexpectedly has two rows for one customer silently duplicates every order of that customer, and any sum over the result is inflated.

> [!warning] The silent explosion
> A left join with a non-unique right key adds rows without any error or warning.
> Pass `validate="many_to_one"` on every fact-to-lookup join and assert `len(result) == len(left)`.

### Auditing a merge

```python
merged = orders.merge(customers, on="customer_id", how="left",
                      validate="many_to_one", indicator=True)
merged["_merge"].value_counts()     # both / left_only / right_only
assert len(merged) == len(orders)
```

`indicator=True` also gives anti-joins, the rows with no partner:

- Customers with no orders: `customers.merge(orders, how="left", indicator=True).query("_merge == 'left_only'")`.
- Orders whose customer is unknown: `orders[~orders["customer_id"].isin(customers["customer_id"])]`.

Orphan rows are a data-quality signal worth reporting, not just dropping; see [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md).

### Key problems

- **Dtype mismatch**: merging an `int64` key with a `str` key raises `ValueError`; an `int64` key and a `float64` key (an integer column with a missing value) merge, but IDs larger than $2^{53}$ may not match exactly.
- **Formatting**: `"b-2 "` and `"B-2"` do not match; normalize with `str.strip().str.upper()` on both sides.
- **Missing keys**: pandas matches `NaN` to `NaN` (and `None` to `None`), so missing keys from two sources join to each other, which SQL would never do.
  Drop or fill missing keys before merging.
- **Overlapping non-key columns**: get suffixes `_x` and `_y`; set `suffixes=("_order", "_customer")` or select columns first.

### Point-in-time joins with `merge_asof`

Many features need "the latest known value at the time of the event": the price when the order was placed, the customer's segment on the day of churn scoring.
An exact-key join cannot do this, and joining on the date alone uses values that were only known later.

`pd.merge_asof(left, right, on="time", by="product")` matches each left row to the last right row with the same `by` key whose `on` value is at or before the left row's time.

| Parameter | Effect |
| :--- | :--- |
| `direction="backward"` (default) | Latest right row at or before the left time: point-in-time safe |
| `direction="forward"` or `"nearest"` | Uses future rows: leaks information if used for features |
| `allow_exact_matches=False` | Only strictly earlier rows (useful when a value at the same timestamp is not yet known) |
| `tolerance=pd.Timedelta("12h")` | No match if the latest value is older than this |
| `by=` | Match within groups, such as per product or per customer |

Both inputs must be sorted by the `on` column.
This is the pandas building block for leakage-free feature joins; the general problem is in [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and the finance-specific version (purging and embargo) in [QP: time-series cross-validation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md).

### Concatenation and patching

- `pd.concat([jan, feb])` stacks rows; columns are the union, missing ones filled with `NaN`. `keys=` records which source each row came from; `ignore_index=True` renumbers.
- `pd.concat([a, b], axis=1)` places columns side by side, aligned on the index (an outer join on the index).
- `primary.combine_first(backup)` takes `primary`'s values and fills its missing cells from `backup`, aligned on index and columns.
- `df.join(other)` is a convenience for merging on the index.

Concatenating inside a loop (`df = pd.concat([df, new])` each iteration) copies everything each time and is quadratic; collect the pieces in a list and concatenate once.

## Worked examples

All numbers below are computed in [code/pandas_joins_merges_and_concatenation.py](code/pandas_joins_merges_and_concatenation.py).

### Example 1: four join types on the same tables

Four customers (ids 1 to 4) and five orders (customer ids 1, 1, 2, 5, 3).
Customer 4 has no orders and order 104 belongs to an unknown customer 5.

- Inner: 4 rows.
  Left (orders): 5 rows.
  Right (customers): 5 rows.
  Outer: 6 rows.
- `indicator=True` on the outer join: 4 `both`, 1 `left_only` (order 104), 1 `right_only` (customer 4).
- The anti-joins return customer 4 and order 104.

### Example 2: a many-to-many explosion

The segment table is really a history: customer 1 appears twice (smb, then mid-market from June 2024).
Left-joining 5 orders to it gives 7 rows, and total revenue jumps from 425 to 495 because customer 1's two orders (50 and 20) are each counted twice.
`validate="many_to_one"` raises `MergeError` instead.
Reducing the segment table to its intended grain (the latest segment per customer) restores 5 rows and revenue 425; whether "latest" or "segment at order time" is right is a modeling decision, and the second needs `merge_asof`.

### Example 3: keys that do not match

SKUs `"A-1"`, `"b-2 "` and `"C-3"` against `"A-1"`, `"B-2"` and `"C-3"` give 2 matches; after `str.strip().str.upper()`, 3.
An `int64` key against a `str` key raises `ValueError`.
Keys `[1, NaN, 3]` against `[NaN, 3]` give 2 rows, because pandas joins the two missing keys; SQL would return only the row for 3.

### Example 4: the price at the time of each event

Prices for product x at 09:00 and 12:00 on May 1 and 09:00 on May 2, and for product y at 10:00 on May 1.
With `merge_asof(on="time", by="product")`:

- An x event at 08:00 gets `NaN`: no price was known yet.
- At 11:59 it gets 10, and at exactly 12:00 it gets 11 (exact matches allowed); with `allow_exact_matches=False` the 12:00 event gets 10.
- On May 3 it gets 12, the May 2 price; with `tolerance=pd.Timedelta("12h")` that 24-hour-old price is rejected and the result is `NaN`.
- The y event at 10:30 gets 5 and never sees x's prices, because of `by="product"`.

### Example 5: stacking monthly files and patching a source

January (users u1, u2) and February (u1, u3 plus a new `coupon` column) concatenate to 4 rows and 3 columns, with `coupon` missing for the 2 January rows; `keys=` adds a month level to the index.
`primary.combine_first(backup)` keeps u1's current email, fills u2's from the backup, and leaves u3 missing in both.

## Pitfalls

- **Not checking row counts.**
  After every merge, compare `len(result)` with what the grain implies; make it an assertion in pipelines.
- **Non-unique lookup keys.**
  A duplicate in a dimension table multiplies facts; use `validate=` and check `df[key].is_unique`.
- **Inner join by default.**
  `merge` defaults to `how="inner"`, which silently drops unmatched rows; state `how` every time.
- **Missing keys matching each other.**
  Drop or fill `NaN` keys before merging unless you really mean "unknown equals unknown".
- **Joining on date instead of time-aware matching.**
  Attaching an end-of-day value to an intraday event leaks the future; use `merge_asof` with `direction="backward"`.
- **Untrimmed, differently cased or differently typed keys.**
  Normalize keys on both sides and cast to the same dtype.
- **Concatenating in a loop.**
  Quadratic copying; build a list and call `concat` once.
- **Suffix soup.**
  Columns like `amount_x` and `amount_y` downstream mean a column was joined twice; select columns before merging.

## Flashcards

#flashcards/ds/py

What does `how="left"` guarantee about the result of a merge?
?
Every left row appears at least once; it appears exactly once only if the right key is unique.

How many rows does an inner join produce for a key appearing $a$ times on the left and $b$ times on the right?
?
$a \times b$ rows for that key, which is how many-to-many joins explode.

What does `validate="many_to_one"` do?
?
Raises `MergeError` if the right-hand key is not unique, catching silent row duplication.

What does `indicator=True` add, and what is it used for?
?
A `_merge` column with `both`, `left_only` or `right_only`; used to audit matches and to write anti-joins.

How do missing keys behave in a pandas merge compared with SQL?
?
pandas matches NaN keys to each other; in SQL, NULL never equals NULL, so they never match.

What is the grain of a table?
?
What one row represents (one order, one customer per day); it determines which keys are unique and how joins behave.

What does `merge_asof` do with `direction="backward"`?
?
Matches each left row to the latest right row at or before its time (optionally within `by` groups and a `tolerance`): a point-in-time join.

Why should `concat` not be called inside a loop?
?
Each call copies all previous data, making the loop quadratic; collect pieces in a list and concatenate once.

What does `combine_first` do?
?
Returns the caller's values, filling its missing cells from the other object, aligned on index and columns.

What is the default `how` for `DataFrame.merge`, and why does it matter?
?
`inner`, which silently drops unmatched rows on both sides.

## Connections

- Before this: [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md).
- Related: [Reshaping, Pivot, Melt and Tidy Data](05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md); [pandas Performance and Memory](07-pandas-Performance-and-Memory.md); DuckDB joins on DataFrames in [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md).
- Applied in: [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md) for the SQL equivalents, [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md) when keys are fuzzy, and [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) for point-in-time joins.
- SQL joins, join algorithms and warehouse modeling: [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: pandas [merge](../90-Archive/03-Python/Pandas/9_merge) and [concat](../90-Archive/03-Python/Pandas/8_concat) notebooks, [Merging DataFrames with pandas](../90-Archive/03-Python/Merging-DataFrames-with-pandas) (including a Summer Olympics case study), and [Joining Data with pandas](../90-Archive/03-Python/Joining-Data-with-pandas).

## Further reading

- McKinney, *Python for Data Analysis* (3rd ed.), chapter 8: combining and merging datasets.
- Kimball and Ross, *The Data Warehouse Toolkit* (3rd ed.), chapters 1 and 2: grain, facts and dimensions, the vocabulary behind safe joins.
- pandas user guide: [merge, join, concatenate and compare](https://pandas.pydata.org/docs/user_guide/merging.html), and the API references for [`DataFrame.merge`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html) and [`merge_asof`](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html).
