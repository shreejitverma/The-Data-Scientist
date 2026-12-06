---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [numpy-arrays-broadcasting-and-vectorization]
est_hours: 4
sources: [McKinney - Python for Data Analysis 3rd ed ch 5, VanderPlas - Python Data Science Handbook 2nd ed ch 13 to 17, Harrison - Effective Pandas 2021, PDEP-7 Copy-on-Write, PDEP-14 Dedicated string data type for pandas 3.0, https://pandas.pydata.org/docs/user_guide/indexing.html, https://pandas.pydata.org/docs/user_guide/copy_on_write.html, https://pandas.pydata.org/docs/whatsnew/v3.0.0.html]
---

# pandas Data Model, Indexing and Selection

pandas adds labels to NumPy arrays: every row and column has a name, and operations line up by name rather than position.
That one idea explains both pandas' power (automatic alignment) and its most confusing bugs (silent `NaN`s, ambiguous `[]`).
This note uses pandas 3 semantics: copy-on-write is always on and text defaults to the new `str` dtype.

## TL;DR

- A `DataFrame` is a dict of column arrays sharing one row `Index`; a `Series` is one column with its index.
  Each column has its own dtype.
- Arithmetic and assignment **align on labels**: mismatched labels give `NaN`, not an error; use `fill_value=` or reindex deliberately.
- Select with `.loc` (labels, slice end included) or `.iloc` (positions, slice end excluded); avoid bare `[]` for anything but columns and boolean masks.
- pandas 3 is copy-on-write: every derived object behaves as a copy, chained assignment like `df[mask]["b"] = 0` never writes, and the fix is one `df.loc[mask, "b"] = 0`.
- Text defaults to the `str` dtype (pyarrow-backed), several times smaller than `object`; nullable dtypes (`Int64`, `boolean`, `string`) hold `pd.NA` without turning integers into floats.
- Write transformations as method chains with `assign`, `query` and `pipe`: no intermediate names, no mutation of inputs.

## Learning objectives

- Describe how Series, DataFrame and Index relate, and predict the result of an operation between misaligned objects.
- Choose dtypes deliberately: NumPy, nullable extension, pyarrow-backed and the pandas 3 `str` dtype.
- Select rows and columns correctly with `.loc`, `.iloc`, boolean masks, `isin`, `between` and `query`.
- Build, query and reshape a `MultiIndex`.
- Explain copy-on-write and rewrite chained assignment correctly.
- Write a readable method chain that does not mutate its input.

## Core concepts

### Series, DataFrame and Index

```mermaid
flowchart LR
    subgraph DataFrame
        I[Index<br/>row labels] --- C1[Column 'region'<br/>dtype str]
        I --- C2[Column 'spend'<br/>dtype float64]
        I --- C3[Column 'orders'<br/>dtype Int64]
    end
    COLS[columns Index<br/>'region', 'spend', 'orders'] --- DataFrame
```

- **Index**: an immutable array of labels with a hash table for fast lookup.
  Rows and columns each have one.
- **Series**: one array of values plus an index.
- **DataFrame**: a collection of Series (columns) that share a row index.
  Columns can have different dtypes; a row of mixed types is not a natural unit, which is why row-wise iteration is slow.

> [!tip] Intuition
> Think of a DataFrame as a dictionary of columns that all agree on the row labels, not as a list of rows.
> Column operations are fast and natural; row-by-row operations fight the design.

### Alignment

Any binary operation between pandas objects first aligns them on their labels, taking the union.
Labels present on only one side produce missing values.

$$
(s_1 + s_2)[\ell] = \begin{cases} s_1[\ell] + s_2[\ell] & \ell \in I_1 \cap I_2 \\ \text{NaN} & \ell \in I_1 \triangle I_2 \end{cases}
$$

This is exactly right when combining two quarters of regional sales where each quarter lacks some regions, and exactly wrong when you expected positional pairing and the indexes differ because of an earlier filter.
`s1.add(s2, fill_value=0)` treats missing as zero; `.to_numpy()` on both sides forces positional arithmetic (only when you have verified they are in the same order).

Alignment also applies to assignment: `df["new"] = other_series` matches by index, so a reset or shuffled index silently scrambles or blanks the column.

### dtypes

| Kind | Examples | Missing value | Notes |
| :--- | :--- | :--- | :--- |
| NumPy numeric | `int64`, `float64`, `bool` | `NaN` (floats only) | One missing value turns an `int64` column into `float64` |
| Datetime | `datetime64[us]`, `datetime64[ns, UTC]` | `NaT` | pandas 3 infers the resolution (microseconds from strings) rather than always nanoseconds |
| Nullable extension | `Int64`, `Float64`, `boolean`, `string` | `pd.NA` | Integers stay integers; comparisons use three-valued logic |
| pandas 3 default text | `str` | `NaN` | Backed by pyarrow when installed; replaces `object` for strings |
| pyarrow-backed | `int64[pyarrow]`, `string[pyarrow]` | `pd.NA` | From `dtype_backend="pyarrow"`; zero-copy to Arrow tools |
| Categorical | `category` | `NaN` | Integer codes plus a small dictionary of labels; see [pandas Performance](07-pandas-Performance-and-Memory.md) |
| object | arbitrary Python objects | `None` or `NaN` | Slow; usually a sign of mixed types |

> [!warning] Two different missing values
> `NaN` is a float that compares unequal to everything; `pd.NA` propagates through logic (`NA > 1` is `NA`).
> A boolean mask containing `NA` selects nothing for those rows, which silently drops them.
> The pandas 3 `str` dtype uses `NaN`; the opt-in `string` dtype (what `convert_dtypes()` returns) uses `pd.NA`.

Use `df.convert_dtypes()` to move a frame to nullable dtypes, or `pd.read_csv(..., dtype_backend="pyarrow")` to read straight into Arrow-backed columns.
File-reading details are in [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md).

### Selecting data

| Goal | Write | Notes |
| :--- | :--- | :--- |
| One column as a Series | `df["spend"]` | `[]` with a column name |
| Several columns | `df[["spend", "orders"]]` | List gives a DataFrame |
| Rows by label | `df.loc["2024-01-01":"2024-01-31"]` | Slice end **included** |
| Rows by position | `df.iloc[:100]` | Slice end **excluded** |
| Rows and columns by label | `df.loc[mask, ["spend", "orders"]]` | The one form that works for reading and writing |
| Single scalar, fast | `df.at[label, "spend"]`, `df.iat[0, 1]` | Skips alignment machinery |
| Membership | `df["region"].isin(["north", "south"])` | Vectorized `in` |
| Range | `df["orders"].between(2, 4)` | Inclusive both ends by default |
| Expression | `df.query("region == 'north' and spend > 100")` | Readable; `@var` references a Python variable |

Combine boolean masks with `&`, `|` and `~`, and parenthesize every comparison: `&` binds more tightly than `==`, so `df["region"] == "north" & (df["spend"] > 100)` tries to compute `"north" & Series` and raises.

> [!warning] Bare `[]` with integers
> On an integer index, `s[0]` is the **label** 0, not the first row.
> On a string index, pandas 3 raises `KeyError` for `s[1]` (the old positional fallback was removed).
> Use `.iloc[0]` for "first row" and `.loc[label]` for "this label", always.

### MultiIndex

A `MultiIndex` labels each row with a tuple, such as `(store, year)`.
It is the natural result of `groupby` on several keys and of `set_index` on several columns.

- `df.loc[("A", 2024)]` selects one combination; `df.loc["A"]` selects a whole outer level.
- `df.xs(2024, level="year")` cross-sections an inner level.
- `pd.IndexSlice` slices inner levels: `df.loc[pd.IndexSlice[:, 2024:2025], :]`; slicing requires a sorted index (`sort_index()`).
- `unstack("year")` moves a level into the columns; `stack()` moves it back (see [Reshaping](05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md)).
- `reset_index()` turns levels back into ordinary columns, which is usually the friendliest shape to hand on.

### Copy-on-write

Before pandas 3, whether `df[mask]` returned a view or a copy depended on internal details, so writes through it might or might not reach `df`, with a `SettingWithCopyWarning` that was often wrong.
pandas 3 makes copy-on-write (PDEP-7) the only behavior:

- Every indexing result and every method result **behaves as a copy**: modifying it never modifies the parent.
- Internally pandas shares memory lazily and copies only when one side is written to, so selection stays cheap.
- **Chained assignment never works**: `df[mask]["b"] = 0` and `df["b"][0] = 99` modify a temporary and are discarded; pandas emits a `ChainedAssignmentError` warning.
- The fix is always a single `.loc` call on the object you want to change: `df.loc[mask, "b"] = 0`.
- `inplace=True` buys no performance and blocks chaining; prefer reassignment.

```mermaid
flowchart TD
    A["sub = df[df.a > 1]"] --> B{Write to sub?}
    B -- no --> C[sub and df share memory<br/>no copy made]
    B -- yes --> D[pandas copies sub's data first<br/>df unchanged]
    E["df[df.a > 1]['b'] = 0"] --> F[Writes into a temporary<br/>ChainedAssignmentError warning<br/>df unchanged]
    G["df.loc[df.a > 1, 'b'] = 0"] --> H[df updated]
```

### Method chaining

A chain reads top to bottom like a recipe, creates no half-processed variables, and never mutates its input:

```python
clean = (
    raw
    .pipe(drop_missing_price)                       # any function DataFrame -> DataFrame
    .assign(
        country=lambda d: d["country"].str.upper(),  # lambda sees the frame at this step
        revenue=lambda d: d["price"] * d["qty"],
    )
    .query("revenue >= 30")
    .sort_values(["revenue", "order_id"], ascending=[False, True])
    .reset_index(drop=True)
)
```

`assign` with a `lambda` refers to the intermediate frame, not the original; `pipe` slots any function into the chain.
Keep chains to one logical transformation and name the result; a 40-line chain is as hard to debug as 40 lines of mutation.

## Worked examples

All numbers below are computed in [code/pandas_data_model_indexing_and_selection.py](code/pandas_data_model_indexing_and_selection.py).

### Example 1: alignment produces NaN, positions produce nonsense

Quarter 1 has sales for north 100, south 80 and east 50; quarter 2 for south 90, east 55 and west 40.

- `q1 + q2` aligns on region and sorts the union: east 105, south 170, and `NaN` for north and west (present in only one quarter).
- `q1.add(q2, fill_value=0)` gives east 105, north 100, south 170, west 40.
- Adding the raw arrays pairs by position, north with south and east with west: `[190, 135, 90]`, silently meaningless.

### Example 2: dtypes from a CSV

A four-column CSV with one missing `visits` value and one missing `name`:

- The default reader gives `id` as `int64`, `visits` as `float64` (one missing value forced floats), `name` as `str` and the parsed date as `datetime64[us]`.
- `convert_dtypes()` turns `visits` into `Int64` with one `<NA>` and `name` into `string`.
- `dtype_backend="pyarrow"` gives `int64[pyarrow]` directly.

For 100,000 short strings, the `str` column takes 2.2 MB and the same data as `object` takes 6.3 MB, because `object` stores a pointer to a separate Python string object for every value.

On an `Int64` Series `[1, 2, <NA>]`, `sum()` is 3 and `mean()` is 1.5 (missing values skipped); the mask `s > 1` is `[False, True, <NA>]`, and filtering with it keeps only the 2.

### Example 3: loc versus iloc

On `s = [10, 20, 30, 40, 50]` indexed `a` to `e`, `s.loc["b":"d"]` is `[20, 30, 40]` (end included) while `s.iloc[1:3]` is `[20, 30]` (end excluded).
`s[1]` raises `KeyError` in pandas 3.
On a Series indexed `[2, 1, 0]`, `s[0]` returns the value labeled 0, which is the last row, while `s.iloc[0]` returns the first.

### Example 4: boolean selection

On 1,000 simulated customers, `(region == "north") & (spend > 100)` selects 136 rows, identical to the `query` version; `isin(["north", "south"]) & orders.between(2, 4)` selects 390.
Dropping the parentheses around `region == "north"` raises `TypeError`, a cheap reminder of operator precedence.

### Example 5: a MultiIndex of store and year

Revenue indexed by `(store, year)`: `loc[("A", 2024)]` is 120; `loc["B"]` returns B's three years; `xs(2024, level="year")` returns `[120, 85]` across stores; `IndexSlice[:, 2024:2025]` returns 4 rows; `unstack("year")` gives a 2-by-3 store-by-year table.

### Example 6: copy-on-write in action

`df[df["a"] > 1]["b"] = 0` raises a `ChainedAssignmentError` warning and leaves `b` as `[4, 5, 6]`; `df.loc[df["a"] > 1, "b"] = 0` gives `[4, 0, 0]`.
A selected column shares memory with the frame until it is written; writing `col.iloc[0] = 100` copies first, so `col` becomes `[100, 2, 3]` and the frame keeps `[1, 2, 3]`.

### Example 7: a method chain

Five orders with one missing price: the chain drops the missing price, upper-cases country, computes revenue, keeps revenue of at least 30 and sorts.
The result is orders `[4, 5, 1, 2]` with total revenue 175; the raw frame still has lower-case `"us"`.
Order 4 and order 5 both have revenue 50, so the chain sorts by `order_id` as a tiebreaker; the default sort is not stable, and ties would otherwise come out in an arbitrary order.

## Pitfalls

- **Assuming positional arithmetic.**
  Misaligned indexes produce `NaN` silently; after filtering or sorting, check `a.index.equals(b.index)` or reset deliberately.
- **Chained assignment.**
  Any `df[...][...] = value` is a no-op in pandas 3; use one `.loc[rows, cols] = value`.
- **`s[0]` meaning "first row".**
  It means label 0; use `.iloc[0]`.
- **Integers turning into floats.**
  A single missing value makes an `int64` column `float64` and large IDs lose precision past $2^{53}$; read IDs as strings or use `Int64`.
- **`NA` in boolean masks.**
  Rows where the condition is `NA` are dropped by the filter; decide explicitly with `mask.fillna(False)` or `fillna(True)`.
- **Unsorted MultiIndex slicing.**
  Slicing an inner level on an unsorted index raises or is slow; call `sort_index()` first.
- **Non-unique index labels.**
  `loc[label]` then returns several rows and joins multiply; check `df.index.is_unique`.
- **Unstable sorts.**
  `sort_values` on a column with ties uses an unstable algorithm by default; add a tiebreaker column or `kind="stable"` if order matters.

## Flashcards

#flashcards/ds/py

What is a DataFrame, structurally?
?
A collection of column arrays, each with its own dtype, sharing one row Index (plus a columns Index).

What happens when you add two Series with different indexes?
?
They align on labels, taking the union; labels missing on either side give NaN. Use `fill_value=` to treat missing as a value.

How do `.loc` and `.iloc` slices differ at the end point?
?
`.loc` (labels) includes the end; `.iloc` (positions) excludes it, like Python slices.

On a Series with an integer index `[2, 1, 0]`, what does `s[0]` return?
?
The value labeled 0 (the last row).
Use `.iloc[0]` for the first row.

What does copy-on-write guarantee in pandas 3?
?
Every derived object behaves as a copy, so modifying it never changes the parent; memory is shared lazily until a write.

Why does `df[df.a > 1]["b"] = 0` do nothing in pandas 3, and what is the fix?
?
The first `[]` returns a new object, and the assignment writes into it, not `df`.
Use `df.loc[df.a > 1, "b"] = 0`.

What is the default dtype for text in pandas 3, and why does it matter?
?
The `str` dtype, backed by pyarrow when available: several times smaller and faster than `object`, and it rejects non-string values.

How do `NaN` and `pd.NA` differ?
?
`NaN` is a float; `pd.NA` is a dtype-independent missing marker with three-valued logic (`NA > 1` is `NA`), used by nullable dtypes such as `Int64`.

Why must comparisons be parenthesized when combining masks with `&`?
?
`&` binds tighter than `==` and `>`, so `a == 1 & b > 2` parses as `a == (1 & b) > 2`.

What do `assign` and `pipe` add to a method chain?
?
`assign` adds or replaces columns (lambdas see the intermediate frame); `pipe` inserts any function that takes and returns a DataFrame.

## Connections

- Before this: [NumPy Arrays, Broadcasting and Vectorization](02-NumPy-Arrays-Broadcasting-and-Vectorization.md).
- Next: [GroupBy, Aggregation and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md), [Reshaping](05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md), [Joins and Merges](06-pandas-Joins-Merges-and-Concatenation.md), and [pandas Performance and Memory](07-pandas-Performance-and-Memory.md).
- Used throughout [Data Acquisition and Wrangling](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md) and [Exploratory Data Analysis](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md).
- In The-Quant-Prep: [Numerical Python, NumPy and Numba](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/11-Numerical-Python-NumPy-and-Numba.md) on views, copies and the pandas 3 copy-on-write change.
- In The-Distinguished-Engineer: [Benchmarking NumPy and pandas](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Benchmarking-pyperf-asv-and-NumPy-Pandas-Profiling.md) covers how copy-on-write and the string dtype show up in profiles.
- Labs: [pandas notebooks from the Python Data Science Handbook](../90-Archive/03-Python/Pandas) (objects, indexing, operations, missing values, hierarchical indexing) and [Data Manipulation with pandas](../90-Archive/03-Python/Data-Manipulation-with-pandas) (slicing and indexing).

## Further reading

- McKinney, *Python for Data Analysis* (3rd ed.), chapter 5: Series, DataFrame, Index and alignment, by pandas' creator.
- Harrison, *Effective Pandas* (2021): dtypes, method chaining and idiomatic style.
- pandas user guide: [indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html), [MultiIndex and advanced indexing](https://pandas.pydata.org/docs/user_guide/advanced.html), [copy-on-write](https://pandas.pydata.org/docs/user_guide/copy_on_write.html), [nullable integers](https://pandas.pydata.org/docs/user_guide/integer_na.html) and [PyArrow functionality](https://pandas.pydata.org/docs/user_guide/pyarrow.html).
- [What's new in pandas 3.0](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html), with the design documents [PDEP-7 copy-on-write](https://pandas.pydata.org/pdeps/0007-copy-on-write.html) and [PDEP-14 string dtype](https://pandas.pydata.org/pdeps/0014-string-dtype.html).
- Augspurger, [Modern Pandas](https://tomaugspurger.net/posts/modern-1-intro/): a blog series on idiomatic, chained pandas.
