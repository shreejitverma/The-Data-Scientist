---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection, pandas-groupby-aggregation-and-window-operations]
est_hours: 3
sources: [Gorelick and Ozsvald - High Performance Python 2nd ed 2020, Harrison - Effective Pandas 2021, McKinney - Python for Data Analysis 3rd ed, https://pandas.pydata.org/docs/user_guide/enhancingperf.html, https://pandas.pydata.org/docs/user_guide/scale.html, https://pandas.pydata.org/docs/user_guide/categorical.html]
---

# pandas Performance and Memory

Slow pandas code is almost always one of three things: Python-level loops over rows, columns stored in a wasteful dtype, or more data in memory than the task needs.
This note shows how to measure each and fix it, with timings measured on the same data rather than folklore.

## TL;DR

- Measure first: `df.memory_usage(deep=True)` for memory, `%timeit` and a profiler for time; the bottleneck is rarely where you guess.
- Choose dtypes: low-cardinality text as `category` (1 byte per row instead of about 50 for `object`), integers downcast to the smallest type that fits, `float32` where 7 significant digits suffice.
  A 1-million-row frame shrank from 34 MB to 8 MB.
- Never loop over rows: `iterrows` and `apply(axis=1)` are orders of magnitude slower than column arithmetic (the example asserts more than 100 times); use vectorized expressions and `np.where` / `np.select` for conditionals.
- pandas 3's pyarrow-backed `str` dtype makes most `.str` methods fast compiled kernels, but methods that build lists (`split` then index) can be slower than a plain Python map: measure.
- Read only what you need (`usecols`, `dtype`, Parquet column pruning), and stream with `chunksize` when the data does not fit; beyond that, use [Polars or DuckDB](08-Polars-DuckDB-and-Arrow.md).

## Learning objectives

- Measure the memory footprint of a DataFrame correctly and attribute it to columns.
- Choose dtypes that cut memory without losing information.
- Replace row loops and `apply` with vectorized column operations, and quantify the speedup.
- Use vectorized string methods where they help and recognize where they do not.
- Process data larger than memory with column selection and chunking.
- Profile a pandas pipeline and decide whether to optimize pandas or switch engines.

## Core concepts

### Where the time and memory go

```mermaid
flowchart TD
    A[pandas code is slow or runs out of memory] --> B{Measured?}
    B -- no --> M[memory_usage deep=True,<br/>%timeit, %prun or a sampling profiler]
    M --> B
    B -- yes --> C{Python-level loop over rows<br/>or apply with a lambda?}
    C -- yes --> D[Vectorize: column arithmetic,<br/>np.where, np.select, built-in agg names]
    C -- no --> E{Object or oversized dtypes?}
    E -- yes --> F[category, downcast ints,<br/>float32, str dtype]
    E -- no --> G{Reading more data than needed?}
    G -- yes --> H[usecols, dtype=, Parquet,<br/>filters, chunksize]
    G -- no --> I[Switch engine: Polars or DuckDB,<br/>or scale out]
```

### Measuring memory

`df.memory_usage()` without `deep=True` counts only the 8-byte pointers of object columns, not the Python strings they point to, so it underestimates text-heavy frames badly.
Always use `df.memory_usage(deep=True)` or `df.info(memory_usage="deep")`.

What a column of $n$ values costs:

| dtype | Bytes per row | Notes |
| :--- | :--- | :--- |
| `int64`, `float64`, `datetime64` | 8 | NumPy defaults |
| `int32`, `float32` | 4 | |
| `int8`, `uint8`, `bool` | 1 | |
| `object` text | 8 for the pointer plus a separate Python `str` (about 50 bytes for short ASCII) | Worst case for memory and speed |
| `str` (pandas 3, pyarrow) | 8 for the offset plus the UTF-8 bytes | One contiguous buffer |
| `category` | 1, 2 or 4 for the code, plus one copy of each distinct label | Best for low cardinality |

### Choosing dtypes

- **Categorical** for columns with few distinct values (country, plan, status): stores integer codes plus a small dictionary of labels.
  It also speeds up `groupby` and `value_counts`.
  Avoid it for high-cardinality columns (user IDs, free text), where the dictionary is as large as the data.
- **Downcast integers**: `pd.to_numeric(s, downcast="integer")` picks the smallest signed type that holds the range; `downcast="unsigned"` for non-negative IDs.
  A user ID below 65,536 fits in `uint16`.
- **`float32`** halves memory and keeps about 7 significant digits; fine for features and model inputs, not for money or for sums over millions of rows (see [QP: Numerical Python](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/11-Numerical-Python-NumPy-and-Numba.md) on accumulation error).
- **Set dtypes at read time**: `pd.read_csv(path, usecols=[...], dtype={"country": "category", "qty": "int8"})` avoids ever materializing the wide default types.

> [!warning] Downcasting is a contract
> `int8` holds -128 to 127; a later value of 200 does not raise on arithmetic, it wraps.
> Downcast storage, but check value ranges at the boundary where new data arrives.

### Never iterate over rows

Each row access in `iterrows` builds a new `Series` (with dtype inference) for that row; `apply(axis=1)` does the same and calls your Python function per row.
`itertuples` is much faster because it yields light named tuples, but it is still a Python loop.
Column arithmetic runs one compiled loop over each column's buffer.

| Pattern | Replace with |
| :--- | :--- |
| `df.apply(lambda r: r.a * r.b, axis=1)` | `df["a"] * df["b"]` |
| `s.apply(lambda x: f(x) if cond(x) else g(x))` | `np.where(cond, f_vec, g_vec)` |
| Several `if`/`elif` branches | `np.select([c1, c2], [v1, v2], default=v3)` |
| Binning with `if` thresholds | `pd.cut(s, bins, labels)` |
| Lookup in a dict per row | `s.map(mapping)` (hash lookup in C) |
| Group-wise lambda | `groupby(...).transform("mean")` and friends (see [GroupBy](04-pandas-GroupBy-Aggregation-and-Window-Operations.md)) |
| Cumulative logic with state | `cumsum`, `cummax`, `shift`, `diff`; if truly sequential, Numba or a compiled loop |

### Strings in pandas 3

The `str` dtype stores text in an Arrow buffer, and most `.str` methods dispatch to pyarrow compute kernels written in C++.
Predicates and transforms such as `lower`, `contains`, `startswith`, `endswith`, `len` and `replace` become much faster than a Python `map`.
Methods that produce nested results, such as `split` followed by `.str[1]`, build list arrays first and can be slower than the Python map; `str.partition` or `str.extract` may help, but measure on your data.

### eval and query

`df.query("price > 30 and qty >= 5")` and `df.eval("revenue = price * qty")` are mainly readability tools.
Their speed advantage comes from the optional `numexpr` engine, which evaluates whole expressions in chunks without full-size temporaries; it pays off only on large frames (hundreds of thousands of rows and up).
`numexpr` is not installed in this vault's environment, so the example checks only that `query` and `eval` give identical results to the boolean-mask forms.

### Data larger than memory

In order of effort:

1. **Read less**: `usecols`, a row filter applied while reading (Parquet `filters=`), the right `dtype`.
2. **Use a columnar file**: Parquet stores each column compressed and typed, so reading 3 of 50 columns reads 3 columns ([Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md)).
3. **Stream**: `pd.read_csv(path, chunksize=100_000)` yields DataFrames one at a time; aggregate each chunk and combine the partial results.
   This works for decomposable aggregates (sums, counts, min, max, and means as sum over count), not for medians or exact distinct counts.
4. **Push the work down**: let DuckDB or Polars scan the file lazily and return only the result ([Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md)).
5. **Scale out** only when one machine truly cannot do it ([Scaling Beyond Memory](09-Scaling-Beyond-Memory-Dask-and-PySpark.md)).

### Profiling a pandas pipeline

`%prun` (cProfile) shows which of your functions dominate; inside pandas, the deep call stacks make line-level tools (`line_profiler`, `%lprun`) and sampling profilers (py-spy, Scalene) more readable.
How these profilers work and how to benchmark without fooling yourself is in [TDE: benchmarking NumPy and pandas](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Benchmarking-pyperf-asv-and-NumPy-Pandas-Profiling.md) and [TDE: memory profiling with Memray and line_profiler](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Memory-Profiling-Memray-and-Line-Profiler.md).

## Worked examples

All numbers below are computed in [code/pandas_performance_and_memory.py](code/pandas_performance_and_memory.py).
Memory numbers are exact; timings were measured as CPU time (best of a few repeats) and depend on the machine, so the example asserts only conservative ratios and the note quotes the asserted bounds.

### Example 1: dtypes cut memory by 4x

A 1-million-row order table: `user_id` (below 50,000), `country` (5 values), `price` and `qty` (1 to 9).

- The `country` column takes 51.0 MB as `object`, 10.0 MB as the pandas 3 `str` dtype (8-byte offsets plus 2 bytes of text per row), and 1.0 MB as `category` (a 1-byte code per row).
- Downcasting `user_id` to `uint16`, `qty` to `int8`, `price` to `float32` and `country` to `category` shrinks the frame from 34.0 MB to 8.0 MB, 4.2 times smaller.
- The `float32` prices differ from the originals by a relative error below $10^{-7}$.

### Example 2: row loops versus column arithmetic

Revenue as `price * qty` on 20,000 rows, four ways:

- `iterrows` and `apply(axis=1)` are both more than 100 times slower than `df["price"] * df["qty"]` (the example asserts 100x; on a laptop the gap is usually several hundred to thousands).
- `itertuples` is much faster than `iterrows` but still a Python loop.
- A conditional discount on 1 million prices with `Series.apply` and an `if` is more than 10 times slower than `np.where(price > 60, price * 0.9, price)`.

### Example 3: vectorized strings, and where they are not faster

On 1 million email addresses stored as `str`:

- `.str.endswith(".com")` and `.str.len()` are more than 5 times faster than the equivalent Python `map` (usually far more), and `.str.lower()` more than 1.5 times faster.
- `.str.split("@").str[1]` gives no such guarantee: it builds a list array before indexing, so it can be slower than the Python map.
  The example prints its timing without asserting a winner.

### Example 4: grouping by a categorical key

Mean price by country on 1 million rows is faster with a `category` key than with a `str` key (the example asserts only that it is faster) and returns identical means.

### Example 5: query and eval

`df.query("price > 30 and qty >= 5")` returns exactly the rows of the boolean-mask version, and `df.eval("revenue = price * qty")` equals the column product.

### Example 6: chunked aggregation

A 300,000-row CSV read in 6 chunks of 50,000 rows with `usecols=["country", "qty"]`, summed per chunk and then combined, gives exactly the totals of reading the full file.

## Pitfalls

- **Measuring memory without `deep=True`.**
  Object columns look 8 bytes per row when they cost several times more.
- **Optimizing without measuring.**
  Profile first; the slow part is often one `apply` or a merge that exploded, not the code you were going to rewrite.
- **`apply` as a default.**
  It is a loop; reach for it only when no vectorized form exists.
- **Category on high-cardinality columns.**
  The dictionary of labels is as large as the data, and merges on mismatched categories fall back to object; keep IDs as integers or `str`.
- **Downcasting money or long sums to `float32`.**
  Rounding error accumulates; keep `float64` (or integer cents) for anything summed or reported.
- **Assuming every `.str` method is fast.**
  List-producing methods can be slower than Python; time the alternatives.
- **Chunking a non-decomposable statistic.**
  The median of chunk medians is not the median; use an engine that can compute it, or an approximate sketch.
- **Growing a DataFrame row by row.**
  `pd.concat` or `.loc[len(df)] = row` inside a loop is quadratic; build a list of records and construct once.

## Flashcards

#flashcards/ds/py

Why must `memory_usage` be called with `deep=True`?
?
Without it, object columns count only their 8-byte pointers, not the Python objects they reference, so text-heavy frames are badly underestimated.

When does the `category` dtype save memory and when does it not?
?
It saves memory when distinct values are few relative to rows (a small code per row plus one copy of each label); with high cardinality the label dictionary is as big as the data.

Why are `iterrows` and `apply(axis=1)` slow?
?
They build a Series per row and call Python code per row, paying interpreter and dtype-inference overhead millions of times.

What replaces an `if`/`elif` chain applied to every row?
?
`np.select([cond1, cond2], [val1, val2], default=val3)`, or `np.where` for a single condition.

What does pandas 3's `str` dtype do for `.str` method speed?
?
Most methods run as pyarrow compute kernels, much faster than a Python map; list-producing methods like `split` can be slower.

What does `eval`/`query` need to be faster than ordinary expressions?
?
The `numexpr` engine and a large frame; otherwise they are mainly for readability.

Which aggregates can be computed chunk by chunk and combined exactly?
?
Decomposable ones: sum, count, min, max, and the mean as total sum over total count.
Medians and exact distinct counts are not.

What is the cheapest way to reduce memory when reading a CSV?
?
Read only the needed columns (`usecols`) with explicit compact dtypes (`dtype=`), or switch to Parquet and read only needed columns.

What is the risk of storing a column as `int8`?
?
Values outside -128 to 127 wrap silently in arithmetic; validate ranges where new data enters.

## Connections

- Before this: [pandas Data Model](03-pandas-Data-Model-Indexing-and-Selection.md) and [GroupBy and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md).
- Next: [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md) when pandas is the bottleneck, [Scaling Beyond Memory](09-Scaling-Beyond-Memory-Dask-and-PySpark.md) when one machine is not enough, and [Writing Efficient and Testable Data Code](10-Writing-Efficient-and-Testable-Data-Code.md) for profiling discipline.
- Related: [NumPy Arrays, Broadcasting and Vectorization](02-NumPy-Arrays-Broadcasting-and-Vectorization.md) for why vectorized code is fast; [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md) for CSV versus Parquet.
- In The-Distinguished-Engineer: [benchmarking pyperf, asv and NumPy and pandas profiling](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Benchmarking-pyperf-asv-and-NumPy-Pandas-Profiling.md) and [cProfile and sampling profilers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-cProfile-Tachyon-and-Sampling-Profilers.md).
- Labs: [efficient memory use in pandas](../90-Archive/03-Python/Pandas/00%20Efficient%20Usage%20of%20Pandas), [performance with eval and query](../90-Archive/03-Python/Pandas/03.12-Performance-Eval-and-Query.ipynb), [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code) and its R counterpart [Writing Efficient R Code](../90-Archive/03-R/Writing-Efficient-R-Code).

## Further reading

- pandas user guide: [enhancing performance](https://pandas.pydata.org/docs/user_guide/enhancingperf.html), [scaling to large datasets](https://pandas.pydata.org/docs/user_guide/scale.html) and [categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html).
- Gorelick and Ozsvald, *High Performance Python* (2nd ed., 2020): profiling, NumPy and pandas performance, and when to compile.
- Harrison, *Effective Pandas* (2021): dtype selection and vectorized idioms.
- McKinney, *Python for Data Analysis* (3rd ed.): categorical data and advanced pandas.
