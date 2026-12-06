---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [pandas-data-model-indexing-and-selection, pandas-performance-and-memory]
est_hours: 4
sources: [Apache Arrow Columnar Format specification, Raasveldt and Muehleisen - DuckDB - an embeddable analytical database - SIGMOD 2019, Abadi Madden and Hachem - Column-stores vs row-stores - how different are they really - SIGMOD 2008, Boncz Zukowski and Nes - MonetDB/X100 - hyper-pipelining query execution - CIDR 2005, https://docs.pola.rs/user-guide/, https://duckdb.org/docs/stable/clients/python/overview, https://parquet.apache.org/docs/]
---

# Polars, DuckDB and Arrow

pandas is no longer the only DataFrame engine on a data scientist's laptop.
Apache Arrow standardized how columnar data sits in memory, and two engines built on columnar execution, Polars and DuckDB, routinely run the same analysis several times faster than pandas on a multi-core machine, and on data larger than memory.
This note explains what each is, how they share data, and how to choose.

## TL;DR

- **Arrow** is a language-independent columnar memory format: each column is a contiguous typed buffer plus a validity bitmap (and offsets for strings), so libraries can share data without copying or converting.
- **Polars** is a DataFrame library written in Rust with an expression API and a **lazy** mode whose query optimizer pushes filters and column selections down to the file scan.
- **DuckDB** is an in-process analytical SQL database: `pip install duckdb`, no server, and it queries pandas and Polars frames, Parquet and CSV files directly with SQL.
- On the same join-filter-aggregate task over 2 million rows, all four ways (pandas, Polars eager, Polars lazy, DuckDB) return identical results, and the example prints the wall-clock time of each; Polars lazy and DuckDB usually finish first, but timings depend on the machine and its load, so they are not asserted.
- Choose by interface and workload: pandas for the ecosystem and small data, Polars for DataFrame-style pipelines that need speed, DuckDB when SQL is the natural language or the data lives in files.

## Learning objectives

- Describe the Arrow memory layout and explain why it enables zero-copy interchange.
- Write Polars expressions and explain eager versus lazy execution, predicate pushdown and projection pushdown.
- Query DataFrames and Parquet files with DuckDB and move results between engines.
- Explain how Parquet row-group statistics let engines skip data.
- Choose between pandas, Polars and DuckDB for a task, and measure the choice on your own data.

## Core concepts

### Row stores, column stores and vectorized execution

Analytical queries touch a few columns of many rows: "total paid revenue by country" reads 3 columns out of perhaps 50.
A **columnar** layout stores each column contiguously, so a query reads only the columns it needs, compresses each column well (similar values sit together), and processes values in tight loops over typed arrays.
Abadi, Madden and Hachem (2008) showed that the speed of column stores comes from this combination of late materialization, compression and block processing, not from the layout alone.

**Vectorized execution** (Boncz and colleagues' MonetDB/X100, 2005) processes a batch of a few thousand values per operator call instead of one row at a time, which amortizes interpretation overhead the same way NumPy does; DuckDB and Polars both use it, and both parallelize across cores by default.
pandas runs most operations single-threaded and eagerly materializes every intermediate result.

### Apache Arrow

Arrow specifies how a column is laid out in memory, identically in C++, Rust, Python, R and Java:

| Buffer | Content | For `["x", "yy", null, "zzz"]` |
| :--- | :--- | :--- |
| Validity bitmap | One bit per value, 1 = present | 1 byte: bits 1, 1, 0, 1 |
| Offsets (strings, lists) | Where each value starts in the data buffer | `[0, 1, 3, 3, 6]`, five 4-byte integers |
| Data | The values back to back | `xyyzzz`, 6 bytes |

Because the layout is fixed, a producer and a consumer that both speak Arrow can hand over pointers instead of serializing.
That is how pandas 3's `str` columns (pyarrow-backed), Polars and DuckDB exchange data cheaply: `pl.from_arrow`, `pl.from_pandas`, `df.to_arrow()`, DuckDB's `.arrow()`, `.pl()` and `.df()`.
Conversions to NumPy-backed pandas columns may still copy (for example strings to `object`, or nullable data to `float64` with `NaN`).

Arrow is the in-memory format; **Parquet** is the on-disk columnar format, with compression, encodings and per-row-group statistics.
Feather (Arrow IPC) is Arrow written to disk almost as is, for fast local caching.
File formats from the reader's side are covered in [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md).

### Polars: expressions and the lazy engine

Polars code is built from **expressions**, descriptions of a column computation that the engine can optimize and run in parallel:

```python
import polars as pl

result = (
    pl.scan_parquet("orders/*.parquet")  # lazy: nothing is read yet
    .filter(pl.col("status") == "paid")
    .join(users.lazy(), on="user_id", how="left", validate="m:1")
    .group_by("country")
    .agg(
        pl.col("amount").sum().alias("revenue"),
        pl.len().alias("n_orders"),
        pl.col("user_id").n_unique().alias("n_users"),
    )
    .sort("country")
    .collect()  # optimize the whole plan, then run it
)
```

| pandas habit | Polars equivalent |
| :--- | :--- |
| `df["c"] = df["a"] * df["b"]` | `df.with_columns((pl.col("a") * pl.col("b")).alias("c"))` |
| `df[df["a"] > 0]` | `df.filter(pl.col("a") > 0)` |
| `df.groupby("g").agg(...)` | `df.group_by("g").agg(...)` |
| `df.groupby("g")["x"].transform("mean")` | `pl.col("x").mean().over("g")` |
| Row index, `loc`, `iloc` | No index: rows are identified by columns |
| `apply(lambda ...)` | `map_elements` exists but defeats the engine; express it with expressions |

**Eager** mode (`pl.DataFrame`) runs each method immediately, like pandas.
**Lazy** mode (`pl.LazyFrame`, from `.lazy()` or `pl.scan_*`) records a query plan and optimizes it before running:

- **Predicate pushdown**: filters move as early as possible, ideally into the file scan.
- **Projection pushdown**: only columns used anywhere in the query are read.
- **Common-subexpression elimination**, join reordering and **streaming** execution for data larger than memory.

`lf.explain()` prints the optimized plan; read it to confirm that the filter reached the scan (`SELECTION`) and that unused columns were pruned (`PROJECT 2/3 COLUMNS`).

### DuckDB: SQL on anything local

DuckDB runs inside the Python process and stores nothing unless you ask it to:

```python
import duckdb

con = duckdb.connect()  # in-memory database
con.register("orders", orders_pandas_df)  # or let DuckDB find a local variable by name
paid = con.sql("""
    SELECT u.country, SUM(o.amount) AS revenue, COUNT(DISTINCT o.user_id) AS n_users
    FROM orders o LEFT JOIN read_parquet('users/*.parquet') u USING (user_id)
    WHERE o.status = 'paid'
    GROUP BY ALL
""")
paid.df()  # pandas;  paid.pl() for Polars, paid.arrow() for Arrow
```

- It scans pandas and Polars frames and Arrow tables in place, and Parquet, CSV and JSON files (local or remote) with `read_parquet`, `read_csv` and globs.
- It pushes filters and projections into Parquet scans and uses row-group statistics to skip data.
- It spills to disk when a join or aggregation exceeds memory.
- Its SQL dialect adds conveniences such as `GROUP BY ALL`, `SELECT * EXCLUDE (...)` and `QUALIFY` for filtering on window functions.

> [!warning] DuckDB 2 relation API
> In DuckDB 2, a relation keeps no result between calls, so `fetchone()` was removed from relations; use `.fetchall()`, `.df()`, `.pl()` or `.arrow()`, or execute on a connection cursor.
> Older tutorials that call `duckdb.sql(...).fetchone()` fail with an `AttributeError`.

The SQL itself (window functions, CTEs, query plans) is The-Data-Engineer's territory; the data-scientist bridge is [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md).

### Parquet row groups and data skipping

A Parquet file is split into **row groups** (typically tens of thousands to a million rows each), and each column chunk in a row group stores statistics such as min, max and null count.
A query with `WHERE k = 3` can skip any row group whose `[min, max]` range for `k` excludes 3 without reading it.
Skipping works only when the data is **clustered** on the filter column: sort or partition by the columns you filter on most (date is the usual choice), or every row group's range will include every value.

```mermaid
flowchart LR
    Q["SELECT SUM(v) WHERE k = 3"] --> P[Planner reads footer:<br/>row-group statistics]
    P --> R0["RG 0: k in [0, 0] skip"]
    P --> R3["RG 3: k in [3, 3] read column v and k"]
    P --> R9["RG 9: k in [9, 9] skip"]
    R3 --> A[Aggregate]
```

### Choosing an engine

| Situation | Good default | Why |
| :--- | :--- | :--- |
| Small data, heavy use of the ecosystem (statsmodels, seaborn, scikit-learn examples) | pandas | Everything accepts it; speed rarely matters below a few million rows |
| DataFrame-style pipeline that is slow in pandas | Polars (lazy) | Same mental model, multithreaded, optimized plans, no index pitfalls |
| Logic is naturally SQL, or data lives in Parquet or CSV files | DuckDB | SQL over files and frames, out-of-core joins, nothing to deploy |
| Data larger than memory on one machine | Polars streaming or DuckDB | Both process in batches and spill |
| Data larger than one machine | Spark or a warehouse | See [Scaling Beyond Memory](09-Scaling-Beyond-Memory-Dask-and-PySpark.md) |

They compose: query files with DuckDB, transform with Polars, hand a small result to pandas for plotting or a statsmodels fit, all through Arrow.
scikit-learn accepts Polars frames as input and, with `set_output(transform="polars")`, returns them.

## Worked examples

All numbers below are computed in [code/polars_duckdb_and_arrow.py](code/polars_duckdb_and_arrow.py).

### Example 1: the Arrow layout of a string column

`pa.array(["x", "yy", None, "zzz"])` has one null, a 1-byte validity bitmap, offsets `[0, 1, 3, 3, 6]` (20 bytes as five `int32` values; the null occupies zero data bytes) and a 6-byte data buffer containing `xyyzzz`.
The same values pass between pandas, pyarrow and Polars with the null preserved.

### Example 2: one task, four engines

Two million orders (85 percent paid) and 50,000 users in 5 countries.
The task: keep paid orders, join each to the user's country, and report revenue, order count and distinct users per country.

- pandas (filter, merge with `validate="many_to_one"`, named aggregation), Polars eager, Polars lazy and DuckDB SQL all return the same 5 rows; 1,700,342 orders are paid.
- In runs on an idle multi-core laptop, Polars lazy and DuckDB finished faster than pandas, often several times faster.
  On a loaded or emulated machine the order can flip, so the example prints the wall-clock times for your machine instead of asserting them.
- Polars lazy usually beats Polars eager on the same expression because the optimizer reorders work and avoids materializing the filtered intermediate.

Do not take anyone's benchmark, including this one, as a verdict for your workload: string-heavy data, many small groups, window functions and memory limits all change the ranking.

### Example 3: the lazy plan and Parquet skipping

A 100,000-row Parquet file sorted by `k` (values 0 to 9) with columns `k`, `v` and `unused` is written in 10 row groups of 10,000 rows; row group 3 has statistics `min = 3`, `max = 3`.

- `pl.scan_parquet(path).filter(pl.col("k") == 3).select(pl.col("v").sum())` produces a plan with `SELECTION: col("k") == 3` inside the Parquet scan and `PROJECT 2/3 COLUMNS`: the `unused` column is never read.
- DuckDB's `EXPLAIN` shows the filter pushed into `READ_PARQUET`.
- pyarrow's statistics-based pruning keeps exactly 1 of the 10 row groups.
- Polars and DuckDB return the same sum as filtering in memory.

### Example 4: DuckDB joins a pandas frame to a Polars frame

A pandas frame `pdf` and a Polars frame `plf` are registered on one DuckDB connection and joined in SQL; the result comes back as pandas (`.df()`) or Polars (`.pl()`) with sums `[40, 40]`.

## Pitfalls

- **Benchmarking on toy data.**
  Below about a million rows the differences are milliseconds; measure on realistic sizes and shapes before switching engines.
- **Collecting too early.**
  Calling `.collect()` (or converting to pandas) after every step throws away the lazy optimizer; build the whole query, then collect once.
- **`map_elements` and Python UDFs.**
  A Python function per row runs at Python speed in any engine and blocks parallelism; express logic with expressions or SQL.
- **Expecting a pandas index.**
  Polars has none; `over()` replaces `transform`, and alignment-by-label does not happen, which removes a class of bugs but changes idioms.
- **Unclustered Parquet.**
  Row-group statistics cannot skip anything if every row group spans every value; sort or partition by the common filter column.
- **Silent conversions at boundaries.**
  Moving nullable integers or strings into NumPy-backed pandas can copy and change dtypes; check dtypes after `.to_pandas()` or `.df()`.
- **Mixing engines without a reason.**
  Each boundary is a place for dtype drift; keep one engine per pipeline stage and convert deliberately.
- **Outdated API examples.**
  Polars and DuckDB both had major releases with breaking changes; check the version you run against the docs.

## Flashcards

#flashcards/ds/py

What is Apache Arrow?
?
A language-independent columnar in-memory format: typed contiguous buffers per column plus a validity bitmap (and offsets for variable-length types), enabling zero-copy sharing between libraries.

Which three buffers represent an Arrow string column?
?
A validity bitmap, an offsets buffer marking where each string starts, and one contiguous data buffer of UTF-8 bytes.

What is the difference between Arrow and Parquet?
?
Arrow is the in-memory layout for computation; Parquet is a compressed on-disk columnar file format with row groups and statistics.

What do predicate pushdown and projection pushdown mean?
?
Predicate pushdown applies filters as early as possible, ideally inside the file scan; projection pushdown reads only the columns the query uses.

What is the difference between Polars eager and lazy mode?
?
Eager runs each operation immediately; lazy records a plan, optimizes it (pushdowns, reordering, streaming) and runs it on `collect()`.

What is DuckDB, architecturally?
?
An in-process analytical SQL database: it runs inside Python with no server, uses columnar vectorized execution, and queries DataFrames and files directly.

How do Parquet row-group statistics speed up a filtered query?
?
Each row group stores min and max per column; groups whose range cannot satisfy the filter are skipped without reading.

Why must data be clustered on a column for row-group skipping to work?
?
If values are scattered, every row group's min-max range covers the filter value and nothing can be skipped.

What replaces pandas `groupby().transform("mean")` in Polars?
?
A window expression: `pl.col("x").mean().over("g")`.

When is pandas still the right choice?
?
For small to medium data when the surrounding ecosystem (statistics, plotting, examples) expects pandas and speed is not the bottleneck.

## Connections

- Before this: [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) and [NumPy Arrays](02-NumPy-Arrays-Broadcasting-and-Vectorization.md).
- Next: [Scaling Beyond Memory: Dask and PySpark](09-Scaling-Beyond-Memory-Dask-and-PySpark.md) for multi-machine data.
- Related: [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md) for Parquet versus CSV, [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md) for DuckDB as a SQL workbench, and [Joins and Merges](06-pandas-Joins-Merges-and-Concatenation.md) for join semantics that carry over unchanged.
- In The-Distinguished-Engineer: [Apache Spark](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/Apache-Spark.md) for the distributed version of the same ideas (Catalyst optimizer, columnar Tungsten execution), and [feature stores and real-time data serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) where Arrow and Parquet appear in production.
- File formats, lakehouses and query engines at warehouse scale: [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: no archive lab uses Polars or DuckDB yet; rerun the [pandas SQL notebook](../90-Archive/03-Python/Pandas/21_sql) queries with DuckDB as an exercise.

## Further reading

- [Apache Arrow columnar format specification](https://arrow.apache.org/docs/format/Columnar.html).
- [Polars user guide](https://docs.pola.rs/user-guide/), especially [the lazy API](https://docs.pola.rs/user-guide/lazy/) and [coming from pandas](https://docs.pola.rs/user-guide/migration/pandas/).
- [DuckDB Python client](https://duckdb.org/docs/stable/clients/python/overview), [SQL on pandas](https://duckdb.org/docs/stable/guides/python/sql_on_pandas) and [reading Parquet](https://duckdb.org/docs/stable/data/parquet/overview).
- [Apache Parquet documentation](https://parquet.apache.org/docs/): file layout, row groups and statistics.
- Raasveldt and Muehleisen, "DuckDB: an Embeddable Analytical Database", SIGMOD 2019 (demo paper).
- Abadi, Madden and Hachem, "Column-Stores vs. Row-Stores: How Different Are They Really?", SIGMOD 2008.
- Boncz, Zukowski and Nes, "MonetDB/X100: Hyper-Pipelining Query Execution", CIDR 2005: the origin of vectorized execution.
