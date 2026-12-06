---
type: moc
status: solid
sources: []
---

# Python Data Stack

This section teaches the tools every later section is written in: isolated environments and notebooks, NumPy arrays, pandas (in its pandas 3 form, with copy-on-write and the Arrow-backed string dtype), the columnar engines Polars and DuckDB, distributed DataFrames, and the habits that keep data code fast and correct.
It does not teach Python the language; that lives in The-Distinguished-Engineer.
Fluency here is what turns an analysis idea into a correct number in minutes instead of hours, and most silent data bugs (misaligned indexes, exploding joins, leaking lag features) are stack bugs, not statistics bugs.

## How to study this section

Read notes 01 to 06 in order on a first pass; they are the daily toolkit for every track.
Read 07 and 10 next, because every later code example assumes vectorized, tested code.
Skim 08 on a first pass and return to it when pandas becomes the bottleneck.
Skip 09 until you meet data that does not fit on one machine, unless you are on the ML or data-platform-heavy track.
Each note has a runnable example in `code/`; run it, change the inputs, and predict the output before you look.

```mermaid
flowchart LR
    N01[01 Environments<br/>and notebooks] --> N02[02 NumPy]
    N02 --> N03[03 pandas data model]
    N03 --> N04[04 GroupBy and windows]
    N03 --> N06[06 Joins and merges]
    N04 --> N05[05 Reshaping and tidy data]
    N03 --> N07[07 Performance and memory]
    N04 --> N07
    N07 --> N08[08 Polars, DuckDB, Arrow]
    N08 --> N09[09 Dask and PySpark]
    N01 --> N10[10 Efficient and testable code]
    N07 --> N10
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Environments, Notebooks and Tooling](01-Environments-Notebooks-and-Tooling.md) | concept | foundation | solid | 2 |  |
| 02 | [NumPy Arrays, Broadcasting and Vectorization](02-NumPy-Arrays-Broadcasting-and-Vectorization.md) | concept | foundation | solid | 4 | [Environments, Notebooks and Tooling](01-Environments-Notebooks-and-Tooling.md) |
| 03 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md) | concept | foundation | solid | 4 | [NumPy Arrays, Broadcasting and Vectorization](02-NumPy-Arrays-Broadcasting-and-Vectorization.md) |
| 04 | [pandas GroupBy, Aggregation and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md) | concept | foundation | solid | 4 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md) |
| 05 | [pandas Reshaping: Pivot, Melt and Tidy Data](05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md) | concept | foundation | solid | 3 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md), [pandas GroupBy, Aggregation and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md) |
| 06 | [pandas Joins, Merges and Concatenation](06-pandas-Joins-Merges-and-Concatenation.md) | concept | foundation | solid | 3 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md) |
| 07 | [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) | concept | core | solid | 3 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md), [pandas GroupBy, Aggregation and Window Operations](04-pandas-GroupBy-Aggregation-and-Window-Operations.md) |
| 08 | [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md) | concept | core | solid | 4 | [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md), [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) |
| 09 | [Scaling Beyond Memory: Dask and PySpark](09-Scaling-Beyond-Memory-Dask-and-PySpark.md) | concept | advanced | solid | 4 | [pandas Performance and Memory](07-pandas-Performance-and-Memory.md), [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md) |
| 10 | [Writing Efficient and Testable Data Code](10-Writing-Efficient-and-Testable-Data-Code.md) | concept | core | solid | 4 | [Environments, Notebooks and Tooling](01-Environments-Notebooks-and-Tooling.md), [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) |

10 notes, about 35 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [TDE Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md): the Python language, idioms and internals this section assumes.
- [QP Numerical Python, NumPy and Numba](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/11-Numerical-Python-NumPy-and-Numba.md): strides, floating-point error, stable summation, integer overflow and compiled loops with Numba.
- [QP Testing Trading and Numerical Code](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/14-Testing-Trading-and-Numerical-Code.md): float tolerances, property and metamorphic tests, golden files and replay regression.
- [TDE Dependency resolution, pip, uv and lockfiles](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Dependency-Resolution-pip-uv-and-PEP-751-Lockfiles.md): how environments are resolved and locked.
- [TDE Conda and Pixi](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Conda-and-Pixi-for-Polyglot-Environments.md): conda environments with non-Python binaries.
- [TDE pdb and debugpy](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-pdb-debugpy-and-Remote-Attach.md): the debugger behind `%debug` and VS Code.
- [TDE cProfile and sampling profilers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-cProfile-Tachyon-and-Sampling-Profilers.md), [Memray and line_profiler](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Memory-Profiling-Memray-and-Line-Profiler.md) and [benchmarking NumPy and pandas](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Benchmarking-pyperf-asv-and-NumPy-Pandas-Profiling.md): how the profilers work and how to benchmark honestly.
- [TDE Hypothesis and type checkers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-Hypothesis-and-Type-Checkers-as-Bug-Prevention.md): property-based testing and static typing in depth.
- [TDE Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md): testing and CI as general software practice.
- [TDE Apache Spark](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/Apache-Spark.md): Spark's driver, executors, Catalyst, Tungsten and shuffle internals.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer): SQL, file formats, pipelines, warehouses and lakehouses.

## Labs

- [Python Data Science Handbook NumPy notebooks](../90-Archive/03-Python/Numpy): dtypes, ufuncs, aggregates, broadcasting, masks, fancy indexing, sorting.
- [pandas notebooks](../90-Archive/03-Python/Pandas): the Handbook's pandas chapters plus short topic notebooks on group-by, concat, merge, pivot, melt, stack, crosstab, time series and SQL.
- [Data Manipulation with pandas](../90-Archive/03-Python/Data-Manipulation-with-pandas): slicing, indexing, transforming, aggregating and plotting DataFrames.
- [Joining Data with pandas](../90-Archive/03-Python/Joining-Data-with-pandas) and [Merging DataFrames with pandas](../90-Archive/03-Python/Merging-DataFrames-with-pandas): joins, concatenation and a Summer Olympics case study.
- [Analyzing Police Activity with pandas](../90-Archive/03-Python/Analyzing-Police-Activity-with-pandas): an end-to-end wrangling exercise on a real dataset.
- [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code) and [Writing Functions in Python](../90-Archive/03-Python/Writing-Functions-in-Python): timing, profiling, and function design.
- [Python Data Science Toolbox Part 1](../90-Archive/03-Python/Python-Data-Science-Toolbox-Part-1) and [Part 2](../90-Archive/03-Python/Python-Data-Science-Toolbox-Part-2): functions, iterators, comprehensions and generators for data work.
- [Introduction to Python](../90-Archive/03-Python/Introduction-to-Python), [Intermediate Python](../90-Archive/03-Python/Intermediate-Python) and [Python Intro scripts](../90-Archive/03-Python/Python-Intro): language refreshers for newcomers.
- [Shell and notebook commands](../90-Archive/03-Python/Commands): conda, notebook and Linux command notebooks.
- R counterparts: [Intermediate R](../90-Archive/03-R/Intermediate-R), [Importing Data in R](../90-Archive/03-R/Introduction-to-Importing-Data-in-R), [Writing Efficient R Code](../90-Archive/03-R/Writing-Efficient-R-Code) and [Parallel Programming in R](../90-Archive/03-R/Parallel-Programming-in-R).
