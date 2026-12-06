---
type: concept
level: advanced
track: [analyst, ml]
status: solid
prereqs: [pandas-performance-and-memory, polars-duckdb-and-arrow]
est_hours: 4
sources: [Dean and Ghemawat - MapReduce - simplified data processing on large clusters - OSDI 2004, Zaharia et al - Resilient distributed datasets - NSDI 2012, Damji Wenig Das and Lee - Learning Spark 2nd ed 2020, Rocklin - Dask - parallel computation with blocked algorithms and task scheduling - SciPy 2015, https://docs.dask.org/en/stable/dataframe.html, https://spark.apache.org/docs/latest/sql-performance-tuning.html]
---

# Scaling Beyond Memory: Dask and PySpark

Sooner or later a dataset does not fit in a laptop's memory, or a job takes hours on one core.
Before reaching for a cluster, exhaust the single-machine options; when you do need a cluster, the costs that matter are partitions, shuffles, skew and Python UDFs, and they show up in the same way in Dask and Spark.

## TL;DR

- Climb the ladder in order: read less (columns, filters, dtypes), stream in chunks, use a single-node columnar engine (Polars, DuckDB), and only then distribute.
- Dask DataFrame is a collection of pandas DataFrames (partitions) plus a lazy task graph; PySpark DataFrames are lazy logical plans that Spark's Catalyst optimizer compiles to stages on a cluster.
- Both are **lazy**: nothing runs until an action (`.compute()` in Dask, `.collect()`, `.count()` or a write in Spark).
- The expensive operation is the **shuffle** (moving rows between machines by key, for groupby and join); a map-side combine (partial aggregation) cut shuffled rows 125-fold in the example.
- **Skew** (one hot key) makes one task do most of the work: 30 percent of rows on one key made the busiest of 16 reducers 5.5 times the mean; salting brought it to about 1.
- **Python UDFs** cost a Python call (and in Spark, serialization) per row; a native expression was more than 3 times faster than a Python UDF even inside DuckDB, and the gap is usually far larger.

## Learning objectives

- Decide whether a job needs distribution, and apply single-machine out-of-core strategies first.
- Explain the Dask DataFrame and PySpark DataFrame execution models: partitions, laziness, task graphs and stages.
- Identify the operations that trigger shuffles and reduce their cost with combiners, broadcast joins and partitioning.
- Diagnose and fix key skew with salting or adaptive execution.
- Choose between Python UDFs, vectorized (pandas or Arrow) UDFs and native expressions.
- Translate a pandas analysis to Dask, PySpark or pandas API on Spark.

## Core concepts

### The scaling ladder

```mermaid
flowchart TD
    A[Job too slow or out of memory] --> B{Reading columns or rows<br/>it does not use?}
    B -- yes --> B1[usecols, Parquet, filters at read,<br/>compact dtypes]
    B -- no --> C{Aggregation decomposable<br/>and data streamable?}
    C -- yes --> C1[Chunked pandas,<br/>or Polars streaming]
    C -- no --> D{Fits on one machine's disk,<br/>needs joins or sorts?}
    D -- yes --> D1[DuckDB or Polars lazy:<br/>out-of-core, multithreaded]
    D -- no --> E{Data in a cluster or lake<br/>already, or terabytes?}
    E -- yes --> E1[Spark, or a warehouse SQL engine]
    E -- "no, Python-native stack" --> E2[Dask]
```

A modern laptop with 32 GB of RAM, a fast SSD and DuckDB or Polars handles hundreds of millions of rows of columnar data.
A cluster adds network transfer, serialization, scheduling and failure handling; it pays off when the data or compute truly exceeds one machine, or when the data already lives in a distributed store next to the cluster.
Single-machine techniques are in [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) and [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md).

### Out-of-core on one machine

**Out-of-core** means processing data in pieces so that peak memory depends on the piece size, not the dataset size.
It works directly for **decomposable** aggregates: a sum over the whole is the sum of chunk sums, and a mean is total sum over total count.
Medians, exact distinct counts and sorts are not decomposable; they need an engine that spills to disk (DuckDB, Polars streaming, Spark) or an approximate sketch (t-digest for quantiles, HyperLogLog for distinct counts).

**Partitioning on disk** gives the next big win: a Hive-style layout (`events/month=3/part-0.parquet`) lets every engine skip whole directories when the query filters on the partition column.
Partition on the columns you filter on most (usually a date), with partitions large enough (hundreds of MB) that per-file overhead does not dominate.

### Dask DataFrame

A Dask DataFrame is many pandas DataFrames, each a **partition** holding a contiguous block of rows, plus a **task graph** describing how to compute results from them.
The API mirrors pandas; operations build the graph, and `.compute()` runs it with a scheduler (threads, processes or a distributed cluster).

```python
import dask.dataframe as dd                      # not installed here: illustrative snippet

orders = dd.read_parquet("s3://bucket/orders/", columns=["user_id", "amount", "status"])
paid = orders[orders["status"] == "paid"]
by_user = paid.groupby("user_id")["amount"].sum()   # still lazy: a task graph
top = by_user.nlargest(10).compute()                 # runs the graph, returns pandas
paid = paid.persist()                                # keep in cluster memory for reuse
orders.npartitions, orders.map_partitions(len).compute()
```

- Row-wise operations and reductions are cheap: each partition is processed independently, then partial results are combined (a tree reduction).
- `set_index`, `sort_values`, joins on non-index columns and groupby with many output groups **shuffle**: rows move between partitions.
- `map_partitions(f)` applies any pandas function to each partition, the escape hatch for anything the API lacks.
- Since 2024, Dask DataFrame is built on dask-expr, a query optimizer that pushes projections and filters into reads, similar to Polars lazy.
- Dask also offers arrays (blocked NumPy) and delayed functions for custom parallel workflows.

### PySpark DataFrame

Spark runs on a cluster: a **driver** process holds the plan, and **executors** on worker machines run **tasks**, one per partition.
DataFrame operations are **transformations** that build a logical plan; **actions** (`collect`, `count`, `show`, `write`) trigger execution.
The Catalyst optimizer rewrites the plan (predicate and projection pushdown, join reordering, constant folding), and the plan is cut into **stages** at shuffle boundaries.

```python
from pyspark.sql import SparkSession, functions as F   # not installed here: illustrative snippet

spark = SparkSession.builder.appName("orders").getOrCreate()
orders = spark.read.parquet("s3://bucket/orders/")
users = spark.read.parquet("s3://bucket/users/")

result = (
    orders.filter(F.col("status") == "paid")
    .join(F.broadcast(users), "user_id", "left")       # small table copied to every executor
    .groupBy("country")
    .agg(F.sum("amount").alias("revenue"), F.countDistinct("user_id").alias("n_users"))
)
result.explain()                 # physical plan: look for Exchange (shuffle) and BroadcastHashJoin
pdf = result.toPandas()          # action: runs the job, returns a small pandas frame to the driver
```

| pandas habit | PySpark | Why it differs |
| :--- | :--- | :--- |
| `df[mask]` | `df.filter(cond)` | Lazy; pushed into the scan when possible |
| `df.assign(c=...)` | `df.withColumn("c", expr)` | Immutable DataFrames, new plan each time |
| `df.groupby(k).agg(...)` | `df.groupBy(k).agg(...)` | Partial aggregation, shuffle, final aggregation |
| `df.merge(other, on=k)` | `df.join(other, k, how)` | Shuffle join, or broadcast join for a small side |
| `df.head()` | `df.limit(5).toPandas()` or `df.show()` | `collect()` on big data brings everything to the driver |
| `len(df)` | `df.count()` | An action: runs a full job |
| index, `loc` | none | No row order or index unless you sort explicitly |

**pandas API on Spark** (`import pyspark.pandas as ps`) exposes a pandas-like API backed by Spark; it eases migration, but index semantics and row order cost extra shuffles, so it is not a drop-in speedup.

The Spark internals (RDD lineage, the DAG scheduler, Tungsten, shuffle service, executor memory) are covered in [TDE: Apache Spark](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/Apache-Spark.md); this note covers what a data scientist controls from PySpark.

### Shuffles and the map-side combine

A groupby or join on a key must bring all rows with the same key to the same task.
Each map task partitions its rows by `hash(key) mod R` and sends each part over the network to the corresponding reducer: the **shuffle**.
It is the dominant cost of most distributed jobs: disk writes, network transfer, serialization and a synchronization barrier between stages.

For decomposable aggregates, each map task first aggregates locally (a **combiner**, the idea from MapReduce), so it sends at most one partial result per key instead of every row.
With $n$ rows, $P$ input partitions and $K$ distinct keys, rows shuffled drop from $n$ to at most $P \cdot K$.
Spark and Dask do this automatically for built-in aggregations; it is lost when you `groupBy().applyInPandas(...)` or collect lists per key.

**Broadcast joins** avoid shuffling the large side altogether: the small table is copied to every executor and joined locally.
Spark broadcasts automatically below `spark.sql.autoBroadcastJoinThreshold` (10 MB by default) and accepts an explicit `F.broadcast(df)` hint.

### Partitions and skew

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| Thousands of tiny tasks, scheduler overhead dominates | Too many small partitions or files | `coalesce`, larger files, fewer shuffle partitions |
| Few huge tasks, executors run out of memory | Too few partitions | `repartition(n)`, more shuffle partitions |
| One task runs far longer than the rest | Key skew | Salting, adaptive skew-join handling, isolate the hot key |
| Job slow despite small output | Many shuffles, or Python UDFs | Read `explain()`, remove shuffles, replace UDFs |

A useful default is partitions of 100 to 200 MB and at least 2 to 3 tasks per executor core.
Spark's **adaptive query execution** (on by default since Spark 3.2) coalesces small shuffle partitions and splits skewed join partitions at runtime.

**Salting** fixes skew by appending a random suffix to the hot key, $(k, s)$ with $s \in \{0, \dots, S-1\}$, so its rows spread over up to $S$ tasks; a second, small aggregation combines the $S$ partial results.
For joins, the other side's rows for the hot key are replicated $S$ times, once per salt.

### The cost of Python UDFs

A Python user-defined function runs once per row in a Python interpreter.
In Spark the data also crosses from the JVM to a Python worker and back, serialized row by row.
Options from fastest to slowest:

1. **Native expressions** (`F.when`, `F.regexp_extract`, SQL `CASE`): run inside the engine's compiled code and are visible to the optimizer.
2. **Vectorized UDFs** (`@pandas_udf` in Spark, `mapInArrow`, Dask `map_partitions`): transfer batches through Arrow and run vectorized pandas or NumPy code per batch.
3. **Row UDFs** (`@udf`): one Python call per row; opaque to the optimizer.

```python
from pyspark.sql.functions import pandas_udf, udf     # not installed here: illustrative snippet

@udf("double")
def discount_row(x):                 # one Python call per row
    return x * 0.9 if x > 50 else x

@pandas_udf("double")
def discount_vec(x: pd.Series) -> pd.Series:   # one call per Arrow batch
    return x.where(x <= 50, x * 0.9)

native = F.when(F.col("x") > 50, F.col("x") * 0.9).otherwise(F.col("x"))   # best
```

## Worked examples

All numbers below are computed in [code/scaling_beyond_memory_dask_and_pyspark.py](code/scaling_beyond_memory_dask_and_pyspark.py).
Dask and PySpark are not installed in this vault's environment, so the examples simulate their mechanics with pandas, pyarrow and DuckDB.

### Example 1: chunked aggregation bounds peak memory

A 400,000-row numeric CSV, summed by store.
Reading it whole peaks at about 21 MB of traced allocations (the example asserts 20 to 23 MB); reading it in 20,000-row chunks and combining per-chunk sums peaks below 2 MB, and the totals are identical.
Peak memory now scales with the chunk size, not the file size.

### Example 2: partition pruning

120,000 events written as a Hive-partitioned Parquet dataset by `month` produce 12 partition files.
Filtering on `month == 3` opens 1 of the 12 files, and DuckDB's `read_parquet(..., hive_partitioning = true)` returns the same March total as filtering in memory.

### Example 3: how much a combiner saves

A groupby-sum of 1,000,000 rows with 1,000 distinct keys read in 8 partitions:

- Without a combiner, all 1,000,000 rows are shuffled.
- With per-partition partial sums, at most $8 \times 1{,}000 = 8{,}000$ partial rows are shuffled, 125 times fewer, and the final sums are identical.

### Example 4: skew and salting

1,000,000 rows where one key holds 30 percent of them, hashed to 16 reducers.
The hot key's reducer receives $0.30 + 0.70/16 = 0.34375$ of all rows against a mean of $1/16$, so the busiest reducer does 5.5 times the average work, and the job waits for it.
Salting the hot key over 16 values spreads it evenly, and the busiest reducer drops to about 1.0 times the mean.

### Example 5: what a Python UDF costs

A discount rule over 1,000,000 rows in DuckDB, three ways: a native `CASE WHEN`, a Python scalar UDF registered with `create_function`, and an Arrow-batch UDF.
All three sums agree.
The native expression is more than 3 times faster than the Python UDF (the example asserts 3x; it is typically tens of times).
In DuckDB, whose execution vectors are small (2,048 rows), the Arrow UDF was not consistently faster than the scalar one; in Spark, where a row UDF also pays per-row serialization between the JVM and Python, a `pandas_udf` usually helps a lot.
The robust lesson is the first one: express logic natively whenever the engine can.

## Pitfalls

- **Distributing too early.**
  A cluster job that DuckDB could run in a minute on a laptop costs more and fails in more ways; measure single-node first.
- **`collect()` or `toPandas()` on big data.**
  It pulls everything to the driver and crashes it; aggregate or `limit` first.
- **Forgetting laziness.**
  An expensive plan reused twice is computed twice; `persist()` / `cache()` intermediate results you reuse, and unpersist when done.
- **Unnecessary shuffles.**
  Every `groupBy`, distinct, non-broadcast join, `repartition` and sort shuffles; read `explain()` and look for `Exchange`.
- **Ignoring skew.**
  One straggling task means one hot key or partition; check task-time distribution in the Spark UI or Dask dashboard, then salt or isolate it.
- **Python UDFs for things the engine can do.**
  Use native functions; if you must write Python, use vectorized UDFs.
- **Many small files.**
  Thousands of tiny Parquet files make planning and scheduling dominate; compact them.
- **Assuming pandas semantics.**
  Spark has no row order or index; results come back in arbitrary order unless you sort, and pandas API on Spark pays extra to emulate the index.

## Flashcards

#flashcards/ds/py

What should you try before distributing a pandas job?
?
Read less (columns, filters, dtypes, Parquet), stream decomposable aggregates in chunks, then use a single-node out-of-core engine such as DuckDB or Polars.

What is a Dask DataFrame?
?
A collection of pandas DataFrames (partitions) plus a lazy task graph; `.compute()` executes the graph with a scheduler.

What is the difference between a transformation and an action in Spark?
?
Transformations (`filter`, `withColumn`, `groupBy`, `join`) build a lazy plan; actions (`count`, `collect`, `show`, `write`) execute it.

What is a shuffle and why is it expensive?
?
Redistributing rows across machines by key for groupby or join: it costs disk writes, network transfer, serialization and a stage barrier.

How does a map-side combiner reduce shuffle volume?
?
Each partition aggregates locally first and sends at most one partial result per key, so shuffled rows fall from $n$ to at most partitions times keys.

What is a broadcast join?
?
Copying a small table to every executor so the large table can be joined locally without shuffling it.

What is key skew and how does salting fix it?
?
One key holds a large share of rows, so one task does most of the work.
Salting appends a random suffix to the hot key to spread it over many tasks, then combines the partial results.

Rank native expressions, vectorized UDFs and row UDFs by speed in Spark.
?
Native expressions are fastest (compiled and optimizable), vectorized pandas or Arrow UDFs next (batch transfer), row UDFs slowest (one Python call and serialization per row).

Why is `toPandas()` on a large Spark DataFrame dangerous?
?
It collects every row to the driver's memory, which can exceed it and crash the job.

What does adaptive query execution do in Spark?
?
Re-optimizes at runtime using actual shuffle statistics: coalescing small partitions, switching join strategies and splitting skewed partitions.

## Connections

- Before this: [pandas Performance and Memory](07-pandas-Performance-and-Memory.md) and [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md).
- Next: [Writing Efficient and Testable Data Code](10-Writing-Efficient-and-Testable-Data-Code.md), and the production side in [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md).
- In The-Distinguished-Engineer: [Apache Spark architecture](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/Apache-Spark.md) for the engine internals, [Hadoop and HDFS](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/Hadoop-and-HDFS.md) for the storage lineage, and [distributed training on Cloud AI infrastructure](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/README.md) for scaling model training rather than data processing.
- Pipelines, orchestration, lakehouse table formats and warehouse engines: [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).
- Labs: [Spark and HDFS notebooks](../90-Archive/17-Big-Data-and-Cloud/Spark), [MapReduce in Python](../90-Archive/17-Big-Data-and-Cloud/MapReduce) (with a tested log parser), and [Parallel Programming in R](../90-Archive/03-R/Parallel-Programming-in-R).

## Further reading

- Damji, Wenig, Das and Lee, *Learning Spark* (2nd ed., 2020): the DataFrame API, Catalyst, partitions and tuning from a user's point of view.
- [Spark SQL performance tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html), including adaptive query execution and broadcast thresholds; [PySpark user guide](https://spark.apache.org/docs/latest/api/python/user_guide/index.html), [Arrow and pandas UDFs](https://spark.apache.org/docs/latest/api/python/tutorial/sql/arrow_pandas.html) and [pandas API on Spark](https://spark.apache.org/docs/latest/api/python/tutorial/pandas_on_spark/index.html).
- [Dask DataFrame documentation](https://docs.dask.org/en/stable/dataframe.html) and [best practices](https://docs.dask.org/en/stable/dataframe-best-practices.html).
- Dean and Ghemawat, "MapReduce: Simplified Data Processing on Large Clusters", OSDI 2004: map, shuffle, reduce and the combiner.
- Zaharia et al., "Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing", NSDI 2012: the foundation of Spark.
- Rocklin, "Dask: Parallel Computation with Blocked Algorithms and Task Scheduling", SciPy 2015.
- [DuckDB Python function API](https://duckdb.org/docs/stable/clients/python/function) used for the UDF comparison.
