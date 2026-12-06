---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [pandas-groupby-aggregation-and-window-operations, pandas-joins-merges-and-concatenation]
est_hours: 3
sources: [Molinaro and de Graaf - SQL Cookbook 2nd ed, Winand - SQL Performance Explained, PEP 249 - Python Database API Specification v2.0, https://duckdb.org/docs/stable/clients/python/overview, https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html, https://docs.sqlalchemy.org/en/20/core/engines.html]
---

# SQL for Data Scientists

Most company data lives in a database or warehouse, and SQL is how you reach it.
This is a bridge note: it covers the Python side of SQL and the handful of analytical query patterns a data scientist writes every day, each with its pandas equivalent.
SQL in depth (joins, indexing, query plans, schema design) is owned by [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).

## TL;DR

- Python talks to databases through the DB-API (PEP 249): a connection, a cursor, `execute` with placeholders, and `fetch`; SQLAlchemy engines and `pd.read_sql` sit on top.
- Never build SQL with f-strings from user input: a crafted value returned all 5 rows of a table instead of 0; always pass parameters.
- Push computation to the database: aggregating there moved 5 rows instead of 1,000,000 (about 37 MB as a DataFrame).
- Window functions (`SUM() OVER`, `RANK`, `ROW_NUMBER`, `LAG`) map to pandas `groupby` plus `cumsum`, `rank` and `diff`; CTEs (`WITH`) are named intermediate steps.
- NULL is not a value: `NOT IN` against a list containing NULL returns no rows; use `NOT EXISTS`.
- DuckDB runs analytical SQL in-process over DataFrames, Parquet and CSV files, so you can use SQL without a server.

## Learning objectives

- Connect to a database from Python, run parameterized queries and load results into pandas.
- Decide what to compute in the database versus in pandas.
- Write window-function, CTE, top-N-per-group and cohort queries, and translate each to pandas.
- Avoid the NULL and type traps that make SQL and pandas disagree.
- Use DuckDB to query DataFrames and files with SQL.

## Core concepts

### The Python database stack

```mermaid
flowchart TD
    A["pandas: pd.read_sql(sql, con, params=...)"] --> B["SQLAlchemy engine<br/>(connection pool, dialects, URL)"]
    A --> C
    B --> C["DB-API 2.0 driver (PEP 249)<br/>sqlite3, psycopg, mysqlclient, snowflake-connector"]
    C --> D[(Database or warehouse)]
    E["DuckDB: duckdb.sql(...) in-process"] --> F[(DataFrames, Parquet, CSV, attached databases)]
```

The **DB-API** is the common driver interface: `connect()` returns a connection, `cursor.execute(sql, params)` runs a statement, and `fetchall()` returns tuples.
Drivers differ in placeholder style (`?` for sqlite3 and DuckDB, `%s` for psycopg, `:name` for named styles).

**SQLAlchemy** adds an engine built from a URL (`postgresql+psycopg://user@host/db`), a connection pool and dialect handling.
`pd.read_sql` accepts a SQLAlchemy engine or connection, or a raw `sqlite3` connection.

*Not executed: SQLAlchemy is not installed in this vault's environment.*

```python
import os
import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine(os.environ["WAREHOUSE_URL"])  # credentials from the environment
with engine.connect() as con:
    df = pd.read_sql(
        text("SELECT * FROM orders WHERE created_at >= :since"), con, params={"since": "2026-01-01"}
    )
```

### Parameterized queries

Building SQL by string formatting lets data become code.
With the input `nobody@example.com' OR '1'='1`, the query `WHERE email = '{input}'` becomes `WHERE email = 'nobody@example.com' OR '1'='1'`, which is true for every row.
A placeholder sends the value separately from the SQL text, so the database treats it as a literal string, never as syntax.

Parameters also let the database reuse query plans and handle quoting, dates and NULLs correctly.
Table and column names cannot be parameters; if they come from users, check them against an allow-list.

### Where to compute: push down, pull up

A query's cost to you is dominated by how many bytes cross the network into Python.
Filter, join and aggregate in the database whenever the result is much smaller than the inputs; pull rows into pandas when you need what SQL does poorly.

| Do it in SQL | Do it in pandas or Python |
| :--- | :--- |
| Filtering, joins across large tables | Complex reshaping, many-column pivots |
| Group-by aggregates, distinct counts | Statistical models, plots, ML |
| Window functions over large partitions | Iterative or row-dependent logic |
| Sampling (`TABLESAMPLE`) before pulling | Ad hoc exploration of an already-small result |

> [!tip] Intuition
> Ship the question to the data, not the data to the question.
> A warehouse scans billions of rows in parallel; your laptop downloads them one packet at a time.

### Analytical SQL patterns and their pandas twins

| Task | SQL | pandas |
| :--- | :--- | :--- |
| Group aggregate | `SELECT g, SUM(x) FROM t GROUP BY g` | `df.groupby("g")["x"].sum()` |
| Filter on an aggregate | `... GROUP BY g HAVING COUNT(*) > 10` | `df.groupby("g").filter(lambda d: len(d) > 10)` |
| Running total | `SUM(x) OVER (PARTITION BY g ORDER BY t)` | `df.sort_values("t").groupby("g")["x"].cumsum()` |
| Rank within group | `RANK() OVER (PARTITION BY g ORDER BY x DESC)` | `groupby("g")["x"].rank(method="min", ascending=False)` |
| Dense rank | `DENSE_RANK() OVER (...)` | `rank(method="dense", ...)` |
| Previous row | `LAG(x) OVER (PARTITION BY g ORDER BY t)` | `groupby("g")["x"].shift()` |
| Top N per group | `QUALIFY ROW_NUMBER() OVER (PARTITION BY g ORDER BY x DESC) <= 3` | `sort_values("x", ascending=False).groupby("g").head(3)` |
| Moving average | `AVG(x) OVER (... ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` | `groupby("g")["x"].rolling(7, min_periods=1).mean()` |
| Named steps | `WITH a AS (...), b AS (...) SELECT ...` | Intermediate variables or a `pipe` chain |
| Anti-join | `WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.k = a.k)` | `a[~a["k"].isin(b["k"])]` |

Window functions compute a value per row from a **window** of related rows without collapsing them, which is the difference from `GROUP BY`.
The `PARTITION BY` clause is the pandas `groupby` key; `ORDER BY` inside `OVER` sets the order within each partition, and by default the frame runs from the partition start to the current row (including ties), which is why `SUM() OVER (ORDER BY ...)` is a running total.
`QUALIFY` (DuckDB, Snowflake, BigQuery) filters on a window function; in Postgres wrap the query in a CTE and filter in the outer `WHERE`.

For many more patterns, see the [window functions note in The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) and [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md).

### Cohort queries

A cohort table answers "of users who started in month $c$, what fraction were active $k$ months later?".
The query has three steps, which CTEs make readable:

1. `firsts`: each user's first activity month (the cohort).
2. `activity`: distinct (user, months since cohort) pairs.
3. Count users per (cohort, month) and divide by the month-0 count.

The same shape covers retention, repeat purchase and payback curves; [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md) covers how to read them.

### NULL: three-valued logic

SQL comparisons with NULL yield UNKNOWN, and `WHERE` keeps only TRUE rows.

- `x = NULL` is never true; use `x IS NULL`.
- `x NOT IN (2, NULL)` means `x <> 2 AND x <> NULL`; the second term is UNKNOWN, so the whole predicate is never TRUE, and the query returns nothing.
- `COUNT(*)` counts rows; `COUNT(col)` counts non-NULL values; `AVG`, `SUM`, `MIN` and `MAX` skip NULLs (as pandas does with `skipna=True`).
- `NULL` keys never match in an inner join, whereas pandas `merge` does match NaN keys to each other: one more reason to check row counts after a join.

### Dialects differ

SQL is a family of dialects.
SQLite, Postgres and SQL Server truncate integer division (`7 / 2` is 3), while DuckDB, Snowflake and BigQuery return 3.5; date functions (`date_trunc`, `DATEADD`, `date_diff`), string concatenation and `QUALIFY` support all vary.
Test a query on the engine it will run on.

### DuckDB: SQL without a server

DuckDB is an in-process analytical (columnar, vectorized) database.
It can query a pandas or Polars DataFrame by its Python variable name, read Parquet, CSV and JSON files directly (`SELECT * FROM 'data/*.parquet'`), and return results as DataFrames with `.df()`.
It is ideal for exploring files larger than comfortable for pandas and for prototyping warehouse SQL locally; see [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md) for measured comparisons.

```python
import duckdb

top = duckdb.sql(
    "SELECT region, SUM(amount) AS rev FROM orders GROUP BY ALL ORDER BY rev DESC"
).df()
```

## Worked examples

All numbers below are computed in [code/sql_for_data_scientists.py](code/sql_for_data_scientists.py), using in-memory sqlite3 and DuckDB databases.

### Example 1: an injection in five rows

A `users` table holds 5 users.
Looking up the email `nobody@example.com' OR '1'='1` with an f-string query returns all 5 rows; the same lookup with a `?` placeholder returns 0, because no user has that literal email.
The f-string version is not only a security hole: any name containing an apostrophe (O'Brien) breaks it.

### Example 2: aggregate where the data lives

A 1,000,000-row `orders` table with 5 regions is summarized two ways:

- Pull every row into pandas, then `groupby`: 1,000,000 rows cross the boundary, about 37 MB as a DataFrame.
- `GROUP BY region` in the database: 5 rows cross.

The counts and revenue sums agree exactly.
Over a network to a warehouse, the first approach costs minutes and memory; the second costs a second.

### Example 3: window functions, side by side

Three reps' daily sales:

| rep | day | amount | running total | RANK | DENSE_RANK | ROW_NUMBER | change |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ann | Jan 1 | 100 | 100 | 1 | 1 | 1 | |
| ann | Jan 2 | 50 | 150 | 3 | 2 | 3 | -50 |
| ann | Jan 3 | 100 | 250 | 1 | 1 | 2 | 50 |
| bob | Jan 1 | 80 | 80 | 2 | 2 | 2 | |
| bob | Jan 2 | 120 | 200 | 1 | 1 | 1 | 40 |
| bob | Jan 3 | 80 | 280 | 2 | 2 | 3 | -40 |
| cy | Jan 1 | 60 | 60 | 1 | 1 | 1 | |

Ann's two 100s tie: `RANK` gives both 1 and skips to 3, `DENSE_RANK` gives the 50 a 2, and `ROW_NUMBER` breaks the tie by the secondary order key (day).
The pandas versions (`cumsum`, `rank(method="min")`, `rank(method="dense")`, `diff`) match every value, and both leave the first row of each rep empty for `LAG`.

### Example 4: cohort retention with CTEs

3,000 users sign up between January and March 2024, and each is active again roughly 30, 60 and 90 days later with probabilities 0.6, 0.45 and 0.34.
The DuckDB CTE query and a pandas `Period` computation produce the same table:

| Cohort | Users | Month 1 | Month 2 | Month 3 | Month 4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2024-01 | 1,031 | 0.558 | 0.458 | 0.361 | 0.016 |
| 2024-02 | 951 | 0.551 | 0.446 | 0.345 | 0.004 |
| 2024-03 | 1,018 | 0.571 | 0.467 | 0.316 | 0.011 |

The small month-4 column is an artifact of calendar months: a user who signs up on January 30 and returns 92 days later lands in May, four calendar months on.
Month-1 retention (0.558) sits below the 0.6 activity rate for the same reason: a 30-day return can land in the signup month itself (January 1 plus 30 days is January 31) or two calendar months on (January 31 plus 30 days is March 1).
Define cohort periods (calendar months versus 30-day windows since signup) explicitly, and say which you used.

### Example 5: NULL and dialect traps

`customers` holds ids 1 to 4; `churned` holds 2 and NULL.

- `WHERE id NOT IN (SELECT id FROM churned)` returns 0 rows.
- `WHERE NOT EXISTS (...)` returns the 3 expected rows (1, 3, 4).
- On `churned`, `COUNT(*)` is 2, `COUNT(id)` is 1, and `AVG(id)` is 2.0 because the NULL is skipped.
- `SELECT 7 / 2` returns 3 in SQLite and 3.5 in DuckDB; DuckDB's `7 // 2` is the integer-division 3.

## Pitfalls

- **Formatting user input into SQL.**
  Always use placeholders; allow-list identifiers that cannot be parameters.
- **`SELECT *` into pandas from a big table.**
  Filter, aggregate and select columns in SQL, or sample with `TABLESAMPLE` or `ORDER BY random() LIMIT n`.
- **`NOT IN` with a nullable subquery.**
  Use `NOT EXISTS` or add `WHERE id IS NOT NULL` to the subquery.
- **Fan-out joins.**
  Joining orders to a many-row table multiplies rows and inflates `SUM`s; aggregate before joining or check that row counts are unchanged, as with pandas `merge(validate=...)`.
- **Assuming ORDER BY persists.**
  Tables and subqueries have no order; only the outermost `ORDER BY` guarantees row order, and window functions need their own `ORDER BY`.
- **Ties in `ROW_NUMBER`.**
  Without a unique tie-breaker, top-N results can change between runs; add a deterministic secondary key.
- **Integer division and implicit casts.**
  Cast to a decimal or float before dividing in engines that truncate.
- **Time zones in timestamps.**
  Warehouses mix `TIMESTAMP` and `TIMESTAMPTZ`; convert to UTC explicitly before comparing (see [Dates, Times and Time Zones](07-Dates-Times-and-Time-Zones.md)).
- **Credentials in notebooks.**
  Read connection URLs from the environment or a secrets manager.

## Flashcards

#flashcards/ds/wr

Why must you never build SQL with f-strings from input?
?
The input becomes part of the SQL syntax, so a value such as `' OR '1'='1` can change the query's logic; placeholders send values separately, as literals.

What does PEP 249 (DB-API 2.0) standardize?
?
The Python driver interface: connections, cursors, `execute` with parameters, `fetchone` and `fetchall`, commit and rollback.

When should you aggregate in the database rather than in pandas?
?
Whenever the result is much smaller than the input: filtering, joins and group-bys in SQL avoid moving rows over the network into memory.

What is the difference between `GROUP BY` and a window function?
?
`GROUP BY` collapses each group to one row; a window function computes a value for every row from a window of related rows, keeping all rows.

How do RANK, DENSE_RANK and ROW_NUMBER treat ties?
?
RANK gives ties the same rank and skips the next ranks (1, 1, 3); DENSE_RANK gives ties the same rank without gaps (1, 1, 2); ROW_NUMBER assigns unique numbers, breaking ties by the order key or arbitrarily.

Why does `WHERE id NOT IN (2, NULL)` return no rows?
?
It expands to `id <> 2 AND id <> NULL`; the comparison with NULL is UNKNOWN, so the predicate is never TRUE.
Use `NOT EXISTS`.

What does `COUNT(col)` count that `COUNT(*)` does not skip?
?
`COUNT(*)` counts all rows; `COUNT(col)` counts only rows where `col` is not NULL.

What is the pandas equivalent of `SUM(x) OVER (PARTITION BY g ORDER BY t)`?
?
`df.sort_values("t").groupby("g")["x"].cumsum()`.

What is DuckDB, and why is it useful to a data scientist?
?
An in-process columnar analytical database that runs SQL directly on DataFrames and on Parquet or CSV files, with no server, returning DataFrames.

## Connections

- Before this: [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md) and [pandas Joins, Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md).
- Next: [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md), [SQL and Data Manipulation Interview Prep](../18-Interview-Playbook/05-SQL-and-Data-Manipulation-Interview-Prep.md) and [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).
- In The-Data-Engineer: [SQL in depth](https://github.com/shreejitverma/The-Data-Engineer): joins, window functions, query plans, indexing, schema design and warehouse modeling.
- In The-Distinguished-Engineer: [data stores in system design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/05-Data-Stores/README.md) for how databases are chosen and scaled.
- Labs: [Introduction to Databases in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Databases-in-Python), [pandas and SQL](../90-Archive/03-Python/Pandas/21_sql) and [SQL for interview prep](../90-Archive/18-Career/Data-Scientist-Career-Path/14.%20SQL%20for%20Interview%20Prep).

## Further reading

- Molinaro and de Graaf, *SQL Cookbook*, 2nd edition (O'Reilly, 2020): recipes for windowing, pivoting and reporting queries.
- Winand, *SQL Performance Explained* and [use-the-index-luke.com](https://use-the-index-luke.com/): what makes queries fast.
- PEP 249, "Python Database API Specification v2.0".
- [DuckDB Python client documentation](https://duckdb.org/docs/stable/clients/python/overview).
- [pandas.read_sql reference](https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html) and [SQLAlchemy engine configuration](https://docs.sqlalchemy.org/en/20/core/engines.html).
