"""Numbers quoted in 09-Scaling-Beyond-Memory-Dask-and-PySpark.md.

Run from this folder: python scaling_beyond_memory_dask_and_pyspark.py

Dask and PySpark are not installed in this vault's environment. Their code appears in the note as
non-executed snippets; every number here comes from pandas, pyarrow and DuckDB simulations of the
same ideas: chunked out-of-core aggregation, partition pruning, shuffle volume with and without a
map-side combine, key skew and salting, and the cost of Python UDFs.
"""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def example_1_chunked_peak_memory() -> None:
    """Peak traced memory of a full read vs a chunked read of the same numeric CSV."""
    rng = np.random.default_rng(0)
    n = 400_000
    df = pd.DataFrame(
        {"store": rng.integers(0, 100, n), "units": rng.integers(1, 20, n), "price": rng.random(n)}
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sales.csv"
        df.to_csv(path, index=False)

        tracemalloc.start()
        full = pd.read_csv(path).groupby("store")["units"].sum()
        _, peak_full = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        parts = [c.groupby("store")["units"].sum() for c in pd.read_csv(path, chunksize=20_000)]
        chunked = pd.concat(parts).groupby(level=0).sum()
        _, peak_chunked = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    print(
        f"ex1 peak traced memory: full={peak_full / 1e6:.1f} MB chunked={peak_chunked / 1e6:.1f} MB"
    )
    assert full.equals(chunked)
    assert peak_chunked * 3 < peak_full
    assert 20e6 < peak_full < 23e6 and peak_chunked < 2e6


def example_2_partition_pruning() -> None:
    """Hive-partitioned Parquet: a filter on the partition column opens only matching files."""
    rng = np.random.default_rng(1)
    n = 120_000
    table = pa.table(
        {
            "month": np.repeat(np.arange(1, 13), n // 12),
            "user_id": rng.integers(0, 10_000, n),
            "amount": rng.gamma(2.0, 10.0, n),
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "events"
        pq.write_to_dataset(table, root, partition_cols=["month"])
        dataset = ds.dataset(root, format="parquet", partitioning="hive")
        all_files = list(dataset.get_fragments())
        march = list(dataset.get_fragments(filter=ds.field("month") == 3))
        total = duckdb.sql(
            f"SELECT SUM(amount) FROM read_parquet('{root}/*/*.parquet', hive_partitioning = true)"
            " WHERE month = 3"
        ).fetchall()[0][0]
    expected = float(np.asarray(table["amount"])[np.asarray(table["month"]) == 3].sum())
    print(f"ex2 files total={len(all_files)} files read for month=3: {len(march)}")
    assert len(all_files) == 12 and len(march) == 1
    assert np.isclose(total, expected)


def example_3_shuffle_with_and_without_combiner() -> None:
    """Rows sent across the network for a distributed group-by sum over 8 partitions."""
    rng = np.random.default_rng(2)
    n, n_partitions, n_keys = 1_000_000, 8, 1_000
    keys = rng.integers(0, n_keys, n)
    values = rng.random(n)
    partition = np.arange(n) % n_partitions  # input split as read from files

    shuffled_without = n  # every row is sent to the reducer that owns its key
    partials = (
        pd.DataFrame({"p": partition, "k": keys, "v": values})
        .groupby(["p", "k"], as_index=False)["v"]
        .sum()
    )
    shuffled_with = len(partials)  # one partial sum per (partition, key)
    final = partials.groupby("k")["v"].sum()
    direct = pd.Series(values).groupby(keys).sum()
    print(f"ex3 rows shuffled: without combiner={shuffled_without:,} with={shuffled_with:,}")
    print(f"ex3 reduction={shuffled_without / shuffled_with:.0f}x")
    assert np.allclose(final.to_numpy(), direct.to_numpy())
    assert shuffled_with == n_partitions * n_keys == 8_000
    assert shuffled_without / shuffled_with == 125


def example_4_skew_and_salting() -> None:
    """One hot key overloads one reducer; salting spreads it."""
    rng = np.random.default_rng(3)
    n, n_reducers = 1_000_000, 16
    hot = rng.random(n) < 0.30
    keys = np.where(hot, 0, rng.integers(1, 100_000, n))

    def max_over_mean(reducer_of_row: np.ndarray) -> float:
        loads = np.bincount(reducer_of_row, minlength=n_reducers)
        return float(loads.max() / loads.mean())

    plain = max_over_mean(keys % n_reducers)
    # Salting: the hot key becomes (key, salt) with a random salt, so its rows hash to many
    # reducers; a second, tiny aggregation then combines the partial results for the hot key.
    salt = rng.integers(0, n_reducers, n)
    salted = max_over_mean(np.where(keys == 0, salt, keys) % n_reducers)
    print(f"ex4 hot key share={hot.mean():.3f}; busiest reducer / mean: plain={plain:.2f}")
    print(f"ex4 after salting the hot key over {n_reducers} buckets: {salted:.2f}")
    assert round(hot.mean(), 2) == 0.30
    # Hot reducer gets 30% + 70%/16 of rows vs a mean of 1/16: ratio 5.5.
    assert round(plain, 1) == 5.5 and salted < 1.1


def example_5_udf_cost() -> None:
    """Native SQL expression vs a Python scalar UDF vs an Arrow-batch UDF in DuckDB."""
    import pyarrow.compute as pc

    con = duckdb.connect()
    con.sql("CREATE TABLE t AS SELECT (i * 7919 % 10000) / 100.0 AS x FROM range(1000000) r(i)")

    def py_discount(x: float) -> float:
        return x * 0.9 if x > 50 else x

    def arrow_discount(x: pa.Array) -> pa.Array:
        return pc.if_else(pc.greater(x, 50), pc.multiply(x, 0.9), x)

    con.create_function("py_discount", py_discount, ["DOUBLE"], "DOUBLE")
    con.create_function("arrow_discount", arrow_discount, ["DOUBLE"], "DOUBLE", type="arrow")
    queries = {
        "native": "SELECT SUM(CASE WHEN x > 50 THEN x * 0.9 ELSE x END) FROM t",
        "python_udf": "SELECT SUM(py_discount(x)) FROM t",
        "arrow_udf": "SELECT SUM(arrow_discount(x)) FROM t",
    }
    results, times = {}, {}
    for name, q in queries.items():
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            results[name] = con.sql(q).fetchall()[0][0]
            best = min(best, time.perf_counter() - t0)
        times[name] = best
    print("ex5 " + ", ".join(f"{k}={v * 1e3:.1f} ms" for k, v in times.items()))
    assert np.isclose(results["native"], results["python_udf"])
    assert np.isclose(results["native"], results["arrow_udf"])
    assert times["native"] * 3 < times["python_udf"]


if __name__ == "__main__":
    example_1_chunked_peak_memory()
    example_2_partition_pruning()
    example_3_shuffle_with_and_without_combiner()
    example_4_skew_and_salting()
    example_5_udf_cost()
