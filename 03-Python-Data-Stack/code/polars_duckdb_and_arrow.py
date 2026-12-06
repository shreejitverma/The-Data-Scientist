"""Numbers quoted in 08-Polars-DuckDB-and-Arrow.md.

Run from this folder: python polars_duckdb_and_arrow.py

The same aggregation is computed with pandas, Polars (eager and lazy) and DuckDB, and the results
are asserted equal. Wall-clock timings are printed but depend on cores and load, so the note does
not quote them.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

N_ORDERS = 2_000_000
N_USERS = 50_000


def make_data(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame(
        {
            "user_id": rng.integers(0, N_USERS, size=N_ORDERS),
            "amount": rng.gamma(2.0, 25.0, size=N_ORDERS).round(2),
            "status": rng.choice(
                ["paid", "refunded", "pending"], size=N_ORDERS, p=[0.85, 0.05, 0.1]
            ),
        }
    )
    users = pd.DataFrame(
        {
            "user_id": np.arange(N_USERS),
            "country": rng.choice(["US", "DE", "IN", "BR", "JP"], size=N_USERS),
        }
    )
    return orders, users


def example_1_arrow_layout() -> None:
    """An Arrow string array is a validity bitmap, an offsets buffer and one data buffer."""
    arr = pa.array(["x", "yy", None, "zzz"])
    validity, offsets, data = arr.buffers()
    offs = np.frombuffer(offsets, dtype=np.int32)[: len(arr) + 1]
    print(f"ex1 type={arr.type} null_count={arr.null_count} offsets={offs.tolist()}")
    print(f"ex1 buffer sizes: validity={validity.size} offsets={offsets.size} data={data.size}")
    assert arr.null_count == 1 and offs.tolist() == [0, 1, 3, 3, 6]
    assert validity.size == 1 and offsets.size == 20 and data.size == 6
    assert data.to_pybytes() == b"xyyzzz"

    # pandas 3 str columns, Polars and DuckDB all speak Arrow.
    s = pd.Series(["x", "yy", None, "zzz"])
    as_arrow = pa.array(s)
    assert as_arrow.to_pylist() == ["x", "yy", None, "zzz"]
    assert pl.from_arrow(pa.table({"s": arr}))["s"].null_count() == 1


def pandas_task(orders: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    return (
        orders[orders["status"] == "paid"]
        .merge(users, on="user_id", how="left", validate="many_to_one")
        .groupby("country")
        .agg(
            revenue=("amount", "sum"),
            n_orders=("amount", "size"),
            n_users=("user_id", "nunique"),
        )
        .sort_index()
    )


def polars_expr(frame, users):
    return (
        frame.filter(pl.col("status") == "paid")
        .join(users, on="user_id", how="left", validate="m:1")
        .group_by("country")
        .agg(
            pl.col("amount").sum().alias("revenue"),
            pl.len().alias("n_orders"),
            pl.col("user_id").n_unique().alias("n_users"),
        )
        .sort("country")
    )


DUCK_SQL = """
    SELECT u.country,
           SUM(o.amount) AS revenue,
           COUNT(*) AS n_orders,
           COUNT(DISTINCT o.user_id) AS n_users
    FROM orders o
    LEFT JOIN users u USING (user_id)
    WHERE o.status = 'paid'
    GROUP BY u.country
    ORDER BY u.country
"""


def example_2_same_task_four_ways() -> None:
    orders, users = make_data()
    orders_pl = pl.from_pandas(orders)
    users_pl = pl.from_pandas(users)
    con = duckdb.connect()
    con.register("orders", orders)
    con.register("users", users)

    timings = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        out = fn()
        timings[name] = time.perf_counter() - t0
        return out

    res_pd = timed("pandas", lambda: pandas_task(orders, users))
    res_eager = timed("polars eager", lambda: polars_expr(orders_pl, users_pl))
    res_lazy = timed(
        "polars lazy", lambda: polars_expr(orders_pl.lazy(), users_pl.lazy()).collect()
    )
    res_duck = timed("duckdb", lambda: con.sql(DUCK_SQL).df().set_index("country"))
    print("ex2 wall-clock: " + ", ".join(f"{k}={v * 1e3:.0f} ms" for k, v in timings.items()))

    as_pd = res_lazy.to_pandas().set_index("country")
    for other in (res_eager.to_pandas().set_index("country"), as_pd, res_duck):
        assert other.index.tolist() == res_pd.index.tolist()
        assert np.allclose(res_pd["revenue"], other["revenue"].astype(float))
        assert (res_pd["n_orders"].to_numpy() == other["n_orders"].to_numpy()).all()
        assert (res_pd["n_users"].to_numpy() == other["n_users"].to_numpy()).all()
    paid = int(res_pd["n_orders"].sum())
    print(f"ex2 all four engines agree; paid orders={paid:,}")
    assert paid == int((orders["status"] == "paid").sum()) == 1_700_342
    # Timings depend on the machine, its core count and its load, so they are printed and only
    # loosely bounded: on an idle multi-core laptop Polars lazy and DuckDB usually beat pandas.
    assert len(timings) == 4 and all(0 < t < 60 for t in timings.values())
    assert res_pd.index.tolist() == ["BR", "DE", "IN", "JP", "US"]


def example_3_lazy_plan_and_parquet_pruning() -> None:
    rng = np.random.default_rng(1)
    k = np.repeat(np.arange(10), 10_000)  # sorted key: each row group holds one value
    table = pl.DataFrame({"k": k, "v": rng.normal(size=k.size), "unused": rng.normal(size=k.size)})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.parquet"
        table.write_parquet(path, row_group_size=10_000)
        meta = pq.ParquetFile(path).metadata
        rg3 = meta.row_group(3).column(0).statistics

        lf = pl.scan_parquet(path).filter(pl.col("k") == 3).select(pl.col("v").sum())
        plan = lf.explain()
        result = lf.collect().item()

        fragment = next(iter(ds.dataset(path).get_fragments()))
        kept = fragment.split_by_row_group(ds.field("k") == 3)

        duck_plan = "\n".join(
            row[1]
            for row in duckdb.sql(
                f"EXPLAIN SELECT SUM(v) FROM read_parquet('{path}') WHERE k = 3"
            ).fetchall()
        )
        duck_result = duckdb.sql(
            f"SELECT SUM(v) FROM read_parquet('{path}') WHERE k = 3"
        ).fetchall()[0][0]  # DuckDB 2 relations have no fetchone()

    print(f"ex3 row groups={meta.num_row_groups}; row group 3 stats min={rg3.min} max={rg3.max}")
    print(f"ex3 row groups whose statistics can match k == 3: {len(kept)}")
    print(f"ex3 polars plan:\n{plan}")
    assert meta.num_row_groups == 10 and (rg3.min, rg3.max) == (3, 3)
    assert len(kept) == 1
    assert "SELECTION" in plan and "PROJECT 2/3 COLUMNS" in plan
    assert "Filters" in duck_plan
    expected = float(table.filter(pl.col("k") == 3)["v"].sum())
    assert np.isclose(result, expected) and np.isclose(duck_result, expected)


def example_4_interop() -> None:
    """DuckDB queries pandas and Polars frames in place and returns either."""
    con = duckdb.connect()
    con.register("pdf", pd.DataFrame({"g": ["a", "b", "a"], "x": [1, 2, 3]}))
    con.register("plf", pl.DataFrame({"g": ["a", "b"], "w": [10, 20]}))
    out = con.sql(
        "SELECT pdf.g, SUM(x * w) AS s FROM pdf JOIN plf USING (g) GROUP BY pdf.g ORDER BY pdf.g"
    )
    as_polars = out.pl()
    as_pandas = out.df()
    print(f"ex4 duckdb over pandas and polars: {as_pandas.to_dict('list')}")
    assert as_pandas["s"].tolist() == [40, 40]
    assert isinstance(as_polars, pl.DataFrame) and as_polars["s"].to_list() == [40, 40]


if __name__ == "__main__":
    example_1_arrow_layout()
    example_2_same_task_four_ways()
    example_3_lazy_plan_and_parquet_pruning()
    example_4_interop()
