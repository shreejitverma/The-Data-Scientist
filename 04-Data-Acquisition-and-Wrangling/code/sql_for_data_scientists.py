"""Numbers quoted in 03-SQL-for-Data-Scientists.md.

Runs entirely in memory with sqlite3 (standard library) and DuckDB.
Run from this folder: python sql_for_data_scientists.py
"""

from __future__ import annotations

import sqlite3

import duckdb
import numpy as np
import pandas as pd


def example_1_parameterized_queries() -> None:
    """String-formatted SQL lets input rewrite the query; placeholders do not."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE users (id INTEGER, email TEXT, plan TEXT)")
    con.executemany(
        "INSERT INTO users VALUES (?, ?, ?)",
        [(i, f"user{i}@example.com", "pro" if i % 3 == 0 else "free") for i in range(1, 6)],
    )
    user_input = "nobody@example.com' OR '1'='1"
    unsafe_sql = f"SELECT * FROM users WHERE email = '{user_input}'"
    unsafe = pd.read_sql(unsafe_sql, con)
    safe = pd.read_sql("SELECT * FROM users WHERE email = ?", con, params=(user_input,))
    print(f"ex1 f-string query returned {len(unsafe)} rows; parameterized returned {len(safe)}")
    assert len(unsafe) == 5 and len(safe) == 0
    con.close()


def orders_frame(n: int = 1_000_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "order_id": np.arange(n),
            "customer_id": rng.integers(0, 20_000, n),
            "region": rng.choice(["north", "south", "east", "west", "central"], n),
            "amount": np.round(rng.gamma(2.0, 25.0, n), 2),
        }
    )


def example_2_push_computation_down() -> None:
    """Aggregate where the data lives and move 5 rows instead of 1,000,000."""
    orders = orders_frame()
    con = duckdb.connect()
    con.register("orders", orders)  # a real database table in practice
    pulled = con.execute("SELECT * FROM orders").df()
    in_pandas = (
        pulled.groupby("region")
        .agg(n=("order_id", "size"), revenue=("amount", "sum"))
        .sort_index()
        .reset_index()
    )
    in_db = con.execute(
        """
        SELECT region, COUNT(*) AS n, SUM(amount) AS revenue
        FROM orders GROUP BY region ORDER BY region
        """
    ).df()
    print(f"ex2 rows moved: pull-then-aggregate={len(pulled):,} aggregate-in-db={len(in_db)}")
    print(f"ex2 bytes moved by the pull ~ {pulled.memory_usage(deep=True).sum() / 1e6:.0f} MB")
    assert len(pulled) == 1_000_000 and len(in_db) == 5
    assert round(pulled.memory_usage(deep=True).sum() / 1e6) == 37
    assert in_db["n"].tolist() == in_pandas["n"].tolist()
    assert np.allclose(in_db["revenue"], in_pandas["revenue"])
    con.close()


SALES = pd.DataFrame(
    {
        "rep": ["ann", "ann", "ann", "bob", "bob", "bob", "cy"],
        "day": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"] * 2 + ["2024-01-01"]),
        "amount": [100, 50, 100, 80, 120, 80, 60],
    }
)


def example_3_window_functions() -> None:
    """Running total, rank within group and lag: SQL windows and their pandas equivalents."""
    sql = duckdb.sql(
        """
        SELECT rep, day, amount,
               SUM(amount) OVER (PARTITION BY rep ORDER BY day) AS running,
               RANK() OVER (PARTITION BY rep ORDER BY amount DESC) AS rnk,
               DENSE_RANK() OVER (PARTITION BY rep ORDER BY amount DESC) AS dense_rnk,
               ROW_NUMBER() OVER (PARTITION BY rep ORDER BY amount DESC, day) AS rn,
               amount - LAG(amount) OVER (PARTITION BY rep ORDER BY day) AS change
        FROM SALES ORDER BY rep, day
        """
    ).df()
    pdf = SALES.sort_values(["rep", "day"]).reset_index(drop=True)
    g = pdf.groupby("rep")["amount"]
    pdf = pdf.assign(
        running=g.cumsum(),
        rnk=g.rank(method="min", ascending=False).astype(int),
        dense_rnk=g.rank(method="dense", ascending=False).astype(int),
        change=g.diff(),
    )
    print(sql.to_string(index=False))
    assert sql["running"].tolist() == pdf["running"].tolist() == [100, 150, 250, 80, 200, 280, 60]
    assert sql["rnk"].tolist() == pdf["rnk"].tolist() == [1, 3, 1, 2, 1, 2, 1]
    assert sql["dense_rnk"].tolist() == pdf["dense_rnk"].tolist() == [1, 2, 1, 2, 1, 2, 1]
    assert sql["rn"].tolist() == [1, 3, 2, 2, 1, 3, 1]  # ties broken by day
    assert pdf["change"].isna().sum() == 3 and sql["change"].isna().sum() == 3
    assert sql["change"].dropna().tolist() == pdf["change"].dropna().tolist() == [-50, 50, 40, -40]


def events_frame(seed: int = 1) -> pd.DataFrame:
    """Signups in Jan-Mar 2024 and activity that decays with months since signup."""
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(3_000):
        signup = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 91)))
        rows.append((user, signup))
        for k in range(1, 4):
            if rng.random() < 0.6 * 0.75 ** (k - 1):
                rows.append((user, signup + pd.Timedelta(days=30 * k + int(rng.integers(0, 5)))))
    return pd.DataFrame(rows, columns=["user_id", "event_time"])


def example_4_cohort_retention() -> pd.DataFrame:
    """Monthly cohort retention with CTEs in DuckDB, cross-checked in pandas."""
    EVENTS = events_frame()  # noqa: N806 - DuckDB finds the local by name
    sql = duckdb.sql(
        """
        WITH firsts AS (
            SELECT user_id, date_trunc('month', MIN(event_time)) AS cohort
            FROM EVENTS GROUP BY user_id
        ),
        activity AS (
            SELECT DISTINCT e.user_id, f.cohort,
                   date_diff('month', f.cohort, date_trunc('month', e.event_time)) AS month_n
            FROM EVENTS e JOIN firsts f USING (user_id)
        )
        SELECT cohort, month_n,
               COUNT(*) / FIRST(COUNT(*)) OVER (PARTITION BY cohort ORDER BY month_n) AS retention
        FROM activity GROUP BY cohort, month_n ORDER BY cohort, month_n
        """
    ).df()
    sql_table = sql.pivot(index="cohort", columns="month_n", values="retention")

    e = EVENTS.copy()
    e["month"] = e["event_time"].dt.to_period("M")
    e["cohort"] = e.groupby("user_id")["month"].transform("min")
    e["month_n"] = (e["month"] - e["cohort"]).apply(lambda d: d.n)
    counts = e.drop_duplicates(["user_id", "month_n"]).pivot_table(
        index="cohort", columns="month_n", values="user_id", aggfunc="count"
    )
    pd_table = counts.div(counts[0], axis=0)
    print(f"ex4 cohort retention (rows: signup month, columns: months since)\n{pd_table.round(3)}")
    assert np.allclose(sql_table.to_numpy(), pd_table.to_numpy(), equal_nan=True)
    jan = pd_table.iloc[0]
    # Calendar-month cohorts: a user active 90-94 days after a late-January signup lands in
    # "month 4", so a small month-4 column appears even though activity stops at day 94.
    assert counts[4].tolist() == [17, 4, 11]
    assert counts[0].tolist() == [1031, 951, 1018]
    assert [round(x, 3) for x in jan.tolist()] == [1.0, 0.558, 0.458, 0.361, 0.016]
    return pd_table


def example_5_null_traps() -> None:
    """NOT IN with a NULL returns nothing; COUNT(col) skips NULLs; integer division differs."""
    con = duckdb.connect()
    con.execute("CREATE TABLE customers AS SELECT * FROM (VALUES (1), (2), (3), (4)) t(id)")
    con.execute("CREATE TABLE churned AS SELECT * FROM (VALUES (2), (NULL)) t(id)")
    not_in = con.execute(
        "SELECT COUNT(*) FROM customers WHERE id NOT IN (SELECT id FROM churned)"
    ).fetchone()[0]
    not_exists = con.execute(
        """SELECT COUNT(*) FROM customers c
           WHERE NOT EXISTS (SELECT 1 FROM churned h WHERE h.id = c.id)"""
    ).fetchone()[0]
    count_star, count_col, avg = con.execute(
        "SELECT COUNT(*), COUNT(id), AVG(id) FROM churned"
    ).fetchone()
    print(f"ex5 NOT IN -> {not_in} rows, NOT EXISTS -> {not_exists} rows")
    print(f"ex5 COUNT(*)={count_star} COUNT(id)={count_col} AVG(id)={avg}")
    assert not_in == 0 and not_exists == 3
    assert (count_star, count_col, avg) == (2, 1, 2.0)

    lite = sqlite3.connect(":memory:")
    sqlite_div = lite.execute("SELECT 7 / 2, 7 / 2.0").fetchone()
    duck_div = duckdb.sql("SELECT 7 / 2, 7 // 2").fetchall()[0]
    print(f"ex5 sqlite 7/2={sqlite_div[0]} duckdb 7/2={duck_div[0]} duckdb 7//2={duck_div[1]}")
    assert sqlite_div == (3, 3.5) and duck_div == (3.5, 3)
    lite.close()
    con.close()


if __name__ == "__main__":
    example_1_parameterized_queries()
    example_2_push_computation_down()
    example_3_window_functions()
    example_4_cohort_retention()
    example_5_null_traps()
