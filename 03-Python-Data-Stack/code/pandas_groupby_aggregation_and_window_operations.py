"""Numbers quoted in 04-pandas-GroupBy-Aggregation-and-Window-Operations.md.

Run from this folder: python pandas_groupby_aggregation_and_window_operations.py

Timings are machine-dependent: the example prints them and asserts only a conservative ratio.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd


def orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer": ["a", "a", "a", "b", "b", "c", "c", "c", "c", None],
            "channel": ["web", "app", "web", "web", "web", "app", "app", "web", "app", "web"],
            "amount": [20.0, 35.0, 15.0, 100.0, np.nan, 10.0, 12.0, 8.0, 30.0, 50.0],
        }
    )


def example_1_named_aggregation() -> None:
    df = orders()
    summary = df.groupby("customer").agg(
        n_rows=("amount", "size"),
        n_amounts=("amount", "count"),
        total=("amount", "sum"),
        mean=("amount", "mean"),
        largest=("amount", "max"),
    )
    print(f"ex1 summary:\n{summary}")
    assert summary.index.tolist() == ["a", "b", "c"]  # the None customer is dropped by default
    assert summary.loc["b", "n_rows"] == 2 and summary.loc["b", "n_amounts"] == 1
    assert summary.loc["b", "total"] == 100.0 and summary.loc["b", "mean"] == 100.0
    assert summary["total"].sum() == 230.0
    with_missing_key = df.groupby("customer", dropna=False)["amount"].sum()
    assert len(with_missing_key) == 4 and with_missing_key.sum() == 280.0


def example_2_agg_transform_filter() -> None:
    df = orders().dropna(subset=["customer"])
    per_customer = df.groupby("customer")["amount"].sum()  # one row per group
    share = df["amount"] / df.groupby("customer")["amount"].transform("sum")  # one row per row
    demeaned = df["amount"] - df.groupby("customer")["amount"].transform("mean")
    loyal = df.groupby("customer").filter(lambda g: len(g) >= 3)
    print(f"ex2 agg shape={per_customer.shape} transform shape={share.shape}")
    print(f"ex2 share of customer total: {share.round(3).tolist()}")
    assert per_customer.shape == (3,) and share.shape == (9,)
    assert np.isclose(share[df["customer"] == "a"].sum(), 1.0)
    assert np.isclose(demeaned[df["customer"] == "c"].sum(), 0.0)
    assert sorted(loyal["customer"].unique().tolist()) == ["a", "c"] and len(loyal) == 7


def example_3_apply_is_slow() -> None:
    """Group-wise z-score: apply with a Python function vs transform with built-ins."""
    rng = np.random.default_rng(0)
    n = 300_000
    df = pd.DataFrame({"g": rng.integers(0, 5_000, size=n), "x": rng.normal(size=n)})

    t0 = time.perf_counter()
    z_apply = df.groupby("g", group_keys=False)["x"].apply(lambda s: (s - s.mean()) / s.std())
    t_apply = time.perf_counter() - t0

    t0 = time.perf_counter()
    g = df.groupby("g")["x"]
    z_transform = (df["x"] - g.transform("mean")) / g.transform("std")
    t_transform = time.perf_counter() - t0

    print(f"ex3 apply={t_apply * 1e3:.0f} ms transform={t_transform * 1e3:.1f} ms")
    print(f"ex3 speedup={t_apply / t_transform:.0f}x")
    assert np.allclose(z_apply.sort_index(), z_transform)
    assert t_apply / t_transform > 5


def example_4_shift_within_groups() -> None:
    """A lag feature computed without groupby leaks across customers."""
    df = pd.DataFrame(
        {
            "customer": ["a", "a", "a", "b", "b"],
            "day": pd.to_datetime(
                ["2024-01-01", "2024-01-05", "2024-01-09", "2024-01-02", "2024-01-03"]
            ),
            "amount": [20.0, 35.0, 15.0, 100.0, 60.0],
        }
    ).sort_values(["customer", "day"])
    wrong = df["amount"].shift(1)
    right = df.groupby("customer")["amount"].shift(1)
    gap = df.groupby("customer")["day"].diff().dt.days
    print(f"ex4 lag without groupby={wrong.tolist()}")
    print(f"ex4 lag within customer={right.tolist()} days since previous={gap.tolist()}")
    assert wrong.iloc[3] == 15.0  # customer b's first order gets customer a's last amount
    assert np.isnan(right.iloc[3])
    assert gap.tolist()[1:3] == [4.0, 4.0]


def example_5_windows() -> None:
    """Row-count windows vs time windows on a series with missing days."""
    days = pd.to_datetime(["2024-03-01", "2024-03-02", "2024-03-03", "2024-03-10", "2024-03-11"])
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=days)
    by_rows = s.rolling(3).mean()
    by_rows_min = s.rolling(3, min_periods=1).mean()
    by_time = s.rolling("3D").mean()
    expanding = s.expanding().mean()
    ewm = s.ewm(halflife=1).mean()
    print(f"ex5 rolling(3)={by_rows.round(2).tolist()}")
    print(f"ex5 rolling('3D')={by_time.round(2).tolist()}")
    print(f"ex5 expanding last={expanding.iloc[-1]:.2f} ewm second={ewm.iloc[1]:.2f}")
    assert by_rows.isna().sum() == 2 and by_rows.iloc[3] == 30.0
    assert by_rows.iloc[:2].isna().all()
    assert by_rows.iloc[2:].round(2).tolist() == [20.0, 30.0, 40.0]
    assert by_time.round(2).tolist() == [10.0, 15.0, 20.0, 40.0, 45.0]
    assert round(ewm.iloc[1], 2) == 16.67
    assert by_rows_min.iloc[0] == 10.0
    assert by_time.iloc[3] == 40.0  # March 10 has no neighbors within 3 days
    assert by_time.iloc[4] == 45.0
    assert expanding.iloc[-1] == 30.0
    assert round(ewm.iloc[1], 4) == round((10 * 0.5 + 20 * 1.0) / 1.5, 4)


def example_6_rank() -> None:
    scores = pd.Series([90, 85, 90, 70, 85, 100])
    ranks = pd.DataFrame(
        {m: scores.rank(method=m, ascending=False) for m in ["average", "min", "dense", "first"]}
    )
    print(f"ex6 ranks:\n{ranks.assign(score=scores)}")
    assert ranks["average"].tolist() == [2.5, 4.5, 2.5, 6.0, 4.5, 1.0]
    assert ranks["min"].tolist() == [2.0, 4.0, 2.0, 6.0, 4.0, 1.0]
    assert ranks["dense"].tolist() == [2.0, 3.0, 2.0, 4.0, 3.0, 1.0]
    assert ranks["first"].tolist() == [2.0, 4.0, 3.0, 6.0, 5.0, 1.0]
    pct = scores.rank(pct=True)
    assert pct.max() == 1.0


def example_7_categorical_observed() -> None:
    df = pd.DataFrame(
        {
            "size": pd.Categorical(["S", "M", "S"], categories=["S", "M", "L", "XL"]),
            "qty": [1, 2, 3],
        }
    )
    observed = df.groupby("size")["qty"].sum()
    all_levels = df.groupby("size", observed=False)["qty"].sum()
    print(f"ex7 observed default={observed.to_dict()} observed=False={all_levels.to_dict()}")
    assert observed.to_dict() == {"S": 4, "M": 2}
    assert all_levels.to_dict() == {"S": 4, "M": 2, "L": 0, "XL": 0}


if __name__ == "__main__":
    example_1_named_aggregation()
    example_2_agg_transform_filter()
    example_3_apply_is_slow()
    example_4_shift_within_groups()
    example_5_windows()
    example_6_rank()
    example_7_categorical_observed()
