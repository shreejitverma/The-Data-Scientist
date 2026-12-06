"""Numbers quoted in 06-pandas-Joins-Merges-and-Concatenation.md.

Run from this folder: python pandas_joins_merges_and_concatenation.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.errors import MergeError


def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {"customer_id": [1, 2, 3, 4], "segment": ["smb", "enterprise", "smb", "consumer"]}
    )


def orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [101, 102, 103, 104, 105],
            "customer_id": [1, 1, 2, 5, 3],
            "amount": [50.0, 20.0, 300.0, 15.0, 40.0],
        }
    )


def example_1_join_types() -> None:
    c, o = customers(), orders()
    sizes = {
        how: len(o.merge(c, on="customer_id", how=how))
        for how in ["inner", "left", "right", "outer"]
    }
    audit = o.merge(c, on="customer_id", how="outer", indicator=True)["_merge"].value_counts()
    print(f"ex1 row counts by join type: {sizes}")
    print(f"ex1 indicator counts: {audit.to_dict()}")
    assert sizes == {"inner": 4, "left": 5, "right": 5, "outer": 6}
    assert audit.to_dict() == {"both": 4, "left_only": 1, "right_only": 1}

    # Anti-join: customers with no orders, and orders with an unknown customer.
    no_orders = c.merge(o, on="customer_id", how="left", indicator=True).query(
        "_merge == 'left_only'"
    )
    orphans = o[~o["customer_id"].isin(c["customer_id"])]
    assert no_orders["customer_id"].tolist() == [4]
    assert orphans["order_id"].tolist() == [104]


def example_2_many_to_many_explosion() -> None:
    o = orders()
    # The segment table accidentally has two rows for customer 1 (a history table, not a lookup).
    seg = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 3],
            "segment": ["smb", "mid-market", "enterprise", "smb"],
            "valid_from": pd.to_datetime(["2023-01-01", "2024-06-01", "2023-01-01", "2023-01-01"]),
        }
    )
    joined = o.merge(seg, on="customer_id", how="left")
    true_revenue = o["amount"].sum()
    joined_revenue = joined["amount"].sum()
    print(f"ex2 rows {len(o)} -> {len(joined)}; revenue {true_revenue:.0f} -> {joined_revenue:.0f}")
    assert len(joined) == 7 and true_revenue == 425.0 and joined_revenue == 495.0
    try:
        o.merge(seg, on="customer_id", how="left", validate="many_to_one")
        caught = False
    except MergeError:
        caught = True
    assert caught
    # Fix: deduplicate to the grain you need (here, the latest segment per customer) first.
    latest = seg.sort_values("valid_from").drop_duplicates("customer_id", keep="last")
    fixed = o.merge(latest, on="customer_id", how="left", validate="many_to_one")
    assert len(fixed) == 5 and fixed["amount"].sum() == 425.0


def example_3_key_problems() -> None:
    left = pd.DataFrame({"sku": ["A-1", "b-2 ", "C-3"], "qty": [1, 2, 3]})
    right = pd.DataFrame({"sku": ["A-1", "B-2", "C-3"], "price": [10.0, 20.0, 30.0]})
    raw = left.merge(right, on="sku", how="inner")
    cleaned = left.assign(sku=lambda d: d["sku"].str.strip().str.upper()).merge(
        right, on="sku", how="inner"
    )
    print(f"ex3 matches before cleaning={len(raw)} after={len(cleaned)}")
    assert len(raw) == 2 and len(cleaned) == 3

    try:
        pd.DataFrame({"k": [1, 2]}).merge(pd.DataFrame({"k": ["1", "2"]}), on="k")
        dtype_error = False
    except ValueError:
        dtype_error = True
    assert dtype_error  # int64 vs str keys refuse to merge

    a = pd.DataFrame({"k": [1.0, np.nan, 3.0], "x": [1, 2, 3]})
    b = pd.DataFrame({"k": [np.nan, 3.0], "y": [10, 30]})
    nan_match = a.merge(b, on="k")
    print(f"ex3 NaN keys matched each other: {len(nan_match)} rows (SQL would give 1)")
    assert len(nan_match) == 2 and nan_match["k"].isna().sum() == 1


def example_4_merge_asof() -> None:
    """Point-in-time join: attach the latest known price at or before each order time."""
    prices = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2024-05-01 09:00", "2024-05-01 12:00", "2024-05-02 09:00", "2024-05-01 10:00"]
            ),
            "product": ["x", "x", "x", "y"],
            "price": [10.0, 11.0, 12.0, 5.0],
        }
    ).sort_values("time")
    events = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2024-05-01 08:00",
                    "2024-05-01 11:59",
                    "2024-05-01 12:00",
                    "2024-05-03 09:00",
                    "2024-05-01 10:30",
                ]
            ),
            "product": ["x", "x", "x", "x", "y"],
        }
    ).sort_values("time")
    backward = pd.merge_asof(events, prices, on="time", by="product")
    limited = pd.merge_asof(events, prices, on="time", by="product", tolerance=pd.Timedelta("12h"))
    strict = pd.merge_asof(events, prices, on="time", by="product", allow_exact_matches=False)
    print(f"ex4 merge_asof backward:\n{backward}")
    got = backward.set_index(["product", "time"])["price"]
    assert np.isnan(got[("x", pd.Timestamp("2024-05-01 08:00"))])  # no earlier price
    assert got[("x", pd.Timestamp("2024-05-01 11:59"))] == 10.0
    assert got[("x", pd.Timestamp("2024-05-01 12:00"))] == 11.0  # exact match allowed
    assert got[("x", pd.Timestamp("2024-05-03 09:00"))] == 12.0
    assert got[("y", pd.Timestamp("2024-05-01 10:30"))] == 5.0
    lim = limited.set_index(["product", "time"])["price"]
    assert lim.isna().sum() == 2  # 08:00 has no price; May 3 is 24 hours stale
    assert np.isnan(lim[("x", pd.Timestamp("2024-05-03 09:00"))])
    st = strict.set_index(["product", "time"])["price"]
    assert st[("x", pd.Timestamp("2024-05-01 12:00"))] == 10.0


def example_5_concat_and_combine_first() -> None:
    jan = pd.DataFrame({"user": ["u1", "u2"], "spend": [10.0, 20.0]})
    feb = pd.DataFrame({"user": ["u1", "u3"], "spend": [15.0, 5.0], "coupon": [True, False]})
    stacked = pd.concat([jan, feb], keys=["2024-01", "2024-02"], names=["month", None])
    print(
        f"ex5 concat shape={stacked.shape}; missing coupon values={stacked['coupon'].isna().sum()}"
    )
    assert stacked.shape == (4, 3) and stacked["coupon"].isna().sum() == 2
    flat = pd.concat([jan, feb], ignore_index=True)
    assert flat.index.tolist() == [0, 1, 2, 3]

    primary = pd.DataFrame({"email": ["a@x.com", None, None]}, index=["u1", "u2", "u3"])
    backup = pd.DataFrame({"email": ["old@x.com", "b@y.com", None]}, index=["u1", "u2", "u3"])
    best = primary.combine_first(backup)
    assert best["email"].tolist()[:2] == ["a@x.com", "b@y.com"]
    assert best["email"].isna().sum() == 1


if __name__ == "__main__":
    example_1_join_types()
    example_2_many_to_many_explosion()
    example_3_key_problems()
    example_4_merge_asof()
    example_5_concat_and_combine_first()
