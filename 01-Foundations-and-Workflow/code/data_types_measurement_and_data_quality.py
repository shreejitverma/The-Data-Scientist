"""Numbers quoted in 04-Data-Types-Measurement-and-Data-Quality.md.

Run from this folder: python data_types_measurement_and_data_quality.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def example_1_interval_vs_ratio() -> None:
    """Ratios are meaningful only on a ratio scale with a true zero."""
    c_hi, c_lo = 20.0, 10.0
    kelvin = (c_hi + 273.15) / (c_lo + 273.15)
    fahrenheit = (c_hi * 9 / 5 + 32) / (c_lo * 9 / 5 + 32)
    print(f"ex1 20C/10C: celsius ratio=2.0 kelvin ratio={kelvin:.4f} fahrenheit={fahrenheit:.2f}")
    assert round(kelvin, 4) == 1.0353 and round(fahrenheit, 2) == 1.36
    # Differences survive any affine change of units: 10 C apart is 18 F apart in both pairs.
    assert (c_hi - c_lo) * 9 / 5 == 18.0


def example_2_ordinal_means() -> None:
    """Means of ordinal codes depend on an arbitrary coding; medians do not."""
    a = pd.Series([4] * 100)
    b = pd.Series([1] * 40 + [5] * 60)
    recode = {1: 1, 2: 2, 3: 3, 4: 4, 5: 10}  # another order-preserving coding
    a2, b2 = a.map(recode), b.map(recode)
    print(f"ex2 codes 1..5: mean A={a.mean():.1f} B={b.mean():.1f}", end=" ")
    print(f"median A={a.median()} B={b.median()}")
    print(f"ex2 recoded:    mean A={a2.mean():.1f} B={b2.mean():.1f}", end=" ")
    print(f"median A={a2.median()} B={b2.median()}")
    assert a.mean() > b.mean() and a2.mean() < b2.mean()  # mean ordering flips
    assert (a.mean(), b.mean(), a2.mean(), b2.mean()) == (4.0, 3.4, 4.0, 6.4)
    assert b.median() > a.median() and b2.median() > a2.median()  # median ordering is stable


def make_orders(seed: int = 0) -> pd.DataFrame:
    """An orders extract with injected quality problems at known rates."""
    rng = np.random.default_rng(seed)
    n = 10_000
    order_ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 90 * 24, n), unit="h")
    df = pd.DataFrame(
        {
            "order_id": np.arange(n),
            "customer_email": [f"user{i}@example.com" for i in rng.integers(0, 4000, n)],
            "country": rng.choice(["US", "GB", "DE", "FR", "IN"], n),
            "qty": rng.integers(1, 6, n),
            "unit_price": rng.choice([9.99, 19.99, 49.99], n),
            "order_ts": order_ts,
        }
    )
    df["total"] = (df["qty"] * df["unit_price"]).round(2)
    df["ship_ts"] = df["order_ts"] + pd.to_timedelta(rng.integers(1, 96, n), unit="h")
    df["loaded_ts"] = df["order_ts"] + pd.to_timedelta(rng.exponential(6, n), unit="h")

    idx = rng.permutation(n)
    df.loc[idx[:300], "customer_email"] = None  # completeness: 3 percent missing
    df.loc[idx[300:400], "customer_email"] = "not-an-email"  # validity: 1 percent malformed
    df.loc[idx[400:450], "country"] = "UK"  # validity: 0.5 percent non-ISO code
    df.loc[idx[450:500], "qty"] = -1  # validity: 0.5 percent negative quantity
    df.loc[idx[500:600], "ship_ts"] = df.loc[idx[500:600], "order_ts"] - pd.Timedelta(hours=5)
    df.loc[idx[600:700], "total"] = df.loc[idx[600:700], "total"] * 100  # cents, not dollars
    dupes = df.loc[idx[700:900]]  # uniqueness: 200 rows loaded twice
    return pd.concat([df, dupes], ignore_index=True)


def quality_report(df: pd.DataFrame) -> dict[str, float]:
    iso = {"US", "GB", "DE", "FR", "IN"}
    email_ok = df["customer_email"].str.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]+", na=False)
    expected_total = (df["qty"] * df["unit_price"]).round(2)
    return {
        "completeness_email": float(df["customer_email"].notna().mean()),
        "uniqueness_order_id": float(1 - df["order_id"].duplicated().mean()),
        "validity_email": float(email_ok[df["customer_email"].notna()].mean()),
        "validity_country": float(df["country"].isin(iso).mean()),
        "validity_qty": float((df["qty"] > 0).mean()),
        "consistency_ship_after_order": float((df["ship_ts"] >= df["order_ts"]).mean()),
        "consistency_total": float(np.isclose(df["total"], expected_total).mean()),
        "timeliness_loaded_24h": float(
            ((df["loaded_ts"] - df["order_ts"]) <= pd.Timedelta(hours=24)).mean()
        ),
    }


def example_3_quality_dimensions() -> None:
    df = make_orders()
    rep = quality_report(df)
    print(f"ex3 rows={len(df)} dtypes email={df['customer_email'].dtype}")
    for k, v in rep.items():
        print(f"ex3 {k:30s} {v:.4f}")
    assert len(df) == 10_200
    assert str(df["customer_email"].dtype) == "str"  # pandas 3 default string dtype
    assert round(rep["completeness_email"], 4) == 0.9706
    assert round(rep["uniqueness_order_id"], 4) == 0.9804
    assert round(rep["validity_email"], 4) == 0.9899
    assert round(rep["validity_country"], 4) == 0.9951
    assert round(rep["validity_qty"], 4) == 0.9951
    assert round(rep["consistency_ship_after_order"], 4) == 0.9902
    assert round(rep["consistency_total"], 4) == 0.9853
    assert round(rep["timeliness_loaded_24h"], 4) == 0.9810
    # 100 totals recorded in cents (1 percent of rows) roughly double reported revenue.
    in_cents = (df["qty"] > 0) & ~np.isclose(df["total"], (df["qty"] * df["unit_price"]).round(2))
    fixed = df["total"].where(~in_cents, df["total"] / 100)
    cents_inflation = df["total"].sum() / fixed.sum() - 1
    # The 200 duplicated rows (2 percent) add about 2 percent more.
    dedup = fixed[~df["order_id"].duplicated()]
    dup_inflation = fixed.sum() / dedup.sum() - 1
    print(f"ex3 rows in cents={int(in_cents.sum())} revenue inflation={cents_inflation:.3f}")
    print(f"ex3 duplicated rows={len(df) - len(dedup)} revenue inflation={dup_inflation:.4f}")
    assert in_cents.sum() == 100 and round(cents_inflation, 2) == 0.98
    assert len(dedup) == 10_000 and round(dup_inflation, 3) == 0.021


def example_4_survivorship() -> None:
    """Funds that lose 30 percent are closed and vanish from the database."""
    rng = np.random.default_rng(1)
    n_funds, years = 2000, 10
    r = rng.normal(0.05, 0.15, size=(n_funds, years))
    wealth = np.cumprod(1 + r, axis=1)
    closed = (wealth < 0.7).any(axis=1)
    mean_all, mean_surv = r.mean(), r[~closed].mean()
    print(f"ex4 closed={closed.mean():.3f} mean return all={mean_all:.4f}", end=" ")
    print(f"survivors={mean_surv:.4f}")
    print(f"ex4 survivorship bias={mean_surv - mean_all:.4f} per year")
    assert round(closed.mean(), 3) == 0.142
    assert round(mean_all, 4) == 0.0483 and round(mean_surv, 4) == 0.0584
    assert round(mean_surv - mean_all, 4) == 0.0101


def example_5_selection_on_approval() -> None:
    """A lender sees outcomes only for approved applicants: the data are selected on the score."""
    rng = np.random.default_rng(2)
    n = 200_000
    score = rng.normal(size=n)
    default = rng.random(n) < 1 / (1 + np.exp(2.0 + 1.5 * score))
    approved = score > 0.5
    rate_all, rate_appr = default.mean(), default[approved].mean()
    corr_all = np.corrcoef(score, default)[0, 1]
    corr_appr = np.corrcoef(score[approved], default[approved])[0, 1]
    print(f"ex5 approved share={approved.mean():.3f} default all={rate_all:.4f}", end=" ")
    print(f"approved={rate_appr:.4f}")
    print(f"ex5 corr(score, default) all={corr_all:.3f} approved only={corr_appr:.3f}")
    assert round(approved.mean(), 3) == 0.307
    assert round(rate_all, 4) == 0.1904 and round(rate_appr, 4) == 0.0286
    assert round(corr_all, 3) == -0.45 and round(corr_appr, 3) == -0.086


if __name__ == "__main__":
    example_1_interval_vs_ratio()
    example_2_ordinal_means()
    example_3_quality_dimensions()
    example_4_survivorship()
    example_5_selection_on_approval()
