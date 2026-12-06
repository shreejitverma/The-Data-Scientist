"""Numbers quoted in 10-Data-Validation-and-Contracts.md.

A minimal pandas-only validator stands in for pandera or Great Expectations, which are not
installed in this environment. Run from this folder: python data_validation_and_contracts.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# A data contract for an `orders` feed: schema, semantics and freshness, agreed with the producer.
CONTRACT = {
    "columns": {
        "order_id": {"dtype": "int64", "nullable": False, "unique": True},
        "customer_id": {"dtype": "int64", "nullable": False},
        "country": {"dtype": "str", "nullable": False, "allowed": ["US", "GB", "DE", "FR"]},
        "amount_usd": {"dtype": "float64", "nullable": False, "min": 0.0, "max": 10_000.0},
        "email": {"dtype": "str", "nullable": True, "regex": r"[^@\s]+@[^@\s]+\.[a-z]{2,}"},
        "created_at": {"dtype": "datetime64[us, UTC]", "nullable": False},
    },
    "row_count": {"min": 900, "max": 1_200},
    "freshness_hours": 24,
    "max_null_rate": {"email": 0.10},
}


@dataclass
class Failure:
    check: str
    column: str
    n_failed: int
    severity: str
    example: str


def validate(df: pd.DataFrame, contract: dict, now: pd.Timestamp) -> list[Failure]:
    out: list[Failure] = []

    def fail(check: str, col: str, mask_or_n, severity: str = "error") -> None:
        if isinstance(mask_or_n, pd.Series):
            n = int(mask_or_n.sum())
            example = str(df.loc[mask_or_n, col].head(2).tolist()) if n and col in df else ""
        else:
            n, example = int(mask_or_n), ""
        if n:
            out.append(Failure(check, col, n, severity, example))

    expected = set(contract["columns"])
    for col in sorted(expected - set(df.columns)):
        fail("missing column", col, 1)
    for col in sorted(set(df.columns) - expected):
        fail("unexpected column", col, 1, "warn")

    for col, rule in contract["columns"].items():
        if col not in df:
            continue
        s = df[col]
        if str(s.dtype) != rule["dtype"]:
            fail(f"dtype {s.dtype} != {rule['dtype']}", col, 1)
            continue  # value checks on the wrong type would only add noise
        if not rule["nullable"]:
            fail("not null", col, s.isna())
        if rule.get("unique"):
            fail("unique", col, s.duplicated(keep=False) & s.notna())
        if "allowed" in rule:
            fail("allowed values", col, ~s.isin(rule["allowed"]) & s.notna())
        if "min" in rule:
            fail("range", col, ~s.between(rule["min"], rule["max"]) & s.notna())
        if "regex" in rule:
            # In pandas 3 the str dtype returns False (not NaN) for missing values, so mask
            # nulls explicitly: nullability is a separate check.
            fail("regex", col, s.notna() & ~s.str.fullmatch(rule["regex"], na=False))

    n = len(df)
    rc = contract["row_count"]
    if not rc["min"] <= n <= rc["max"]:
        fail(f"row count {n} outside [{rc['min']}, {rc['max']}]", "*", 1)
    if "created_at" in df and str(df["created_at"].dtype).startswith("datetime64"):
        lag = (now - df["created_at"].max()) / pd.Timedelta(hours=1)
        if lag > contract["freshness_hours"]:
            fail(f"stale: newest row {lag:.0f} h old", "created_at", 1)
        fail("created_at in the future", "created_at", df["created_at"] > now)
    for col, limit in contract["max_null_rate"].items():
        if col in df and df[col].isna().mean() > limit:
            fail(f"null rate {df[col].isna().mean():.2f} > {limit}", col, 1, "warn")
    return out


NOW = pd.Timestamp("2026-06-01 12:00", tz="UTC")


def make_batch(n: int = 1_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    emails = pd.Series([f"user{i}@example.com" for i in range(n)], dtype="str")
    emails[rng.random(n) < 0.05] = np.nan
    return pd.DataFrame(
        {
            "order_id": np.arange(100_000, 100_000 + n),
            "customer_id": rng.integers(1, 5_000, n),
            "country": pd.Series(
                rng.choice(["US", "GB", "DE", "FR"], n, p=[0.5, 0.2, 0.2, 0.1]), dtype="str"
            ),
            "amount_usd": np.round(rng.gamma(2, 30, n), 2),
            "email": emails,
            "created_at": NOW - pd.to_timedelta(rng.integers(60, 20 * 3600, n), unit="s"),
        }
    ).astype({"created_at": "datetime64[us, UTC]"})


def example_1_good_and_bad_batches() -> None:
    good = make_batch()
    assert validate(good, CONTRACT, NOW) == []

    bad = make_batch(seed=1)
    bad.loc[[3, 4], "order_id"] = bad.loc[2, "order_id"]  # re-sent rows: duplicate keys
    bad.loc[10:14, "country"] = "UK"  # a new code the contract does not allow
    bad.loc[20:59, "amount_usd"] *= 100  # a producer switched 40 rows to cents
    bad.loc[60:62, "email"] = "not-an-email"
    bad.loc[70, "created_at"] = NOW + pd.Timedelta(days=2)  # clock skew upstream
    failures = validate(bad, CONTRACT, NOW)
    report = pd.DataFrame([f.__dict__ for f in failures])
    print(report.to_string(index=False))
    got = {(f.check, f.column): f.n_failed for f in failures}
    assert got == {
        ("unique", "order_id"): 3,
        ("allowed values", "country"): 5,
        ("range", "amount_usd"): 14,
        ("regex", "email"): 3,
        ("created_at in the future", "created_at"): 1,
    }
    # Only 14 of the 40 rows in cents exceed the 10,000 cap: range checks catch gross errors only.
    cents_rows = bad.loc[20:59, "amount_usd"]
    assert int((cents_rows > 10_000).sum()) == 14
    # A batch-level statistic sees all 40: the mean amount jumps sixfold.
    ratio = bad["amount_usd"].mean() / good["amount_usd"].mean()
    print(
        f"ex1 rows in cents over the cap={int((cents_rows > 10_000).sum())} of 40; "
        f"batch mean / reference mean={ratio:.1f}"
    )
    assert round(ratio, 1) == 6.0


def example_2_schema_drift() -> None:
    drifted = make_batch(seed=2).rename(columns={"amount_usd": "amount"})
    drifted["customer_id"] = drifted["customer_id"].astype("str")
    drifted["created_at"] = drifted["created_at"] - pd.Timedelta(days=3)
    failures = validate(drifted, CONTRACT, NOW)
    checks = sorted((f.check, f.column, f.severity) for f in failures)
    print(f"ex2 drift failures={checks}")
    assert checks == [
        ("dtype str != int64", "customer_id", "error"),
        ("missing column", "amount_usd", "error"),
        ("stale: newest row 72 h old", "created_at", "error"),
        ("unexpected column", "amount", "warn"),
    ]


def psi(expected: pd.Series, actual: pd.Series) -> float:
    """Population stability index over shared categories, with a small floor on shares."""
    cats = sorted(set(expected) | set(actual))
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def example_3_distribution_checks() -> None:
    """Passing the schema is not enough: compare each batch with a reference batch."""
    ref = make_batch(seed=10)
    same = make_batch(seed=11)
    rng = np.random.default_rng(12)
    shifted = make_batch(seed=12)
    shifted["country"] = pd.Series(
        rng.choice(["US", "GB", "DE", "FR"], len(shifted), p=[0.25, 0.25, 0.25, 0.25]),
        dtype="str",
    )
    psi_same = psi(ref["country"], same["country"])
    psi_shift = psi(ref["country"], shifted["country"])
    print(f"ex3 PSI country: same process={psi_same:.4f} new mix={psi_shift:.3f}")
    assert validate(shifted, CONTRACT, NOW) == []  # schema-valid, yet the mix changed
    assert psi_same < 0.01 and psi_shift > 0.1
    assert round(psi_same, 4) == 0.0013
    assert round(psi_shift, 3) == 0.383

    # Null-rate drift: email null rate jumps from 5 to 30 percent and trips the warn rule.
    leaky = make_batch(seed=13)
    leaky.loc[leaky.sample(frac=0.27, random_state=0).index, "email"] = np.nan
    warn = [f for f in validate(leaky, CONTRACT, NOW) if f.column == "email"]
    print(f"ex3 null-rate check: {[(f.check, f.severity) for f in warn]}")
    assert len(warn) == 1 and warn[0].severity == "warn"
    assert warn[0].check == "null rate 0.31 > 0.1"


if __name__ == "__main__":
    example_1_good_and_bad_batches()
    example_2_schema_drift()
    example_3_distribution_checks()
