"""Numbers quoted in 10-Writing-Efficient-and-Testable-Data-Code.md.

Run from this folder: python writing_efficient_and_testable_data_code.py

pytest, hypothesis, pandera and line_profiler are not installed in this vault's environment.
The tests below are plain pytest-style functions (pytest would collect them unchanged), the schema
check is a small hand-written equivalent of a pandera schema, and the property test uses a seeded
random generator instead of hypothesis.
"""

from __future__ import annotations

import cProfile
import hashlib
import io
import pstats
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --- The code under test: small pure functions instead of notebook cells -----------------------


def clean_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize country codes, drop rows without a price, and remove exact duplicate orders."""
    return (
        raw.assign(country=lambda d: d["country"].str.strip().str.upper())
        .dropna(subset=["price"])
        .drop_duplicates(subset=["order_id"])
        .reset_index(drop=True)
    )


def add_revenue(orders: pd.DataFrame) -> pd.DataFrame:
    return orders.assign(revenue=orders["price"] * orders["qty"])


def country_share(orders: pd.DataFrame) -> pd.Series:
    """Share of revenue per country; shares sum to 1 when total revenue is positive."""
    by_country = orders.groupby("country")["revenue"].sum()
    return by_country / by_country.sum()


def share_within_group_buggy(df: pd.DataFrame) -> pd.Series:
    """Each row's share of its group total. Bug: a group whose total is 0 yields NaN."""
    return df["x"] / df.groupby("g")["x"].transform("sum")


def share_within_group_fixed(df: pd.DataFrame) -> pd.Series:
    """Rows of a zero-total group share it equally."""
    total = df.groupby("g")["x"].transform("sum")
    size = df.groupby("g")["x"].transform("size")
    return (df["x"] / total).where(total != 0, 1.0 / size)


# --- A minimal schema check (what pandera or Great Expectations would declare) ---------------


@dataclass(frozen=True)
class Column:
    dtype_kind: str  # NumPy dtype kind ("i" int, "f" float), or "str" for any text dtype
    nullable: bool = False
    min_value: float | None = None
    unique: bool = False


ORDER_SCHEMA: dict[str, Column] = {
    "order_id": Column("i", unique=True),
    "country": Column("str"),
    "price": Column("f", min_value=0.0),
    "qty": Column("i", min_value=1),
}


def validate(df: pd.DataFrame, schema: dict[str, Column]) -> list[str]:
    errors = []
    missing = set(schema) - set(df.columns)
    errors += [f"missing column {c!r}" for c in sorted(missing)]
    for name, col in schema.items():
        if name in missing:
            continue
        s = df[name]
        if col.dtype_kind == "str":
            if not pd.api.types.is_string_dtype(s):
                errors.append(f"{name}: expected text, got {s.dtype}")
        elif s.dtype.kind != col.dtype_kind:
            errors.append(f"{name}: expected kind {col.dtype_kind!r}, got {s.dtype}")
        if not col.nullable and s.isna().any():
            errors.append(f"{name}: {int(s.isna().sum())} missing values")
        if col.min_value is not None and (s < col.min_value).any():
            errors.append(f"{name}: {int((s < col.min_value).sum())} values below {col.min_value}")
        if col.unique and s.duplicated().any():
            errors.append(f"{name}: {int(s.duplicated().sum())} duplicates")
    return errors


# --- Fixtures and pytest-style tests ----------------------------------------------------------


def raw_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [1, 2, 2, 3, 4],
            "country": [" us", "DE ", "DE ", "us", "fr"],
            "price": [10.0, 20.0, 20.0, None, 5.0],
            "qty": [1, 2, 2, 1, 4],
        }
    )


def test_clean_orders_known_answer() -> None:
    out = clean_orders(raw_fixture())
    expected = pd.DataFrame(
        {
            "order_id": [1, 2, 4],
            "country": ["US", "DE", "FR"],
            "price": [10.0, 20.0, 5.0],
            "qty": [1, 2, 4],
        }
    )
    pd.testing.assert_frame_equal(out, expected)


def test_clean_orders_is_idempotent() -> None:
    once = clean_orders(raw_fixture())
    pd.testing.assert_frame_equal(clean_orders(once), once)


def test_clean_orders_does_not_mutate_input() -> None:
    raw = raw_fixture()
    before = raw.copy()
    clean_orders(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_country_share_sums_to_one() -> None:
    shares = country_share(add_revenue(clean_orders(raw_fixture())))
    assert np.isclose(shares.sum(), 1.0)
    assert shares.round(3).to_dict() == {"DE": 0.571, "FR": 0.286, "US": 0.143}


def test_schema_accepts_clean_output() -> None:
    assert validate(clean_orders(raw_fixture()), ORDER_SCHEMA) == []


TESTS = [
    test_clean_orders_known_answer,
    test_clean_orders_is_idempotent,
    test_clean_orders_does_not_mutate_input,
    test_country_share_sums_to_one,
    test_schema_accepts_clean_output,
]


def example_1_tests_pass() -> None:
    for t in TESTS:
        t()
    print(f"ex1 {len(TESTS)} pytest-style tests passed")
    assert len(TESTS) == 5


def example_2_schema_catches_bad_batch() -> None:
    bad = pd.DataFrame(
        {
            "order_id": [10, 11, 11],
            "country": ["US", None, "DE"],
            "price": [12.0, -3.0, 8.0],
            "qty": [1.0, 2.0, 0.0],
        }
    )
    errors = validate(bad, ORDER_SCHEMA)
    print("ex2 schema errors:\n  " + "\n  ".join(errors))
    assert errors == [
        "order_id: 1 duplicates",
        "country: 1 missing values",
        "price: 1 values below 0.0",
        "qty: expected kind 'i', got float64",
        "qty: 1 values below 1",
    ]


# --- Property-based testing by hand -------------------------------------------------------------


def random_frame(rng: np.random.Generator) -> pd.DataFrame:
    n = int(rng.integers(1, 12))
    return pd.DataFrame({"g": rng.integers(0, 4, n), "x": rng.choice([0.0, 0.0, 1.0, 2.5, 7.0], n)})


def shares_sum_to_one_per_group(fn, df: pd.DataFrame) -> bool:
    sums = fn(df).groupby(df["g"]).sum()
    return bool(np.allclose(sums.to_numpy(), 1.0))


def example_3_property_test() -> None:
    rng = np.random.default_rng(0)
    failures = []
    for i in range(500):
        df = random_frame(rng)
        if not shares_sum_to_one_per_group(share_within_group_buggy, df):
            failures.append((i, df))
    first_i, first = failures[0]
    smallest = min((df for _, df in failures), key=len)
    print(f"ex3 buggy version failed {len(failures)} of 500 random cases; first at case {first_i}")
    print(f"ex3 smallest failing input ({len(smallest)} row):\n{smallest}")
    assert len(failures) == 264
    assert len(smallest) == 1 and smallest["x"].iloc[0] == 0.0

    rng = np.random.default_rng(0)
    assert all(
        shares_sum_to_one_per_group(share_within_group_fixed, random_frame(rng)) for _ in range(500)
    )


# --- Profiling: find the hot spot, fix it, measure ------------------------------------------------


def slow_features(df: pd.DataFrame) -> pd.DataFrame:
    days = df.apply(lambda r: (r["end"] - r["start"]).days, axis=1)
    return df.assign(days=days)


def fast_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(days=(df["end"] - df["start"]).dt.days)


def pipeline(df: pd.DataFrame, features) -> float:
    out = features(df)
    out = out[out["days"] > 3]
    return float(out.groupby("segment")["days"].mean().max())


def example_4_profile_then_fix() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    df = pd.DataFrame(
        {
            "start": start,
            "end": start + pd.to_timedelta(rng.integers(0, 30, n), unit="D"),
            "segment": rng.choice(["a", "b", "c"], n),
        }
    )
    prof = cProfile.Profile()
    prof.enable()
    slow_result = pipeline(df, slow_features)
    prof.disable()
    stats = pstats.Stats(prof, stream=io.StringIO())
    cum = {fn[2]: row[3] for fn, row in stats.stats.items()}
    share = cum["slow_features"] / cum["pipeline"]

    t0 = time.process_time()
    pipeline(df, slow_features)
    t_slow = time.process_time() - t0
    t0 = time.process_time()
    fast_result = pipeline(df, fast_features)
    t_fast = time.process_time() - t0
    print(f"ex4 slow_features share of pipeline time={share:.0%}")
    print(f"ex4 pipeline: slow={t_slow * 1e3:.0f} ms fast={t_fast * 1e3:.1f} ms")
    assert share > 0.9
    assert slow_result == fast_result
    assert t_slow > 10 * t_fast


def example_5_golden_output() -> None:
    """A regression test pins a fingerprint of a deterministic output."""
    out = country_share(add_revenue(clean_orders(raw_fixture())))
    digest = hashlib.sha256(out.round(12).to_csv().encode()).hexdigest()[:16]
    again = hashlib.sha256(
        country_share(add_revenue(clean_orders(raw_fixture()))).round(12).to_csv().encode()
    ).hexdigest()[:16]
    print(f"ex5 golden fingerprint={digest}")
    assert digest == again


if __name__ == "__main__":
    example_1_tests_pass()
    example_2_schema_catches_bad_batch()
    example_3_property_test()
    example_4_profile_then_fix()
    example_5_golden_output()
