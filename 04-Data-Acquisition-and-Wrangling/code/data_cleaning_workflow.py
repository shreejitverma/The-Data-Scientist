"""Numbers quoted in 04-Data-Cleaning-Workflow.md.

A messy 1,000-row customer extract with known, injected problems is profiled and cleaned by a
pipeline of small logged steps. Run from this folder: python data_cleaning_workflow.py
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

N_CLEAN = 1_000


def make_raw(seed: int = 7) -> pd.DataFrame:
    """Build the raw extract, injecting each problem a known number of times."""
    rng = np.random.default_rng(seed)
    n = N_CLEAN
    df = pd.DataFrame(
        {
            "customer_id": np.arange(10_000, 10_000 + n),
            "state": rng.choice(["CA", "NY", "TX", "WA"], n, p=[0.4, 0.3, 0.2, 0.1]),
            "age": rng.integers(18, 80, n).astype(float),
            "height_cm": np.round(rng.normal(170, 9, n), 1),
            "spend": np.round(rng.gamma(2.0, 60.0, n), 2),
            "signup": pd.Timestamp("2023-01-01")
            + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        }
    )
    df["last_seen"] = df["signup"] + pd.to_timedelta(rng.integers(0, 300, n), unit="D")

    idx = rng.permutation(n)
    take = iter(np.split(idx, np.cumsum([30, 40, 8, 25, 6]))[:-1])
    variants = {"CA": ["ca", "Calif.", " California"], "NY": ["ny", "New York "]}
    i = next(take)  # 30 messy state labels
    df.loc[i, "state"] = [rng.choice(variants.get(s, [s.lower()])) for s in df.loc[i, "state"]]
    i = next(take)  # 40 heights recorded in inches
    df.loc[i, "height_cm"] = np.round(df.loc[i, "height_cm"] / 2.54, 1)
    i = next(take)  # 8 impossible ages
    df.loc[i, "age"] = rng.choice([-1.0, 0.0, 999.0, 150.0], len(i))
    i = next(take)  # 25 missing ages
    df.loc[i, "age"] = np.nan
    i = next(take)  # 6 rows whose last_seen precedes signup (swapped at the source)
    df.loc[i, ["signup", "last_seen"]] = df.loc[
        i, ["last_seen", "signup"]
    ].to_numpy() - np.timedelta64(1, "D")

    # Spend arrives as formatted text, with sentinels.
    spend_text = df["spend"].map(lambda x: f"${x:,.2f}").astype(object)
    na_rows = rng.choice(idx[109:], 12, replace=False)
    spend_text[na_rows] = "N/A"
    df["spend"] = spend_text

    # 20 exact duplicate rows (a re-sent batch) and 5 conflicting re-registrations, copied from
    # rows without injected problems so that every problem count below is exact.
    pool = df.drop(index=np.r_[idx[:109], na_rows])
    exact = pool.sample(20, random_state=1)
    conflict = pool.drop(exact.index).sample(5, random_state=2).copy()
    conflict["state"] = "TX"
    conflict["last_seen"] = conflict["last_seen"] + pd.Timedelta(days=30)
    raw = pd.concat([df, exact, conflict], ignore_index=True)
    return raw.sample(frac=1, random_state=3).reset_index(drop=True)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: the first look before touching anything."""
    rows = []
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "n_null": int(s.isna().sum()),
                "n_unique": int(s.nunique()),
                "min": s.min() if numeric else None,
                "max": s.max() if numeric else None,
                "top": s.value_counts().index[0],
            }
        )
    return pd.DataFrame(rows).set_index("column")


@dataclass
class CleaningLog:
    entries: list[dict] = field(default_factory=list)

    def record(self, step: str, rows: int, decision: str) -> None:
        self.entries.append({"step": step, "rows_affected": rows, "decision": decision})


STATE_MAP = {"CA": "CA", "CALIF.": "CA", "CALIFORNIA": "CA", "NY": "NY", "NEW YORK": "NY"}
STATE_MAP |= {"TX": "TX", "WA": "WA"}


def clean(raw: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = raw.copy()  # never mutate the raw frame

    n = df.duplicated().sum()
    df = df.drop_duplicates()
    log.record("exact duplicates", int(n), "dropped; identical re-sent rows")

    spend = df["spend"].replace("N/A", pd.NA)
    df["spend"] = pd.to_numeric(spend.str.replace(r"[$,]", "", regex=True), errors="raise")
    log.record("spend to numeric", int(spend.isna().sum()), "'N/A' kept as missing, not 0")

    key = df["state"].str.strip().str.upper()
    unknown = sorted(set(key) - set(STATE_MAP))
    assert not unknown, f"unmapped state labels: {unknown}"  # fail loudly on new variants
    changed = int((key.map(STATE_MAP) != df["state"]).sum())
    df["state"] = key.map(STATE_MAP)
    log.record("state labels", changed, "mapped variants with an explicit dictionary")

    inches = df["height_cm"] < 100
    df.loc[inches, "height_cm"] = (df.loc[inches, "height_cm"] * 2.54).round(1)
    log.record("height units", int(inches.sum()), "values under 100 are inches; converted")

    bad_age = ~df["age"].between(16, 110) & df["age"].notna()
    df.loc[bad_age, "age"] = np.nan
    log.record("age range", int(bad_age.sum()), "outside 16-110 set to missing, flagged")

    swapped = df["last_seen"] < df["signup"]
    df.loc[swapped, ["signup", "last_seen"]] = df.loc[swapped, ["last_seen", "signup"]].to_numpy()
    log.record("date order", int(swapped.sum()), "last_seen before signup: swapped back")

    dup_key = df["customer_id"].duplicated(keep=False)
    n_conflict = int(df.loc[dup_key, "customer_id"].nunique())
    df = df.sort_values("last_seen").drop_duplicates("customer_id", keep="last")
    log.record("conflicting ids", n_conflict, "kept the most recent record per customer_id")

    return df.sort_values("customer_id").reset_index(drop=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    raw = make_raw()
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = Path(tmp) / "customers_raw.parquet"
        raw.to_parquet(raw_path, index=False)
        digest_before = sha256(raw_path)

        raw_in = pd.read_parquet(raw_path)
        prof = profile(raw_in)
        print("profile of raw extract\n", prof.to_string())
        log = CleaningLog()
        clean_df = clean(raw_in, log)
        clean_df.to_parquet(Path(tmp) / "customers_clean.parquet", index=False)
        digest_after = sha256(raw_path)

    log_df = pd.DataFrame(log.entries)
    print(log_df.to_string(index=False))
    unchanged = digest_before == digest_after
    print(f"rows raw={len(raw)} clean={len(clean_df)} raw file unchanged={unchanged}")

    # Profile findings that motivate each step.
    assert len(raw) == 1_025
    assert prof.loc["spend", "dtype"] == "str"  # numbers hidden in text
    assert prof.loc["spend", "top"] == "N/A"  # the most common "amount" is a sentinel
    assert prof.loc["height_cm", "min"] == 58.8
    assert prof.loc["state", "n_unique"] == 11
    assert prof.loc["age", "min"] == -1 and prof.loc["age", "max"] == 999
    assert prof.loc["height_cm", "min"] < 100  # inches hiding among centimeters
    assert prof.loc["customer_id", "n_unique"] == 1_000  # 1,025 rows, 1,000 ids

    # The log recovers every injected problem.
    affected = dict(zip(log_df["step"], log_df["rows_affected"], strict=True))
    assert affected == {
        "exact duplicates": 20,
        "spend to numeric": 12,
        "state labels": 30,
        "height units": 40,
        "age range": 8,
        "date order": 6,
        "conflicting ids": 5,
    }
    assert len(clean_df) == N_CLEAN and clean_df["customer_id"].is_unique
    assert set(clean_df["state"]) == {"CA", "NY", "TX", "WA"}
    assert clean_df["height_cm"].between(130, 210).all()
    assert clean_df["age"].isna().sum() == 33  # 25 missing + 8 invalid
    assert (clean_df["last_seen"] >= clean_df["signup"]).all()
    assert str(clean_df["spend"].dtype) == "float64" and clean_df["spend"].isna().sum() == 12
    assert digest_before == digest_after

    # The alternative decision: treating "N/A" spend as 0 drags the mean down by 1.2 percent.
    as_zero = clean_df["spend"].fillna(0).mean()
    drop_pct = 1 - as_zero / clean_df["spend"].mean()
    print(f"mean spend: N/A as missing={clean_df['spend'].mean():.2f} as zero={as_zero:.2f}")
    assert round(drop_pct, 3) == 0.012
    assert (round(clean_df["spend"].mean(), 2), round(as_zero, 2)) == (119.61, 118.17)


if __name__ == "__main__":
    main()
