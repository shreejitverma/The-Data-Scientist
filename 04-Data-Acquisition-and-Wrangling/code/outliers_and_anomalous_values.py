"""Numbers quoted in 06-Outliers-and-Anomalous-Values.md.

Run from this folder: python outliers_and_anomalous_values.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.mstats import winsorize


def z_flags(x: np.ndarray, k: float = 3.0) -> np.ndarray:
    return np.abs((x - x.mean()) / x.std(ddof=1)) > k


def robust_z(x: np.ndarray) -> np.ndarray:
    """Iglewicz-Hoaglin modified z-score: 0.6745 (x - median) / MAD."""
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 0.6745 * (x - med) / mad


def robust_flags(x: np.ndarray, k: float = 3.5) -> np.ndarray:
    return np.abs(robust_z(x)) > k


def iqr_flags(x: np.ndarray, k: float = 1.5) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def example_1_false_alarm_rates() -> None:
    """On clean normal data, how often does each rule flag a perfectly good value?"""
    x = np.random.default_rng(0).normal(size=1_000_000)
    rates = {
        "|z| > 3": z_flags(x).mean(),
        "|robust z| > 3.5": robust_flags(x).mean(),
        "IQR 1.5": iqr_flags(x).mean(),
        "IQR 3": iqr_flags(x, 3.0).mean(),
    }
    q3 = stats.norm.ppf(0.75)
    theory = {
        "|z| > 3": 2 * stats.norm.sf(3),
        "|robust z| > 3.5": 2 * stats.norm.sf(3.5 / 0.6745 * stats.norm.ppf(0.75)),
        "IQR 1.5": 2 * stats.norm.sf(q3 + 1.5 * 2 * q3),
        "IQR 3": 2 * stats.norm.sf(q3 + 3 * 2 * q3),
    }
    for k in rates:
        print(f"ex1 {k:17s} flagged {rates[k]:.4%} (theory {theory[k]:.4%})")
    print(f"ex1 IQR fences on N(0,1): +/-{q3 + 1.5 * 2 * q3:.3f} and +/-{q3 + 3 * 2 * q3:.3f}")
    assert round(theory["|z| > 3"], 4) == 0.0027
    assert round(theory["IQR 1.5"], 4) == 0.0070
    assert round(theory["|robust z| > 3.5"], 5) == 0.00047
    assert round(theory["IQR 3"] * 1e6, 1) == 2.3
    for k in rates:
        assert abs(rates[k] - theory[k]) < 0.0003
    assert [round(100 * v, 3) for v in rates.values()] == [0.271, 0.046, 0.697, 0.0]
    assert round(100 * rates["IQR 3"], 4) == 0.0001


def example_2_masking() -> None:
    """Three gross errors inflate the SD enough to hide themselves from the z-score."""
    rng = np.random.default_rng(1)
    x = np.r_[np.round(rng.normal(50, 5, 17), 1), [500.0, 510.0, 520.0]]
    z = (x - x.mean()) / x.std(ddof=1)
    rz = robust_z(x)
    print(f"ex2 mean={x.mean():.1f} sd={x.std(ddof=1):.1f} median={np.median(x):.1f}")
    print(f"ex2 z of the three errors={np.round(z[-3:], 2)} robust z={np.round(rz[-3:], 1)}")
    print(
        f"ex2 flagged: z>3 {z_flags(x).sum()}, robust {robust_flags(x).sum()}, "
        f"IQR {iqr_flags(x).sum()}"
    )
    assert z_flags(x).sum() == 0  # masking: no value exceeds |z| = 3
    assert robust_flags(x).sum() == 3
    assert iqr_flags(x).sum() == 4  # the IQR rule also flags one genuine low value
    assert round(x.mean(), 1) == 119.5 and round(np.median(x), 1) == 51.8
    assert [round(v, 2) for v in z[-3:]] == [2.26, 2.32, 2.38]
    assert round(x.std(ddof=1), 1) == 168.4

    # The largest possible |z| in a sample of n is (n - 1) / sqrt(n).
    bounds = {n: float((n - 1) / np.sqrt(n)) for n in (5, 10, 11, 20)}
    print(f"ex2 max possible |z| by n: { {n: round(b, 2) for n, b in bounds.items()} }")
    assert bounds[10] < 3 < bounds[11]  # with n <= 10, |z| > 3 can never fire
    assert round(bounds[20], 2) == 4.25


def example_3_skewed_data() -> None:
    """Genuine extremes in skewed data: rules built for symmetry over-flag; transform first."""
    rng = np.random.default_rng(2)
    income = rng.lognormal(mean=10.8, sigma=0.8, size=100_000)
    raw = iqr_flags(income).mean()
    logged = iqr_flags(np.log(income)).mean()
    print(f"ex3 lognormal incomes: IQR flags {raw:.2%} raw, {logged:.2%} after log")
    assert round(raw, 4) == 0.0624 and round(logged, 4) == 0.0070
    upper_only = (income > np.percentile(income, 75) + 1.5 * stats.iqr(income)).mean()
    assert upper_only == raw  # every flag is in the right tail


def example_4_winsorize_and_robust_summaries() -> None:
    rng = np.random.default_rng(3)
    clean = rng.normal(100, 15, 990)
    errors = rng.uniform(5_000, 10_000, 10)  # 1 percent gross errors (e.g. cents as dollars)
    x = np.r_[clean, errors]
    w = np.asarray(winsorize(x, limits=(0.01, 0.01)))
    summaries = {
        "mean": (clean.mean(), x.mean()),
        "median": (np.median(clean), np.median(x)),
        "10% trimmed mean": (stats.trim_mean(clean, 0.1), stats.trim_mean(x, 0.1)),
        "1% winsorized mean": (clean.mean(), w.mean()),
        "sd": (clean.std(ddof=1), x.std(ddof=1)),
        "MAD x 1.4826": (
            stats.median_abs_deviation(clean, scale="normal"),
            stats.median_abs_deviation(x, scale="normal"),
        ),
    }
    for k, (c, d) in summaries.items():
        print(f"ex4 {k:20s} clean={c:8.2f} contaminated={d:8.2f}")
    assert round(summaries["mean"][1], 1) == 173.7
    got = [round(d, 2) for _, d in summaries.values()]
    assert got == [173.67, 100.64, 100.91, 101.14, 737.28, 15.4]
    assert abs(summaries["median"][1] - summaries["median"][0]) < 1
    assert abs(summaries["10% trimmed mean"][1] - summaries["10% trimmed mean"][0]) < 1
    assert abs(summaries["1% winsorized mean"][1] - clean.mean()) < 2
    assert summaries["sd"][1] > 40 * summaries["sd"][0]
    assert abs(summaries["MAD x 1.4826"][1] - summaries["MAD x 1.4826"][0]) < 1


def example_5_error_or_genuine() -> None:
    """Statistics flag extremes; only a domain rule tells an error from a genuine bulk order."""
    rng = np.random.default_rng(4)
    n = 2_000
    qty = rng.integers(1, 6, n)
    price = np.round(rng.lognormal(2.8, 0.5, n), 2)
    kind = np.array(["ok"] * n, dtype=object)
    i = rng.choice(n, 30, replace=False)
    qty[i[15:30]] = rng.integers(150, 300, 15)  # genuine bulk orders
    kind[i[15:30]] = "bulk"
    amount = np.round(qty * price, 2)
    amount[i[:10]] = np.round(amount[i[:10]] * 100, 2)  # total entered in cents
    kind[i[:10]] = "cents"
    amount[i[10:15]] = -amount[i[10:15]]  # sign error
    kind[i[10:15]] = "negative"
    df = pd.DataFrame({"qty": qty, "price": price, "amount": amount, "kind": kind})

    pos = df["amount"].abs()
    df["stat_flag"] = np.abs(robust_z(np.log(pos).to_numpy())) > 3.5
    df["rule_negative"] = df["amount"] < 0
    expected = (df["qty"] * df["price"]).round(2)
    df["rule_mismatch"] = (df["amount"].abs() - expected).abs() > 0.01
    df["rule_cents"] = np.isclose(df["amount"], 100 * expected)
    caught = df.groupby("kind")[["stat_flag", "rule_negative", "rule_mismatch", "rule_cents"]]
    caught = caught.sum()
    print(f"ex5 flags by true kind\n{caught}")
    assert caught.loc["bulk", "stat_flag"] == 15 and caught.loc["cents", "stat_flag"] == 10
    assert caught.loc["ok", "stat_flag"] == 1  # robust z on log amounts rarely misfires
    assert caught.loc["bulk", "rule_mismatch"] == 0  # genuine: amount = qty x price holds
    assert caught.loc["cents", "rule_cents"] == 10 and caught.loc["negative", "rule_negative"] == 5
    assert caught.loc["ok"].drop("stat_flag").sum() == 0


if __name__ == "__main__":
    example_1_false_alarm_rates()
    example_2_masking()
    example_3_skewed_data()
    example_4_winsorize_and_robust_summaries()
    example_5_error_or_genuine()
