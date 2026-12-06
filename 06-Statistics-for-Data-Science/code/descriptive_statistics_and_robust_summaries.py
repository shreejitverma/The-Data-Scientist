"""Numbers quoted in 01-Descriptive-Statistics-and-Robust-Summaries.md.

Run from this folder: python descriptive_statistics_and_robust_summaries.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.weightstats import DescrStatsW

SALARIES = np.array([42, 45, 48, 50, 52, 55, 58, 60, 65, 1200], dtype=float)  # thousands


def example_1_one_outlier() -> None:
    """Ten salaries, one of them the founder's: which summaries survive?"""
    x = SALARIES
    mean, median = x.mean(), np.median(x)
    trim10 = stats.trim_mean(x, 0.1)
    sd = x.std(ddof=1)
    mad_raw = stats.median_abs_deviation(x)
    mad = stats.median_abs_deviation(x, scale="normal")
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    print(f"ex1 mean={mean:.1f} median={median:.1f} trim10={trim10:.2f}")
    print(f"ex1 sd={sd:.1f} mad_raw={mad_raw:.1f} mad_normal={mad:.2f} iqr={iqr:.2f}")

    body = x[:-1]
    print(f"ex1 without outlier mean={body.mean():.2f} sd={body.std(ddof=1):.2f}")
    assert round(mean, 1) == 167.5 and median == 53.5
    assert round(trim10, 2) == 54.12
    assert round(sd, 1) == 362.9
    assert mad_raw == 6.0 and round(mad, 2) == 8.90
    assert iqr == 11.0
    assert np.median(body) == 52.0
    assert 3 < mean / body.mean() < 3.5 and 45 < sd / body.std(ddof=1) < 50
    assert round(body.mean(), 2) == 52.78 and round(body.std(ddof=1), 2) == 7.43

    z75 = stats.norm.ppf(0.75)
    print(f"ex1 normal data: MAD={z75:.4f} sigma, 1/MAD={1 / z75:.4f}, IQR={2 * z75:.3f} sigma")
    assert round(z75, 4) == 0.6745 and round(1 / z75, 4) == 1.4826 and round(2 * z75, 3) == 1.349

    ddof_gap = x.std(ddof=1) / x.std(ddof=0) - 1
    print(f"ex1 n={len(x)}: ddof=1 sd exceeds ddof=0 sd by {ddof_gap:.1%}")
    assert np.isclose(ddof_gap, np.sqrt(10 / 9) - 1) and round(ddof_gap, 3) == 0.054

    # Breakdown: push the outlier to infinity, the mean follows, the median does not move.
    y = x.copy()
    y[-1] = 1e9
    assert np.median(y) == median and y.mean() > 1e7


def example_2_efficiency(reps: int = 20_000, n: int = 100, seed: int = 1) -> None:
    """Sampling variance of mean, median, 10% trimmed mean on clean and contaminated data."""
    rng = np.random.default_rng(seed)
    clean = rng.normal(size=(reps, n))
    contaminated = clean.copy()
    mask = rng.random((reps, n)) < 0.05
    contaminated[mask] = rng.normal(scale=10, size=mask.sum())

    def variances(data: np.ndarray) -> dict[str, float]:
        return {
            "mean": data.mean(axis=1).var(),
            "median": np.median(data, axis=1).var(),
            "trim10": stats.trim_mean(data, 0.1, axis=1).var(),
        }

    v_clean, v_cont = variances(clean), variances(contaminated)
    eff_median_clean = v_clean["mean"] / v_clean["median"]
    eff_trim_clean = v_clean["mean"] / v_clean["trim10"]
    eff_median_cont = v_cont["mean"] / v_cont["median"]
    eff_trim_cont = v_cont["mean"] / v_cont["trim10"]
    print(f"ex2 clean: eff(median)={eff_median_clean:.2f} eff(trim10)={eff_trim_clean:.2f}")
    print(f"ex2 5% contaminated: eff(median)={eff_median_cont:.2f} eff(trim10)={eff_trim_cont:.2f}")
    print(f"ex2 theory eff(median)=2/pi={2 / np.pi:.3f}, extra data needed={np.pi / 2 - 1:.0%}")
    assert round(np.pi / 2 - 1, 2) == 0.57
    assert abs(eff_median_clean - 2 / np.pi) < 0.03
    assert round(eff_median_clean, 2) == 0.65 and round(eff_trim_clean, 2) == 0.95
    assert round(eff_median_cont, 2) == 3.49 and round(eff_trim_cont, 2) == 4.76


def example_3_percentile_definitions() -> None:
    """The same 90th percentile of ten numbers under five common definitions."""
    x = np.arange(1, 11, dtype=float)
    methods = {
        "inverted_cdf": "type 1",
        "hazen": "type 5",
        "weibull": "type 6, Excel PERCENTILE.EXC",
        "linear": "type 7, numpy/pandas/Excel PERCENTILE.INC",
        "median_unbiased": "type 8, Hyndman-Fan recommended",
    }
    vals = {m: float(np.percentile(x, 90, method=m)) for m in methods}
    for m, label in methods.items():
        print(f"ex3 p90 {m:16s} ({label}) = {vals[m]:.3f}")
    assert vals == {
        "inverted_cdf": 9.0,
        "hazen": 9.5,
        "weibull": 9.9,
        "linear": 9.1,
        "median_unbiased": vals["median_unbiased"],
    }
    assert round(vals["median_unbiased"], 3) == 9.633
    assert pd.Series(x).quantile(0.9) == vals["linear"]


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Smallest x whose cumulative weight share reaches q (inverted-CDF definition)."""
    order = np.argsort(x)
    xs, ws = x[order], w[order]
    cum = np.cumsum(ws) / ws.sum()
    return float(xs[np.searchsorted(cum, q)])


def example_4_weighted() -> None:
    """Average order value per region versus per order; weighted median."""
    regions = pd.DataFrame(
        {"region": ["North", "South", "West"], "aov": [80.0, 40.0, 120.0], "orders": [900, 90, 10]}
    )
    unweighted = regions["aov"].mean()
    weighted = np.average(regions["aov"], weights=regions["orders"])
    w_median = weighted_quantile(regions["aov"].to_numpy(), regions["orders"].to_numpy(), 0.5)
    d = DescrStatsW(regions["aov"], weights=regions["orders"], ddof=1)
    print(f"ex4 mean of region AOVs={unweighted:.2f} order-weighted mean={weighted:.2f}")
    print(f"ex4 weighted median={w_median:.0f} weighted sd={d.std:.2f}")
    assert unweighted == 80.0 and round(weighted, 2) == 76.80
    assert w_median == 80.0
    assert np.isclose(d.mean, weighted)
    assert round(d.std, 2) == 12.24


def example_5_ratios_and_growth() -> None:
    """Mean of ratios vs ratio of means; arithmetic vs geometric mean of growth."""
    clicks = np.array([1, 2, 90])
    views = np.array([2, 10, 1000])
    mean_of_ratios = np.mean(clicks / views)
    ratio_of_means = clicks.sum() / views.sum()
    print(f"ex5 CTR mean of ratios={mean_of_ratios:.4f} ratio of sums={ratio_of_means:.4f}")
    assert round(mean_of_ratios, 4) == 0.2633 and round(ratio_of_means, 4) == 0.0919

    growth = np.array([0.5, -0.5])
    arith = growth.mean()
    geo = stats.gmean(1 + growth) - 1
    print(f"ex5 growth +50% then -50%: arithmetic={arith:.3f} geometric={geo:.4f}")
    assert arith == 0.0 and round(geo, 4) == -0.1340

    speeds = np.array([60.0, 30.0])
    harmonic = stats.hmean(speeds)
    print(f"ex5 round trip at 60 and 30 km/h: average speed={harmonic:.1f}")
    assert harmonic == 40.0


def example_6_shape(seed: int = 7) -> None:
    """Skewness and excess kurtosis of a lognormal sample, and how the sample kurtosis wanders."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(mean=3.0, sigma=0.8, size=5_000)
    skew = stats.skew(x)
    kurt = stats.kurtosis(x)  # excess (Fisher) by default
    s2 = 0.8**2
    true_skew = (np.exp(s2) + 2) * np.sqrt(np.exp(s2) - 1)
    print(f"ex6 lognormal: mean={x.mean():.1f} median={np.median(x):.1f} skew={skew:.2f}")
    print(f"ex6 true skew={true_skew:.2f} excess kurtosis={kurt:.1f}")
    assert round(x.mean(), 1) == 27.2 and round(np.median(x), 1) == 19.6
    assert round(true_skew, 2) == 3.69
    assert round(skew, 2) == 3.85 and round(kurt, 1) == 36.4
    log_skew = stats.skew(np.log(x))
    print(f"ex6 skew after log={log_skew:.3f}")
    assert round(log_skew, 3) == 0.029

    kurts = [stats.kurtosis(rng.lognormal(3.0, 0.8, 5_000)) for _ in range(10)]
    print(f"ex6 excess kurtosis over 10 samples: min={min(kurts):.1f} max={max(kurts):.1f}")
    assert round(min(kurts), 1) == 13.5 and round(max(kurts), 1) == 29.4


if __name__ == "__main__":
    example_1_one_outlier()
    example_2_efficiency()
    example_3_percentile_definitions()
    example_4_weighted()
    example_5_ratios_and_growth()
    example_6_shape()
