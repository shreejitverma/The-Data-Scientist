"""Numbers quoted in 01-Metrics-Design-North-Star-and-Metric-Trees.md.

Run from this folder: python metrics_design_north_star_and_metric_trees.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def example_1_metric_tree() -> None:
    """Revenue = visitors x conversion x orders per buyer x average order value.

    Log changes add up exactly, so each driver's share of the total change is well defined.
    """
    before = dict(visitors=200_000, conversion=0.030, orders_per_buyer=1.25, aov=48.0)
    after = dict(visitors=230_000, conversion=0.027, orders_per_buyer=1.25, aov=50.0)
    rev_b = np.prod(list(before.values()))
    rev_a = np.prod(list(after.values()))
    total_log = np.log(rev_a / rev_b)
    print(f"ex1 revenue before={rev_b:,.0f} after={rev_a:,.0f} change={rev_a / rev_b - 1:+.2%}")
    assert round(rev_b) == 360_000 and round(rev_a) == 388_125
    assert round(rev_a / rev_b - 1, 4) == 0.0781
    shares = {}
    contributions = {}
    for k in before:
        lc = np.log(after[k] / before[k])
        contributions[k] = round(float(lc), 4)
        shares[k] = lc / total_log
        print(f"ex1 {k:17s} change={after[k] / before[k] - 1:+.1%} log contribution={lc:+.4f} "
              f"share of revenue change={shares[k]:+.0%}")  # fmt: skip
    assert np.isclose(sum(shares.values()), 1.0)
    assert round(shares["visitors"], 2) == 1.86 and round(shares["conversion"], 2) == -1.40
    assert round(shares["aov"], 2) == 0.54 and shares["orders_per_buyer"] == 0.0
    changes = {k: round(after[k] / before[k] - 1, 3) for k in before}
    assert changes == {"visitors": 0.15, "conversion": -0.1, "orders_per_buyer": 0.0, "aov": 0.042}
    assert contributions == {
        "visitors": 0.1398, "conversion": -0.1054, "orders_per_buyer": 0.0, "aov": 0.0408,
    }  # fmt: skip


def example_2_sensitivity() -> None:
    """Sample size per arm to detect a 1 percent relative lift depends on the metric's CV."""
    rng = np.random.default_rng(0)
    n = 200_000
    converted = rng.random(n) < 0.05
    order_value = np.where(converted, rng.lognormal(3.5, 1.2, n), 0.0)
    sessions = rng.poisson(rng.gamma(2.0, 2.0, n)) + 1
    cap = np.quantile(order_value[converted], 0.99)
    candidates = {
        "sessions per user": sessions.astype(float),
        "conversion rate": converted.astype(float),
        "revenue per user": order_value,
        "revenue per user, capped at p99": np.minimum(order_value, cap),
    }
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    required = {}
    cvs = {}
    for name, x in candidates.items():
        cv = x.std() / x.mean()
        n_arm = 2 * (z * cv / 0.01) ** 2
        required[name] = n_arm
        cvs[name] = round(float(cv), 2)
        print(f"ex2 {name:32s} CV={cv:5.2f} users per arm for a 1% lift={n_arm:,.0f}")
    assert required["sessions per user"] < required["conversion rate"]
    assert required["conversion rate"] < required["revenue per user"]
    ratio = required["revenue per user"] / required["revenue per user, capped at p99"]
    print(f"ex2 capping at p99 cuts the required sample by a factor of {ratio:.2f}")
    assert round(ratio, 2) == 1.27
    rounded = {k: round(v / 1e5) / 10 for k, v in required.items()}  # millions, 1 decimal
    assert rounded == {
        "sessions per user": 0.1,
        "conversion rate": 3.0,
        "revenue per user": 11.8,
        "revenue per user, capped at p99": 9.3,
    }
    assert round(required["sessions per user"], -3) == 76_000
    assert list(cvs.values()) == [0.69, 4.38, 8.68, 7.69]
    times = required["revenue per user"] / required["sessions per user"]
    print(f"ex2 revenue per user needs {times:.0f}x the users of sessions per user")
    assert round(times) == 157


def example_3_ratio_metrics() -> None:
    """Click-through rate: ratio of sums versus mean of per-user ratios."""
    df = pd.DataFrame(
        {
            "user": ["heavy", "light_1", "light_2", "light_3"],
            "impressions": [1_000, 10, 10, 10],
            "clicks": [10, 3, 2, 4],
        }
    )
    ratio_of_sums = df["clicks"].sum() / df["impressions"].sum()
    mean_of_ratios = (df["clicks"] / df["impressions"]).mean()
    print(f"ex3 CTR ratio of sums={ratio_of_sums:.4f} mean of per-user CTR={mean_of_ratios:.4f}")
    assert round(ratio_of_sums, 4) == 0.0184 and round(mean_of_ratios, 4) == 0.2275


def example_4_goodhart() -> None:
    """Optimizing a proxy: pick the top 1 percent of items by predicted clicks."""
    rng = np.random.default_rng(1)
    n = 100_000
    quality = rng.normal(size=n)  # what users actually value
    results = {}
    for bait_sd in (0.0, 0.5, 1.5):
        bait = rng.normal(0, bait_sd, n)  # clickbait raises clicks and lowers satisfaction
        clicks = quality + bait + rng.normal(0, 0.5, n)
        satisfaction = quality - 0.5 * bait
        corr = np.corrcoef(clicks, satisfaction)[0, 1]
        top = clicks >= np.quantile(clicks, 0.99)
        best_possible = np.sort(satisfaction)[-top.sum() :].mean()
        results[bait_sd] = (corr, satisfaction[top].mean(), best_possible)
        print(f"ex4 clickbait sd={bait_sd}: corr(clicks, satisfaction)={corr:.2f}")
        print(f"ex4   top-1% by clicks: mean satisfaction={satisfaction[top].mean():.2f}")
        print(f"ex4   best possible top-1% satisfaction={best_possible:.2f}")
    assert results[0.0][1] > results[0.5][1] > results[1.5][1]
    assert results[1.5][1] < 0.5 * results[0.0][1]
    assert [round(results[k][0], 2) for k in (0.0, 0.5, 1.5)] == [0.89, 0.69, -0.06]
    assert [round(results[k][1], 2) for k in (0.0, 0.5, 1.5)] == [2.39, 1.94, -0.18]
    assert [round(results[k][2], 2) for k in (0.0, 0.5, 1.5)] == [2.67, 2.74, 3.32]


if __name__ == "__main__":
    example_1_metric_tree()
    example_2_sensitivity()
    example_3_ratio_metrics()
    example_4_goodhart()
