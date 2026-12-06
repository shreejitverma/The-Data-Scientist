"""Numbers quoted in 03-Metrics-for-Experiments-Guardrails-and-OEC.md.

Run from this folder: python metrics_for_experiments_guardrails_and_oec.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)


def simulate_users(rng: np.random.Generator, n: int, shape: tuple[int, ...] = ()):
    """Pageviews and clicks per user; click propensity varies a lot between users."""
    views = 1 + rng.poisson(9, size=(*shape, n))
    ctr = rng.beta(0.5, 4.5, size=(*shape, n))
    return views, rng.binomial(views, ctr)


def ratio_delta_var(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """Delta-method variance of sum(x)/sum(y) when units (rows of x, y) are iid."""
    n = x.shape[axis]
    mx, my = x.mean(axis=axis), y.mean(axis=axis)
    vx, vy = x.var(axis=axis, ddof=1), y.var(axis=axis, ddof=1)
    cxy = ((x - np.expand_dims(mx, axis)) * (y - np.expand_dims(my, axis))).sum(axis=axis) / (n - 1)
    r = mx / my
    return (vx - 2 * r * cxy + r**2 * vy) / (n * my**2)


def example_1_delta_method_se() -> None:
    """Standard error of click-through rate (clicks / views) with users as the unit."""
    rng = np.random.default_rng(3)
    n = 5_000
    views, clicks = simulate_users(rng, n)
    ctr = clicks.sum() / views.sum()
    se_delta = np.sqrt(ratio_delta_var(clicks, views))
    se_naive = np.sqrt(ctr * (1 - ctr) / views.sum())
    boot = np.empty(2_000)
    for b in range(boot.size):
        idx = rng.integers(0, n, n)
        boot[b] = clicks[idx].sum() / views[idx].sum()
    se_boot = boot.std(ddof=1)
    # Ground truth: the spread of the estimate over many fresh experiments of the same size.
    v_rep, c_rep = simulate_users(np.random.default_rng(4), n, shape=(2_000,))
    se_true = (c_rep.sum(axis=1) / v_rep.sum(axis=1)).std(ddof=1)
    print(f"ex1 ctr={ctr:.4f} views={views.sum():,}")
    print(
        f"ex1 se naive={se_naive:.5f} delta={se_delta:.5f} bootstrap={se_boot:.5f} "
        f"true={se_true:.5f} ratio delta/naive={se_delta / se_naive:.2f}"
    )
    assert round(ctr, 4) == 0.1002 and views.sum() == 49_668
    assert abs(se_delta / se_true - 1) < 0.06 and abs(se_boot / se_true - 1) < 0.06
    assert round(se_naive, 5) == 0.00135 and round(se_delta, 5) == 0.00217
    assert round(se_boot, 5) == 0.00216 and round(se_true, 5) == 0.00221
    assert round(se_delta / se_naive, 2) == 1.61
    assert round(1 - se_naive / se_delta, 2) == 0.38  # intervals 38 percent too narrow
    assert abs(se_delta / se_true - 1) < 0.03 and abs(se_boot / se_true - 1) < 0.03


def example_2_aa_coverage() -> None:
    """Coverage of 95 percent intervals for the CTR difference across 2,000 A/A tests."""
    rng = np.random.default_rng(5)
    n, sims = 2_000, 2_000
    v, c = simulate_users(rng, n, shape=(2, sims))
    r = c.sum(axis=2) / v.sum(axis=2)
    diff = r[1] - r[0]
    se_delta = np.sqrt(ratio_delta_var(c[0], v[0]) + ratio_delta_var(c[1], v[1]))
    se_naive = np.sqrt((r * (1 - r) / v.sum(axis=2)).sum(axis=0))
    cover_delta = np.mean(np.abs(diff) < Z * se_delta)
    cover_naive = np.mean(np.abs(diff) < Z * se_naive)
    print(f"ex2 95% CI coverage: delta method={cover_delta:.4f} naive binomial={cover_naive:.4f}")
    assert abs(cover_delta - 0.95) < 0.015
    assert round(cover_delta, 4) == 0.9545 and round(cover_naive, 4) == 0.7755
    assert round(1 - cover_naive, 2) == 0.22


def example_3_metric_sensitivity() -> None:
    """Conversion versus revenue per user, and the effect of capping revenue."""
    rng = np.random.default_rng(6)
    n = 1_000_000
    buy = rng.random(n) < 0.03
    revenue = np.where(buy, rng.lognormal(3.5, 1.2, n), 0.0)
    cv_conv = np.sqrt(0.03 * 0.97) / 0.03
    cv_rev = revenue.std() / revenue.mean()
    cap = np.quantile(revenue[buy], 0.99)
    capped = np.minimum(revenue, cap)
    cv_cap = capped.std() / capped.mean()
    print(f"ex3 CV conversion={cv_conv:.2f} revenue={cv_rev:.2f} capped revenue={cv_cap:.2f}")
    print(f"ex3 n ratio revenue/conversion={(cv_rev / cv_conv) ** 2:.1f}")
    saved = 1 - (cv_cap / cv_rev) ** 2
    print(f"ex3 cap at purchaser p99={cap:.0f}; n saved by capping={saved:.0%}")
    assert round(cv_conv, 2) == 5.69
    assert round(cv_rev, 2) == 11.74 and round(cv_cap, 2) == 9.74 and round(cap) == 523
    assert round((cv_rev / cv_conv) ** 2, 1) == 4.3
    assert round(saved, 2) == 0.31


def example_4_guardrail_false_alarms() -> None:
    """Ten independent guardrails, each tested at 5 percent, on a harmless change."""
    k = 10
    any_alarm = 1 - 0.95**k
    bonferroni = 1 - (1 - 0.05 / k) ** k
    rng = np.random.default_rng(7)
    z = rng.standard_normal((100_000, k))
    sim = np.mean((np.abs(z) > Z).any(axis=1))
    print(f"ex4 P(any of {k} guardrails fires)={any_alarm:.3f} simulated={sim:.3f}")
    print(f"ex4 with Bonferroni alpha/{k}: {bonferroni:.4f}")
    assert round(any_alarm, 3) == 0.401 and abs(sim - any_alarm) < 0.005
    assert round(bonferroni, 3) == 0.049


if __name__ == "__main__":
    example_1_delta_method_se()
    example_2_aa_coverage()
    example_3_metric_sensitivity()
    example_4_guardrail_false_alarms()
