"""Numbers quoted in 03-Product-Sense-and-Analytical-Case-Framework.md.

Run from this folder: python product_sense_and_analytical_case_framework.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def lognormal_from_80(lo: float, hi: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draws whose 10th and 90th percentiles are lo and hi."""
    mu = (np.log(lo) + np.log(hi)) / 2
    sigma = (np.log(hi) - np.log(lo)) / (2 * stats.norm.ppf(0.9))
    return rng.lognormal(mu, sigma, size)


def example_1_fermi() -> None:
    """Daily ride-hailing trips in a metro area of 8 million people."""
    rng = np.random.default_rng(0)
    n = 200_000
    factors = {
        "population": (8e6, 8e6),
        "share of adults (age 18+)": (0.75, 0.80),
        "share of adults who use ride-hailing monthly": (0.10, 0.30),
        "trips per monthly user per month": (2.0, 6.0),
    }
    point = 1.0
    draws = np.ones(n)
    gmeans = []
    for lo, hi in factors.values():
        gmeans.append(np.sqrt(lo * hi))  # geometric mean of the range
        point *= gmeans[-1]
        draws *= hi if lo == hi else lognormal_from_80(lo, hi, n, rng)
    g_pop, g_adult, g_user, g_trips = gmeans
    print(f"ex1 geometric means={g_pop:,.0f}, {g_adult:.3f}, {g_user:.3f}, {g_trips:.2f}")
    assert round(g_pop) == 8_000_000 and (round(g_adult, 3), round(g_user, 3)) == (0.775, 0.173)
    assert round(g_trips, 2) == 3.46
    per_day = draws / 30
    point /= 30
    p10, p50, p90 = np.percentile(per_day, [10, 50, 90])
    print(f"ex1 point estimate (geometric means)={point:,.0f} trips per day")
    print(f"ex1 Monte Carlo median={p50:,.0f}, 80% interval {p10:,.0f} to {p90:,.0f}")
    assert round(point, -3) == 124_000
    assert (round(p10, -3), round(p90, -3)) == (57_000, 269_000)
    assert abs(p50 / point - 1) < 0.02 and round(p50) == 124_107
    width = p90 / p10
    single_widths = [hi / lo for lo, hi in factors.values() if hi > lo]
    print(f"ex1 80% interval ratio={width:.1f}; factor ratios={np.round(single_widths, 2)}")
    assert width < np.prod(single_widths)  # errors partly cancel in log space
    assert round(width, 1) == 4.7 and round(float(np.prod(single_widths)), 1) == 9.6


def example_2_opportunity_sizing() -> None:
    """How much does fixing one funnel step move revenue?"""
    visitors = 1_000_000  # per month
    steps = {"view product": 0.60, "add to cart": 0.25, "start checkout": 0.55, "pay": 0.70}
    aov = 60.0
    base_conv = np.prod(list(steps.values()))
    base_rev = visitors * base_conv * aov
    print(f"ex2 baseline conversion={base_conv:.5f} monthly revenue={base_rev:,.0f}")
    assert np.isclose(base_conv, 0.05775) and round(base_rev) == 3_465_000
    # A payment fix lifts "pay" from 70 to 77 percent (10 percent relative).
    new = dict(steps, pay=0.77)
    gain = visitors * np.prod(list(new.values())) * aov - base_rev
    print(f"ex2 payment fix: +{gain:,.0f} per month (+{gain / base_rev:.0%})")
    assert round(gain) == 346_500
    # Any 10 percent relative lift at any single step gives the same 10 percent revenue gain.
    for s in steps:
        alt = dict(steps, **{s: steps[s] * 1.1})
        assert np.isclose(np.prod(list(alt.values())) / base_conv, 1.1)


def example_3_launch_decision() -> None:
    """Engagement up, revenue down: expected value and the probability of a net gain."""
    users = 2_000_000
    # Experiment estimates per user per month, with standard errors.
    eng_lift, eng_se = 0.020, 0.006  # +2.0% sessions per user
    rev_lift, rev_se = -0.05, 0.03  # -$0.05 direct revenue per user-month
    value_per_pct = (
        0.05  # long-run dollars per user-month for each +1% sessions (from a past study)
    )
    net_mean = 100 * eng_lift * value_per_pct + rev_lift
    net_se = np.hypot(100 * eng_se * value_per_pct, rev_se)
    p_positive = 1 - stats.norm.cdf(0, net_mean, net_se)
    annual = net_mean * users * 12
    print(f"ex3 net value per user-month={net_mean:.3f} (se {net_se:.4f})")
    print(f"ex3 P(net > 0)={p_positive:.3f} expected annual value={annual:,.0f}")
    assert np.isclose(net_mean, 0.05) and round(net_se, 4) == 0.0424
    assert round(p_positive, 3) == 0.881 and round(annual) == 1_200_000
    breakeven = -rev_lift / (100 * eng_lift)
    print(f"ex3 break-even value of +1% sessions={breakeven:.3f} dollars per user-month")
    assert np.isclose(breakeven, 0.025)
    for v in (0.02, 0.10):
        m = 100 * eng_lift * v + rev_lift
        se = np.hypot(100 * eng_se * v, rev_se)
        p = 1 - stats.norm.cdf(0, m, se)
        print(f"ex3 if +1% sessions is worth {v:.2f}: net={m:+.3f}, P(net > 0)={p:.3f}")
    m_lo = 100 * eng_lift * 0.02 + rev_lift
    m_hi = 100 * eng_lift * 0.10 + rev_lift
    assert np.isclose(m_lo, -0.01) and np.isclose(m_hi, 0.15)
    probs = [
        1 - stats.norm.cdf(0, 100 * eng_lift * v + rev_lift, np.hypot(100 * eng_se * v, rev_se))
        for v in (0.02, 0.10)
    ]
    assert [round(p, 3) for p in probs] == [0.378, 0.987]


if __name__ == "__main__":
    example_1_fermi()
    example_2_opportunity_sizing()
    example_3_launch_decision()
