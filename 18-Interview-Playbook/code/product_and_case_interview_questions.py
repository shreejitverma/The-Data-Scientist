"""Numbers quoted in 04-Product-and-Case-Interview-Questions.md.

Run from this folder: python product_and_case_interview_questions.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def r(x: float, d: int) -> float:
    return round(float(x), d)


def c01_mix_shift() -> None:
    """Conversion fell from 4.0 to 3.6 percent: rate change or mix change?"""
    before = pd.DataFrame(
        {"sessions": [60_000, 40_000], "rate": [0.050, 0.025]}, index=["desktop", "mobile"]
    )
    after = pd.DataFrame(
        {"sessions": [42_000, 58_000], "rate": [0.050, 0.0258]}, index=["desktop", "mobile"]
    )
    total = lambda d: (d["sessions"] * d["rate"]).sum() / d["sessions"].sum()  # noqa: E731
    w0, w1 = (
        before["sessions"] / before["sessions"].sum(),
        after["sessions"] / after["sessions"].sum(),
    )
    mix = ((w1 - w0) * before["rate"]).sum()
    rate = (w1 * (after["rate"] - before["rate"])).sum()
    t0, t1 = total(before), total(after)
    print(
        f"c01 overall {t0:.4f} -> {t1:.4f} change={t1 - t0:+.4f}: mix={mix:+.4f} rate={rate:+.4f}"
    )
    assert r(t0, 4) == 0.0400 and r(t1, 4) == 0.0360
    assert r(mix, 4) == -0.0045 and r(rate, 4) == 0.0005 and np.isclose(mix + rate, t1 - t0)


def c03_launch_decision() -> None:
    """Checkout redesign: +2.0 percent conversion, -0.5 percent 90-day retention."""
    users, conv, order_value, orders_per_retained = 1_000_000, 0.05, 60.0, 3.0
    retention = 0.40
    base = users * conv * order_value * (1 + retention * orders_per_retained)
    new = users * conv * 1.02 * order_value * (1 + retention * 0.995 * orders_per_retained)
    print(f"c03 90-day revenue base={base:,.0f} new={new:,.0f} change={new / base - 1:+.2%}")
    assert round(base) == 6_600_000 and round(new) == 6_713_640 and r(new / base - 1, 4) == 0.0172

    def ratio(k: float) -> float:
        return 1.02 * (1 + retention * 0.995 * k) / (1 + retention * k)

    limit = 1.02 * 0.995 - 1
    ks = np.arange(0, 1001)
    breakeven_drop = 1 - (base / (users * conv * 1.02 * order_value) - 1) / (
        retention * orders_per_retained
    )
    print(
        f"c03 change as repeat orders grow -> {limit:+.2%} (never negative); "
        f"retention drop that flips it at 3 repeat orders={breakeven_drop:.1%}"
    )
    assert all(ratio(k) > 1 for k in ks) and np.all(np.diff([ratio(k) for k in ks]) < 0)
    assert r(limit, 4) == 0.0149 and r(breakeven_drop, 3) == 0.036


def c04_pricing_test_duration() -> None:
    """Detect a 3 percent relative drop in conversion (guardrail) at a 5 percent baseline."""
    p1 = 0.05
    p2 = p1 * 0.97
    za, zb = 1.96, 0.8416
    pbar = (p1 + p2) / 2
    n = (
        za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2 / (p1 - p2) ** 2
    daily_per_arm = 40_000 / 2
    days = math.ceil(n / daily_per_arm)
    weeks = math.ceil(days / 7)
    print(f"c04 n per arm={math.ceil(n):,} days at 20k/arm/day={days} -> run {weeks} full weeks")
    assert math.ceil(n) == 326_687 and days == 17 and weeks == 3


def c06_fermi_rideshare() -> None:
    """Daily ride-share trips in a city of 8 million."""
    adults = 8_000_000 * 0.8
    users = adults * 0.25
    trips_per_user_week = 1.5
    daily = users * trips_per_user_week / 7
    drivers_needed = daily / (2.5 * 8)  # 2.5 trips per hour, 8-hour shift
    print(f"c06 daily trips ~ {daily:,.0f}; full-time drivers ~ {drivers_needed:,.0f}")
    assert adults == 6_400_000 and users == 1_600_000
    assert round(daily, -3) == 343_000 and round(drivers_needed, -2) == 17_100


def c07_revenue_decomposition() -> None:
    """DAU +10 percent, revenue flat: decompose revenue = DAU x payer rate x ARPPU."""
    dau0, payer0, arppu0 = 1_000_000, 0.040, 12.0
    dau1, payer1, arppu1 = 1_100_000, 0.0368, 11.85
    rev0, rev1 = dau0 * payer0 * arppu0, dau1 * payer1 * arppu1
    logs = {
        "DAU": math.log(dau1 / dau0),
        "payer rate": math.log(payer1 / payer0),
        "ARPPU": math.log(arppu1 / arppu0),
    }
    print(f"c07 revenue {rev0:,.0f} -> {rev1:,.0f} ({rev1 / rev0 - 1:+.2%})")
    print("c07 log contributions " + ", ".join(f"{k}={v:+.3f}" for k, v in logs.items()))
    assert round(rev0) == 480_000 and round(rev1) == 479_688 and r(rev1 / rev0 - 1, 4) == -0.0007
    assert r(logs["DAU"], 3) == 0.095 and r(logs["payer rate"], 3) == -0.083
    assert r(logs["ARPPU"], 3) == -0.013


def c08_funnel() -> None:
    steps = ["visit", "search", "product view", "add to cart", "checkout", "purchase"]
    counts = np.array([100_000, 62_000, 40_000, 9_000, 5_400, 4_300])
    step_rate = counts[1:] / counts[:-1]
    for s, rate in zip(steps[1:], step_rate, strict=True):
        print(f"c08 {s:12s} step conversion={rate:.3f}")
    # Relative gain in purchases from a +10 percent relative improvement at each step is the same,
    # so prioritize by cost and feasibility; absolute drop-off is largest at visit -> search
    # and step conversion is lowest at view -> cart.
    drops = counts[:-1] - counts[1:]
    biggest = steps[int(np.argmax(drops)) + 1]
    print(f"c08 largest absolute drop is into '{biggest}' ({drops.max():,} users)")
    weakest = steps[int(np.argmin(step_rate)) + 1]
    print(f"c08 lowest step conversion is into '{weakest}' ({step_rate.min():.3f})")
    assert biggest == "search" and drops.max() == 38_000
    assert weakest == "add to cart" and r(step_rate[2], 3) == 0.225 and drops[2] == 31_000
    assert r(counts[-1] / counts[0], 3) == 0.043
    assert [r(x, 3) for x in step_rate] == [0.62, 0.645, 0.225, 0.6, 0.796]


def c11_srm() -> None:
    control, treatment = 50_600, 49_400
    res = stats.chisquare([control, treatment])
    print(f"c11 SRM chi2={res.statistic:.2f} p={res.pvalue:.5f}")
    assert r(res.statistic, 2) == 14.4 and r(res.pvalue, 5) == 0.00015


def c13_diff_in_diff() -> None:
    """Feature launched in one market only; weekly orders per store, before and after."""
    treated_before, treated_after = 410.0, 468.0
    control_before, control_after = 395.0, 431.0
    did = (treated_after - treated_before) - (control_after - control_before)
    print(f"c13 naive change={treated_after - treated_before:.0f}, DiD effect={did:.0f}")
    assert did == 22


def c14_retention_cohorts() -> None:
    weeks = np.arange(0, 9)
    cohorts = {
        "January": 0.20 + 0.80 * np.exp(-weeks / 1.5),
        "April": 0.28 + 0.72 * np.exp(-weeks / 1.5),
    }
    for name, curve in cohorts.items():
        print(f"c14 {name} week-8 retention={curve[-1]:.3f}")
    assert r(cohorts["January"][-1], 3) == 0.204 and r(cohorts["April"][-1], 3) == 0.283


def c15_discount() -> None:
    """A 20 percent discount raises conversion from 3.0 to 3.5 percent; price 50, unit cost 30."""
    visitors, price, cost = 100_000, 50.0, 30.0
    base_profit = visitors * 0.030 * (price - cost)
    disc_profit = visitors * 0.035 * (price * 0.8 - cost)
    base_rev, disc_rev = visitors * 0.030 * price, visitors * 0.035 * price * 0.8
    needed = 0.030 * (price - cost) / (price * 0.8 - cost)
    print(
        f"c15 revenue {base_rev:,.0f} -> {disc_rev:,.0f}; "
        f"profit {base_profit:,.0f} -> {disc_profit:,.0f}"
    )
    print(f"c15 conversion needed to break even on profit={needed:.3f}")
    got = [round(v) for v in (base_rev, disc_rev, base_profit, disc_profit)]
    assert got == [150_000, 140_000, 60_000, 35_000] and r(needed, 3) == 0.06


def c16_novelty(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    days = np.arange(28)
    true_lift = 0.01 + 0.04 * np.exp(-days / 5)  # novelty decays toward a 1 percent lift
    observed = true_lift + rng.normal(0, 0.004, 28)
    week1, week4 = observed[:7].mean(), observed[21:].mean()
    print(f"c16 mean daily lift week 1={week1:.3f}, week 4={week4:.3f}")
    assert r(week1, 3) == 0.035 and r(week4, 3) == 0.011


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("c") and name[1:3].isdigit():
            fn()
