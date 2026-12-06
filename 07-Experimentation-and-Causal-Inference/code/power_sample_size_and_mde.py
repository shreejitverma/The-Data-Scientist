"""Numbers quoted in 02-Power-Sample-Size-and-MDE.md.

Run from this folder: python power_sample_size_and_mde.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower, tt_ind_solve_power
from statsmodels.stats.proportion import proportion_effectsize

ALPHA, POWER = 0.05, 0.80
Z_A = stats.norm.ppf(1 - ALPHA / 2)
Z_B = stats.norm.ppf(POWER)


def n_per_arm_proportions(p1: float, p2: float, alpha: float = ALPHA, power: float = POWER):
    """Pooled variance under H0 for the critical value, unpooled under H1 for the power."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(num**2 / (p2 - p1) ** 2)


def power_two_proportions(p1: float, p2: float, n1: int, n2: int, alpha: float = ALPHA) -> float:
    za = stats.norm.ppf(1 - alpha / 2)
    pbar = (n1 * p1 + n2 * p2) / (n1 + n2)
    se0 = math.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n2))
    se1 = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = abs(p2 - p1)
    return float(stats.norm.cdf((d - za * se0) / se1) + stats.norm.cdf((-d - za * se0) / se1))


def simulated_power_proportions(p1, p2, n, sims=20_000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.binomial(n, p1, sims), rng.binomial(n, p2, sims)
    pool = (x1 + x2) / (2 * n)
    z = (x2 / n - x1 / n) / np.sqrt(pool * (1 - pool) * 2 / n)
    return float(np.mean(np.abs(z) > Z_A))


def example_1_conversion_sample_size() -> None:
    """Baseline 10 percent, detect a 5 percent relative lift (0.5 points)."""
    p1, p2 = 0.10, 0.105
    n = n_per_arm_proportions(p1, p2)
    n_rule = round(16 * p1 * (1 - p1) / (p2 - p1) ** 2)  # 2*(1.96+0.84)^2 ~ 15.7 ~ 16
    h = proportion_effectsize(p2, p1)
    n_sm = NormalIndPower().solve_power(effect_size=h, alpha=ALPHA, power=POWER)
    sim = simulated_power_proportions(p1, p2, n)
    mc_se = math.sqrt(POWER * (1 - POWER) / 20_000)
    print(f"ex1 n per arm={n:,} rule of 16={n_rule:,} statsmodels (Cohen h)={n_sm:,.0f}")
    print(f"ex1 analytic power={power_two_proportions(p1, p2, n, n):.4f} simulated={sim:.4f}")
    assert n == 57_763
    assert round(2 * (Z_A + Z_B) ** 2, 1) == 15.7 and round(Z_A + Z_B, 2) == 2.80
    assert round((n - n_rule) / n, 3) == 0.003
    assert round(mc_se, 4) == 0.0028
    assert n_rule == 57_600
    assert abs(n_sm - n) / n < 0.01 and abs(n_sm - 57_756) < 1
    assert abs(sim - POWER) < 3 * mc_se
    assert round(sim, 3) == 0.798

    # Halving the MDE quadruples the sample size.
    n_half = n_per_arm_proportions(p1, 0.1025)
    print(f"ex1 n for 2.5% relative lift={n_half:,} ratio={n_half / n:.2f}")
    assert round(n_half / n, 2) == 3.96 and n_half == 228_555


def example_2_continuous_metric() -> None:
    """Minutes per user: mean 10, sd 8, skewed (gamma). Detect +0.2 minutes (2 percent)."""
    mu, sd, delta = 10.0, 8.0, 0.2
    n = math.ceil(2 * (Z_A + Z_B) ** 2 * sd**2 / delta**2)
    n_sm = tt_ind_solve_power(effect_size=delta / sd, alpha=ALPHA, power=POWER)
    rng = np.random.default_rng(2)
    shape = (mu / sd) ** 2
    scale = sd**2 / mu
    sims, rejections = 1_000, 0
    for _ in range(10):
        c = rng.gamma(shape, scale, size=(sims // 10, n))
        t = rng.gamma(shape, scale, size=(sims // 10, n)) + delta  # additive shift
        se = np.sqrt(c.var(axis=1, ddof=1) / n + t.var(axis=1, ddof=1) / n)
        rejections += int(np.sum(np.abs((t.mean(axis=1) - c.mean(axis=1)) / se) > Z_A))
    sim = rejections / sims
    mc_se = math.sqrt(POWER * (1 - POWER) / sims)
    print(f"ex2 n per arm={n:,} statsmodels t={n_sm:,.0f} simulated power (gamma)={sim:.3f}")
    n_rounded = math.ceil(2 * 2.80**2 * sd**2 / delta**2)
    print(f"ex2 z quantiles={Z_A:.5f} + {Z_B:.5f}", end="; ")
    print(f"with the multiplier rounded to 2.80 n={n_rounded:,}")
    assert n == 25_117 and n_rounded == 25_088
    assert (round(Z_A, 5), round(Z_B, 5)) == (1.95996, 0.84162)
    assert abs(n_sm - n) < 1
    assert abs(sim - POWER) < 3 * mc_se
    assert round(sim, 3) == 0.795


def example_3_duration_and_mde() -> None:
    """10,000 eligible users per day, split 50/50."""
    daily = 10_000
    n = n_per_arm_proportions(0.10, 0.105)
    days = 2 * n / daily
    weeks = math.ceil(days / 7)
    per_arm = weeks * 7 * daily // 2
    mde_abs = (Z_A + Z_B) * math.sqrt(0.10 * 0.90 * 2 / per_arm)
    print(f"ex3 days needed={days:.1f} -> run {weeks} weeks, {per_arm:,} per arm")
    print(f"ex3 MDE at {weeks} weeks: {mde_abs:.4f} absolute, {mde_abs / 0.10:.1%} relative")
    assert round(days, 1) == 11.6 and weeks == 2 and per_arm == 70_000
    assert round(mde_abs, 4) == 0.0045 and round(mde_abs / 0.10, 3) == 0.045

    # MDE shrinks only with the square root of duration.
    mde_by_weeks = {
        w: (Z_A + Z_B) * math.sqrt(0.09 * 2 / (w * 7 * daily // 2)) / 0.10 for w in (1, 2, 4, 8)
    }
    shown = ", ".join(f"{w}w={m:.1%}" for w, m in mde_by_weeks.items())
    print(f"ex3 relative MDE by weeks: {shown}")
    assert round(mde_by_weeks[1], 3) == 0.064 and round(mde_by_weeks[4], 3) == 0.032
    assert round(mde_by_weeks[8], 3) == 0.022
    assert round(1 - 1 / math.sqrt(2), 2) == 0.29  # doubling duration cuts the MDE by 29 percent


def example_4_unequal_allocation() -> None:
    """Same 140,000 users, split 50/50 versus 10 percent treatment."""
    total, p1, p2 = 140_000, 0.10, 0.105
    p_even = power_two_proportions(p1, p2, total // 2, total // 2)
    p_skew = power_two_proportions(p1, p2, int(0.9 * total), int(0.1 * total))
    inflation = (1 / (0.5 * 0.5)) / (1 / (0.9 * 0.1))
    planned_total = 2 * n_per_arm_proportions(p1, p2)
    total_needed = math.ceil(planned_total / inflation)
    p_needed = power_two_proportions(
        p1, p2, int(0.9 * total_needed), total_needed - int(0.9 * total_needed)
    )
    print(f"ex4 power 50/50={p_even:.3f} power 90/10={p_skew:.3f}")
    print(f"ex4 variance factor 90/10 vs 50/50={1 / inflation:.2f}x")
    print(f"ex4 total needed at 90/10={total_needed:,} power there={p_needed:.3f}")
    assert round(p_even, 3) == 0.870 and round(p_skew, 3) == 0.464
    assert round(1 / inflation, 2) == 2.78 and round(1 / 0.09, 1) == 11.1
    assert math.isclose(1 / inflation, 25 / 9) and planned_total == 115_526
    assert total_needed == 320_906 and round(p_needed, 3) == 0.803

    # Many treatments sharing one control: the square-root rule n_control = sqrt(k) * n_treatment.
    k = 4
    best_share_control = math.sqrt(k) / (math.sqrt(k) + k)
    print(f"ex4 with {k} treatments the control should get {best_share_control:.0%} of traffic")
    assert round(best_share_control, 3) == 0.333


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    lifts = np.linspace(0, 0.10, 101)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n, ls in [(20_000, ":"), (57_763, "-"), (120_000, "--")]:
        pw = [power_two_proportions(0.10, 0.10 * (1 + lift), n, n) for lift in lifts]
        ax.plot(lifts * 100, pw, ls=ls, label=f"{n:,} per arm")
    ax.axhline(0.8, color="grey", lw=0.8)
    ax.axvline(5, color="grey", lw=0.8)
    ax.set(xlabel="True relative lift (percent), baseline 10%", ylabel="Power at alpha = 0.05")
    ax.set_title("Power curves: the planned n gives 80% power at a 5% lift")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_conversion_sample_size()
    example_2_continuous_metric()
    example_3_duration_and_mde()
    example_4_unequal_allocation()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "power-curves.png")
