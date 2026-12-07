"""Answers to 13-Experimentation-Problem-Set.md.

Run from this folder: python experimentation_problem_set.py

Each problem is one function that prints and asserts every number its solution quotes.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

Z975 = stats.norm.ppf(0.975)
Z80 = stats.norm.ppf(0.80)
Z90 = stats.norm.ppf(0.90)


def n_per_arm(p1: float, p2: float, power_z: float = Z80) -> int:
    pbar = (p1 + p2) / 2
    num = Z975 * math.sqrt(2 * pbar * (1 - pbar)) + power_z * math.sqrt(
        p1 * (1 - p1) + p2 * (1 - p2)
    )
    return math.ceil(num**2 / (p2 - p1) ** 2)


def p1_two_proportion() -> None:
    xc, nc, xt, nt = 4_800, 60_000, 5_040, 60_000
    pc, pt = xc / nc, xt / nt
    pool = (xc + xt) / (nc + nt)
    z = (pt - pc) / math.sqrt(pool * (1 - pool) * (1 / nc + 1 / nt))
    p = 2 * stats.norm.sf(abs(z))
    se = math.sqrt(pc * (1 - pc) / nc + pt * (1 - pt) / nt)
    lo, hi = pt - pc - Z975 * se, pt - pc + Z975 * se
    print(f"p1 rates {pc:.4f} {pt:.4f} z={z:.3f} p={p:.4f}")
    print(f"p1 ci=[{lo:.5f}, {hi:.5f}] lift={pt / pc - 1:.3f}")
    assert round(z, 2) == 2.53 and round(p, 4) == 0.0116
    assert round((xc + xt) / (nc + nt), 3) == 0.082
    assert (round(lo, 4), round(hi, 4)) == (0.0009, 0.0071) and round(pt / pc - 1, 3) == 0.05


def p2_sample_size() -> None:
    n80 = n_per_arm(0.03, 0.033)
    n90 = n_per_arm(0.03, 0.033, Z90)
    rule = 16 * 0.03 * 0.97 / 0.003**2
    print(f"p2 n per arm at 80% power={n80:,} at 90% power={n90:,} rule of 16={rule:,.0f}")
    assert n80 == 53_211 and n90 == 71_233 and round(rule) == 51_733
    assert round(n90 / n80, 2) == 1.34


def p3_mde_continuous() -> None:
    per_arm = 200_000  # 2 weeks x 200,000 users per week, split 50/50
    mde = (Z975 + Z80) * 15 * math.sqrt(2 / per_arm)
    print(f"p3 MDE=${mde:.4f} = {mde / 2:.2%} of the $2 mean")
    assert round(mde, 3) == 0.133 and round(mde / 2, 4) == 0.0664


def p4_duration() -> None:
    n = n_per_arm(0.10, 0.104)  # 4 percent relative lift on 10 percent
    eligible_per_day = 0.30 * 40_000
    days = 2 * n / eligible_per_day
    print(f"p4 n per arm={n:,} days={days:.1f} -> {math.ceil(days / 7)} weeks")
    assert n == 89_865 and round(days, 1) == 15.0 and math.ceil(days / 7) == 3
    assert 2 * n == 179_730 and eligible_per_day == 12_000


def p5_srm_two_arms() -> None:
    res = stats.chisquare([505_000, 495_000])
    print(f"p5 chi2={res.statistic:.1f} p={res.pvalue:.2e}")
    assert round(res.statistic, 1) == 100.0 and 1e-23 < res.pvalue < 1e-22
    assert math.sqrt(1_000_000) / 2 == 500 and 5_000 / 500 == 10


def p6_srm_three_arms() -> None:
    obs = np.array([33_600, 33_200, 32_400])
    res = stats.chisquare(obs)
    print(f"p6 chi2={res.statistic:.2f} df=2 p={res.pvalue:.5f}")
    assert round(res.statistic, 2) == 22.58 and round(res.pvalue, 5) == 0.00001
    assert round(obs.mean(), 1) == 33_066.7


def p7_peeking() -> None:
    rng = np.random.default_rng(130)
    sims, looks = 50_000, 14
    z = np.cumsum(rng.standard_normal((sims, looks)), axis=1) / np.sqrt(np.arange(1, looks + 1))
    fpr = np.mean((np.abs(z) > Z975).any(axis=1))
    print(f"p7 false positive rate with 14 daily looks={fpr:.3f}")
    assert round(fpr, 2) == 0.22
    assert fpr / 0.05 > 4


def p8_multiple_metrics() -> None:
    k = 20
    expected = k * 0.05
    any_fp = 1 - 0.95**k
    p = np.array([0.001, 0.004, 0.012, 0.03, 0.04, 0.2, 0.5])
    bonf = multipletests(p, alpha=0.05, method="bonferroni")[0].sum()
    holm = multipletests(p, alpha=0.05, method="holm")[0].sum()
    bh = multipletests(p, alpha=0.05, method="fdr_bh")[0].sum()
    print(f"p8 expected false positives={expected:.1f} P(at least one)={any_fp:.3f}")
    print(f"p8 rejections: Bonferroni={bonf} Holm={holm} BH={bh}")
    assert expected == 1.0 and round(any_fp, 3) == 0.642
    assert (bonf, holm, bh) == (2, 2, 3)
    assert round(0.05 / 7, 4) == 0.0071 and round(3 * 0.05 / 7, 3) == 0.021
    holm_third = 0.05 / (len(p) - 3 + 1)
    print(f"p8 Holm threshold for the third smallest p-value={holm_third:.2f}")
    assert round(holm_third, 2) == 0.01 and p[2] > holm_third


def p9_cuped_duration() -> None:
    rho = 0.6
    factor = 1 - rho**2
    weeks = 4 * factor
    print(f"p9 variance factor={factor:.2f} weeks needed={weeks:.2f} -> {math.ceil(weeks)}")
    assert round(factor, 2) == 0.64 and round(weeks, 2) == 2.56 and math.ceil(weeks) == 3


def p10_cuped_estimate() -> None:
    cov_yx, var_x = 30.0, 25.0
    theta = cov_yx / var_x
    d_y, d_x = 0.80, 0.30
    adjusted = d_y - theta * d_x
    print(f"p10 theta={theta:.2f} adjusted effect={adjusted:.2f}")
    assert theta == 1.2 and round(adjusted, 2) == 0.44


def p11_delta_method() -> None:
    n, mx, my, vx, vy, cxy = 10_000, 1.2, 10.0, 4.0, 64.0, 12.0
    r = mx / my
    se = math.sqrt((vx - 2 * r * cxy + r**2 * vy) / (n * my**2))
    se_naive = math.sqrt(r * (1 - r) / (n * my))
    print(f"p11 ratio={r:.3f} delta SE={se:.5f} naive SE={se_naive:.5f} ratio={se / se_naive:.2f}")
    assert round(r, 2) == 0.12 and round(se, 5) == 0.00143 and round(se_naive, 5) == 0.00103
    assert round(se / se_naive, 2) == 1.39


def p12_did() -> None:
    pre_t, post_t, pre_c, post_c = 50.0, 58.0, 40.0, 45.0
    did = (post_t - pre_t) - (post_c - pre_c)
    print(f"p12 DiD={did:.1f}")
    assert did == 3.0


def p13_pretrend_bias() -> None:
    gap_per_week = 0.5
    weeks_between_midpoints = 6  # pre weeks 1-4, post weeks 7-10: midpoints 2.5 and 8.5
    bias = gap_per_week * weeks_between_midpoints
    print(f"p13 bias from differential trend={bias:.1f}; corrected effect={3.0 - bias:.1f}")
    assert bias == 3.0 and 3.0 - bias == 0.0


def p14_novelty() -> None:
    daily = np.array([3.0, 2.6, 2.2, 1.9, 1.6, 1.4, 1.2, 1.1, 1.0, 0.9, 0.9, 0.8, 0.8, 0.8])
    w1, w2 = daily[:7].mean(), daily[7:].mean()
    print(f"p14 week 1 lift={w1:.2f}% week 2 lift={w2:.2f}% overall={daily.mean():.2f}%")
    assert round(w1, 2) == 1.99 and round(w2, 2) == 0.90 and round(daily.mean(), 2) == 1.44


def p15_interpret_ci() -> None:
    diff, se = 0.010, 0.0055
    lo, hi = diff - Z975 * se, diff + Z975 * se
    p = 2 * stats.norm.sf(diff / se)
    print(f"p15 p={p:.3f} ci=[{lo:.4f}, {hi:.4f}]")
    assert round(p, 3) == 0.069 and (round(lo, 4), round(hi, 4)) == (-0.0008, 0.0208)


def p16_simpson_ramp() -> None:
    # Day 1: 10% treated, weekend users convert at 20%. Day 2: 50% treated, weekday 10%.
    # The treatment adds 1 point on both days.
    days = [(100_000, 0.10, 0.20), (100_000, 0.50, 0.10)]
    t_conv = t_n = c_conv = c_n = 0.0
    strat = []
    for n, share, base in days:
        nt, nc = n * share, n * (1 - share)
        t_conv += nt * (base + 0.01)
        c_conv += nc * base
        t_n += nt
        c_n += nc
        strat.append(((base + 0.01) - base, n))
    pooled = t_conv / t_n - c_conv / c_n
    stratified = sum(d * n for d, n in strat) / sum(n for _, n in strat)
    print(f"p16 pooled difference={pooled:.4f} stratified by day={stratified:.4f}")
    assert round(pooled, 4) == -0.0376 and round(stratified, 4) == 0.01
    assert (round(t_conv / t_n, 4), round(c_conv / c_n, 4)) == (0.1267, 0.1643)


def p17_noncompliance() -> None:
    itt, adopt_t, adopt_c = 0.006, 0.30, 0.0
    cace = itt / (adopt_t - adopt_c)
    print(f"p17 effect on adopters (CACE)={cace:.3f}")
    assert round(cace, 3) == 0.02


def p18_design_effect() -> None:
    icc, m, clusters = 0.02, 50, 400
    deff = 1 + (m - 1) * icc
    ess = clusters * m / deff
    print(f"p18 design effect={deff:.2f} effective sample size={ess:,.0f} of {clusters * m:,}")
    assert round(deff, 2) == 1.98 and round(ess) == 10_101


def p19_ab_regret() -> None:
    rates = np.array([0.050, 0.055])
    n = 200_000
    regret = n / 2 * (rates.max() - rates.min())
    print(f"p19 conversions lost by a 50/50 test of {n:,} users={regret:.0f}")
    assert round(regret, 6) == 500


if __name__ == "__main__":
    for fn in [
        p1_two_proportion,
        p2_sample_size,
        p3_mde_continuous,
        p4_duration,
        p5_srm_two_arms,
        p6_srm_three_arms,
        p7_peeking,
        p8_multiple_metrics,
        p9_cuped_duration,
        p10_cuped_estimate,
        p11_delta_method,
        p12_did,
        p13_pretrend_bias,
        p14_novelty,
        p15_interpret_ci,
        p16_simpson_ramp,
        p17_noncompliance,
        p18_design_effect,
        p19_ab_regret,
    ]:
        fn()
