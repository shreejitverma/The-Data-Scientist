"""Numbers quoted in 05-Effect-Sizes-and-Practical-Significance.md.

Run from this folder: python effect_sizes_and_practical_significance.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.weightstats import ttost_ind


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference with the pooled SD."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp)


def example_1_cohens_d(seed: int = 0) -> None:
    """Task time with a new onboarding flow: d, Hedges' g, its CI, and common-language effect."""
    rng = np.random.default_rng(seed)
    new = rng.normal(52, 10, 30)
    old = rng.normal(57, 10, 30)
    na, nb = len(new), len(old)
    d = cohens_d(new, old)
    j = 1 - 3 / (4 * (na + nb) - 9)
    g = j * d
    se = np.sqrt((na + nb) / (na * nb) + d**2 / (2 * (na + nb)))
    lo, hi = d - 1.96 * se, d + 1.96 * se
    p = stats.ttest_ind(new, old).pvalue
    cl = stats.norm.cdf(-d / np.sqrt(2))  # P(random new user is faster than random old user)
    print(f"ex1 d={d:.2f} g={g:.2f} 95% CI [{lo:.2f}, {hi:.2f}] p={p:.5f}")
    print(f"ex1 probability a new-flow user is faster={cl:.2f}")
    assert round(d, 2) == -1.01 and round(g, 2) == -1.00
    assert round(lo, 2) == -1.55 and round(hi, 2) == -0.47
    assert round(p, 5) == 0.00025 and round(cl, 2) == 0.76
    wins = int((old[:, None] > new[None, :]).sum())
    print(f"ex1 empirical AUC (old slower than new) = {wins}/{na * nb} = {wins / (na * nb):.3f}")
    assert wins == 669 and round(wins / (na * nb), 3) == 0.743

    welch = stats.ttest_ind(new, old, equal_var=False)
    ci = welch.confidence_interval(0.95)
    diff = new.mean() - old.mean()
    print(
        f"ex1 report: means {old.mean():.1f} -> {new.mean():.1f}, diff={diff:.1f} "
        f"CI [{ci.low:.1f}, {ci.high:.1f}] Welch t={welch.statistic:.2f} p={welch.pvalue:.5f}"
    )
    assert round(old.mean(), 1) == 59.8 and round(new.mean(), 1) == 50.8
    assert round(diff, 1) == -9.0 and round(ci.low, 1) == -13.6 and round(ci.high, 1) == -4.4
    assert round(welch.statistic, 2) == -3.91 and round(welch.pvalue, 5) == 0.00025


def example_2_significant_vs_important() -> None:
    """A huge test with a negligible effect and a small test with a large, uncertain one."""
    n = 2_000_000
    conv_t, conv_c = 201_200, 200_000  # 10.06% and 10.00%
    z, p = proportions_ztest([conv_t, conv_c], [n, n])
    rd = 0.1006 - 0.1000
    se = np.sqrt(0.1006 * 0.8994 / n + 0.1 * 0.9 / n)
    print(f"ex2 big test: diff={rd * 100:.2f} pp lift={rd / 0.1:.1%} z={z:.2f} p={p:.3f}")
    lo_pp, hi_pp = (rd - 1.96 * se) * 100, (rd + 1.96 * se) * 100
    print(f"ex2 big test 95% CI for diff: [{lo_pp:.3f}, {hi_pp:.3f}] pp")
    assert round(rd / 0.1, 3) == 0.006 and round(z, 2) == 2.00 and round(p, 3) == 0.046
    assert round(lo_pp, 3) == 0.001 and round(hi_pp, 3) == 0.119

    m1, m2, s, k = 105.0, 100.0, 10.0, 20
    t = (m1 - m2) / (s * np.sqrt(2 / k))
    p_small = 2 * stats.t.sf(abs(t), 2 * k - 2)
    half = stats.t.ppf(0.975, 2 * k - 2) * s * np.sqrt(2 / k)
    print(
        f"ex2 small test: diff=5.0 d=0.50 p={p_small:.3f} 95% CI [{5 - half:.2f}, {5 + half:.2f}]"
    )
    assert (
        round(p_small, 3) == 0.122 and round(5 - half, 2) == -1.40 and round(5 + half, 2) == 11.40
    )


def example_3_risk_measures() -> None:
    """Churn 30% under the old plan vs 20% under the new: RD, RR, OR, NNT with CIs."""
    table = np.array([[200, 800], [300, 700]])  # rows: new plan, old plan; cols: churned, stayed
    t = Table2x2(table)
    p_new, p_old = 200 / 1000, 300 / 1000
    rd = p_new - p_old
    se_rd = np.sqrt(p_new * (1 - p_new) / 1000 + p_old * (1 - p_old) / 1000)
    rr, (rr_lo, rr_hi) = t.riskratio, t.riskratio_confint()
    orr, (or_lo, or_hi) = t.oddsratio, t.oddsratio_confint()
    nnt = 1 / abs(rd)
    print(
        f"ex3 RD={rd:.2f} 95% CI [{rd - 1.96 * se_rd:.3f}, {rd + 1.96 * se_rd:.3f}] NNT={nnt:.0f}"
    )
    print(f"ex3 RR={rr:.3f} [{rr_lo:.3f}, {rr_hi:.3f}] OR={orr:.3f} [{or_lo:.3f}, {or_hi:.3f}]")
    assert round(rd, 2) == -0.10 and round(nnt) == 10
    assert round(rd - 1.96 * se_rd, 3) == -0.138 and round(rd + 1.96 * se_rd, 3) == -0.062
    assert round(rr, 3) == 0.667 and round(rr_lo, 3) == 0.570 and round(rr_hi, 3) == 0.779
    assert round(orr, 3) == 0.583 and round(or_lo, 3) == 0.475 and round(or_hi, 3) == 0.717

    for base, treat in ((0.02, 0.03), (0.50, 0.60)):
        rr2 = treat / base
        or2 = (treat / (1 - treat)) / (base / (1 - base))
        print(f"ex3 baseline {base:.0%} -> {treat:.0%}: RR={rr2:.2f} OR={or2:.2f}")
    assert round(0.03 / 0.02, 2) == 1.50 and round((0.03 / 0.97) / (0.02 / 0.98), 2) == 1.52
    assert round((0.6 / 0.4) / (0.5 / 0.5), 2) == 1.50 and round(0.6 / 0.5, 2) == 1.20


def example_4_relative_lift(seed: int = 4, reps: int = 2_000) -> None:
    """Relative lift in revenue per user with a delta-method CI, and its simulated coverage."""
    rng = np.random.default_rng(seed)
    n = 5_000
    mu_c, mu_t = np.exp(3 + 0.5), np.exp(np.log(1.05) + 3 + 0.5)
    true_lift = mu_t / mu_c - 1

    def lift_ci(c: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
        mc, mt = c.mean(), t.mean()
        vc, vt = c.var(ddof=1) / len(c), t.var(ddof=1) / len(t)
        lift = mt / mc - 1
        se = np.sqrt(vt / mc**2 + mt**2 * vc / mc**4)
        return lift, lift - 1.96 * se, lift + 1.96 * se

    c = rng.lognormal(3, 1, n)
    t = rng.lognormal(np.log(1.05) + 3, 1, n)
    lift, lo, hi = lift_ci(c, t)
    print(f"ex4 lift={lift:.2%} 95% CI [{lo:.2%}, {hi:.2%}] (true {true_lift:.0%})")
    cover = 0
    for _ in range(reps):
        _, lo_i, hi_i = lift_ci(rng.lognormal(3, 1, n), rng.lognormal(np.log(1.05) + 3, 1, n))
        cover += lo_i <= true_lift <= hi_i
    print(f"ex4 delta-method CI coverage over {reps} runs={cover / reps:.3f}")
    assert round(lift, 4) == 0.0732 and round(lo, 4) == 0.0216 and round(hi, 4) == 0.1248
    assert abs(cover / reps - 0.945) < 6e-4


def example_5_equivalence(seed: int = 5) -> None:
    """A model refactor should not change latency by more than 2 ms: TOST, not a failed t-test."""
    rng = np.random.default_rng(seed)
    old = rng.normal(100, 8, 400)
    new = rng.normal(100.3, 8, 400)
    p_diff = stats.ttest_ind(new, old).pvalue
    p_tost, _, _ = ttost_ind(new, old, -2.0, 2.0)
    diff = new.mean() - old.mean()
    se = np.sqrt(new.var(ddof=1) / 400 + old.var(ddof=1) / 400)
    lo90, hi90 = diff - 1.645 * se, diff + 1.645 * se
    print(f"ex5 diff={diff:.2f} ms, t-test p={p_diff:.2f}, TOST p={p_tost:.4f}")
    print(f"ex5 90% CI [{lo90:.2f}, {hi90:.2f}] lies inside the +-2 ms margin")
    assert round(diff, 2) == 0.97 and round(p_diff, 2) == 0.08
    assert round(p_tost, 4) == 0.0332 and round(lo90, 2) == 0.06 and round(hi90, 2) == 1.89


def example_6_variance_explained(seed: int = 2) -> None:
    """Eta squared and omega squared for the three page layouts of note 04, example 6."""
    rng = np.random.default_rng(seed)
    groups = [rng.normal(m, 8, 40) for m in (30, 33, 37)]
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = np.sum((allv - grand) ** 2)
    k, n = len(groups), len(allv)
    ms_within = (ss_total - ss_between) / (n - k)
    eta2 = ss_between / ss_total
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    print(f"ex6 eta^2={eta2:.3f} omega^2={omega2:.3f}")
    assert round(eta2, 3) == 0.114 and round(omega2, 3) == 0.098


if __name__ == "__main__":
    example_1_cohens_d()
    example_2_significant_vs_important()
    example_3_risk_measures()
    example_4_relative_lift()
    example_5_equivalence()
    example_6_variance_explained()
