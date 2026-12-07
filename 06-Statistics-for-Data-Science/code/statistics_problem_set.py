"""Answers to every problem in 13-Statistics-Problem-Set.md.

Run from this folder: python statistics_problem_set.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

ANSWERS: dict[str, object] = {}


def plain(value: object) -> object:
    """Convert numpy scalars inside tuples, lists and dicts to Python floats and ints."""
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(plain(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def record(key: str, value: object) -> None:
    ANSWERS[key] = plain(value)
    print(f"{key} = {ANSWERS[key]}")


def p01_robust_outliers() -> None:
    x = np.array([110, 115, 120, 118, 125, 122, 119, 5000], dtype=float)
    med = np.median(x)
    mad = stats.median_abs_deviation(x, scale="normal")
    robust_z = (x - med) / mad
    record("p01 mean", round(x.mean(), 1))
    record("p01 median", med)
    record("p01 MAD normal", round(mad, 2))
    record("p01 robust z of 5000", round(robust_z[-1], 0))
    record("p01 flagged", x[np.abs(robust_z) > 3.5].tolist())


def p02_post_stratified_nps() -> None:
    nps = np.array([42.0, 18.0, 30.0])
    responses = np.array([600, 300, 100])
    pop_share = np.array([0.30, 0.50, 0.20])
    record("p02 unweighted", round(np.average(nps, weights=responses), 1))
    record("p02 post-stratified", round(np.sum(pop_share * nps), 1))


def p03_overdispersed_counts() -> None:
    mu, var = 3.0, 7.5
    r = mu**2 / (var - mu)
    p = r / (r + mu)
    record("p03 dispersion index", var / mu)
    record("p03 NB size r", r)
    record("p03 P(X>=10) Poisson", round(stats.poisson.sf(9, mu), 4))
    record("p03 P(X>=10) NB", round(stats.nbinom.sf(9, r, p), 4))


def p04_sample_size_for_margin() -> None:
    sd, margin = 40.0, 2.0
    n = (stats.norm.ppf(0.975) * sd / margin) ** 2
    record("p04 n", int(np.ceil(n)))


def p05_design_effect() -> None:
    clusters, m, icc = 100, 20, 0.05
    deff = 1 + (m - 1) * icc
    record("p05 deff", round(deff, 2))
    record("p05 n_eff", round(clusters * m / deff))


def p06_welch_from_summary() -> None:
    res = stats.ttest_ind_from_stats(52.1, 12.4, 35, 47.3, 6.1, 120, equal_var=False)
    res_student = stats.ttest_ind_from_stats(52.1, 12.4, 35, 47.3, 6.1, 120, equal_var=True)
    record("p06 Welch t", round(res.statistic, 2))
    record("p06 Welch p", round(res.pvalue, 3))
    record("p06 Student p", round(res_student.pvalue, 4))
    ratio = res.pvalue / res_student.pvalue
    print(f"p06 Welch p / Student p = {ratio:.1f}")
    assert ratio > 10


def p07_two_proportions() -> None:
    z, p = proportions_ztest([540, 480], [6000, 6000])
    p1, p2 = 540 / 6000, 480 / 6000
    se = np.sqrt(p1 * (1 - p1) / 6000 + p2 * (1 - p2) / 6000)
    record("p07 z", round(z, 3))
    record("p07 p", round(p, 4))
    record("p07 diff CI", (round(p1 - p2 - 1.96 * se, 5), round(p1 - p2 + 1.96 * se, 5)))
    record("p07 relative lift", round(p1 / p2 - 1, 3))


def p08_srm() -> None:
    res = stats.chisquare([50_600, 49_400])
    record("p08 chi2", round(res.statistic, 1))
    record("p08 p", float(f"{res.pvalue:.2g}"))


def p09_fisher() -> None:
    res = stats.fisher_exact([[9, 1], [3, 7]])
    record("p09 Fisher p", round(res.pvalue, 4))
    record("p09 sample OR", round(res.statistic, 1))


def p10_risk_measures() -> None:
    # Reminder email: 90 of 1,500 lapsed with the email, 150 of 1,500 without.
    p_t, p_c = 90 / 1500, 150 / 1500
    rr = p_t / p_c
    orr = (p_t / (1 - p_t)) / (p_c / (1 - p_c))
    se_log_rr = np.sqrt(1 / 90 - 1 / 1500 + 1 / 150 - 1 / 1500)
    record("p10 RD", round(p_t - p_c, 3))
    record("p10 RR", round(rr, 2))
    record(
        "p10 RR CI",
        (round(rr * np.exp(-1.96 * se_log_rr), 3), round(rr * np.exp(1.96 * se_log_rr), 3)),
    )
    record("p10 OR", round(orr, 3))
    record("p10 NNT", round(1 / abs(p_t - p_c)))


def p11_sign_flip_exact() -> None:
    d = np.array([3.1, 1.4, -0.6, 2.2, 0.9, 1.8, -0.3, 2.5])
    signs = np.array(np.meshgrid(*[[-1, 1]] * 8)).reshape(8, -1).T
    means = (signs * np.abs(d)).mean(axis=1)
    p = np.mean(np.abs(means) >= abs(d.mean()) - 1e-12)
    res = stats.permutation_test(
        (d,), np.mean, permutation_type="samples", n_resamples=np.inf, alternative="two-sided"
    )
    assert np.isclose(p, res.pvalue)
    record("p11 sign patterns", len(means))
    record("p11 exact p", round(p, 4))
    record("p11 paired t p", round(stats.ttest_1samp(d, 0).pvalue, 4))


def p12_bootstrap_median() -> None:
    x = np.array([3.2, 4.1, 4.4, 5.0, 5.3, 5.9, 6.4, 7.7, 9.8, 14.6, 21.0, 35.5])
    res = stats.bootstrap((x,), np.median, n_resamples=9_999, rng=np.random.default_rng(12))
    record("p12 median", float(np.median(x)))
    ci = res.confidence_interval
    record("p12 BCa CI", (round(ci.low, 2), round(ci.high, 2)))


def p13_correlation_ci() -> None:
    r, n = 0.45, 40
    z = np.arctanh(r)
    half = 1.96 / np.sqrt(n - 3)
    record("p13 CI", (round(np.tanh(z - half), 3), round(np.tanh(z + half), 3)))
    t = r * np.sqrt((n - 2) / (1 - r**2))
    record("p13 p", round(2 * stats.t.sf(t, n - 2), 4))


def p14_log_interpretation() -> None:
    record("p14 log-log 10 pct", round(1.10**0.8 - 1, 4))
    record("p14 dummy 0.35", round(np.exp(0.35) - 1, 3))
    record("p14 log-level 0.35 approx error pts", round((np.exp(0.35) - 1 - 0.35) * 100, 1))


def p15_logistic_probability() -> None:
    p0, orr = 0.20, 1.5
    odds = p0 / (1 - p0) * orr
    record("p15 new p", round(odds / (1 + odds), 4))
    odds3 = p0 / (1 - p0) * orr**3
    record("p15 p after +3", round(odds3 / (1 + odds3), 4))


def p16_rate_ratio() -> None:
    a, ta, b, tb = 18, 40.0, 30, 120.0
    rr = (a / ta) / (b / tb)
    se = np.sqrt(1 / a + 1 / b)
    record("p16 RR", round(rr, 2))
    record("p16 RR CI", (round(rr * np.exp(-1.96 * se), 3), round(rr * np.exp(1.96 * se), 3)))


def p17_shrinkage() -> None:
    tau, sigma, n, raw, grand = 0.5, 2.0, 4, 8.2, 7.0
    lam = tau**2 / (tau**2 + sigma**2 / n)
    record("p17 lambda", round(lam, 2))
    record("p17 pooled", round(grand + lam * (raw - grand), 2))
    n_half = sigma**2 / tau**2
    record("p17 n for lambda 0.5", n_half)


def p18_beta_binomial() -> None:
    post = stats.beta(2 + 9, 48 + 120 - 9)
    record("p18 posterior mean", round(post.mean(), 4))
    lo, hi = post.ppf([0.025, 0.975])
    record("p18 95% CrI", (round(lo, 4), round(hi, 4)))
    record("p18 P(p > 0.05)", round(post.sf(0.05), 3))


def p19_kaplan_meier() -> None:
    t = np.array([2, 3, 3, 5, 6, 8, 9, 12], dtype=float)
    e = np.array([1, 1, 0, 1, 0, 1, 0, 1])
    s, out, counts = 1.0, {}, {}
    for ti in np.unique(t[e == 1]):
        n_at_risk = np.sum(t >= ti)
        d = np.sum((t == ti) & (e == 1))
        s *= 1 - d / n_at_risk
        out[float(ti)] = round(s, 4)
        counts[float(ti)] = (int(n_at_risk), int(d))
    record("p19 at risk, churned", counts)
    record("p19 S(t)", out)
    record("p19 median", min(k for k, v in out.items() if v <= 0.5))


def p20_holm_bh() -> None:
    p = np.array([0.001, 0.012, 0.021, 0.04, 0.30])
    holm = multipletests(p, alpha=0.05, method="holm")[0]
    bh = multipletests(p, alpha=0.05, method="fdr_bh")[0]
    record("p20 Holm rejections", int(holm.sum()))
    record("p20 BH rejections", int(bh.sum()))


def checks_of_prose_claims() -> None:
    """Numbers quoted in the solutions' explanations rather than as answers."""
    x = np.array([110, 115, 120, 118, 125, 122, 119, 5000], dtype=float)
    z_classic = (x[-1] - x.mean()) / x.std(ddof=1)
    assert round(z_classic, 2) == 2.47 and round(7 / np.sqrt(8), 2) == 2.47
    assert round(1 / stats.poisson.sf(9, 3.0) / 365, 1) == 2.5
    assert round(1 / stats.nbinom.sf(9, 2.0, 0.4)) == 33
    assert round((1.96 * 40 / 2) ** 2, 1) == 1536.6
    assert stats.contingency.expected_freq([[9, 1], [3, 7]]).min() == 4.0
    odds = [0.25 * 1.5**k for k in range(4)]
    probs = [o / (1 + o) for o in odds]
    steps = np.diff(probs)
    assert round(steps[0], 3) == 0.073 and steps[1] > steps[0] and steps[2] > steps[1]
    assert (18 / 40, 30 / 120) == (0.45, 0.25)
    assert round(9 / 120, 3) == 0.075
    assert np.mean([2, 3, 5, 8, 12]) == 6.0
    print("prose checks passed")


EXPECTED: dict[str, object] = {
    "p01 mean": 728.6,
    "p01 median": 119.5,
    "p01 MAD normal": 5.19,
    "p01 robust z of 5000": 941.0,
    "p01 flagged": [5000.0],
    "p02 unweighted": 33.6,
    "p02 post-stratified": 27.6,
    "p03 dispersion index": 2.5,
    "p03 NB size r": 2.0,
    "p03 P(X>=10) Poisson": 0.0011,
    "p03 P(X>=10) NB": 0.0302,
    "p04 n": 1537,
    "p05 deff": 1.95,
    "p05 n_eff": 1026,
    "p06 Welch t": 2.21,
    "p06 Welch p": 0.033,
    "p06 Student p": 0.002,
    "p07 z": 1.964,
    "p07 p": 0.0495,
    "p07 diff CI": (2e-05, 0.01998),
    "p07 relative lift": 0.125,
    "p08 chi2": 14.4,
    "p08 p": 0.00015,
    "p09 Fisher p": 0.0198,
    "p09 sample OR": 21.0,
    "p10 RD": -0.04,
    "p10 RR": 0.6,
    "p10 RR CI": (0.467, 0.771),
    "p10 OR": 0.574,
    "p10 NNT": 25,
    "p11 sign patterns": 256,
    "p11 exact p": 0.0391,
    "p11 paired t p": 0.0209,
    "p12 median": 6.15,
    "p12 BCa CI": (4.7, 12.2),
    "p13 CI": (0.161, 0.668),
    "p13 p": 0.0036,
    "p14 log-log 10 pct": 0.0792,
    "p14 dummy 0.35": 0.419,
    "p14 log-level 0.35 approx error pts": 6.9,
    "p15 new p": 0.2727,
    "p15 p after +3": 0.4576,
    "p16 RR": 1.8,
    "p16 RR CI": (1.003, 3.229),
    "p17 lambda": 0.2,
    "p17 pooled": 7.24,
    "p17 n for lambda 0.5": 16.0,
    "p18 posterior mean": 0.0647,
    "p18 95% CrI": (0.0329, 0.1061),
    "p18 P(p > 0.05)": 0.773,
    "p19 at risk, churned": {2.0: (8, 1), 3.0: (7, 1), 5.0: (5, 1), 8.0: (3, 1), 12.0: (1, 1)},
    "p19 S(t)": {2.0: 0.875, 3.0: 0.75, 5.0: 0.6, 8.0: 0.4, 12.0: 0.0},
    "p19 median": 8.0,
    "p20 Holm rejections": 2,
    "p20 BH rejections": 4,
}


if __name__ == "__main__":
    for fn in [
        p01_robust_outliers,
        p02_post_stratified_nps,
        p03_overdispersed_counts,
        p04_sample_size_for_margin,
        p05_design_effect,
        p06_welch_from_summary,
        p07_two_proportions,
        p08_srm,
        p09_fisher,
        p10_risk_measures,
        p11_sign_flip_exact,
        p12_bootstrap_median,
        p13_correlation_ci,
        p14_log_interpretation,
        p15_logistic_probability,
        p16_rate_ratio,
        p17_shrinkage,
        p18_beta_binomial,
        p19_kaplan_meier,
        p20_holm_bh,
    ]:
        fn()
    checks_of_prose_claims()
    for key, value in EXPECTED.items():
        assert ANSWERS[key] == value, (key, ANSWERS[key], value)
