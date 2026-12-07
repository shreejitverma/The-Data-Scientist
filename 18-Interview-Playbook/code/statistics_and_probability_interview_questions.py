"""Numbers quoted in 02-Statistics-and-Probability-Interview-Questions.md.

Run from this folder: python statistics_and_probability_interview_questions.py
Each function is one problem; it prints and asserts the numbers the solution quotes.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def close(x: float, target: float, digits: int) -> bool:
    return round(x, digits) == target


def p01_p_value_from_z() -> None:
    p = 2 * stats.norm.sf(2.1)
    print(f"p01 two-sided p for z=2.1: {p:.4f}")
    assert close(p, 0.0357, 4)


def p02_ci_for_proportion() -> None:
    x, n = 120, 1000
    phat = x / n
    se = np.sqrt(phat * (1 - phat) / n)
    lo, hi = phat - 1.96 * se, phat + 1.96 * se
    w_lo, w_hi = stats.binomtest(x, n).proportion_ci(method="wilson")
    print(f"p02 Wald CI ({lo:.4f}, {hi:.4f}) Wilson CI ({w_lo:.4f}, {w_hi:.4f}) se={se:.4f}")
    assert close(se, 0.0103, 4) and close(lo, 0.0999, 4) and close(hi, 0.1401, 4)
    assert close(w_lo, 0.1013, 4) and close(w_hi, 0.1416, 4)


def p03_two_proportion_test() -> None:
    x1, n1, x2, n2 = 200, 2000, 250, 2000
    p1, p2 = x1 / n1, x2 / n2
    pool = (x1 + x2) / (n1 + n2)
    z = (p2 - p1) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    p = 2 * stats.norm.sf(abs(z))
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    lo, hi = p2 - p1 - 1.96 * se_diff, p2 - p1 + 1.96 * se_diff
    print(f"p03 z={z:.3f} p={p:.4f} diff CI ({lo:.4f}, {hi:.4f}) relative lift={p2 / p1 - 1:.0%}")
    assert close(z, 2.502, 3) and close(p, 0.0124, 4)
    assert close(lo, 0.0054, 4) and close(hi, 0.0446, 4)
    assert close(pool, 0.1125, 4) and close(p2 / p1 - 1, 0.25, 2)


def p04_sample_size() -> None:
    p1, p2, alpha, power = 0.10, 0.11, 0.05, 0.80
    za, zb = stats.norm.isf(alpha / 2), stats.norm.isf(1 - power)
    pbar = (p1 + p2) / 2
    n = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (
        p2 - p1
    ) ** 2
    rule = 16 * pbar * (1 - pbar) / (p2 - p1) ** 2
    print(f"p04 n per arm={np.ceil(n):.0f} (rule of thumb 16 p(1-p)/d^2 = {rule:.0f})")
    assert int(np.ceil(n)) == 14751 and round(rule) == 15036
    assert 0 < rule / np.ceil(n) - 1 < 0.02


def p05_precision_at_low_base_rate() -> None:
    base, tpr, fpr = 0.005, 0.90, 0.02
    precision = base * tpr / (base * tpr + (1 - base) * fpr)
    per_10k_tp, per_10k_fp = 10_000 * base * tpr, 10_000 * (1 - base) * fpr
    print(f"p05 precision={precision:.4f}; per 10k: TP={per_10k_tp:.0f} FP={per_10k_fp:.0f}")
    assert close(precision, 0.1844, 4) and per_10k_tp == 45 and round(per_10k_fp) == 199
    accuracy = base * tpr + (1 - base) * (1 - fpr)
    print(f"p05 accuracy={accuracy:.4f}; share of flags that are wrong={1 - precision:.2f}")
    assert close(accuracy, 0.98, 2) and close(1 - precision, 0.8, 1)


def p06_multiple_metrics() -> None:
    k, alpha = 20, 0.05
    fwer = 1 - (1 - alpha) ** k
    print(f"p06 P(at least one false positive in {k})={fwer:.4f}, Bonferroni alpha={alpha / k}")
    assert close(fwer, 0.6415, 4) and alpha / k == 0.0025


def p07_peeking(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    sims, n, looks = 4000, 10_000, 10
    checkpoints = np.linspace(n // looks, n, looks).astype(int)
    hits_any, hits_end = 0, 0
    for _ in range(sims):
        a = rng.random(n) < 0.1
        b = rng.random(n) < 0.1
        ca, cb = np.cumsum(a), np.cumsum(b)
        zs = []
        for m in checkpoints:
            pa, pb = ca[m - 1] / m, cb[m - 1] / m
            pool = (pa + pb) / 2
            zs.append((pb - pa) / np.sqrt(pool * (1 - pool) * 2 / m))
        zs = np.abs(np.array(zs))
        hits_any += bool((zs > 1.96).any())
        hits_end += bool(zs[-1] > 1.96)
    print(f"p07 false positive rate: one final look={hits_end / sims:.3f}")
    print(f"p07 false positive rate: any of 10 looks={hits_any / sims:.3f}")
    assert close(hits_end / sims, 0.049, 3) and close(hits_any / sims, 0.185, 3)


def p08_clt_exponential() -> None:
    mean, n = 5.0, 100
    se = mean / np.sqrt(n)
    p_normal = stats.norm.sf(6, loc=mean, scale=se)
    p_exact = stats.gamma.sf(6 * n, a=n, scale=mean)  # sum of n exponentials is gamma
    print(f"p08 se={se} P(mean>6) normal={p_normal:.4f} exact gamma={p_exact:.4f}")
    assert se == 0.5 and close(p_normal, 0.0228, 4) and close(p_exact, 0.0279, 4)


def p09_simpson() -> None:
    a = {"small": (81, 87), "large": (192, 263)}
    b = {"small": (234, 270), "large": (55, 80)}
    for k in a:
        print(f"p09 {k}: A={a[k][0] / a[k][1]:.3f} B={b[k][0] / b[k][1]:.3f}")
    ta = sum(x for x, _ in a.values()) / sum(n for _, n in a.values())
    tb = sum(x for x, _ in b.values()) / sum(n for _, n in b.values())
    print(f"p09 overall A={ta:.3f} B={tb:.3f}")
    assert all(a[k][0] / a[k][1] > b[k][0] / b[k][1] for k in a) and ta < tb
    assert close(ta, 0.780, 3) and close(tb, 0.826, 3)
    rates = [round(x / n, 3) for x, n in (a["small"], b["small"], a["large"], b["large"])]
    assert rates == [0.931, 0.867, 0.73, 0.688]


def p10_regression_to_mean(seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    rho, n = 0.5, 200_000
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(size=n)
    top = z1 >= np.quantile(z1, 0.9)
    m1, m2 = z1[top].mean(), z2[top].mean()
    theory = stats.norm.pdf(stats.norm.isf(0.1)) / 0.1
    print(f"p10 top decile: period 1 mean={m1:.3f} sd, period 2 mean={m2:.3f} sd")
    print(f"p10 theory: {theory:.3f} and {rho * theory:.3f}")
    assert close(theory, 1.755, 3) and close(m1, 1.751, 3) and close(m2, 0.879, 3)
    assert close(rho * theory, 0.877, 3)


def p11_power_of_t_test() -> None:
    d, n, alpha = 0.2, 200, 0.05
    ncp = d * np.sqrt(n / 2)
    df = 2 * n - 2
    crit = stats.t.isf(alpha / 2, df)
    power = stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    n80 = 2 * (stats.norm.isf(0.025) + stats.norm.isf(0.2)) ** 2 / d**2
    print(f"p11 power at d=0.2, n=200 per group: {power:.3f}; n for 80% power ~ {np.ceil(n80):.0f}")
    assert close(power, 0.514, 3) and int(np.ceil(n80)) == 393


def p12_heavy_tailed_revenue(seed: int = 2) -> None:
    rng = np.random.default_rng(seed)
    sims, n = 1000, 500
    rej_t = rej_mw = 0
    for _ in range(sims):
        a = rng.lognormal(3.0, 1.5, n)
        b = rng.lognormal(3.15, 1.5, n)
        rej_t += stats.ttest_ind(a, b, equal_var=False).pvalue < 0.05
        rej_mw += stats.mannwhitneyu(a, b).pvalue < 0.05
    print(f"p12 power Welch t={rej_t / sims:.3f} Mann-Whitney={rej_mw / sims:.3f}")
    assert close(rej_t / sims, 0.146, 3) and close(rej_mw / sims, 0.345, 3)


def p13_delta_method_ctr(seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    users = 5000
    views = rng.poisson(rng.gamma(2.0, 10.0, users)) + 1
    user_ctr = rng.beta(2, 30, users)
    clicks = rng.binomial(views, user_ctr)
    ctr = clicks.sum() / views.sum()
    naive_se = np.sqrt(ctr * (1 - ctr) / views.sum())
    mx, my = views.mean(), clicks.mean()
    vx, vy = views.var(ddof=1), clicks.var(ddof=1)
    cxy = np.cov(views, clicks)[0, 1]
    delta_var = (vy / mx**2 - 2 * my * cxy / mx**3 + my**2 * vx / mx**4) / users
    delta_se = np.sqrt(delta_var)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, users, users)
        boot.append(clicks[idx].sum() / views[idx].sum())
    print(f"p13 CTR={ctr:.4f} naive se={naive_se:.5f} delta se={delta_se:.5f}")
    print(f"p13 bootstrap se={np.std(boot):.5f}")
    assert close(ctr, 0.0624, 4) and close(naive_se, 0.00074, 5) and close(delta_se, 0.00102, 5)
    assert close(delta_se / naive_se, 1.4, 1) and abs(np.std(boot) / delta_se - 1) < 0.05
    assert close(np.std(boot), 0.00104, 5)


def p14_geometric() -> None:
    p = 0.02
    expected = 1 / p
    p_none_100 = (1 - p) ** 100
    print(
        f"p14 expected visits to first conversion={expected:.0f}, P(none in 100)={p_none_100:.4f}"
    )
    assert expected == 50 and close(p_none_100, 0.1326, 4)


def p15_poisson_tickets() -> None:
    p = stats.poisson.sf(5, 3)
    print(f"p15 P(at least 6 tickets | rate 3/hour)={p:.4f}")
    print(f"p15 expected chance alerts per day of 24 checks={24 * p:.2f}")
    assert close(p, 0.0839, 4) and close(24 * p, 2.01, 2)


def p16_bayesian_ab(seed: int = 4) -> None:
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + 40, 1 + 460, 400_000)
    b = rng.beta(1 + 55, 1 + 445, 400_000)
    p_b_better = (b > a).mean()
    lift = np.percentile(b / a - 1, [2.5, 50, 97.5])
    print(f"p16 P(B > A)={p_b_better:.3f} relative lift median={lift[1]:.3f}")
    print(f"p16 95% credible interval ({lift[0]:.3f}, {lift[2]:.3f})")
    assert close(p_b_better, 0.947, 3) and close(lift[1], 0.369, 3)
    assert close(lift[0], -0.064, 3) and close(lift[2], 1.022, 3)


def p17_coin_fairness() -> None:
    p = stats.binomtest(60, 100, 0.5).pvalue
    print(f"p17 exact two-sided binomial p for 60/100 heads={p:.4f}")
    lo, hi = stats.binomtest(60, 100).proportion_ci(method="exact")
    print(f"p17 Clopper-Pearson 95% CI ({lo:.3f}, {hi:.3f})")
    assert close(p, 0.0569, 4) and close(lo, 0.497, 3) and close(hi, 0.697, 3)


def p18_chi_square_independence() -> None:
    table = np.array([[120, 90, 40], [80, 110, 60]])
    res = stats.chi2_contingency(table)
    v = np.sqrt(res.statistic / (table.sum() * (min(table.shape) - 1)))
    print(f"p18 chi2={res.statistic:.2f} df={res.dof} p={res.pvalue:.4f} Cramer's V={v:.3f}")
    assert res.dof == 2 and close(res.statistic, 14.00, 2) and close(res.pvalue, 0.0009, 4)
    assert close(v, 0.167, 3)
    assert (np.sign(table - res.expected_freq) == [[1, -1, -1], [-1, 1, 1]]).all()


def p19_bootstrap_median_diff(seed: int = 5) -> None:
    rng = np.random.default_rng(seed)
    a = rng.lognormal(3.0, 0.8, 400)
    b = rng.lognormal(3.2, 0.8, 400)
    obs = np.median(b) - np.median(a)
    boots = [
        np.median(rng.choice(b, b.size)) - np.median(rng.choice(a, a.size)) for _ in range(5000)
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"p19 median difference={obs:.2f} 95% percentile bootstrap CI ({lo:.2f}, {hi:.2f})")
    assert lo > 0 and close(obs, 7.78, 2) and close(lo, 5.04, 2) and close(hi, 11.01, 2)


def p20_variance_of_sum() -> None:
    sx, sy, rho = 3.0, 4.0, 0.5
    var_sum = sx**2 + sy**2 + 2 * rho * sx * sy
    var_diff = sx**2 + sy**2 - 2 * rho * sx * sy
    print(f"p20 sd(X+Y)={np.sqrt(var_sum):.3f} sd(X-Y)={np.sqrt(var_diff):.3f}")
    assert var_sum == 37 and var_diff == 13
    assert close(np.sqrt(var_sum), 6.083, 3) and close(np.sqrt(var_diff), 3.606, 3)


def p21_expected_value_coupon() -> None:
    users, base_rate, uplift, margin, coupon = 10_000, 0.05, 0.03, 40.0, 10.0
    profit_without = users * base_rate * margin
    buyers_with = users * (base_rate + uplift)
    profit_with = buyers_with * (margin - coupon)
    print(f"p21 profit without={profit_without:.0f} with coupon={profit_with:.0f}")
    breakeven_uplift = base_rate * margin / (margin - coupon) - base_rate
    print(f"p21 break-even uplift={breakeven_uplift:.4f}")
    assert profit_without == 20_000 and profit_with == 24_000
    assert close(breakeven_uplift, 0.0167, 4)


def p22_mean_vs_median_skew(seed: int = 6) -> None:
    rng = np.random.default_rng(seed)
    x = rng.lognormal(10.5, 1.0, 100_000)
    mean, median = x.mean(), np.median(x)
    theory_mean, theory_median = np.exp(10.5 + 0.5), np.exp(10.5)
    print(f"p22 mean={mean:.0f} median={median:.0f} ratio={mean / median:.3f}")
    print(f"p22 theory ratio e^0.5={np.exp(0.5):.3f}")
    assert round(mean) == 59870 and round(median) == 36181
    assert close(mean / median, 1.655, 3) and close(np.exp(0.5), 1.649, 3)
    assert abs(mean / theory_mean - 1) < 0.02 and abs(median / theory_median - 1) < 0.02


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("p") and k[1:3].isdigit()]:
        fn()
