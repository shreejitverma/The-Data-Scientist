"""Numbers quoted in 07-Correlation-Association-and-Contingency-Tables.md.

Run from this folder: python correlation_association_and_contingency_tables.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats.contingency import association
from sklearn.feature_selection import mutual_info_regression


def example_1_three_correlations(seed: int = 0) -> None:
    """Monotone but curved, and a single outlier: Pearson, Spearman, Kendall."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 5, 200)
    y = np.exp(x) * rng.lognormal(0, 0.3, 200)
    r_p = stats.pearsonr(x, y).statistic
    r_s = stats.spearmanr(x, y).statistic
    tau = stats.kendalltau(x, y).statistic
    print(f"ex1 curved: Pearson={r_p:.3f} Spearman={r_s:.3f} Kendall={tau:.3f}")
    assert round(r_p, 3) == 0.805 and round(r_s, 3) == 0.976 and round(tau, 3) == 0.867

    u = rng.normal(size=30)
    v = rng.normal(size=30)
    u2, v2 = np.append(u, 8.0), np.append(v, 8.0)
    before = stats.pearsonr(u, v).statistic
    after_p = stats.pearsonr(u2, v2).statistic
    after_s = stats.spearmanr(u2, v2).statistic
    print(f"ex1 outlier: Pearson {before:.3f} -> {after_p:.3f}; Spearman after={after_s:.3f}")
    assert round(before, 3) == 0.005 and round(after_p, 3) == 0.668 and round(after_s, 3) == 0.199


def example_2_fisher_z(seed: int = 1) -> None:
    """95% CI for a correlation of about 0.3 with n = 100."""
    rng = np.random.default_rng(seed)
    cov = [[1, 0.3], [0.3, 1]]
    x, y = rng.multivariate_normal([0, 0], cov, size=100, method="cholesky").T
    res = stats.pearsonr(x, y)
    ci = res.confidence_interval(0.95)
    z = np.arctanh(res.statistic)
    lo, hi = np.tanh(z - 1.96 / np.sqrt(97)), np.tanh(z + 1.96 / np.sqrt(97))
    print(f"ex2 r={res.statistic:.3f} p={res.pvalue:.4f} CI [{ci.low:.3f}, {ci.high:.3f}]")
    assert np.isclose(ci.low, lo, atol=1e-3) and np.isclose(ci.high, hi, atol=1e-3)
    assert round(res.statistic, 3) == 0.197 and round(res.pvalue, 4) == 0.0490
    assert round(ci.low, 3) == 0.001 and round(ci.high, 3) == 0.379


def example_3_point_biserial(seed: int = 2) -> None:
    """Pearson with a 0/1 variable: point-biserial r, its link to t and Cohen's d."""
    rng = np.random.default_rng(seed)
    g = np.repeat([0, 1], 200)
    y = rng.normal(0, 1, 400) + 0.5 * g
    r = stats.pointbiserialr(g, y).statistic
    r_p = stats.pearsonr(g, y).statistic
    a, b = y[g == 0], y[g == 1]
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = (b.mean() - a.mean()) / sp
    t = stats.ttest_ind(b, a).statistic
    n = len(y)
    print(f"ex3 r_pb={r:.3f} d={d:.3f} t={t:.3f} r from t={t / np.sqrt(t**2 + n - 2):.3f}")
    assert np.isclose(r, r_p) and np.isclose(r, t / np.sqrt(t**2 + n - 2))
    assert round(r, 3) == 0.224 and round(d, 3) == 0.458 and round(t, 3) == 4.575
    assert abs(r - d / np.sqrt(d**2 + 4)) < 0.002


def example_4_cramers_v() -> None:
    """Plan by device (the table from note 04): how strong is the association?"""
    table = np.array([[320, 140, 40], [410, 110, 20], [150, 70, 30]])
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    n = table.sum()
    r, k = table.shape
    v = association(table, method="cramer")
    v_manual = np.sqrt(chi2 / (n * (min(r, k) - 1)))
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    v_bc = np.sqrt(phi2c / min(kc - 1, rc - 1))
    print(f"ex4 chi2={chi2:.2f} n={n} Cramer's V={v:.3f} bias-corrected={v_bc:.3f}")
    assert np.isclose(v, v_manual) and round(v, 3) == 0.115 and round(v_bc, 3) == 0.108
    assert round(chi2, 2) == 33.93 and n == 1290

    big = table * 100
    p_big = stats.chi2_contingency(big).pvalue
    v_big = association(big, method="cramer")
    print(f"ex4 same proportions, 100x the data: V={v_big:.3f} p={p_big:.1e}")
    assert np.isclose(v_big, v) and p_big < 1e-300


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Szekely-Rizzo distance correlation (V-statistic version)."""

    def centered(z: np.ndarray) -> np.ndarray:
        d = np.abs(z[:, None] - z[None, :])
        return d - d.mean(axis=0) - d.mean(axis=1)[:, None] + d.mean()

    a, b = centered(x), centered(y)
    dcov2 = (a * b).mean()
    return float(np.sqrt(dcov2 / np.sqrt((a * a).mean() * (b * b).mean())))


def example_5_nonmonotone(seed: int = 3) -> None:
    """y depends on x through x^2: rank and linear correlation see nothing, MI and dCor do."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 500)
    y = x**2 + rng.normal(0, 0.05, 500)
    r_p = stats.pearsonr(x, y).statistic
    r_s = stats.spearmanr(x, y).statistic
    mi = mutual_info_regression(x.reshape(-1, 1), y, random_state=0)[0]
    noise = rng.normal(size=500)
    mi_noise = mutual_info_regression(x.reshape(-1, 1), noise, random_state=0)[0]
    dcor = distance_correlation(x, y)
    print(f"ex5 Pearson={r_p:.3f} Spearman={r_s:.3f} MI={mi:.2f} nats (noise {mi_noise:.2f})")
    print(f"ex5 distance correlation={dcor:.3f}")
    assert round(r_p, 3) == -0.070 and round(r_s, 3) == -0.040
    assert round(mi, 2) == 1.53 and mi_noise < 0.005 and round(dcor, 3) == 0.486


def example_6_partial_correlation(seed: int = 4) -> None:
    """Ice-cream sales and drownings, both driven by temperature."""
    rng = np.random.default_rng(seed)
    temp = rng.normal(22, 6, 365)
    ice = 50 + 8 * temp + rng.normal(0, 30, 365)
    drown = 1 + 0.15 * temp + rng.normal(0, 1, 365)
    r_raw = stats.pearsonr(ice, drown).statistic

    def resid(v: np.ndarray, z: np.ndarray) -> np.ndarray:
        beta = np.polyfit(z, v, 1)
        return v - np.polyval(beta, z)

    r_partial = stats.pearsonr(resid(ice, temp), resid(drown, temp)).statistic
    prec = np.linalg.inv(np.corrcoef(np.vstack([ice, drown, temp])))
    r_prec = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
    print(f"ex6 raw r={r_raw:.3f} partial r given temperature={r_partial:.3f} ({r_prec:.3f})")
    assert round(r_raw, 3) == 0.585 and abs(r_partial - 0.037) < 0.001
    assert np.isclose(r_partial, r_prec)


def example_7_restriction_of_range(seed: int = 5) -> None:
    """Admission test score versus first-year grade, in all applicants and in the admitted."""
    rng = np.random.default_rng(seed)
    cov = [[1, 0.6], [0.6, 1]]
    test, grade = rng.multivariate_normal([0, 0], cov, size=20_000, method="cholesky").T
    admitted = test > np.quantile(test, 0.8)
    r_all = stats.pearsonr(test, grade).statistic
    r_adm = stats.pearsonr(test[admitted], grade[admitted]).statistic
    print(f"ex7 r all applicants={r_all:.3f} admitted top 20%={r_adm:.3f}")
    assert round(r_all, 3) == 0.596 and round(r_adm, 3) == 0.323


def example_8_spurious_max(seed: int = 6, n: int = 50, features: int = 200) -> None:
    """Largest absolute correlation between pure-noise features and a pure-noise target."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, features))
    y = rng.normal(size=n)
    r = np.array([stats.pearsonr(X[:, j], y).statistic for j in range(features)])
    p = np.array([stats.pearsonr(X[:, j], y).pvalue for j in range(features)])
    print(f"ex8 max |r|={np.abs(r).max():.3f}; features with p < 0.05: {np.sum(p < 0.05)}")
    assert round(np.abs(r).max(), 3) == 0.394 and np.sum(p < 0.05) == 6


if __name__ == "__main__":
    example_1_three_correlations()
    example_2_fisher_z()
    example_3_point_biserial()
    example_4_cramers_v()
    example_5_nonmonotone()
    example_6_partial_correlation()
    example_7_restriction_of_range()
    example_8_spurious_max()
