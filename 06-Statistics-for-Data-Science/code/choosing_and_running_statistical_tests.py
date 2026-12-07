"""Numbers quoted in 04-Choosing-and-Running-Statistical-Tests.md.

Run from this folder: python choosing_and_running_statistical_tests.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


def example_1_student_vs_welch(reps: int = 20_000, seed: int = 0) -> None:
    """Equal means, small noisy group versus large quiet group: type I error of each t-test."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 4, size=(reps, 10))
    b = rng.normal(0, 1, size=(reps, 40))
    p_student = stats.ttest_ind(a, b, axis=1, equal_var=True).pvalue
    p_welch = stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue
    fpr_student, fpr_welch = (p_student < 0.05).mean(), (p_welch < 0.05).mean()
    print(f"ex1 type I error at 5%: Student={fpr_student:.3f} Welch={fpr_welch:.3f}")
    assert round(fpr_student, 3) == 0.290 and round(fpr_welch, 3) == 0.048

    # Reversed: the large group is the noisy one; Student becomes conservative.
    a2 = rng.normal(0, 1, size=(reps, 10))
    b2 = rng.normal(0, 4, size=(reps, 40))
    fpr_rev = (stats.ttest_ind(a2, b2, axis=1, equal_var=True).pvalue < 0.05).mean()
    print(f"ex1 reversed (large group noisy): Student type I error={fpr_rev:.4f}")
    assert round(fpr_rev, 4) == 0.0009


def example_2_paired(seed: int = 1) -> None:
    """Twenty users timed on the old and new checkout: paired versus unpaired analysis."""
    rng = np.random.default_rng(seed)
    user = rng.normal(60, 15, size=20)  # each user's baseline speed, seconds
    old = user + rng.normal(0, 3, size=20)
    new = user - 3 + rng.normal(0, 3, size=20)
    d = new - old
    paired = stats.ttest_rel(new, old)
    unpaired = stats.ttest_ind(new, old, equal_var=False)
    wil = stats.wilcoxon(new, old)
    print(f"ex2 mean difference={d.mean():.2f}s sd(diff)={d.std(ddof=1):.2f}")
    print(f"ex2 paired t={paired.statistic:.2f} p={paired.pvalue:.4f}")
    print(f"ex2 unpaired Welch t={unpaired.statistic:.2f} p={unpaired.pvalue:.2f}")
    print(f"ex2 Wilcoxon signed-rank p={wil.pvalue:.4f}")
    assert round(d.mean(), 2) == -3.36 and round(d.std(ddof=1), 2) == 4.32
    assert round(paired.statistic, 2) == -3.48 and round(paired.pvalue, 4) == 0.0025
    assert round(unpaired.statistic, 2) == -1.22 and round(unpaired.pvalue, 2) == 0.23
    assert round(wil.pvalue, 4) == 0.0042


def example_3_two_proportions() -> None:
    """Conversion 200/4000 versus 250/4000: z-test, chi-square, Wilson intervals."""
    count = np.array([250, 200])
    nobs = np.array([4000, 4000])
    z, p = proportions_ztest(count, nobs)
    table = np.array([[250, 3750], [200, 3800]])
    chi2, p_chi2, _, _ = stats.chi2_contingency(table, correction=False)
    lo_t, hi_t = proportion_confint(250, 4000, method="wilson")
    lo_c, hi_c = proportion_confint(200, 4000, method="wilson")
    print(f"ex3 z={z:.3f} p={p:.4f}; chi2={chi2:.3f} (z^2={z**2:.3f}) p={p_chi2:.4f}")
    print(f"ex3 Wilson 95%: treatment [{lo_t:.4f}, {hi_t:.4f}] control [{lo_c:.4f}, {hi_c:.4f}]")
    assert round(z, 3) == 2.426 and round(p, 4) == 0.0153 and round(chi2, 3) == 5.887
    assert np.isclose(chi2, z**2) and np.isclose(p, p_chi2)
    assert round(lo_t, 4) == 0.0554 and round(hi_t, 4) == 0.0704
    assert round(lo_c, 4) == 0.0437 and round(hi_c, 4) == 0.0572
    assert hi_c > lo_t, "the two individual intervals overlap even though the test rejects"


def example_4_fisher_exact() -> None:
    """A small 2x2 table: expected counts below 5, so use Fisher's exact test."""
    table = np.array([[7, 1], [2, 8]])
    expected = stats.contingency.expected_freq(table)
    res = stats.fisher_exact(table)
    chi2, p_chi2, _, _ = stats.chi2_contingency(table, correction=False)
    print(f"ex4 min expected count={expected.min():.2f}")
    print(f"ex4 Fisher exact p={res.pvalue:.4f} odds ratio={res.statistic:.0f}")
    print(f"ex4 uncorrected chi-square p={p_chi2:.4f}")
    assert expected.min() == 4.0
    assert round(res.pvalue, 4) == 0.0152 and res.statistic == 28.0
    assert round(p_chi2, 4) == 0.0044 and res.pvalue / p_chi2 > 3


def example_5_chi_square_independence() -> None:
    """Plan choice by device: is there any association?"""
    table = np.array(
        [
            [320, 140, 40],  # desktop: basic, pro, team
            [410, 110, 20],  # mobile
            [150, 70, 30],  # tablet
        ]
    )
    res = stats.chi2_contingency(table)
    n = table.sum()
    row_share = table.sum(axis=1, keepdims=True) / n
    col_share = table.sum(axis=0, keepdims=True) / n
    pearson = (table - res.expected_freq) / np.sqrt(res.expected_freq)
    adjusted = pearson / np.sqrt((1 - row_share) * (1 - col_share))
    print(f"ex5 chi2={res.statistic:.2f} dof={res.dof} p={res.pvalue:.2e}")
    cell = tuple(int(i) for i in np.unravel_index(pearson.argmax(), pearson.shape))
    print(f"ex5 largest Pearson residual={pearson.max():.2f} at {cell}")
    big = tuple(int(i) for i in np.unravel_index(np.abs(adjusted).argmax(), adjusted.shape))
    print(
        f"ex5 adjusted residuals: largest={adjusted[big]:.2f} at {big}, "
        f"tablet-team={adjusted[2, 2]:.2f}, cells beyond 2 in size={(np.abs(adjusted) > 2).sum()}"
    )
    assert res.dof == 4 and round(res.statistic, 2) == 33.93
    assert round(res.pvalue, 8) == 7.7e-7 and round(pearson.max(), 2) == 3.01 and cell == (2, 2)
    assert big == (1, 0) and round(adjusted[big], 2) == 5.05 and round(adjusted[2, 2], 2) == 3.47
    assert (np.abs(adjusted) > 2).sum() == 7


def example_6_anova_family(seed: int = 2) -> None:
    """Three page layouts, time on page: ANOVA, Welch-type ANOVA, Kruskal-Wallis, Tukey HSD."""
    rng = np.random.default_rng(seed)
    a = rng.normal(30, 8, 40)
    b = rng.normal(33, 8, 40)
    c = rng.normal(37, 8, 40)
    f = stats.f_oneway(a, b, c)
    welch = stats.f_oneway(a, b, c, equal_var=False)
    kw = stats.kruskal(a, b, c)
    tk = stats.tukey_hsd(a, b, c)
    print(f"ex6 ANOVA F={f.statistic:.2f} p={f.pvalue:.5f}; Welch ANOVA p={welch.pvalue:.5f}")
    print(f"ex6 Kruskal-Wallis H={kw.statistic:.2f} p={kw.pvalue:.5f}")
    print(
        f"ex6 Tukey HSD p: A-B={tk.pvalue[0, 1]:.3f} A-C={tk.pvalue[0, 2]:.5f} "
        f"B-C={tk.pvalue[1, 2]:.3f}"
    )
    assert round(f.statistic, 2) == 7.52 and round(f.pvalue, 5) == 0.00084
    assert round(welch.pvalue, 5) == 0.00061
    assert round(kw.statistic, 2) == 11.41 and round(kw.pvalue, 5) == 0.00332
    assert round(tk.pvalue[0, 1], 3) == 0.109 and round(tk.pvalue[0, 2], 5) == 0.00051
    assert round(tk.pvalue[1, 2], 3) == 0.159


def example_7_t_vs_mann_whitney_power(reps: int = 4_000, n: int = 200, seed: int = 3) -> None:
    """Power to detect a 20% multiplicative shift in lognormal data."""
    rng = np.random.default_rng(seed)
    a = rng.lognormal(0.0, 1.0, size=(reps, n))
    b = rng.lognormal(np.log(1.2), 1.0, size=(reps, n))
    p_t = stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue
    p_mw = stats.mannwhitneyu(a, b, axis=1).pvalue
    p_tlog = stats.ttest_ind(np.log(a), np.log(b), axis=1).pvalue
    pw = {k: float((v < 0.05).mean()) for k, v in {"t": p_t, "mw": p_mw, "tlog": p_tlog}.items()}
    print(
        f"ex7 power: Welch t on raw={pw['t']:.3f} Mann-Whitney={pw['mw']:.3f} "
        f"t on log={pw['tlog']:.3f}"
    )
    assert round(pw["t"], 3) == 0.297 and round(pw["mw"], 3) == 0.422
    assert round(pw["tlog"], 3) == 0.434
    assert round(pw["mw"] / pw["t"], 2) == 1.42 and round(pw["tlog"] / pw["t"], 2) == 1.46


if __name__ == "__main__":
    example_1_student_vs_welch()
    example_2_paired()
    example_3_two_proportions()
    example_4_fisher_exact()
    example_5_chi_square_independence()
    example_6_anova_family()
    example_7_t_vs_mann_whitney_power()
