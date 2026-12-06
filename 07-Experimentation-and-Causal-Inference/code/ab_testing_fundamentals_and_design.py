"""Numbers quoted in 01-AB-Testing-Fundamentals-and-Design.md.

Run from this folder: python ab_testing_fundamentals_and_design.py [--figures]
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)


def two_proportion_test(x_c: int, n_c: int, x_t: int, n_t: int) -> dict[str, float]:
    """Pooled z for the test, unpooled standard error for the interval."""
    p_c, p_t = x_c / n_c, x_t / n_t
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    # Relative lift interval: delta method on log(p_t / p_c), then exponentiate.
    se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))
    log_ratio = np.log(p_t / p_c)
    return {
        "p_c": p_c,
        "p_t": p_t,
        "diff": diff,
        "z": z,
        "p_value": p_value,
        "ci_lo": diff - Z * se_unpooled,
        "ci_hi": diff + Z * se_unpooled,
        "lift": p_t / p_c - 1,
        "lift_lo": np.exp(log_ratio - Z * se_log) - 1,
        "lift_hi": np.exp(log_ratio + Z * se_log) - 1,
    }


def example_1_conversion_test() -> None:
    """Checkout redesign: 10,000 users per arm, 1,000 vs 1,090 conversions."""
    r = two_proportion_test(1_000, 10_000, 1_090, 10_000)
    print(f"ex1 p_c={r['p_c']:.4f} p_t={r['p_t']:.4f} diff={r['diff']:.4f} z={r['z']:.4f}")
    print(f"ex1 p_value={r['p_value']:.5f} ci=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
    print(f"ex1 lift={r['lift']:.3f} lift ci=[{r['lift_lo']:.3f}, {r['lift_hi']:.3f}]")
    assert round(r["z"], 4) == 2.0804
    assert round(r["p_value"], 3) == 0.037
    assert round(r["ci_lo"], 4) == 0.0005 and round(r["ci_hi"], 4) == 0.0175
    assert round(r["lift"], 3) == 0.090
    assert round(r["lift_lo"], 3) == 0.005 and round(r["lift_hi"], 3) == 0.182

    # Cross-check against statsmodels.
    z_sm, p_sm = proportions_ztest([1_090, 1_000], [10_000, 10_000])
    lo, hi = confint_proportions_2indep(1_090, 10_000, 1_000, 10_000, method="wald")
    assert np.isclose(z_sm, r["z"]) and np.isclose(p_sm, r["p_value"])
    assert np.isclose(lo, r["ci_lo"]) and np.isclose(hi, r["ci_hi"])


def aa_tests(n_sims: int = 4_000, n_users: int = 1_000, seed: int = 1, chunk: int = 500):
    """A/A tests where users (the randomization unit) see several pageviews each.

    Each user has their own click propensity, so pageviews from one user are correlated.
    Returns user-level (valid) and pageview-level (invalid) p-values, vectorized over tests.
    """
    rng = np.random.default_rng(seed)
    p_user, p_view = [], []
    for _ in range(n_sims // chunk):
        views = 1 + rng.poisson(9, size=(2, chunk, n_users))
        ctr = rng.beta(0.5, 4.5, size=(2, chunk, n_users))  # mean 0.10, very heterogeneous
        clicks = rng.binomial(views, ctr)
        # Right: one number per user (clicks per user), Welch t-test across users.
        m, v = clicks.mean(axis=2), clicks.var(axis=2, ddof=1) / n_users
        t = (m[1] - m[0]) / np.sqrt(v[0] + v[1])
        df = (v[0] + v[1]) ** 2 / (v[0] ** 2 / (n_users - 1) + v[1] ** 2 / (n_users - 1))
        p_user.append(2 * stats.t.sf(np.abs(t), df))
        # Wrong: treat every pageview as an independent Bernoulli trial.
        x, n = clicks.sum(axis=2), views.sum(axis=2)
        pool = x.sum(axis=0) / n.sum(axis=0)
        se = np.sqrt(pool * (1 - pool) * (1 / n[0] + 1 / n[1]))
        p_view.append(2 * stats.norm.sf(np.abs((x[1] / n[1] - x[0] / n[0]) / se)))
    return np.concatenate(p_user), np.concatenate(p_view)


def example_2_aa_tests() -> None:
    p_user, p_view = aa_tests()
    fpr_user, fpr_view = np.mean(p_user < ALPHA), np.mean(p_view < ALPHA)
    ks_user = stats.kstest(p_user, "uniform").pvalue
    ks_view = stats.kstest(p_view, "uniform").pvalue
    mc_se = np.sqrt(ALPHA * (1 - ALPHA) / len(p_user))
    print(f"ex2 fpr user-level={fpr_user:.3f} pageview-level={fpr_view:.3f} mc_se={mc_se:.4f}")
    print(f"ex2 KS uniformity p: user-level={ks_user:.3f} pageview-level={ks_view:.2e}")
    assert abs(fpr_user - ALPHA) < 3 * mc_se, "valid analysis holds its false positive rate"
    assert round(fpr_user, 3) == 0.047 and round(fpr_view, 3) == 0.227
    assert round(ks_user, 3) == 0.605 and round(np.log10(ks_view)) == -202
    assert round(mc_se, 4) == 0.0034


def bucket(experiment: str, user_id: int, buckets: int = 10_000) -> int:
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    return int(digest[:15], 16) % buckets


def example_3_hash_assignment() -> None:
    """Deterministic, salted hashing: stable per user, independent across experiments."""
    n = 100_000
    a = np.array([bucket("checkout_v2", u) < 5_000 for u in range(n)])
    b = np.array([bucket("search_ranker", u) < 5_000 for u in range(n)])
    share_a = a.mean()
    srm_p = stats.chisquare([a.sum(), n - a.sum()]).pvalue
    table = np.array([[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]])
    indep_p = stats.chi2_contingency(table).pvalue
    first = [bucket("checkout_v2", u) for u in range(8)]
    print(f"ex3 first buckets under checkout_v2={first}")
    print(f"ex3 treatment share={share_a:.4f} srm p={srm_p:.3f}")
    print(f"ex3 overlap cells={table.ravel().tolist()} independence p={indep_p:.2f}")
    assert first == [9361, 7072, 4360, 5199, 4147, 9270, 2410, 1593]
    assert round(share_a, 4) == 0.4967 and round(srm_p, 3) == 0.036
    assert srm_p > 0.001, "chance imbalance, not an SRM alarm at a strict threshold"
    assert table.ravel().tolist() == [24862, 24806, 25266, 25066]
    assert round(indep_p, 2) == 0.66
    assert all(abs(c / n - 0.25) < 0.005 for c in table.ravel())


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    p_user, p_view = aa_tests()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    bins = np.linspace(0, 1, 21)
    for a, p, title in [
        (ax[0], p_user, "Analyzed per user (valid)"),
        (ax[1], p_view, "Analyzed per pageview (invalid)"),
    ]:
        a.hist(p, bins=bins, color="#4C72B0", edgecolor="white")
        a.axhline(len(p) / 20, ls="--", color="grey", label="uniform")
        a.set(title=f"{title}: {np.mean(p < ALPHA):.1%} below 0.05", xlabel="p-value")
        a.legend()
    ax[0].set_ylabel("A/A tests")
    fig.suptitle("4,000 A/A tests: p-values should be uniform", y=1.0)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_conversion_test()
    example_2_aa_tests()
    example_3_hash_assignment()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "aa-test-pvalue-histograms.png")
