"""Numbers quoted in 06-Nonparametric-Methods-and-Permutation-Tests.md.

Run from this folder: python nonparametric_methods_and_permutation_tests.py
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats


def diff_in_means(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def example_1_permutation_by_hand(seed: int = 0, B: int = 10_000) -> None:
    """Revenue per user, 25 per arm: a permutation test written out, then with scipy."""
    rng = np.random.default_rng(seed)
    a = rng.lognormal(3.0, 1.0, 25)
    b = rng.lognormal(3.5, 1.0, 25)
    obs = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(B):
        perm = rng.permutation(pooled)
        count += abs(perm[25:].mean() - perm[:25].mean()) >= abs(obs)
    p_hand = (count + 1) / (B + 1)
    res = stats.permutation_test(
        (b, a), diff_in_means, n_resamples=B, vectorized=True, rng=np.random.default_rng(1)
    )
    p_welch = stats.ttest_ind(b, a, equal_var=False).pvalue
    p_mw = stats.mannwhitneyu(b, a).pvalue
    print(f"ex1 observed difference={obs:.2f}; true median ratio={np.exp(0.5):.2f}")
    assert round(np.exp(0.5), 2) == 1.65 and round(np.sqrt(0.001 * 0.999 / B), 4) == 0.0003
    print(f"ex1 p: by hand={p_hand:.4f} scipy={res.pvalue:.4f} Welch={p_welch:.4f} MW={p_mw:.4f}")
    assert round(obs, 2) == 43.52
    assert round(p_hand, 4) == 0.0010 and round(res.pvalue, 4) == 0.0010
    assert round(p_welch, 4) == 0.0031 and round(p_mw, 4) == 0.0034


def example_2_exact_small() -> None:
    """Five versus five: enumerate all 252 relabelings for an exact p-value."""
    x = np.array([12.0, 15.0, 9.0, 14.0, 18.0])
    y = np.array([8.0, 7.0, 11.0, 6.0, 10.0])
    pooled = np.concatenate([x, y])
    obs = x.mean() - y.mean()
    stats_all = []
    for idx in combinations(range(10), 5):
        mask = np.zeros(10, dtype=bool)
        mask[list(idx)] = True
        stats_all.append(pooled[mask].mean() - pooled[~mask].mean())
    stats_all = np.array(stats_all)
    p_exact = np.mean(np.abs(stats_all) >= abs(obs) - 1e-12)
    res = stats.permutation_test((x, y), diff_in_means, n_resamples=np.inf, vectorized=True)
    print(f"ex2 relabelings={len(stats_all)} obs={obs:.1f}")
    print(f"ex2 exact p={p_exact:.4f} scipy={res.pvalue:.4f}")
    assert len(stats_all) == 252 and np.isclose(obs, 5.2)
    assert np.isclose(p_exact, 8 / 252) and np.isclose(res.pvalue, p_exact)


def example_3_mann_whitney_is_not_a_median_test(seed: int = 3, n: int = 1_000) -> None:
    """Equal medians, different shapes: Mann-Whitney rejects, Mood's median test does not."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    b = rng.exponential(1, n) - np.log(2)  # median exactly 0
    mw = stats.mannwhitneyu(b, a)
    auc = mw.statistic / (n * n)
    mood = stats.median_test(a, b)
    print(f"ex3 sample medians a={np.median(a):.3f} b={np.median(b):.3f}")
    print(f"ex3 MW p={mw.pvalue:.4f} P(B > A)={auc:.3f}; Mood median test p={mood.pvalue:.2f}")
    assert round(mw.pvalue, 4) == 0.0046 and round(auc, 3) == 0.537
    assert round(mood.pvalue, 2) == 0.14


def example_4_hodges_lehmann(seed: int = 4) -> None:
    """The shift estimate that goes with Mann-Whitney: median of all pairwise differences."""
    rng = np.random.default_rng(seed)
    a = rng.standard_t(2, 40) + 10
    b = rng.standard_t(2, 40) + 12
    hl = np.median(np.subtract.outer(b, a))
    print(
        f"ex4 true shift=2: HL={hl:.2f} difference in means={b.mean() - a.mean():.2f} "
        f"difference in medians={np.median(b) - np.median(a):.2f}"
    )
    assert round(hl, 2) == 2.30 and round(b.mean() - a.mean(), 2) == 1.85
    assert round(np.median(b) - np.median(a), 2) == 2.43
    # Asymptotic efficiency relative to the mean on normal data: HL 3/pi, median 2/pi.
    assert round(3 / np.pi, 2) == 0.95 and round(2 / np.pi, 2) == 0.64


def example_5_bootstrap_cis(seed: int = 5) -> None:
    """p90 latency from 200 requests: percentile, basic and BCa intervals with scipy."""
    rng = np.random.default_rng(seed)
    lat = rng.lognormal(np.log(120), 0.5, 200)

    def p90(x: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.quantile(x, 0.9, axis=axis)

    out = {}
    for method in ("percentile", "basic", "BCa"):
        r = stats.bootstrap(
            (lat,), p90, n_resamples=9_999, method=method, rng=np.random.default_rng(6)
        )
        out[method] = (r.confidence_interval.low, r.confidence_interval.high)
        print(
            f"ex5 p90={p90(lat):.1f} {method:10s} CI [{out[method][0]:.1f}, {out[method][1]:.1f}]"
        )
    true_p90 = 120 * np.exp(0.5 * stats.norm.ppf(0.9))
    print(f"ex5 true p90={true_p90:.1f}")
    assert round(p90(lat), 1) == 234.4 and round(true_p90, 1) == 227.8
    expected = {"percentile": (189.8, 266.0), "basic": (202.8, 279.0), "BCa": (194.1, 267.5)}
    for method, (lo, hi) in expected.items():
        assert (round(out[method][0], 1), round(out[method][1], 1)) == (lo, hi), method
    lows, highs = [lo for lo, _ in out.values()], [hi for _, hi in out.values()]
    spread_lo, spread_hi = max(lows) - min(lows), max(highs) - min(highs)
    below = 1 - out["percentile"][0] / p90(lat)
    above = out["percentile"][1] / p90(lat) - 1
    print(
        f"ex5 ends differ by {spread_lo:.1f} (low) and {spread_hi:.1f} (high) ms; "
        f"percentile CI is {below:.1%} below to {above:.1%} above the observed p90"
    )
    assert round(spread_lo) == 13 and round(spread_hi) == 13
    assert round(below, 3) == 0.190 and round(above, 3) == 0.135


def example_6_coverage(seed: int = 7, reps: int = 1_000, n: int = 30) -> None:
    """Coverage of 95% intervals for the mean of skewed data, n = 30."""
    rng = np.random.default_rng(seed)
    true_mean = np.exp(0.5)  # lognormal(0, 1)
    hits = {"t": 0, "percentile": 0, "BCa": 0}
    for _ in range(reps):
        x = rng.lognormal(0, 1, n)
        lo, hi = stats.t.interval(0.95, n - 1, loc=x.mean(), scale=x.std(ddof=1) / np.sqrt(n))
        hits["t"] += lo <= true_mean <= hi
        for method in ("percentile", "BCa"):
            ci = stats.bootstrap(
                (x,), np.mean, n_resamples=1_999, method=method, rng=rng
            ).confidence_interval
            hits[method] += ci.low <= true_mean <= ci.high
    cov = {k: v / reps for k, v in hits.items()}
    print(
        f"ex6 coverage n={n}: t={cov['t']:.3f} percentile={cov['percentile']:.3f} "
        f"BCa={cov['BCa']:.3f}"
    )
    assert np.allclose([cov["t"], cov["percentile"], cov["BCa"]], [0.905, 0.901, 0.909], atol=6e-4)
    shortfall = sorted(round(100 * (0.95 - c), 1) for c in cov.values())
    mc_se = [np.sqrt(c * (1 - c) / reps) for c in cov.values()]
    print(f"ex6 shortfall {shortfall[0]}-{shortfall[-1]} points, Monte Carlo SE {max(mc_se):.4f}")
    assert shortfall == [4.1, 4.5, 4.9] and all(round(se, 3) == 0.009 for se in mc_se)


def example_7_cluster_bootstrap(seed: int = 8, B: int = 2_000) -> None:
    """Mean session length: resample sessions versus resample users."""
    rng = np.random.default_rng(seed)
    n_users = 300
    sessions_per_user = rng.poisson(8, n_users) + 1
    user_mean = rng.lognormal(np.log(5), 0.6, n_users)
    users = np.repeat(np.arange(n_users), sessions_per_user)
    length = rng.exponential(user_mean[users])
    n = length.size

    naive = np.array([length[rng.integers(0, n, n)].mean() for _ in range(B)]).std()
    sums = np.bincount(users, weights=length)
    counts = np.bincount(users)
    clustered = []
    for _ in range(B):
        pick = rng.integers(0, n_users, n_users)
        clustered.append(sums[pick].sum() / counts[pick].sum())
    clustered = np.std(clustered)
    print(f"ex7 sessions={n} users={n_users} mean={length.mean():.2f}")
    print(f"ex7 bootstrap SE: resample sessions={naive:.3f} resample users={clustered:.3f}")
    print(f"ex7 ratio={clustered / naive:.2f}")
    assert n == 2766 and round(naive, 3) == 0.185 and round(clustered, 3) == 0.345
    assert round(clustered / naive, 2) == 1.87


if __name__ == "__main__":
    example_1_permutation_by_hand()
    example_2_exact_small()
    example_3_mann_whitney_is_not_a_median_test()
    example_4_hodges_lehmann()
    example_5_bootstrap_cis()
    example_6_coverage()
    example_7_cluster_bootstrap()
