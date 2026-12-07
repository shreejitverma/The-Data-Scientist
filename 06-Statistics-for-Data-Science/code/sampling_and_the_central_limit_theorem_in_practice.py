"""Numbers quoted in 03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md.

Run from this folder: python sampling_and_the_central_limit_theorem_in_practice.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats


def revenue_population(n: int = 1_000_000, seed: int = 0) -> np.ndarray:
    """Revenue per user: 5% buyers with lognormal spend, everyone else zero."""
    rng = np.random.default_rng(seed)
    buyer = rng.random(n) < 0.05
    return np.where(buyer, rng.lognormal(3.0, 1.2, size=n), 0.0)


def example_1_standard_error(reps: int = 4_000, n: int = 400, seed: int = 1) -> None:
    """SE of a mean: formula versus simulation; SE of a median: only simulation."""
    rng = np.random.default_rng(seed)
    pop = rng.lognormal(3.5, 0.6, size=1_000_000)  # order values
    sigma = pop.std()
    idx = rng.integers(0, pop.size, size=(reps, n))
    samples = pop[idx]
    se_formula = sigma / np.sqrt(n)
    se_sim = samples.mean(axis=1).std()
    se_median_sim = np.median(samples, axis=1).std()
    one = samples[0]
    se_plugin = one.std(ddof=1) / np.sqrt(n)
    print(f"ex1 SE(mean): formula={se_formula:.3f} simulated={se_sim:.3f} plug-in={se_plugin:.3f}")
    print(f"ex1 SE(median) simulated={se_median_sim:.3f}")
    assert abs(se_sim / se_formula - 1) < 0.03
    assert round(se_formula, 2) == 1.30 and round(se_sim, 2) == 1.29
    assert round(se_plugin, 2) == 1.23 and round(se_median_sim, 2) == 1.23
    pop_mean, pop_median = pop.mean(), np.median(pop)
    rel_mean, rel_median = 100 * se_sim / pop_mean, 100 * se_median_sim / pop_median
    print(
        f"ex1 targets: mean={pop_mean:.1f} median={pop_median:.1f}; "
        f"relative SE: mean={rel_mean:.1f}% median={rel_median:.1f}%"
    )
    assert round(pop_mean, 1) == 39.6 and round(pop_median, 1) == 33.1
    assert round(rel_mean, 1) == 3.3 and round(rel_median, 1) == 3.7

    se_1600 = sigma / np.sqrt(4 * n)
    se_sim_1600 = pop[rng.integers(0, pop.size, size=(reps, 4 * n))].mean(axis=1).std()
    print(
        f"ex1 SE at n=1600: formula={se_1600:.3f} simulated={se_sim_1600:.3f} "
        f"simulated ratio n=400/n=1600={se_sim / se_sim_1600:.2f}"
    )
    assert round(se_1600, 3) == 0.652 and round(se_sim_1600, 3) == 0.657
    assert abs(se_sim / se_sim_1600 - 2) < 0.05


def example_2_clt_is_slow_under_skew(reps: int = 4_000, seed: int = 2) -> None:
    """Coverage of the 95% t-interval for mean revenue per user at several sample sizes."""
    rng = np.random.default_rng(seed)
    pop = revenue_population()
    mu = pop.mean()
    skew = stats.skew(pop)
    n_rule = 355 * skew**2
    print(f"ex2 population mean={mu:.3f} skewness={skew:.1f} Kohavi 355*s^2={n_rule:,.0f}")
    assert round(mu, 2) == 2.06 and round(skew, 1) == 33.6 and round(n_rule, -3) == 401_000

    results = {}
    for n in (100, 1_000, 10_000, 100_000):
        r = reps if n <= 10_000 else 1_000
        means = np.empty(r)
        ses = np.empty(r)
        for i in range(r):
            x = pop[rng.integers(0, pop.size, size=n)]
            means[i] = x.mean()
            ses[i] = x.std(ddof=1) / np.sqrt(n)
        t = stats.t.ppf(0.975, n - 1)
        miss_low = np.mean(means - t * ses > mu)  # interval entirely above the truth
        miss_high = np.mean(means + t * ses < mu)  # interval entirely below the truth
        results[n] = (1 - miss_low - miss_high, miss_low, miss_high)
        print(
            f"ex2 n={n:>6}: coverage={results[n][0]:.3f} "
            f"misses above={miss_low:.3f} below={miss_high:.3f}"
        )
    expected = {
        100: (0.727, 0.000, 0.273),
        1_000: (0.880, 0.002, 0.118),
        10_000: (0.938, 0.010, 0.053),
        100_000: (0.942, 0.018, 0.040),
    }
    for n, exp in expected.items():
        assert np.allclose(results[n], exp, atol=6e-4), (n, results[n])
    above, below = round(results[100][1] * reps), round(results[100][2] * reps)
    print(f"ex2 n=100: of {reps} intervals, {above} sit above the truth and {below} below it")
    assert above <= 2 and below > reps / 4 and above / (above + below) < 0.01


def example_3_stratified(reps: int = 4_000, n: int = 500, seed: int = 3) -> None:
    """SRS versus proportional and Neyman stratified sampling for mean annual spend."""
    rng = np.random.default_rng(seed)
    sizes = np.array([80_000, 18_000, 2_000])  # small, mid-market, enterprise accounts
    means = np.array([50.0, 300.0, 5_000.0])
    sds = np.array([20.0, 100.0, 2_000.0])
    strata = [
        rng.normal(m, s, size=N).clip(min=0) for N, m, s in zip(sizes, means, sds, strict=True)
    ]
    pop = np.concatenate(strata)
    N = pop.size
    W = sizes / N
    S = np.array([s.std(ddof=1) for s in strata])

    def stratified_var(alloc: np.ndarray) -> float:
        return float(np.sum(W**2 * S**2 / alloc * (1 - alloc / sizes)))

    prop = np.round(W * n).astype(int)
    neyman_raw = n * W * S / np.sum(W * S)
    neyman = np.round(neyman_raw).astype(int)
    neyman[0] += n - neyman.sum()
    var_srs = pop.var(ddof=1) / n * (1 - n / N)
    var_prop, var_ney = stratified_var(prop), stratified_var(neyman)

    sim_srs = np.array([pop[rng.choice(N, n, replace=False)].mean() for _ in range(reps)]).var()
    sim_ney = np.array(
        [
            sum(
                w * s[rng.choice(s.size, k, replace=False)].mean()
                for w, s, k in zip(W, strata, neyman, strict=True)
            )
            for _ in range(reps)
        ]
    ).var()
    print(f"ex3 allocations: proportional={prop.tolist()} Neyman={neyman.tolist()}")
    print(
        f"ex3 SE: SRS={np.sqrt(var_srs):.2f} proportional={np.sqrt(var_prop):.2f} "
        f"Neyman={np.sqrt(var_ney):.2f}"
    )
    print(f"ex3 simulated SE: SRS={np.sqrt(sim_srs):.2f} Neyman={np.sqrt(sim_ney):.2f}")
    print(f"ex3 variance ratio SRS/Neyman={var_srs / var_ney:.1f}")
    assert prop.tolist() == [400, 90, 10] and neyman.tolist() == [108, 122, 270]
    assert round(np.sqrt(var_srs), 2) == 33.67 and round(np.sqrt(var_prop), 2) == 12.69
    assert round(np.sqrt(var_ney), 2) == 3.17 and round(var_srs / var_ney) == 113
    assert round(np.sqrt(sim_srs), 2) == 34.17 and round(np.sqrt(sim_ney), 2) == 3.15
    assert abs(np.sqrt(sim_srs) / np.sqrt(var_srs) - 1) < 0.05
    assert abs(np.sqrt(sim_ney) / np.sqrt(var_ney) - 1) < 0.05


def example_4_cluster(reps: int = 2_000, seed: int = 4) -> None:
    """Sampling 20 whole stores of 50 customers: design effect and naive-SE coverage."""
    rng = np.random.default_rng(seed)
    n_stores, m, icc = 1_000, 50, 0.1
    sigma_b, sigma_w = np.sqrt(icc), np.sqrt(1 - icc)
    store_effect = rng.normal(0, sigma_b, size=n_stores)
    pop = store_effect[:, None] + rng.normal(0, sigma_w, size=(n_stores, m))
    mu = pop.mean()
    k = 20
    deff_theory = 1 + (m - 1) * icc

    cluster_means = np.empty(reps)
    covered_naive = 0
    covered_cluster = 0
    for i in range(reps):
        chosen = pop[rng.choice(n_stores, k, replace=False)]
        x = chosen.ravel()
        est = x.mean()
        cluster_means[i] = est
        se_naive = x.std(ddof=1) / np.sqrt(x.size)
        se_cluster = chosen.mean(axis=1).std(ddof=1) / np.sqrt(k)
        covered_naive += abs(est - mu) < 1.96 * se_naive
        covered_cluster += abs(est - mu) < stats.t.ppf(0.975, k - 1) * se_cluster
    var_srs = pop.var() / (k * m)
    deff_sim = cluster_means.var() / var_srs
    print(f"ex4 design effect: theory={deff_theory:.1f} simulated={deff_sim:.1f}")
    print(f"ex4 effective sample size of {k * m} customers = {k * m / deff_theory:.0f}")
    print(
        f"ex4 95% CI coverage: naive SE={covered_naive / reps:.3f} "
        f"cluster SE={covered_cluster / reps:.3f}"
    )
    assert round(deff_theory, 1) == 5.9 and round(k * m / deff_theory) == 169
    assert round(deff_sim, 1) == 6.2
    assert round(covered_naive / reps, 2) == 0.56 and round(covered_cluster / reps, 3) == 0.948
    assert 0.93 <= covered_cluster / reps <= 0.97


def example_5_survey_weights() -> None:
    """Under-35s are 40% of the population but 20% of respondents: reweight."""
    pop_share = {"under35": 0.40, "35plus": 0.60}
    respondents = {"under35": 200, "35plus": 800}
    support = {"under35": 0.70, "35plus": 0.40}
    n = sum(respondents.values())
    unweighted = sum(respondents[g] * support[g] for g in support) / n
    weighted = sum(pop_share[g] * support[g] for g in support)
    w = {g: pop_share[g] / (respondents[g] / n) for g in support}
    weights = np.concatenate([np.full(respondents[g], w[g]) for g in support])
    kish = weights.sum() ** 2 / np.sum(weights**2)
    print(f"ex5 unweighted support={unweighted:.3f} weighted={weighted:.3f}")
    print(f"ex5 weights under35={w['under35']:.2f} 35plus={w['35plus']:.2f} Kish n_eff={kish:.0f}")
    assert round(unweighted, 2) == 0.46 and round(weighted, 2) == 0.52
    assert np.isclose(w["under35"], 2.0) and np.isclose(w["35plus"], 0.75) and round(kish) == 800


def example_6_fpc() -> None:
    """Sampling half of a finite population shrinks the SE by sqrt(1 - f)."""
    f = 5_000 / 10_000
    print(f"ex6 finite population correction at f=0.5: SE multiplier={np.sqrt(1 - f):.3f}")
    assert round(np.sqrt(1 - f), 3) == 0.707


def figure(out: Path, reps: int = 4_000, seed: int = 5) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    pop = revenue_population()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, n in zip(ax, (100, 1_000, 10_000), strict=True):
        means = np.array([pop[rng.integers(0, pop.size, size=n)].mean() for _ in range(reps)])
        a.hist(means, bins=60, density=True, alpha=0.75)
        grid = np.linspace(means.min(), means.max(), 300)
        a.plot(grid, stats.norm.pdf(grid, pop.mean(), pop.std() / np.sqrt(n)), color="black")
        a.axvline(pop.mean(), ls="--", color="grey")
        a.set(title=f"n = {n:,}", xlabel="Sample mean revenue per user", yticks=[])
    fig.suptitle("Sampling distribution of mean revenue (95% zeros) against the CLT normal")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_standard_error()
    example_2_clt_is_slow_under_skew()
    example_3_stratified()
    example_4_cluster()
    example_5_survey_weights()
    example_6_fpc()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "clt-skewed-revenue.png")
