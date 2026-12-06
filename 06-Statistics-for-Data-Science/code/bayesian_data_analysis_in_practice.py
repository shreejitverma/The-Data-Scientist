"""Numbers quoted in 11-Bayesian-Data-Analysis-in-Practice.md.

Everything runs on numpy and scipy: conjugate updates, a grid approximation, and a
random-walk Metropolis sampler with split R-hat and effective sample size written out.

Run from this folder: python bayesian_data_analysis_in_practice.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit


def example_1_beta_binomial_ab(seed: int = 0, draws: int = 200_000) -> None:
    """A/B conversion with an informative prior: prior predictive, posterior, P(B > A), loss."""
    rng = np.random.default_rng(seed)
    a0, b0 = 5.0, 95.0  # prior: conversion around 5%, worth 100 pseudo-visitors
    n = 2_000
    prior_p = rng.beta(a0, b0, draws)
    prior_pred = rng.binomial(n, prior_p)
    lo, hi = np.quantile(prior_pred, [0.05, 0.95])
    print(f"ex1 prior predictive conversions out of {n}: 90% in [{lo:.0f}, {hi:.0f}]")
    assert (lo, hi) == (39.0, 182.0)

    conv_a, conv_b = 100, 128
    post_a = stats.beta(a0 + conv_a, b0 + n - conv_a)
    post_b = stats.beta(a0 + conv_b, b0 + n - conv_b)
    pa, pb = post_a.rvs(draws, random_state=rng), post_b.rvs(draws, random_state=rng)
    p_b_better = np.mean(pb > pa)
    lift = pb / pa - 1
    l_lo, l_hi = np.quantile(lift, [0.025, 0.975])
    loss_ship_b = np.mean(np.maximum(pa - pb, 0))
    loss_keep_a = np.mean(np.maximum(pb - pa, 0))
    print(
        f"ex1 posterior means A={post_a.mean():.4f} B={post_b.mean():.4f} P(B > A)={p_b_better:.3f}"
    )
    print(f"ex1 lift 95% credible interval [{l_lo:.1%}, {l_hi:.1%}]")
    print(f"ex1 expected loss: ship B={loss_ship_b:.5f} keep A={loss_keep_a:.5f}")
    assert round(post_a.mean(), 4) == 0.0500 and round(post_b.mean(), 4) == 0.0633
    assert round(p_b_better, 3) == 0.970 and round(l_lo, 3) == -0.010 and round(l_hi, 3) == 0.629
    assert round(loss_ship_b, 5) == 0.00008 and round(loss_keep_a, 5) == 0.01343


def example_2_prior_sensitivity(seed: int = 1, draws: int = 200_000) -> None:
    """Small test, three priors: how much does the conclusion depend on the prior?"""
    rng = np.random.default_rng(seed)
    n, conv_a, conv_b = 300, 12, 21
    priors = {
        "flat Beta(1,1)": (1, 1),
        "weak Beta(5,95)": (5, 95),
        "strong Beta(50,950)": (50, 950),
    }
    out = {}
    for name, (a, b) in priors.items():
        pa = rng.beta(a + conv_a, b + n - conv_a, draws)
        pb = rng.beta(a + conv_b, b + n - conv_b, draws)
        out[name] = (np.mean(pb > pa), np.median(pb / pa - 1))
        print(f"ex2 {name:20s} P(B > A)={out[name][0]:.3f} median lift={out[name][1]:.1%}")
    expected = {
        "flat Beta(1,1)": (0.945, 0.711),
        "weak Beta(5,95)": (0.923, 0.540),
        "strong Beta(50,950)": (0.790, 0.146),
    }
    for name, (p_better, lift) in expected.items():
        assert np.allclose(out[name], (p_better, lift), atol=6e-4), name
    assert round(out["flat Beta(1,1)"][1] / out["strong Beta(50,950)"][1]) == 5


def example_3_grid_normal(seed: int = 2) -> None:
    """Twelve latency measurements: joint grid posterior for mean and SD, prior 1/sigma."""
    rng = np.random.default_rng(seed)
    x = rng.normal(250, 30, 12)
    mu = np.linspace(180, 320, 701)
    sigma = np.linspace(5, 120, 576)
    M, S = np.meshgrid(mu, sigma, indexing="ij")
    loglik = stats.norm.logpdf(x[:, None, None], M, S).sum(axis=0) - np.log(S)  # p(sigma) ~ 1/sigma
    post = np.exp(loglik - loglik.max())
    post /= post.sum()
    marg_mu = post.sum(axis=1)
    cdf = np.cumsum(marg_mu)
    lo, hi = mu[np.searchsorted(cdf, 0.025)], mu[np.searchsorted(cdf, 0.975)]
    t_lo, t_hi = stats.t.interval(0.95, 11, x.mean(), x.std(ddof=1) / np.sqrt(12))
    print(f"ex3 mean={x.mean():.1f} grid 95% interval [{lo:.1f}, {hi:.1f}]")
    print(f"ex3 t-interval [{t_lo:.1f}, {t_hi:.1f}]")
    assert abs(lo - t_lo) < 0.5 and abs(hi - t_hi) < 0.5
    assert round(x.mean(), 1) == 251.5 and (round(lo, 1), round(hi, 1)) == (230.6, 272.2)
    assert (round(t_lo, 1), round(t_hi, 1)) == (230.7, 272.3)


# Bioassay data (Racine, Grieve, Fluhler and Smith 1986; Gelman et al. BDA3 section 3.7)
DOSE = np.array([-0.86, -0.30, -0.05, 0.73])
N = np.array([5, 5, 5, 5])
DEATHS = np.array([0, 1, 3, 5])


def log_post(theta: np.ndarray) -> float:
    a, b = theta
    p = np.clip(expit(a + b * DOSE), 1e-12, 1 - 1e-12)
    return float(np.sum(DEATHS * np.log(p) + (N - DEATHS) * np.log1p(-p)))  # flat prior


def metropolis(n_iter: int, step: float, start: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    chain = np.empty((n_iter, 2))
    cur, cur_lp = start.copy(), log_post(start)
    for i in range(n_iter):
        prop = cur + rng.normal(0, step, 2) * np.array([1.0, 5.0])
        prop_lp = log_post(prop)
        if np.log(rng.random()) < prop_lp - cur_lp:
            cur, cur_lp = prop, prop_lp
        chain[i] = cur
    return chain


def split_rhat(chains: np.ndarray) -> float:
    """chains: (m, n) draws of one scalar; split each chain in half (Gelman et al. BDA3)."""
    m, n = chains.shape
    half = n // 2
    c = np.concatenate([chains[:, :half], chains[:, half : 2 * half]])
    w = c.var(axis=1, ddof=1).mean()
    b = half * c.mean(axis=1).var(ddof=1)
    var_plus = (half - 1) / half * w + b / half
    return float(np.sqrt(var_plus / w))


def ess(chains: np.ndarray) -> float:
    """Effective sample size from autocorrelations with Geyer's initial positive sequence."""
    m, n = chains.shape
    centered = chains - chains.mean(axis=1, keepdims=True)
    acov = np.array(
        [np.fft.irfft(np.abs(np.fft.rfft(c, 2 * n)) ** 2)[:n] / n for c in centered]
    ).mean(axis=0)
    w = chains.var(axis=1, ddof=1).mean()
    var_plus = w * (n - 1) / n + chains.mean(axis=1).var(ddof=1)
    rho = 1 - (w - acov) / var_plus
    rho[0] = 1.0
    total, t = 0.0, 0
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        total += pair
        t += 2
    return float(m * n / (2 * total - 1))


def example_4_mcmc_diagnostics(seed: int = 3) -> None:
    """Four chains on the bioassay model: a badly tuned and a well tuned sampler."""
    rng = np.random.default_rng(seed)
    starts = np.array([[-2.0, -5.0], [3.0, 30.0], [0.0, 10.0], [2.0, 1.0]])
    results = {}
    for label, step in (("tiny step", 0.02), ("tuned step", 1.0)):
        chains = np.stack([metropolis(10_000, step, s, rng)[5_000:] for s in starts])
        beta = chains[:, :, 1]
        acc = np.mean(np.any(np.diff(chains, axis=1) != 0, axis=2))
        results[label] = (split_rhat(beta), ess(beta), acc, chains)
        print(
            f"ex4 {label:10s}: R-hat(beta)={results[label][0]:.3f} "
            f"ESS(beta)={results[label][1]:.0f} of {beta.size} acceptance={acc:.2f}"
        )
    chains = results["tuned step"][3].reshape(-1, 2)
    ld50 = -chains[chains[:, 1] > 0, 0] / chains[chains[:, 1] > 0, 1]
    lo, hi = np.quantile(ld50, [0.025, 0.975])
    print(f"ex4 P(beta > 0)={np.mean(chains[:, 1] > 0):.3f} LD50 95% interval [{lo:.2f}, {hi:.2f}]")
    assert round(results["tiny step"][0], 2) == 2.50 and round(results["tiny step"][1]) == 3
    assert round(results["tuned step"][0], 3) == 1.002 and round(results["tuned step"][1]) == 1056
    assert round(results["tiny step"][2], 2) == 0.99 and round(results["tuned step"][2], 2) == 0.48
    assert round(lo, 2) == -0.27 and round(hi, 2) == 0.12
    assert np.mean(chains[:, 1] > 0) == 1.0 and chains.shape[0] == 20_000


def example_5_posterior_predictive_check(seed: int = 4, draws: int = 4_000) -> None:
    """A gamma-Poisson model for overdispersed daily signups fails a check on the variance."""
    rng = np.random.default_rng(seed)
    y = rng.negative_binomial(3, 3 / (3 + 20), size=60)  # mean 20, variance about 153
    a, b = 1.0 + y.sum(), 0.01 + len(y)  # Gamma(1, 0.01) prior on the Poisson rate
    lam = rng.gamma(a, 1 / b, draws)
    reps = rng.poisson(lam[:, None], size=(draws, len(y)))
    t_obs = y.var(ddof=1)
    t_rep = reps.var(axis=1, ddof=1)
    ppp = np.mean(t_rep >= t_obs)
    print(f"ex5 observed variance={t_obs:.1f}; replicated 99th pct={np.quantile(t_rep, 0.99):.1f}")
    print(f"ex5 posterior predictive p-value for the variance={ppp:.4f}")
    t_mean = reps.mean(axis=1)
    ppp_mean = np.mean(t_mean >= y.mean())
    print(f"ex5 posterior predictive p-value for the mean={ppp_mean:.2f}")
    assert round(t_obs, 1) == 165.0 and round(np.quantile(t_rep, 0.99), 1) == 31.7
    assert ppp == 0.0 and round(ppp_mean, 2) == 0.52
    assert np.sqrt(y.mean() / t_obs) < 0.5, "Poisson predictive SD is under half the real SD"


if __name__ == "__main__":
    example_1_beta_binomial_ab()
    example_2_prior_sensitivity()
    example_3_grid_normal()
    example_4_mcmc_diagnostics()
    example_5_posterior_predictive_check()
