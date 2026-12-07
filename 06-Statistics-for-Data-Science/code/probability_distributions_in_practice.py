"""Numbers quoted in 02-Probability-Distributions-in-Practice.md.

Run from this folder: python probability_distributions_in_practice.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats


def ticket_counts(seed: int = 0, hours: int = 2_000) -> np.ndarray:
    """Hourly support tickets: negative binomial with mean 4 and size 2 (variance 12)."""
    rng = np.random.default_rng(seed)
    mu, size = 4.0, 2.0
    return rng.negative_binomial(size, size / (size + mu), size=hours)


def fit_nbinom(y: np.ndarray) -> tuple[float, float, float]:
    """MLE of (mean, size) for a negative binomial; returns (mu, size, loglik)."""

    def nll(theta: np.ndarray) -> float:
        mu, size = np.exp(theta)
        return -stats.nbinom.logpmf(y, size, size / (size + mu)).sum()

    res = optimize.minimize(nll, x0=np.log([y.mean(), 1.0]), method="Nelder-Mead")
    mu, size = np.exp(res.x)
    return float(mu), float(size), float(-res.fun)


def example_1_counts() -> None:
    """Poisson or negative binomial for hourly tickets, and what the choice does to the tail."""
    y = ticket_counts()
    mean, var = y.mean(), y.var(ddof=1)
    lam = mean
    ll_pois = stats.poisson.logpmf(y, lam).sum()
    mu, size, ll_nb = fit_nbinom(y)
    aic_pois, aic_nb = 2 * 1 - 2 * ll_pois, 2 * 2 - 2 * ll_nb
    print(f"ex1 mean={mean:.2f} var={var:.2f} dispersion index={var / mean:.2f}")
    print(f"ex1 NB MLE mu={mu:.2f} size={size:.2f}; AIC Poisson={aic_pois:.0f} NB={aic_nb:.0f}")

    k = 15
    p_emp = (y >= k).mean()
    p_pois = stats.poisson.sf(k - 1, lam)
    p_nb = stats.nbinom.sf(k - 1, size, size / (size + mu))
    print(f"ex1 P(>= {k} in an hour): empirical={p_emp:.4f} Poisson={p_pois:.2e} NB={p_nb:.4f}")
    print(f"ex1 hours per year with >= {k}: Poisson={8760 * p_pois:.2f} NB={8760 * p_nb:.0f}")

    assert round(mean, 2) == 3.98 and round(var, 2) == 12.24 and round(var / mean, 2) == 3.07
    assert abs(mu - 3.98) < 0.01 and abs(size - 1.90) < 0.01
    assert round(aic_pois) == 11517 and abs(aic_nb - 9816) < 1
    n_tail = int((y >= k).sum())
    print(f"ex1 hours with >= {k}: {n_tail} of {len(y)}")
    assert n_tail == 36 and len(y) == 2000 and abs(p_nb - 0.0146) < 0.0001
    assert round(p_pois, 7) == 1.91e-5
    assert round(1 / (8760 * p_pois)) == 6 and abs(aic_pois - aic_nb - 1701) < 1
    assert round(8760 * p_pois, 2) == 0.17 and abs(8760 * p_nb - 128) < 1


def waiting_times(seed: int = 1, n: int = 500) -> np.ndarray:
    """Days between a user's sessions: Weibull with shape 0.7 (bursty) and scale 2 days."""
    rng = np.random.default_rng(seed)
    return 2.0 * rng.weibull(0.7, size=n)


def example_2_waiting_times() -> None:
    """Exponential versus Weibull for gaps between sessions; AIC, KS and Anderson-Darling."""
    x = waiting_times()
    loc_e, scale_e = stats.expon.fit(x, floc=0)
    c_w, loc_w, scale_w = stats.weibull_min.fit(x, floc=0)
    ll_e = stats.expon.logpdf(x, loc_e, scale_e).sum()
    ll_w = stats.weibull_min.logpdf(x, c_w, loc_w, scale_w).sum()
    aic_e, aic_w = 2 * 1 - 2 * ll_e, 2 * 2 - 2 * ll_w
    print(f"ex2 exponential mean={scale_e:.2f}; Weibull shape={c_w:.2f} scale={scale_w:.2f}")
    print(f"ex2 AIC exponential={aic_e:.0f} Weibull={aic_w:.0f}")

    naive_e = stats.kstest(x, "expon", args=(loc_e, scale_e)).pvalue
    naive_w = stats.kstest(x, "weibull_min", args=(c_w, loc_w, scale_w)).pvalue
    print(f"ex2 naive KS p-value: exponential={naive_e:.2e} Weibull={naive_w:.2f}")
    assert round(scale_e, 2) == 2.45 and abs(c_w - 0.69) < 0.01 and abs(scale_w - 1.91) < 0.01
    assert round(aic_e) == 1900 and abs(aic_w - 1766) < 1
    assert abs(naive_e / 5.8e-12 - 1) < 0.01 and abs(naive_w - 0.94) < 0.01

    gof = stats.goodness_of_fit(
        stats.weibull_min,
        x,
        known_params={"loc": 0.0},
        statistic="ad",
        n_mc_samples=499,
        rng=np.random.default_rng(11),
    )
    print(f"ex2 parametric-bootstrap Anderson-Darling p-value for Weibull={gof.pvalue:.2f}")
    assert abs(gof.pvalue - 0.53) < 0.02

    p_tail_e = stats.expon.sf(14, loc_e, scale_e)
    p_tail_w = stats.weibull_min.sf(14, c_w, loc_w, scale_w)
    p_tail_emp = (x > 14).mean()
    print(
        f"ex2 P(gap > 14 days): empirical={p_tail_emp:.3f} exponential={p_tail_e:.4f} "
        f"Weibull={p_tail_w:.3f}"
    )
    assert round(p_tail_emp, 3) == 0.018 and abs(p_tail_w - 0.019) < 0.001
    assert round(p_tail_e, 4) == 0.0033 and p_tail_w / p_tail_e > 5


def example_3_naive_ks_is_conservative(reps: int = 2_000, n: int = 200, seed: int = 3) -> None:
    """Plugging fitted parameters into kstest makes the test far too lenient (Lilliefors)."""
    rng = np.random.default_rng(seed)
    rejections = 0
    for _ in range(reps):
        x = rng.exponential(scale=3.0, size=n)
        rejections += stats.kstest(x, "expon", args=(0, x.mean())).pvalue < 0.05
    rate = rejections / reps
    print(f"ex3 naive KS with estimated rate: type I error at nominal 5% = {rate:.3%}")
    assert round(rate, 4) == 0.0065 and round(0.05 / rate) == 8


def example_4_big_n_rejects_tiny_misfit(seed: int = 4) -> None:
    """With 200,000 rows, KS rejects a t(20) as normal although the CDFs differ by under 0.01."""
    rng = np.random.default_rng(seed)
    x = rng.standard_t(20, size=200_000)
    res = stats.kstest(x, stats.norm(x.mean(), x.std(ddof=1)).cdf)
    grid = np.linspace(-5, 5, 20_001)
    sd_t = np.sqrt(20 / 18)
    max_gap = np.max(np.abs(stats.t.cdf(grid, 20) - stats.norm.cdf(grid, scale=sd_t)))
    print(f"ex4 KS D={res.statistic:.4f} p={res.pvalue:.1e}; true max CDF gap={max_gap:.4f}")
    q_t, q_n = stats.t.ppf(0.999, 20), stats.norm.ppf(0.999, scale=sd_t)
    print(f"ex4 99.9th percentile: t(20)={q_t:.2f} matched normal={q_n:.2f}")
    assert round(np.log10(res.pvalue)) == -10
    assert round(res.statistic, 4) == 0.0077 and round(max_gap, 4) == 0.0074
    assert round(q_t, 2) == 3.55 and round(q_n, 2) == 3.26


def example_5_proportions(seed: int = 5) -> None:
    """Conversion rates of 300 stores: fit a Beta and read off the spread of true rates."""
    rng = np.random.default_rng(seed)
    p_true = rng.beta(8, 92, size=300)
    visits = 2_000
    conv = rng.binomial(visits, p_true)
    rate = conv / visits
    a, b, _, _ = stats.beta.fit(rate, floc=0, fscale=1)
    lo, hi = stats.beta.ppf([0.05, 0.95], a, b)
    print(
        f"ex5 Beta fit a={a:.1f} b={b:.1f} mean={a / (a + b):.3f}; "
        f"90% of stores in [{lo:.3f}, {hi:.3f}]"
    )
    true_lo, true_hi = stats.beta.ppf([0.05, 0.95], 8, 92)
    print(f"ex5 true Beta(8, 92) 90% range [{true_lo:.3f}, {true_hi:.3f}]")
    assert abs(a - 8.3) < 0.1 and abs(b - 93.3) < 0.1 and abs(a / (a + b) - 0.082) < 0.001
    assert abs(lo - 0.042) < 0.001 and abs(hi - 0.131) < 0.001
    assert round(true_lo, 3) == 0.041 and round(true_hi, 3) == 0.129
    a0, b0, _, _ = stats.beta.fit(p_true, floc=0, fscale=1)
    lo0, hi0 = stats.beta.ppf([0.05, 0.95], a0, b0)
    widening = (hi - lo) / (hi0 - lo0)
    print(
        f"ex5 90% width: fit={hi - lo:.3f} true={true_hi - true_lo:.3f}; "
        f"observed mean rate={rate.mean():.3f} (true 0.080); "
        f"fit to observed rates is {widening - 1:.0%} wider than a fit to the true rates"
    )
    assert abs((hi - lo) - 0.088) < 0.001 and round(true_hi - true_lo, 3) == 0.088
    assert round(rate.mean(), 3) == 0.082
    assert abs(widening - 1.06) < 0.02


def example_6_heavy_tail(seed: int = 6) -> None:
    """A lognormal fit to Pareto data misses the tail quantiles by a growing factor."""
    rng = np.random.default_rng(seed)
    alpha, xm = 1.5, 1.0
    x = xm * (1 + rng.pareto(alpha, size=5_000))
    s, loc, scale = stats.lognorm.fit(x, floc=0)
    for q in (0.5, 0.99, 0.9999):
        emp = np.quantile(x, q)
        ln = stats.lognorm.ppf(q, s, loc, scale)
        true = xm * (1 - q) ** (-1 / alpha)
        print(f"ex6 q={q}: true={true:.1f} empirical={emp:.1f} lognormal fit={ln:.1f}")
    true_99, true_9999 = xm * (1e-2) ** (-1 / alpha), xm * (1e-4) ** (-1 / alpha)
    ln_99, ln_9999 = stats.lognorm.ppf([0.99, 0.9999], s, loc, scale)
    assert round(true_99, 1) == 21.5 and round(ln_99, 1) == 8.5
    assert round(true_9999, 1) == 464.2 and round(ln_9999, 1) == 20.7
    assert round(np.quantile(x, 0.9999), 1) == 252.9 and round(np.quantile(x, 0.99), 1) == 18.9
    assert round(xm * 0.5 ** (-1 / alpha), 1) == 1.6
    assert round(stats.lognorm.ppf(0.5, s, loc, scale), 1) == 1.9 and round(np.median(x), 1) == 1.6


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    x = np.sort(waiting_times())
    n = len(x)
    pp = (np.arange(1, n + 1) - 0.5) / n
    loc_e, scale_e = stats.expon.fit(x, floc=0)
    c_w, loc_w, scale_w = stats.weibull_min.fit(x, floc=0)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    panels = [
        (stats.expon.ppf(pp, loc_e, scale_e), "Exponential fit"),
        (stats.weibull_min.ppf(pp, c_w, loc_w, scale_w), f"Weibull fit (shape {c_w:.2f})"),
    ]
    for a, (theo, title) in zip(ax, panels, strict=True):
        a.scatter(theo, x, s=8, alpha=0.6)
        hi = max(theo.max(), x.max())
        a.plot([0, hi], [0, hi], "--", color="grey")
        a.set(xlabel="Theoretical quantile (days)", ylabel="Observed gap (days)", title=title)
        a.grid(alpha=0.3)
    fig.suptitle("QQ plots: gaps between sessions")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_counts()
    example_2_waiting_times()
    example_3_naive_ks_is_conservative()
    example_4_big_n_rejects_tiny_misfit()
    example_5_proportions()
    example_6_heavy_tail()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "qq-exponential-vs-weibull.png")
