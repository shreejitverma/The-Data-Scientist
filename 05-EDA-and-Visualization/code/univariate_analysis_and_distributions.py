"""Numbers quoted in 02-Univariate-Analysis-and-Distributions.md.

Run from this folder: python univariate_analysis_and_distributions.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def lognormal_sample(n: int = 2_000, seed: int = 1) -> np.ndarray:
    """Order values in dollars: lognormal with median exp(4) = 54.6 and sigma = 1."""
    return np.random.default_rng(seed).lognormal(mean=4.0, sigma=1.0, size=n)


def bimodal_sample(n: int = 1_000, seed: int = 2) -> np.ndarray:
    """Session lengths from two user types: 70% casual around 0, 30% power users around 3."""
    rng = np.random.default_rng(seed)
    casual = rng.random(n) < 0.7
    return np.where(casual, rng.normal(0.0, 1.0, n), rng.normal(3.0, 0.5, n))


def example_1_bin_rules() -> None:
    x = lognormal_sample()
    n = len(x)
    q1, q3 = np.percentile(x, [25, 75])
    fd_width = 2 * (q3 - q1) / n ** (1 / 3)
    sturges_bins = int(np.ceil(np.log2(n))) + 1
    bins = {rule: len(np.histogram_bin_edges(x, bins=rule)) - 1 for rule in ["sturges", "fd"]}
    logx = np.log(x)
    log_fd = len(np.histogram_bin_edges(logx, bins="fd")) - 1
    print(f"ex1 n={n} IQR={q3 - q1:.1f} FD width={fd_width:.2f} range={x.max() - x.min():.0f}")
    print(f"ex1 sturges bins={bins['sturges']} (formula {sturges_bins}) fd bins={bins['fd']}")
    print(f"ex1 fd bins on log scale={log_fd}")
    assert round(np.exp(4.0)) == 55
    assert round(q3 - q1, 1) == 79.5
    assert round(x.max() - x.min()) == 2324
    assert bins["sturges"] == sturges_bins == 12
    assert round((x.max() - x.min()) / sturges_bins) == 194
    assert round(fd_width, 1) == 12.6
    assert bins["fd"] == 185
    assert log_fd == 34


def count_modes(x: np.ndarray, factor: float) -> int:
    kde = stats.gaussian_kde(x, bw_method=factor)
    grid = np.linspace(x.min() - 1, x.max() + 1, 2_000)
    d = kde(grid)
    return int(np.sum((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])))


def example_2_kde_bandwidth() -> None:
    x = bimodal_sample()
    n = len(x)
    scott = n ** (-1 / 5)
    scipy_silverman = (n * 3 / 4) ** (-1 / 5)
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    silverman_rot = 0.9 * min(sd, iqr / 1.34) * n ** (-1 / 5)
    modes = {f: count_modes(x, f) for f in [0.03, scott, 1.0]}
    print(f"ex2 sd={sd:.2f} scott factor={scott:.3f} -> bandwidth={scott * sd:.3f}")
    print(f"ex2 scipy 'silverman' bandwidth={scipy_silverman * sd:.3f}")
    print(f"ex2 Silverman rule of thumb 0.9*min(sd, IQR/1.34)*n^-1/5={silverman_rot:.3f}")
    print(f"ex2 modes by bandwidth factor={modes}")
    assert np.isclose(stats.gaussian_kde(x).factor, scott)
    assert round(scott, 3) == 0.251 and round(sd, 2) == 1.65
    assert round(scott * sd, 2) == 0.42
    assert round(silverman_rot, 2) == 0.37
    assert round(scipy_silverman * sd, 2) == 0.44
    assert modes[scott] == 2
    assert modes[0.03] > 5, "undersmoothing invents modes"
    assert modes[0.03] == 31
    assert modes[1.0] == 1, "oversmoothing hides the power users"


def example_3_box_plot_flags() -> None:
    z = stats.norm.ppf(0.75)
    normal_rate = 2 * stats.norm.sf(z + 1.5 * 2 * z)
    upper_fence = np.exp(z) + 1.5 * (np.exp(z) - np.exp(-z))
    upper_fence_log = np.log(upper_fence)
    lognormal_rate = stats.norm.sf(upper_fence_log)
    x = lognormal_sample(100_000, seed=3)

    def flagged(v: np.ndarray) -> float:
        q1, q3 = np.percentile(v, [25, 75])
        return float(np.mean((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))))

    raw_rate, log_rate = flagged(x), flagged(np.log(x))
    print(f"ex3 normal: Q3={z:.4f} sd, IQR={2 * z:.3f} sd, upper fence={4 * z:.3f} sd")
    print(f"ex3 theory: normal flagged={normal_rate:.4f} lognormal flagged={lognormal_rate:.4f}")
    print(f"ex3 lognormal upper fence={upper_fence:.3f} times the median scale")
    print(f"ex3 sample: raw flagged={raw_rate:.4f} log flagged={log_rate:.4f}")
    assert round(z, 4) == 0.6745 and round(2 * z, 3) == 1.349 and round(4 * z, 3) == 2.698
    assert round(normal_rate, 4) == 0.0070
    assert round(lognormal_rate, 4) == 0.0776
    assert round(upper_fence, 2) == 4.14
    assert round(raw_rate, 4) == 0.0771
    assert round(log_rate, 4) == 0.0069
    assert abs(raw_rate - lognormal_rate) < 0.003
    assert abs(log_rate - normal_rate) < 0.001


def example_4_skew_log_ecdf_qq() -> None:
    x = lognormal_sample()
    logx = np.log(x)
    mean, median = x.mean(), np.median(x)
    frac_below_mean = np.mean(x < mean)
    theory_below_mean = stats.norm.cdf(0.5)  # P(X < E X) = Phi(sigma / 2) for a lognormal
    p90 = np.quantile(x, 0.9)
    skew_raw, skew_log = stats.skew(x), stats.skew(logx)
    r_raw = stats.probplot(x, dist="norm")[1][2]
    r_log = stats.probplot(logx, dist="norm")[1][2]
    print(f"ex4 mean={mean:.1f} median={median:.1f} P(X < mean)={frac_below_mean:.3f}")
    print(f"ex4 theory P(X < mean)={theory_below_mean:.3f} p90={p90:.0f}")
    print(f"ex4 skew raw={skew_raw:.2f} log={skew_log:.2f}")
    print(f"ex4 QQ correlation raw={r_raw:.3f} log={r_log:.4f}")
    assert round(mean) == 90 and round(median) == 53
    assert round(theory_below_mean, 2) == 0.69 and abs(frac_below_mean - theory_below_mean) < 0.02
    assert round(frac_below_mean, 3) == 0.689 and round(theory_below_mean, 3) == 0.691
    assert round(p90) == 195
    assert round(skew_raw) == 6 and abs(skew_log) < 0.1
    assert round(skew_log, 2) == 0.04
    assert round(r_raw, 2) == 0.74 and r_log > 0.999
    assert round(r_raw, 3) == 0.744 and round(r_log, 4) == 0.9997


def figures() -> None:
    import matplotlib.pyplot as plt

    x = lognormal_sample()
    b = bimodal_sample()
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6))
    hist_specs = [(5, "5 bins: too coarse"), ("fd", "Freedman-Diaconis"), (600, "600 bins: noise")]
    for a, (bins, label) in zip(ax[0], hist_specs, strict=True):
        a.hist(x, bins=bins, color="#4c72b0", range=(0, 500))
        a.set(title=label, xlabel="order value ($)", xlim=(0, 500))
    grid = np.linspace(-4, 5.5, 600)
    kde_specs = [(0.03, "too small"), (None, "Scott's rule"), (1.0, "too large")]
    for a, (f, label) in zip(ax[1], kde_specs, strict=True):
        a.hist(b, bins=40, density=True, color="#dddddd")
        a.plot(grid, stats.gaussian_kde(b, bw_method=f)(grid), color="#c44e52", lw=2)
        title = label if f is None else f"bandwidth {label}"
        a.set(title=title, xlabel="session length (standardized)")
    ax[0][0].set_ylabel("count")
    ax[1][0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(ASSETS / "histogram-bins-and-kde-bandwidth.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    xs = np.sort(x)
    ax[0].step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color="#4c72b0")
    ax[0].axvline(np.median(x), color="#55a868", ls="--", label=f"median {np.median(x):.0f}")
    ax[0].axvline(x.mean(), color="#c44e52", ls="--", label=f"mean {x.mean():.0f}")
    ax[0].set(xlim=(0, 400), title="ECDF of order value", xlabel="order value ($)")
    ax[0].set_ylabel("fraction of orders at or below")
    ax[0].legend(loc="lower right")
    for a, v, title in [(ax[1], x, "QQ vs normal: raw"), (ax[2], np.log(x), "QQ vs normal: log")]:
        (osm, osr), (slope, icpt, r) = stats.probplot(v, dist="norm")
        a.scatter(osm, osr, s=4, color="#4c72b0")
        a.plot(osm, slope * osm + icpt, color="#c44e52")
        a.set(title=f"{title} (r={r:.4f})", xlabel="normal quantiles", ylabel="sample quantiles")
    fig.tight_layout()
    fig.savefig(ASSETS / "skew-ecdf-and-qq-plots.png", dpi=110)
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    example_1_bin_rules()
    example_2_kde_bandwidth()
    example_3_box_plot_flags()
    example_4_skew_log_ecdf_qq()
    if "--figures" in sys.argv:
        figures()
