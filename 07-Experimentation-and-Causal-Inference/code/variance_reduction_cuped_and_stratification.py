"""Numbers quoted in 04-Variance-Reduction-CUPED-and-Stratification.md.

Run from this folder: python variance_reduction_cuped_and_stratification.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

TAU = 0.1  # true treatment effect on the in-experiment metric
SD = 3.0
Z = stats.norm.ppf(0.975)


def draw(rng, rho: float, n: int, sims: int):
    """Pre-period metric x and in-experiment metric y with corr(x, y) = rho in each arm."""
    x = rng.normal(10, SD, size=(2, sims, n))
    e = rng.normal(0, SD, size=(2, sims, n))
    y = 10 + rho * (x - 10) + np.sqrt(1 - rho**2) * e
    y[1] += TAU
    return x, y


def cuped(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """theta from the pooled arms (treatment-independent), then y - theta * (x - mean x)."""
    xc = x - x.mean(axis=(0, 2), keepdims=True)
    yc = y - y.mean(axis=(0, 2), keepdims=True)
    theta = (xc * yc).sum(axis=(0, 2)) / (xc**2).sum(axis=(0, 2))
    return y - theta[None, :, None] * xc


def example_1_cuped_by_rho() -> dict[float, float]:
    """Variance of the difference in means with and without CUPED, over 1,000 experiments."""
    rng = np.random.default_rng(10)
    n, sims = 5_000, 1_000
    ratios = {}
    for rho in (0.3, 0.5, 0.7, 0.9):
        x, y = draw(rng, rho, n, sims)
        d_raw = y[1].mean(axis=1) - y[0].mean(axis=1)
        y_adj = cuped(x, y)
        d_cuped = y_adj[1].mean(axis=1) - y_adj[0].mean(axis=1)
        ratio = d_cuped.var(ddof=1) / d_raw.var(ddof=1)
        ratios[rho] = ratio
        bias_se = d_cuped.std(ddof=1) / np.sqrt(sims)
        print(
            f"ex1 rho={rho}: var ratio={ratio:.3f} (theory {1 - rho**2:.3f}) "
            f"mean raw={d_raw.mean():.4f} mean cuped={d_cuped.mean():.4f}"
        )
        assert abs(d_cuped.mean() - TAU) < 4 * bias_se, "CUPED stays unbiased"
        if rho == 0.7:
            assert round(d_cuped.mean(), 4) == 0.0997
        assert abs(ratio - (1 - rho**2)) < 0.1 * (1 - rho**2) + 0.02
    assert round(ratios[0.7], 3) == 0.529 and round(ratios[0.9], 3) == 0.195
    assert round(ratios[0.3], 3) == 0.921 and round(ratios[0.5], 3) == 0.748
    se_factor = [round(float(np.sqrt(1 - r**2)), 2) for r in (0.3, 0.5, 0.7, 0.9)]
    assert se_factor == [0.95, 0.87, 0.71, 0.44]
    assert round(np.sqrt(2 / (sims - 1)), 3) == 0.045
    rel_se = {rho: 2 * rho / np.sqrt(sims - 1) for rho in ratios}
    shown = ", ".join(f"rho={rho}: {se:.3f}" for rho, se in rel_se.items())
    print(f"ex1 relative standard error of the variance ratio: {shown}")
    assert round(rel_se[0.3], 3) == 0.019 and round(rel_se[0.9], 3) == 0.057
    rho_equal = 1 / np.sqrt(2)
    print(f"ex1 the ratio is less noisy than one variance estimate when rho < {rho_equal:.3f}")
    assert round(rho_equal, 3) == 0.707
    assert all((rel_se[r] < np.sqrt(2 / (sims - 1))) == (r < rho_equal) for r in rel_se)
    for rho, ratio in ratios.items():
        assert abs(ratio / (1 - rho**2) - 1) < rel_se[rho]
    return ratios


def example_2_power_gain() -> None:
    """At rho = 0.7 and 5,000 users per arm, power for TAU = 0.1 with and without CUPED."""
    rng = np.random.default_rng(11)
    n, sims, rho = 5_000, 2_000, 0.7
    x, y = draw(rng, rho, n, sims)

    def reject(v: np.ndarray) -> np.ndarray:
        d = v[1].mean(axis=1) - v[0].mean(axis=1)
        se = np.sqrt(v[0].var(axis=1, ddof=1) / n + v[1].var(axis=1, ddof=1) / n)
        return np.abs(d / se) > Z

    p_raw, p_cuped = reject(y).mean(), reject(cuped(x, y)).mean()
    se_raw = SD * np.sqrt(2 / n)
    a_raw = stats.norm.cdf(TAU / se_raw - Z)
    a_cuped = stats.norm.cdf(TAU / (se_raw * np.sqrt(1 - rho**2)) - Z)
    print(
        f"ex2 power raw={p_raw:.3f} (theory {a_raw:.3f}) cuped={p_cuped:.3f} (theory {a_cuped:.3f})"
    )
    print(f"ex2 equivalent sample-size saving={rho**2:.0%}")
    assert round(a_raw, 3) == 0.385 and round(a_cuped, 3) == 0.646
    assert abs(p_raw - a_raw) < 0.035 and abs(p_cuped - a_cuped) < 0.035
    assert round(p_raw, 3) == 0.368 and round(p_cuped, 3) == 0.660
    assert round(rho**2, 2) == 0.49


def example_3_regression_equivalence() -> None:
    """OLS of y on treatment and centered x gives (almost) the CUPED estimate."""
    rng = np.random.default_rng(12)
    x, y = draw(rng, 0.7, 5_000, 1)
    df = pd.DataFrame(
        {
            "y": np.r_[y[0, 0], y[1, 0]],
            "x": np.r_[x[0, 0], x[1, 0]],
            "t": np.r_[np.zeros(5_000), np.ones(5_000)],
        }
    )
    df["xc"] = df["x"] - df["x"].mean()
    adj = cuped(x, y)
    d_cuped = adj[1, 0].mean() - adj[0, 0].mean()
    d_raw = y[1, 0].mean() - y[0, 0].mean()
    fit = smf.ols("y ~ t + xc", data=df).fit(cov_type="HC2")
    lin = smf.ols("y ~ t * xc", data=df).fit(cov_type="HC2")
    se_raw = smf.ols("y ~ t", data=df).fit(cov_type="HC2").bse["t"]
    print(f"ex3 raw diff={d_raw:.4f} cuped={d_cuped:.4f} ols={fit.params['t']:.4f}", end=" ")
    print(f"lin={lin.params['t']:.4f}")
    print(f"ex3 se raw={se_raw:.4f} ols={fit.bse['t']:.4f} lin (interacted)={lin.bse['t']:.4f}")
    assert abs(d_cuped - fit.params["t"]) < 2e-3 and round(d_cuped, 3) == 0.069
    assert round(d_raw, 3) == 0.107 and abs(fit.params["t"] - 0.069) < 1e-3
    assert abs(se_raw - 0.0603) < 1e-4 and abs(fit.bse["t"] - 0.0428) < 1e-4
    assert abs(lin.bse["t"] - 0.0428) < 1e-4 and abs(lin.params["t"] - 0.069) < 1e-3
    assert abs(fit.bse["t"] / se_raw - 0.71) < 0.01


def example_4_post_stratification() -> None:
    """Platform strata with different means; post-stratify on known population shares."""
    rng = np.random.default_rng(13)
    w = np.array([0.5, 0.3, 0.2])
    mu = np.array([5.0, 10.0, 20.0])
    n, sims, tau = 3_000, 2_000, 0.3
    raw, post = np.empty(sims), np.empty(sims)
    for s in range(sims):
        est = []
        for arm in range(2):
            g = rng.choice(3, size=n, p=w)
            yy = rng.normal(mu[g] + tau * arm, 4.0)
            means = np.array([yy[g == k].mean() for k in range(3)])
            est.append((yy.mean(), (w * means).sum()))
        raw[s] = est[1][0] - est[0][0]
        post[s] = est[1][1] - est[0][1]
    between = (w * (mu - (w * mu).sum()) ** 2).sum()
    share = between / (between + 16.0)
    ratio = post.var(ddof=1) / raw.var(ddof=1)
    print(f"ex4 between-strata variance share={share:.3f} -> theory var ratio={1 - share:.3f}")
    print(f"ex4 simulated var ratio post/raw={ratio:.3f}")
    print(f"ex4 means raw={raw.mean():.3f} post-stratified={post.mean():.3f}")
    assert round(share, 3) == 0.668 and round(1 - share, 3) == 0.332
    assert abs(ratio - (1 - share)) < 0.03
    assert round(ratio, 3) == 0.334
    assert abs(post.mean() - tau) < 0.01
    assert round(raw.mean(), 3) == 0.301 and round(post.mean(), 3) == 0.299


def example_5_post_treatment_covariate() -> None:
    """Failure mode: adjusting for a covariate measured after treatment started."""
    rng = np.random.default_rng(14)
    n, sims = 5_000, 1_000
    est_bad, est_good = np.empty(sims), np.empty(sims)
    for s in range(sims):
        t = np.r_[np.zeros(n), np.ones(n)]
        engagement = rng.normal(0, 1, 2 * n) + 0.5 * t  # moved by the treatment
        pre = rng.normal(0, 1, 2 * n)
        y = 1.0 * engagement + 0.5 * pre + rng.normal(0, 1, 2 * n)  # total effect of t is 0.5
        X_bad = np.column_stack([np.ones(2 * n), t, engagement - engagement.mean()])
        X_good = np.column_stack([np.ones(2 * n), t, pre - pre.mean()])
        est_bad[s] = np.linalg.lstsq(X_bad, y, rcond=None)[0][1]
        est_good[s] = np.linalg.lstsq(X_good, y, rcond=None)[0][1]
    print(f"ex5 true effect=0.5 pre-period adjusted={est_good.mean():.3f}")
    print(f"ex5 adjusted for a post-treatment covariate={est_bad.mean():.3f}")
    assert abs(est_good.mean() - 0.5) < 0.01
    assert abs(est_bad.mean()) < 0.01, "the covariate absorbs the whole effect"
    assert abs(est_good.mean() - 0.498) < 5e-4 and abs(est_bad.mean() + 0.001) < 5e-4


def figure(out: Path, ratios: dict[float, float]) -> None:
    import matplotlib.pyplot as plt

    grid = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(grid, 1 - grid**2, color="#4C72B0", label=r"theory: $1-\rho^2$")
    ax.scatter(list(ratios), list(ratios.values()), color="#DD8452", zorder=3, label="simulated")
    ax.set(
        xlabel=r"Correlation $\rho$ between pre-period and experiment metric",
        ylabel="Variance with CUPED / without",
        title="CUPED removes the share of variance the covariate explains",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    r = example_1_cuped_by_rho()
    example_2_power_gain()
    example_3_regression_equivalence()
    example_4_post_stratification()
    example_5_post_treatment_covariate()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "cuped-variance-ratio.png", r)
