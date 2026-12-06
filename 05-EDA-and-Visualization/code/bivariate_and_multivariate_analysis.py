"""Numbers quoted in 03-Bivariate-and-Multivariate-Analysis.md.

Run from this folder: python bivariate_and_multivariate_analysis.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# Anscombe (1973), "Graphs in statistical analysis", The American Statistician 27(1).
X123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ANSCOMBE = {
    "I": (X123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (X123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (X123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": (
        [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
        [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89],
    ),
}

# Kidney stones: Charig et al. (1986) BMJ 292, as analysed by Julious and Mullee (1994) BMJ 309.
KIDNEY = pd.DataFrame(
    {
        "treatment": ["open surgery", "open surgery", "PCNL", "PCNL"],
        "stone": ["small", "large", "small", "large"],
        "success": [81, 192, 234, 55],
        "n": [87, 263, 270, 80],
    }
)

# UC Berkeley 1973, six largest departments: Bickel, Hammel and O'Connell (1975) Science 187.
BERKELEY = pd.DataFrame(
    {
        "dept": list("ABCDEF") * 2,
        "sex": ["men"] * 6 + ["women"] * 6,
        "admitted": [512, 353, 120, 138, 53, 22, 89, 17, 202, 131, 94, 24],
        "applied": [825, 560, 325, 417, 191, 373, 108, 25, 593, 375, 393, 341],
    }
)


def example_1_anscombe() -> dict:
    rows = {}
    for name, (x, y) in ANSCOMBE.items():
        x, y = np.asarray(x, float), np.asarray(y, float)
        fit = stats.linregress(x, y)
        rows[name] = {
            "mean_x": x.mean(),
            "var_x": x.var(ddof=1),
            "mean_y": y.mean(),
            "var_y": y.var(ddof=1),
            "pearson": fit.rvalue,
            "intercept": fit.intercept,
            "slope": fit.slope,
            "spearman": stats.spearmanr(x, y).statistic,
        }
    table = pd.DataFrame(rows).T
    print("ex1 Anscombe summary\n" + table.round(3).to_string())
    assert np.allclose(table["mean_x"], 9) and np.allclose(table["var_x"], 11)
    assert np.allclose(table["mean_y"].round(2), 7.50)
    assert np.allclose(table["var_y"].round(1), 4.1)
    assert np.allclose(table["pearson"], 0.816, atol=1e-3)
    assert np.allclose(table["intercept"], 3.00, atol=5e-3)
    assert np.allclose(table["slope"].round(3), 0.500)
    sp = table["spearman"].round(3).to_dict()
    assert sp == {"I": 0.818, "II": 0.691, "III": 0.991, "IV": 0.5}
    return rows


def example_2_pearson_vs_spearman() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 5, 200)
    y = np.exp(x)
    p_mono = stats.pearsonr(x, y).statistic
    s_mono = stats.spearmanr(x, y).statistic
    # Fifty unrelated points plus one extreme point.
    a, b = rng.normal(size=50), rng.normal(size=50)
    p_null, s_null = stats.pearsonr(a, b).statistic, stats.spearmanr(a, b).statistic
    a1, b1 = np.r_[a, 12.0], np.r_[b, 12.0]
    p_out, s_out = stats.pearsonr(a1, b1).statistic, stats.spearmanr(a1, b1).statistic
    print(f"ex2 y=exp(x): pearson={p_mono:.3f} spearman={s_mono:.3f}")
    print(f"ex2 noise: pearson={p_null:.3f} spearman={s_null:.3f}")
    print(f"ex2 noise + one point at (12,12): pearson={p_out:.3f} spearman={s_out:.3f}")
    assert s_mono == 1.0 and round(p_mono, 2) == 0.87
    assert abs(p_null) < 0.2 and abs(s_null) < 0.2
    assert round(p_out, 2) == 0.69 and round(s_out, 2) == -0.01


def example_3_simpson() -> None:
    k = KIDNEY.assign(rate=KIDNEY["success"] / KIDNEY["n"])
    strat = k.pivot(index="stone", columns="treatment", values="rate")
    agg = k.groupby("treatment")[["success", "n"]].sum()
    agg_rate = agg["success"] / agg["n"]
    share_large = k[k.stone == "large"].set_index("treatment")["n"] / agg["n"]
    print("ex3 kidney success by stone size\n" + strat.round(3).to_string())
    print(f"ex3 kidney overall {agg_rate.round(3).to_dict()} share large {share_large.to_dict()}")
    assert (strat["open surgery"] > strat["PCNL"]).all(), "open surgery wins in each stratum"
    assert agg_rate["PCNL"] > agg_rate["open surgery"], "PCNL wins overall"
    assert round(agg_rate["open surgery"], 2) == 0.78 and round(agg_rate["PCNL"], 2) == 0.83
    assert round(share_large["open surgery"], 2) == 0.75 and round(share_large["PCNL"], 2) == 0.23

    b = BERKELEY.assign(rate=BERKELEY["admitted"] / BERKELEY["applied"])
    overall = b.groupby("sex")[["admitted", "applied"]].sum()
    overall_rate = overall["admitted"] / overall["applied"]
    by_dept = b.pivot(index="dept", columns="sex", values="rate")
    women_higher = int((by_dept["women"] > by_dept["men"]).sum())
    # Direct standardization: apply each sex's department rates to the pooled applicant mix.
    weights = b.groupby("dept")["applied"].sum() / b["applied"].sum()
    standardized = (by_dept.mul(weights, axis=0)).sum()
    print(f"ex3 berkeley overall {overall_rate.round(3).to_dict()}")
    print(f"ex3 berkeley women higher in {women_higher} of 6 departments")
    print(f"ex3 berkeley standardized {standardized.round(3).to_dict()}")
    assert round(overall_rate["men"], 3) == 0.445 and round(overall_rate["women"], 3) == 0.304
    assert women_higher == 4
    assert round(standardized["men"], 2) == 0.39 and round(standardized["women"], 2) == 0.43


def example_4_overplotting() -> None:
    rng = np.random.default_rng(1)
    n = 200_000
    x = rng.normal(size=n)
    y = 0.6 * x + 0.8 * rng.normal(size=n)
    # Rasterize to a 400 x 300 pixel canvas spanning +-4 standard deviations.
    hx = np.clip(((x + 4) / 8 * 400).astype(int), 0, 399)
    hy = np.clip(((y + 4) / 8 * 300).astype(int), 0, 299)
    counts = np.bincount(hx * 300 + hy, minlength=400 * 300)
    occupied = int((counts > 0).sum())
    hidden = 1 - occupied / n
    single = float(np.mean(counts[counts > 0] == 1))
    print(f"ex4 points={n} occupied pixels={occupied} share of points hidden={hidden:.3f}")
    print(f"ex4 busiest pixel holds {counts.max()} points; {single:.3f} of used pixels hold one")
    assert round(hidden, 2) == 0.83
    assert counts.max() == 36
    assert round(single, 2) == 0.28
    # Stacked opacity of k points drawn with transparency alpha is 1 - (1 - alpha)^k.
    for alpha in [0.02, 0.3]:
        lone, busiest = alpha, 1 - (1 - alpha) ** counts.max()
        k95 = int(np.ceil(np.log(0.05) / np.log(1 - alpha)))
        share = float(np.mean(counts[hx * 300 + hy] >= k95))
        print(
            f"ex4 alpha={alpha}: lone point opacity={lone:.2f} busiest={busiest:.3f} "
            f"95% opaque after {k95} points, share of points in such pixels={share:.3f}"
        )
        if alpha == 0.02:
            assert round(busiest, 2) == 0.52 and k95 == 149 and share == 0.0
        else:
            assert k95 == 9 and round(share, 3) == 0.625


def figures() -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), sharex=True, sharey=True)
    line = np.array([3, 20])
    for ax, (name, (x, y)) in zip(axes.ravel(), ANSCOMBE.items(), strict=True):
        ax.scatter(x, y, color="#4c72b0", zorder=3)
        ax.plot(line, 3 + 0.5 * line, color="#c44e52", lw=1.5)
        ax.set_title(f"{name}: r = 0.816, y = 3.00 + 0.500x", fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Anscombe's quartet: identical summaries, different data")
    fig.tight_layout()
    fig.savefig(ASSETS / "anscombe-quartet.png", dpi=110)
    plt.close(fig)

    rng = np.random.default_rng(1)
    n = 200_000
    x = rng.normal(size=n)
    y = 0.6 * x + 0.8 * rng.normal(size=n)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True)
    ax[0].scatter(x, y, s=2, color="#4c72b0")
    ax[0].set_title("200,000 points, opaque")
    ax[1].scatter(x, y, s=2, color="#4c72b0", alpha=0.02, linewidths=0)
    ax[1].set_title("alpha = 0.02")
    hb = ax[2].hexbin(x, y, gridsize=45, cmap="viridis", mincnt=1, bins="log")
    ax[2].set_title("hexbin, log color scale")
    fig.colorbar(hb, ax=ax[2], label="points per hexagon")
    for a in ax:
        a.set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel="x")
    ax[0].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(ASSETS / "overplotting-alpha-hexbin.png", dpi=110)
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    example_1_anscombe()
    example_2_pearson_vs_spearman()
    example_3_simpson()
    example_4_overplotting()
    if "--figures" in sys.argv:
        figures()
