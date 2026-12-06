"""Numbers quoted in 06-Seaborn-Statistical-Visualization.md.

seaborn's sample datasets need a network connection, so the examples simulate a tidy
restaurant-bills table instead.

Run from this folder: python seaborn_statistical_visualization.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import seaborn.objects as so  # noqa: E402
from scipy import stats  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DAYS = ["Thu", "Fri", "Sat", "Sun"]


def make_bills(n: int = 600, seed: int = 4) -> pd.DataFrame:
    """One row per restaurant bill (tidy: one observation per row, one variable per column)."""
    rng = np.random.default_rng(seed)
    day = rng.choice(DAYS, size=n, p=[0.2, 0.1, 0.4, 0.3])
    time = np.where(np.isin(day, ["Thu", "Fri"]) & (rng.random(n) < 0.6), "Lunch", "Dinner")
    size = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.05, 0.55, 0.15, 0.17, 0.05, 0.03])
    total = np.round(rng.gamma(4 + 2 * size, 1.6) + 2, 2)
    tip_pct = np.clip(rng.normal(0.165 - 0.008 * size, 0.04), 0.02, None)
    df = pd.DataFrame(
        {
            "day": pd.Categorical(day, categories=DAYS, ordered=True),
            "time": time,
            "size": size,
            "total_bill": total,
            "tip": np.round(total * tip_pct, 2),
        }
    )
    return df.assign(tip_pct=df["tip"] / df["total_bill"])


def example_1_figure_vs_axes_level() -> None:
    df = make_bills()
    g = sns.relplot(data=df, x="total_bill", y="tip", col="day", hue="time", height=2.5)
    ax = sns.scatterplot(data=df, x="total_bill", y="tip", ax=plt.figure().gca())
    print(f"ex1 relplot returns {type(g).__name__} with axes shape {g.axes.shape}")
    print(f"ex1 scatterplot returns {type(ax).__name__}")
    assert type(g).__name__ == "FacetGrid" and g.axes.shape == (1, 4)
    assert type(ax).__name__ == "Axes"
    g2 = sns.relplot(data=df, x="total_bill", y="tip", col="day", col_wrap=2, height=2)
    print(f"ex1 col_wrap=2 gives {len(g2.axes)} axes in a 2x2 grid")
    assert len(g2.axes) == 4
    plt.close("all")


def example_2_bar_estimator_and_errorbars() -> None:
    df = make_bills()
    means = df.groupby("day", observed=True)["tip"].mean()
    sds = df.groupby("day", observed=True)["tip"].std()
    ns = df.groupby("day", observed=True).size()

    fig, ax = plt.subplots()
    sns.barplot(data=df, x="day", y="tip", errorbar="sd", ax=ax)
    heights = np.array([p.get_height() for p in ax.patches])
    sd_lines = [line.get_ydata() for line in ax.lines]
    plt.close(fig)
    print(f"ex2 bar heights={heights.round(3).tolist()}")
    print(f"ex2 group means={means.round(3).tolist()} n={ns.tolist()}")
    assert np.allclose(heights, means.to_numpy())
    assert means.round(3).tolist() == [2.541, 2.493, 2.365, 2.342]
    assert ns.tolist() == [106, 55, 236, 203]
    assert np.allclose([lo for lo, _ in sd_lines], (means - sds).to_numpy())

    fig, ax = plt.subplots()
    sns.barplot(data=df, x="day", y="tip", ax=ax, seed=0)  # default errorbar=("ci", 95)
    ci = np.array([line.get_ydata() for line in ax.lines])
    plt.close(fig)
    widths = ci[:, 1] - ci[:, 0]
    normal_widths = 2 * 1.96 * (sds / np.sqrt(ns)).to_numpy()
    print(f"ex2 bootstrap 95% CI widths={widths.round(3).tolist()}")
    print(f"ex2 normal-theory widths={normal_widths.round(3).tolist()}")
    assert np.all(np.abs(widths / normal_widths - 1) < 0.15)
    assert widths.round(3).tolist() == [0.445, 0.463, 0.249, 0.260]
    assert normal_widths.round(3).tolist() == [0.457, 0.509, 0.259, 0.256]
    ratio = float(sds["Sat"] / (widths[2] / 2))
    sat_mean, sat_half = float(means["Sat"]), float(widths[2] / 2)
    print(f"ex2 Saturday: sd={sds['Sat']:.2f} is {ratio:.1f}x the CI half-width")
    print(f"ex2 Saturday: mean tip=${sat_mean:.2f}, CI half-width=${sat_half:.2f}")
    assert round(sat_mean, 2) == 2.36 and round(sat_half, 2) == 0.12
    assert round(ratio, 1) == 8.2 and round(float(sds["Sat"]), 2) == 1.02


def example_3_common_norm() -> None:
    rng = np.random.default_rng(5)
    sessions = pd.DataFrame(
        {
            "user": ["returning"] * 800 + ["new"] * 200,
            "minutes": np.r_[rng.normal(12, 3, 800), rng.normal(6, 2, 200)],
        }
    )
    areas = {}
    for common in [True, False]:
        fig, ax = plt.subplots()
        sns.histplot(
            data=sessions, x="minutes", hue="user", stat="density", common_norm=common, ax=ax
        )
        # histplot draws hue levels in reverse order; read areas per BarContainer.
        for container, label in zip(ax.containers, ["new", "returning"], strict=True):
            areas[(common, label)] = sum(p.get_height() * p.get_width() for p in container)
        plt.close(fig)
    shown = {k: round(float(v), 3) for k, v in areas.items()}
    print(f"ex3 density areas by (common_norm, group)={shown}")
    assert np.isclose(areas[(True, "new")], 0.2) and np.isclose(areas[(True, "returning")], 0.8)
    assert np.isclose(areas[(False, "new")], 1.0) and np.isclose(areas[(False, "returning")], 1.0)


def example_4_kde_matches_scipy() -> None:
    df = make_bills()
    x = df["total_bill"].to_numpy()
    fig, ax = plt.subplots()
    sns.kdeplot(x=x, bw_adjust=0.5, cut=0, ax=ax)
    grid, dens = ax.lines[0].get_data()
    plt.close(fig)
    scott = len(x) ** (-1 / 5)
    ref = stats.gaussian_kde(x, bw_method=scott * 0.5)(grid)
    print(f"ex4 n={len(x)} scott factor={scott:.3f}; bw_adjust=0.5 -> factor {scott * 0.5:.3f}")
    print(f"ex4 max |seaborn - scipy| density={np.max(np.abs(dens - ref)):.2e}")
    assert np.allclose(dens, ref, rtol=1e-6, atol=1e-9)
    assert len(x) == 600 and round(scott, 3) == 0.278 and round(scott * 0.5, 3) == 0.139
    assert np.max(np.abs(dens - ref)) < 1e-16
    assert grid.min() == x.min() and grid.max() == x.max(), "cut=0 stops at the data range"


def example_5_regplot_is_ols() -> None:
    df = make_bills()
    fig, ax = plt.subplots()
    sns.regplot(data=df, x="total_bill", y="tip", ax=ax, seed=0, n_boot=200)
    xs, ys = ax.lines[0].get_data()
    plt.close(fig)
    slope_plot = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
    slope_ols, intercept_ols = np.polyfit(df["total_bill"], df["tip"], 1)
    print(f"ex5 regplot slope={slope_plot:.4f} OLS slope={slope_ols:.4f}")
    print(f"ex5 OLS intercept={intercept_ols:.3f}")
    assert np.isclose(slope_plot, slope_ols)
    assert round(slope_ols, 4) == 0.1265 and round(intercept_ols, 2) == 0.26
    assert round(intercept_ols, 3) == 0.256 and round(100 * slope_ols, 2) == 12.65


def example_6_objects_interface() -> None:
    df = make_bills()
    p = (
        so.Plot(df, x="total_bill", y="tip", color="time")
        .add(so.Dots(alpha=0.4))
        .add(so.Line(), so.PolyFit(order=1))
        .facet(col="time")
        .label(x="Total bill ($)", y="Tip ($)")
    )
    fig = p.plot()._figure
    n_axes = len(fig.axes)
    print(f"ex6 objects interface built a figure with {n_axes} facets")
    assert n_axes == 2
    plt.close("all")


def figures() -> None:
    rng = np.random.default_rng(5)
    sessions = pd.DataFrame(
        {
            "user": ["returning"] * 800 + ["new"] * 200,
            "minutes": np.r_[rng.normal(12, 3, 800), rng.normal(6, 2, 200)],
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharex=True)
    palette = {"returning": "#0072B2", "new": "#E69F00"}
    for a, common in zip(ax, [True, False], strict=True):
        sns.histplot(
            data=sessions, x="minutes", hue="user", stat="density", common_norm=common,
            element="step", palette=palette, ax=a,
        )  # fmt: skip
        a.set_title(f"common_norm={common}: " + ("areas 0.8 and 0.2" if common else "each area 1"))
    fig.tight_layout()
    fig.savefig(ASSETS / "seaborn-common-norm.png", dpi=110)
    plt.close(fig)

    df = make_bills()
    g = sns.catplot(
        data=df, x="size", y="tip_pct", col="time", kind="box", height=3, aspect=1.3,
        color="#56B4E9", showfliers=False,
    )  # fmt: skip
    g.map_dataframe(sns.stripplot, x="size", y="tip_pct", color="0.25", size=2, alpha=0.5)
    g.set_axis_labels("party size", "tip as share of bill")
    g.set_titles("{col_name}")
    g.figure.suptitle("catplot(kind='box', col='time') with a strip-plot layer", y=1.03)
    g.savefig(ASSETS / "seaborn-faceted-catplot.png", dpi=110)
    plt.close("all")
    print("wrote figures")


if __name__ == "__main__":
    example_1_figure_vs_axes_level()
    example_2_bar_estimator_and_errorbars()
    example_3_common_norm()
    example_4_kde_matches_scipy()
    example_5_regplot_is_ols()
    example_6_objects_interface()
    if "--figures" in sys.argv:
        figures()
