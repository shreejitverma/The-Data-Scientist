"""Numbers quoted in 05-Matplotlib-Anatomy-and-Customization.md.

Run from this folder: python matplotlib_anatomy_and_customization.py [--figures]
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def png_size(fig: plt.Figure, **kwargs) -> tuple[tuple[int, int], int]:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **kwargs)
    return Image.open(io.BytesIO(buf.getvalue())).size, len(buf.getvalue())


def example_1_sizes_and_dpi() -> None:
    with plt.rc_context(matplotlib.rcParamsDefault):
        figsize, dpi = list(plt.rcParams["figure.figsize"]), plt.rcParams["figure.dpi"]
        fig = plt.figure()
        (w, h), _ = png_size(fig)
        plt.close(fig)
    print(f"ex1 default figsize={figsize} in, dpi={dpi} -> {w}x{h} px")
    assert figsize == [6.4, 4.8] and dpi == 100 and (w, h) == (640, 480)

    # A single journal column is about 3.5 in wide; print wants 300 dpi.
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot([0, 1], [0, 1])
    (pw, ph), _ = png_size(fig, dpi=300)
    plt.close(fig)
    print(f"ex1 3.5x2.5 in at 300 dpi -> {pw}x{ph} px")
    assert (pw, ph) == (1050, 750)


def example_2_artist_tree() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    lines = axes[0].plot([1, 2, 3], [1, 4, 9], [1, 2, 3], [1, 2, 3])
    axes[1].scatter([1, 2, 3], [3, 2, 1])
    kinds = sorted({type(c).__name__ for c in axes[0].get_children()})
    print(f"ex2 figure axes={len(fig.axes)} lines on axes[0]={len(axes[0].lines)}")
    print(f"ex2 artist types under axes[0]={kinds}")
    assert len(fig.axes) == 2 and len(lines) == 2
    assert all(isinstance(line, Line2D) for line in lines)
    assert {"Line2D", "XAxis", "YAxis", "Spine", "Text", "Rectangle"} <= set(kinds)
    assert len(axes[1].collections) == 1, (
        "scatter adds one PathCollection, not one artist per point"
    )
    plt.close(fig)


def example_3_transforms() -> None:
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    ax.set(xlim=(0, 10), ylim=(0, 100))
    fig.canvas.draw()
    px = ax.transData.transform((5, 50))
    back = ax.transData.inverted().transform(px)
    corner = ax.transAxes.transform((0, 0))
    bbox = ax.get_position()
    print(f"ex3 data (5, 50) -> display {px.round(1).tolist()} px")
    print(f"ex3 inverse transform -> {back.round(6).tolist()}")
    print(f"ex3 axes fraction (0, 0) -> display {corner.round(1).tolist()} px")
    print(f"ex3 axes position in figure fraction {np.round(bbox.bounds, 3).tolist()}")
    assert np.allclose(back, [5, 50])
    assert px.round(1).tolist() == [205.0, 148.5] and corner.round(1).tolist() == [50.0, 33.0]
    assert np.allclose(corner, [bbox.x0 * 400, bbox.y0 * 300])
    assert np.allclose(px, [(bbox.x0 + bbox.width / 2) * 400, (bbox.y0 + bbox.height / 2) * 300])
    plt.close(fig)


def example_4_raster_vs_vector() -> None:
    rng = np.random.default_rng(0)
    sizes = {}
    for n in [100, 100_000]:
        x, y = rng.normal(size=(2, n))
        for fmt in ["png", "svg"]:
            for rasterized in [False, True] if fmt == "svg" else [False]:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.scatter(x, y, s=2, rasterized=rasterized)
                buf = io.BytesIO()
                fig.savefig(buf, format=fmt, dpi=150)
                plt.close(fig)
                key = f"{fmt}{'-rasterized' if rasterized else ''}"
                sizes[(n, key)] = len(buf.getvalue()) / 1024
    for k, v in sizes.items():
        print(f"ex4 n={k[0]:>6} {k[1]:<15} {v:8.0f} KB")
    svg_growth = sizes[(100_000, "svg")] / sizes[(100, "svg")]
    png_growth = sizes[(100_000, "png")] / sizes[(100, "png")]
    print(f"ex4 growth from 100 to 100,000 points: svg x{svg_growth:.0f} png x{png_growth:.1f}")
    assert svg_growth > 100 and png_growth < 5
    assert 9_000 < sizes[(100_000, "svg")] < 12_000, "about 10 MB of vector paths"
    assert sizes[(100_000, "png")] < 50 and sizes[(100_000, "svg-rasterized")] < 50
    assert sizes[(100_000, "svg-rasterized")] < sizes[(100_000, "svg")] / 20


def example_5_layout() -> None:
    fig, axd = plt.subplot_mosaic(
        "AAB;CCB", figsize=(6, 4), width_ratios=[1, 1, 1], layout="constrained"
    )
    fig.canvas.draw()
    w = {k: ax.get_position().width for k, ax in axd.items()}
    h = {k: ax.get_position().height for k, ax in axd.items()}
    print(f"ex5 mosaic keys={sorted(axd)} width A/B={w['A'] / w['B']:.2f}")
    print(f"ex5 height B/A={h['B'] / h['A']:.2f}")
    assert sorted(axd) == ["A", "B", "C"]
    assert 1.8 < w["A"] / w["B"] < 2.2, "A spans two of three columns"
    assert 1.8 < h["B"] / h["A"] < 2.3, "B spans both rows"
    plt.close(fig)


def example_6_styles_and_state() -> None:
    before = plt.rcParams["axes.facecolor"]
    with plt.style.context("ggplot"):
        inside = plt.rcParams["axes.facecolor"]
    after = plt.rcParams["axes.facecolor"]
    print(f"ex6 axes.facecolor before={before} inside ggplot={inside} after={after}")
    assert inside == "#E5E5E5" and before == after

    # The pyplot state machine: plt.* acts on the *current* figure, the last one created.
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    plt.title("where does this go?")
    print(f"ex6 plt.title went to fig2={ax2.get_title() != ''} fig1={ax1.get_title() != ''}")
    assert ax2.get_title() == "where does this go?" and ax1.get_title() == ""
    plt.close("all")


def figure() -> None:
    rng = np.random.default_rng(3)
    months = np.arange(1, 13)
    a = 100 + np.cumsum(rng.normal(2, 3, 12))
    b = 95 + np.cumsum(rng.normal(1, 3, 12))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.88, bottom=0.12)
    fig.patch.set_facecolor("#ececec")
    ax.plot(months, a, marker="o", color="#0072B2", label="Line2D: plan A")
    ax.plot(months, b, marker="s", color="#E69F00", label="Line2D: plan B")
    ax.set(xlabel="x-axis label (XAxis)", ylabel="y-axis label (YAxis)", xlim=(0.5, 12.5))
    ax.set_title("Axes title (a Text artist)")
    fig.suptitle("Figure suptitle: the Figure is the whole grey canvas", x=0.1, ha="left")
    ax.set_xticks(months)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", title="Legend")
    ax.set_ylim(70, 125)
    red = "#c44e52"
    kw = dict(color=red, fontsize=9, arrowprops=dict(arrowstyle="->", color=red))
    frac = dict(xycoords="axes fraction", textcoords="axes fraction")
    ax.annotate("Axes: the white plotting area,\nwith its own data coordinates",
                xy=(0.36, 0.01), xytext=(0.22, 0.22), **frac, **kw)  # fmt: skip
    ax.annotate("Spine (top)", xy=(0.62, 1.0), xytext=(0.5, 0.87), **frac, **kw)  # fmt: skip
    ax.annotate("major tick and tick label", xy=(0.0455, 0.0), xytext=(0.06, 0.1),
                **frac, **kw)  # fmt: skip
    ax.annotate("annotate(): Text plus an arrow\npointing at a data coordinate",
                xy=(months[-1], b[-1]), xytext=(8.4, 76), **kw)  # fmt: skip
    fig.savefig(ASSETS / "matplotlib-anatomy.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote figure")


if __name__ == "__main__":
    example_1_sizes_and_dpi()
    example_2_artist_tree()
    example_3_transforms()
    example_4_raster_vs_vector()
    example_5_layout()
    example_6_styles_and_state()
    if "--figures" in sys.argv:
        figure()
