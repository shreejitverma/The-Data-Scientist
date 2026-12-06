"""Numbers quoted in 04-Principles-of-Effective-Visualization.md.

Run from this folder: python principles_of_effective_visualization.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# Okabe and Ito (2008), "Color Universal Design": safe for common color-vision deficiencies.
OKABE_ITO = {
    "orange": "#E69F00",
    "sky blue": "#56B4E9",
    "bluish green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish purple": "#CC79A7",
}


def lie_factor(shown_a: float, shown_b: float, data_a: float, data_b: float) -> float:
    """Tufte: size of effect shown in the graphic divided by size of effect in the data."""
    return ((shown_b - shown_a) / shown_a) / ((data_b - data_a) / data_a)


def example_1_truncated_axis() -> None:
    control, treatment = 50.0, 52.0  # conversion rates in percent
    baseline = 49.0
    lf_truncated = lie_factor(control - baseline, treatment - baseline, control, treatment)
    lf_zero = lie_factor(control, treatment, control, treatment)
    data_effect = (treatment - control) / control
    shown_effect = ((treatment - baseline) - (control - baseline)) / (control - baseline)
    print(f"ex1 bars drawn from {baseline}: heights {control - baseline} vs {treatment - baseline}")
    print(f"ex1 effect in data={data_effect:.0%} shown={shown_effect:.0%}")
    print(f"ex1 lie factor truncated={lf_truncated:.0f} zero baseline={lf_zero:.0f}")
    assert (control - baseline, treatment - baseline) == (1.0, 3.0)
    assert round(data_effect, 2) == 0.04 and shown_effect == 2.0
    assert lf_truncated == 50 and lf_zero == 1
    # Area encoding: scaling a circle's radius with the value squares the visual effect.
    lf_radius = lie_factor(np.pi * 1**2, np.pi * 2**2, 1, 2)
    print(f"ex1 circle with radius doubled for a doubled value: lie factor={lf_radius:.0f}")
    assert round(lf_radius) == 3


def srgb_to_lightness(rgb: np.ndarray) -> np.ndarray:
    """CIE L* (0 black to 100 white) of sRGB colors in [0, 1], D65 white point."""
    rgb = np.asarray(rgb, float)[..., :3]
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    f = np.where(y > (6 / 29) ** 3, np.cbrt(y), y / (3 * (6 / 29) ** 2) + 4 / 29)
    return 116 * f - 16


def example_2_colormap_lightness() -> None:
    t = np.linspace(0, 1, 256)
    res = {}
    for name in ["viridis", "gray", "jet"]:
        lightness = srgb_to_lightness(mpl.colormaps[name](t))
        d = np.diff(lightness)
        res[name] = {
            "monotone": bool(np.all(d > 0)),
            "first": lightness[0],
            "last": lightness[-1],
            "min": lightness.min(),
            "max": lightness.max(),
            "direction_changes": int(np.sum(np.diff(np.sign(d[np.abs(d) > 1e-9])) != 0)),
        }
        print(
            f"ex2 {name}: L* {lightness[0]:.1f} -> {lightness[-1]:.1f}, "
            f"range [{lightness.min():.1f}, {lightness.max():.1f}], "
            f"monotone={res[name]['monotone']}, "
            f"direction changes={res[name]['direction_changes']}"
        )
    assert res["viridis"]["monotone"] and res["gray"]["monotone"]
    assert not res["jet"]["monotone"] and res["jet"]["direction_changes"] >= 3
    jet = srgb_to_lightness(mpl.colormaps["jet"](t))
    peak = t[np.argmax(jet)]
    print(f"ex2 jet is brightest at t={peak:.2f} (L*={jet.max():.1f}), not at either end")
    assert 0.3 < peak < 0.7
    assert round(res["viridis"]["min"]) == 15 and round(res["viridis"]["max"]) == 91
    assert round(res["viridis"]["first"], 1) == 14.9 and round(res["viridis"]["last"], 1) == 90.9
    assert round(res["gray"]["first"], 1) == 0.0 and round(res["gray"]["last"], 1) == 100.0
    assert round(res["jet"]["first"], 1) == 12.9 and round(res["jet"]["last"], 1) == 25.4
    assert round(jet.max(), 1) == 95.9 and round(peak, 2) == 0.64
    assert res["jet"]["direction_changes"] == 3


def example_3_palette_lightness() -> None:
    tab = {"tab:red": "#d62728", "tab:green": "#2ca02c"}
    lt = {k: float(srgb_to_lightness(mpl.colors.to_rgb(v))) for k, v in tab.items()}
    lo = {k: float(srgb_to_lightness(mpl.colors.to_rgb(v))) for k, v in OKABE_ITO.items()}
    gap_tab = abs(lt["tab:red"] - lt["tab:green"])
    gap_oi = abs(lo["blue"] - lo["orange"])
    print(f"ex3 L* tab:red={lt['tab:red']:.1f} tab:green={lt['tab:green']:.1f} gap={gap_tab:.1f}")
    print(f"ex3 L* Okabe-Ito blue={lo['blue']:.1f} orange={lo['orange']:.1f} gap={gap_oi:.1f}")
    assert gap_tab < 12, "red and green differ mainly in hue, which is what CVD removes"
    assert gap_oi > 20, "blue and orange also differ strongly in lightness"
    assert round(gap_tab) == 11 and round(gap_oi) == 25
    assert round(lt["tab:red"], 1) == 46.8 and round(lt["tab:green"], 1) == 57.9
    assert round(lo["blue"], 1) == 46.0 and round(lo["orange"], 1) == 70.6


def example_4_pie_angles() -> None:
    shares = np.array([0.23, 0.25, 0.27, 0.25])
    angles = shares * 360
    print(f"ex4 pie slice angles={angles.round(1).tolist()}")
    assert angles.round(1).tolist() == [82.8, 90.0, 97.2, 90.0]
    assert round(angles[2] - angles[1], 1) == 7.2


def example_5_dual_axis_trends() -> None:
    """Two independent random walks: levels look related, changes are not."""
    rng = np.random.default_rng(11)
    a = np.cumsum(rng.normal(0.3, 1, 120))
    b = np.cumsum(rng.normal(0.3, 1, 120))
    r_levels = np.corrcoef(a, b)[0, 1]
    n_changes = len(np.diff(a))
    r_changes = np.corrcoef(np.diff(a), np.diff(b))[0, 1]
    se_changes = 1 / np.sqrt(n_changes)
    print(f"ex5 independent trending series: corr(levels)={r_levels:.2f}")
    print(f"ex5 corr(changes)={r_changes:.2f} over {n_changes} changes, se={se_changes:.2f}")
    assert len(a) == 120 and n_changes == 119
    assert round(se_changes, 2) == 0.09
    assert r_levels > 0.8 and abs(r_changes) < 0.15
    assert round(r_levels, 2) == 0.92 and round(r_changes, 2) == 0.13


def figures() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
    labels = ["A", "B", "C", "D"]
    shares = [23, 25, 27, 25]
    colors = [OKABE_ITO[c] for c in ["blue", "orange", "bluish green", "reddish purple"]]
    ax[0].pie(shares, labels=labels, colors=colors, startangle=90, counterclock=False)
    ax[0].set_title("Pie: which slice is largest?")
    order = np.argsort(shares)
    ax[1].barh([labels[i] for i in order], [shares[i] for i in order], color="#0072B2")
    ax[1].set(title="Bar, sorted: C is largest", xlabel="share (%)", xlim=(0, 30))
    for spine in ["top", "right"]:
        ax[1].spines[spine].set_visible(False)
    ax[2].bar(["control", "treatment"], [50, 52], color=["#999999", "#E69F00"])
    ax[2].set_ylim(49, 52.5)
    ax[2].set(title="Truncated axis: 4% looks like 3x", ylabel="conversion (%)")
    fig.tight_layout()
    fig.savefig(ASSETS / "pie-vs-bar-and-truncated-axis.png", dpi=110)
    plt.close(fig)

    t = np.linspace(0, 1, 256)
    fig = plt.figure(figsize=(8, 4))
    gs = fig.add_gridspec(4, 1, height_ratios=[6, 1, 1, 1], hspace=0.35)
    ax = fig.add_subplot(gs[0])
    for name, color in [("viridis", "#440154"), ("jet", "#d62728"), ("gray", "#555555")]:
        ax.plot(t, srgb_to_lightness(mpl.colormaps[name](t)), label=name, color=color, lw=2)
    ax.set(ylabel="perceived lightness L*", title="Lightness along each colormap", ylim=(0, 100))
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_xticklabels([])
    for i, name in enumerate(["viridis", "jet", "gray"]):
        cax = fig.add_subplot(gs[i + 1])
        cax.imshow(t[None, :], aspect="auto", cmap=name, extent=(0, 1, 0, 1))
        cax.set_yticks([0.5], [name])
        cax.set_xticks([])
    fig.savefig(ASSETS / "colormap-lightness.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    example_1_truncated_axis()
    example_2_colormap_lightness()
    example_3_palette_lightness()
    example_4_pie_angles()
    example_5_dual_axis_trends()
    if "--figures" in sys.argv:
        figures()
