"""Numbers quoted in 09-Data-Storytelling-and-Communicating-Results.md.

Run from this folder: python data_storytelling_and_communicating_results.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRICE_CHANGE = 5  # index of June


def example_1_natural_frequencies() -> None:
    prevalence, sensitivity, fpr = 0.01, 0.90, 0.09
    ppv = prevalence * sensitivity / (prevalence * sensitivity + (1 - prevalence) * fpr)
    n = 1_000
    sick = round(n * prevalence)
    true_pos = round(sick * sensitivity)
    false_pos = round((n - sick) * fpr)
    print(f"ex1 P(condition | positive)={ppv:.3f}")
    print(f"ex1 of {n}: {sick} have it and {true_pos} of them test positive")
    print(f"ex1 {n - sick} do not have it and {false_pos} of them test positive")
    print(f"ex1 so {true_pos} of {true_pos + false_pos} positives have the condition")
    assert round(ppv, 3) == 0.092
    assert (sick, true_pos, false_pos) == (10, 9, 89)
    assert n - sick == 990 and true_pos + false_pos == 98
    assert round(true_pos / (true_pos + false_pos), 3) == 0.092


def example_2_ab_result_in_business_terms() -> None:
    n_c, x_c, n_t, x_t = 10_000, 1_000, 10_000, 1_080
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    z = diff / se
    p_value = 2 * stats.norm.sf(abs(z))
    visitors, value = 1_000_000, 40.0
    extra = diff * visitors * value
    extra_lo, extra_hi = lo * visitors * value, hi * visitors * value
    print(f"ex2 control={p_c:.3f} treatment={p_t:.3f} lift={diff * 100:.1f} pp ({diff / p_c:.0%})")
    print(f"ex2 95% CI for the lift=[{lo * 100:.2f}, {hi * 100:.2f}] pp, z={z:.2f} p={p_value:.3f}")
    print(f"ex2 monthly value={extra:,.0f} range [{extra_lo:,.0f}, {extra_hi:,.0f}]")
    assert round(p_c * 100, 1) == 10.0 and round(p_t * 100, 1) == 10.8
    assert round(diff * 100, 1) == 0.8 and round(diff / p_c, 2) == 0.08
    assert round(z, 2) == 1.85
    assert round(lo * 100, 2) == -0.05 and round(hi * 100, 2) == 1.65
    assert round(p_value, 3) == 0.064
    assert round(extra) == 320_000
    rel_lo, rel_hi = lo / p_c, hi / p_c
    print(f"ex2 relative lift CI=[{rel_lo:.1%}, {rel_hi:.1%}]")
    assert round(rel_lo, 3) == -0.005 and round(rel_hi, 3) == 0.165
    assert round(rel_hi * 100) == 16
    assert round(extra_lo, -3) == -18_000 and round(extra_hi, -3) == 658_000
    assert round(extra_hi, -4) == 660_000


def example_3_relative_vs_absolute() -> None:
    base, new = 2 / 10_000, 4 / 10_000
    relative = new / base - 1
    absolute_pp = (new - base) * 100
    nnh = 1 / (new - base)
    print(f"ex3 relative increase={relative:.0%} absolute={absolute_pp:.2f} pp")
    print(f"ex3 one extra case per {nnh:,.0f} people")
    assert relative == 1.0 and round(absolute_pp, 2) == 0.02 and round(nnh) == 5_000


def churn_by_plan(seed: int = 12) -> pd.DataFrame:
    """Monthly churn rate by plan (simulated); a Basic price change in June doubles its churn."""
    rng = np.random.default_rng(seed)
    base = {"Basic": 0.040, "Pro": 0.025, "Team": 0.020, "Enterprise": 0.010}
    rows = {}
    for plan, rate in base.items():
        level = np.full(12, rate)
        if plan == "Basic":
            level[PRICE_CHANGE:] *= 2.0
        rows[plan] = np.clip(level + rng.normal(0, 0.0025, 12), 0.002, None)
    return pd.DataFrame(rows, index=MONTHS)


def example_4_makeover_numbers() -> None:
    df = churn_by_plan()
    before = df["Basic"].iloc[:PRICE_CHANGE].mean()
    after = df["Basic"].iloc[PRICE_CHANGE:].mean()
    others_after = df.drop(columns="Basic").iloc[PRICE_CHANGE:].mean().round(3).to_dict()
    print(f"ex4 Basic churn before={before:.3f} after={after:.3f} ratio={after / before:.2f}")
    print(f"ex4 other plans after June={others_after}")
    assert round(before, 3) == 0.042 and round(after, 3) == 0.079
    assert round(after / before, 1) == 1.9
    assert round(after / before, 2) == 1.89
    assert others_after == {"Pro": 0.025, "Team": 0.019, "Enterprise": 0.010}


def figure() -> None:
    import matplotlib.pyplot as plt

    df = churn_by_plan()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = ax[0]
    df.plot(ax=a, marker="o", grid=True)
    a.set(title="Churn rate by plan by month", ylabel="churn_rate", xlabel="month")
    a.set_xticks(range(12), MONTHS)
    a.legend(title="plan", loc="upper left")

    a = ax[1]
    x = np.arange(12)
    for plan in ["Pro", "Team", "Enterprise"]:
        a.plot(x, df[plan] * 100, color="#bbbbbb", lw=1.5)
        a.text(11.2, df[plan].iloc[-1] * 100, plan, color="#888888", va="center", fontsize=9)
    a.plot(x, df["Basic"] * 100, color="#D55E00", lw=2.5)
    a.text(11.2, df["Basic"].iloc[-1] * 100, "Basic", color="#D55E00", va="center",
           fontsize=10, weight="bold")  # fmt: skip
    a.axvline(PRICE_CHANGE - 0.5, color="0.3", ls=":", lw=1)
    a.annotate("June: Basic price\nraised 20%", xy=(PRICE_CHANGE - 0.5, 9.6),
               xytext=(1.2, 9.3), fontsize=9, color="0.25",
               arrowprops=dict(arrowstyle="->", color="0.4"))  # fmt: skip
    a.set_xticks(x, MONTHS)
    a.set_ylabel("monthly churn (%)")
    a.set_ylim(0, 10.5)
    a.set_xlim(-0.3, 12.6)
    a.spines[["top", "right"]].set_visible(False)
    a.set_title("Basic-plan churn nearly doubled after the June price rise", loc="left",
                fontsize=11, weight="bold")  # fmt: skip
    fig.tight_layout(w_pad=4, rect=(0, 0, 1, 0.93))
    fig.text(0.01, 0.97, "BEFORE: library defaults", fontsize=10, color="0.4", weight="bold")
    fig.text(0.53, 0.97, "AFTER: one message, one accent color, direct labels", fontsize=10,
             color="0.4", weight="bold")  # fmt: skip
    fig.savefig(ASSETS / "chart-makeover-before-after.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote figure")


if __name__ == "__main__":
    example_1_natural_frequencies()
    example_2_ab_result_in_business_terms()
    example_3_relative_vs_absolute()
    example_4_makeover_numbers()
    if "--figures" in sys.argv:
        figure()
