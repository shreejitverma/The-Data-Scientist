"""Numbers quoted in 10-Difference-in-Differences-and-Synthetic-Control.md.

Run from this folder: python difference_in_differences_and_synthetic_control.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize


def panel_2x2(rng, pre_trend_gap: float = 0.0) -> pd.DataFrame:
    """500 stores per region, 10 weeks; policy starts in week 5 in the treated region.

    True effect is 5. Treated stores are bigger (level gap 20); both regions share
    seasonality. pre_trend_gap adds a differential linear trend for treated stores.
    """
    n_units, weeks = 1_000, 10
    unit = np.repeat(np.arange(n_units), weeks)
    week = np.tile(np.arange(weeks), n_units)
    treated = (unit < 500).astype(int)
    store_effect = rng.normal(0, 5, n_units)[unit] + 20 * treated
    season = np.array([0, 2, 5, 3, 1, 4, 8, 6, 3, 2])[week]
    post = (week >= 5).astype(int)
    y = (
        100
        + store_effect
        + season
        + pre_trend_gap * treated * week
        + 5.0 * treated * post
        + rng.normal(0, 1.5, unit.size)
    )
    return pd.DataFrame({"unit": unit, "week": week, "treated": treated, "post": post, "y": y})


def example_1_did() -> None:
    rng = np.random.default_rng(100)
    df = panel_2x2(rng)
    m = df.groupby(["treated", "post"])["y"].mean()
    did = (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])
    before_after = m[1, 1] - m[1, 0]
    control_change = m[0, 1] - m[0, 0]
    post_only = m[1, 1] - m[0, 1]
    fit = smf.ols("y ~ treated * post", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["unit"]}
    )
    # Two-way fixed effects via the within transformation (unit means removed).
    dm = df.copy()
    dm["tp"] = dm["treated"] * dm["post"]
    dm[["y", "tp"]] -= dm.groupby("unit")[["y", "tp"]].transform("mean")
    fe = smf.ols("y ~ tp + C(week)", data=dm).fit()
    print(f"ex1 cell means: {m.round(2).to_dict()}")
    print(
        f"ex1 post-only comparison={post_only:.2f} before-after={before_after:.3f} "
        f"control change={control_change:.3f} DiD={did:.3f}"
    )
    print(
        f"ex1 regression DiD={fit.params['treated:post']:.3f} "
        f"(cluster se {fit.bse['treated:post']:.3f}); TWFE={fe.params['tp']:.3f}"
    )
    assert np.isclose(did, fit.params["treated:post"]) and np.isclose(did, fe.params["tp"])
    assert round(post_only, 2) == 24.53 and round(before_after, 3) == 7.395
    assert round(control_change, 3) == 2.361
    assert [round(m[k], 2) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]] == [
        102.72,
        105.08,
        122.21,
        129.6,
    ]
    assert round(did, 3) == 5.034 and abs(fit.bse["treated:post"] - 0.059) < 5e-4


def event_study(df: pd.DataFrame) -> pd.Series:
    """Leads and lags relative to week 5, reference week 4, unit and week fixed effects."""
    d = df.copy()
    names = []
    for w in range(10):
        if w == 4:
            continue
        col = f"e{w}"
        d[col] = ((d["week"] == w) & (d["treated"] == 1)).astype(int)
        names.append(col)
    # Unit fixed effects by demeaning every variable within unit (Frisch-Waugh-Lovell).
    cols = ["y", *names]
    d[cols] = d[cols] - d.groupby("unit")[cols].transform("mean")
    fit = smf.ols("y ~ " + " + ".join(names) + " + C(week)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["unit"]}
    )
    return fit.params[names].rename(lambda c: int(c[1:]) - 5)


def example_2_event_study() -> tuple[pd.Series, pd.Series]:
    good = event_study(panel_2x2(np.random.default_rng(101)))
    bad_df = panel_2x2(np.random.default_rng(101), pre_trend_gap=0.8)
    bad = event_study(bad_df)
    m = bad_df.groupby(["treated", "post"])["y"].mean()
    did_bad = (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])
    print(f"ex2 parallel trends hold, leads: {good.loc[-5:-2].round(2).tolist()}")
    print(f"ex2 parallel trends hold, lags: {good.loc[0:].round(2).tolist()}")
    print(f"ex2 parallel trends hold, max |lead|={good.loc[-5:-2].abs().max():.4f}")
    print(f"ex2 diverging trend, leads: {bad.loc[-5:-2].round(2).tolist()}")
    print(f"ex2 diverging trend, 2x2 DiD={did_bad:.2f} (truth 5)")
    assert max(abs(x) for x in good.loc[-5:-2]) < 0.115
    assert abs(good.loc[0:].min() - 4.98) < 0.005 and abs(good.loc[0:].max() - 5.21) < 0.005
    assert all(abs(x - 5) < 0.25 for x in good.loc[0:])
    assert bad.loc[-5] < -3 and round(did_bad, 2) == 9.08
    assert np.allclose(bad.loc[-5:-2], [-3.1, -2.3, -1.6, -0.9], rtol=0, atol=0.05)
    return good, bad


COHORTS = [("early", 2), ("late", 6), ("never", None)]


def staggered_panel(rng, per_cohort: int = 60, periods: int = 10):
    """Balanced panel: outcome y[unit, t], treatment d[unit, t], true effect[unit, t].

    Cohorts are treated from period 2, from period 6, or never. The effect grows by 2 for
    every period a unit has been treated.
    """
    ys, ds, effs = [], [], []
    t = np.arange(periods)[None, :]
    for _, g in COHORTS:
        alpha = rng.normal(0, 2, (per_cohort, 1))
        exposure = np.zeros((1, periods)) if g is None else np.clip(t - g + 1, 0, None)
        eff = np.broadcast_to(2.0 * exposure, (per_cohort, periods))
        ys.append(10 + alpha + 0.5 * t + eff + rng.normal(0, 1, (per_cohort, periods)))
        ds.append(np.broadcast_to((exposure > 0).astype(float), (per_cohort, periods)))
        effs.append(eff)
    return np.vstack(ys), np.vstack(ds), np.vstack(effs), per_cohort


def twfe(y: np.ndarray, d: np.ndarray) -> float:
    """Two-way fixed effects coefficient on d for a balanced panel (double demeaning)."""
    dd = d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + d.mean()
    return float((dd * y).sum() / (dd**2).sum())


def clean_did(y: np.ndarray, per: int) -> float:
    """Average of ATT(g, t): each cohort's change since g - 1 minus the never-treated change."""
    m = {name: y[i * per : (i + 1) * per].mean(axis=0) for i, (name, _) in enumerate(COHORTS)}
    gaps = [
        (m[c][t] - m[c][g - 1]) - (m["never"][t] - m["never"][g - 1])
        for c, g in COHORTS[:2]
        for t in range(g, y.shape[1])
    ]
    return float(np.mean(gaps))


def example_3_staggered() -> None:
    y, d, eff, per = staggered_panel(np.random.default_rng(102))
    true_att = eff[d == 1].mean()
    tw, clean = twfe(y, d), clean_did(y, per)
    # Cross-check the double-demeaning shortcut against a dummy-variable regression.
    long = pd.DataFrame(
        {
            "y": y.ravel(),
            "d": d.ravel(),
            "unit": np.repeat(np.arange(y.shape[0]), y.shape[1]),
            "t": np.tile(np.arange(y.shape[1]), y.shape[0]),
        }
    )
    tw_ols = smf.ols("y ~ d + C(unit) + C(t)", data=long).fit().params["d"]
    reps = [staggered_panel(np.random.default_rng(1_000 + r)) for r in range(200)]
    tw_reps = np.array([twfe(r[0], r[1]) for r in reps])
    cl_reps = np.array([clean_did(r[0], r[3]) for r in reps])
    print(f"ex3 true ATT over treated unit-periods={true_att:.2f}")
    print(f"ex3 one panel: TWFE={tw:.2f} (dummy-variable OLS {tw_ols:.2f}) clean={clean:.2f}")
    print(
        f"ex3 200 panels: TWFE mean={tw_reps.mean():.2f} sd={tw_reps.std():.2f}; "
        f"clean mean={cl_reps.mean():.2f} sd={cl_reps.std():.2f}"
    )
    assert np.isclose(tw, tw_ols)
    assert round(true_att, 2) == 7.67
    assert abs(cl_reps.mean() - true_att) < 0.03 and abs(tw_reps.mean() - true_att) > 3
    assert (round(tw_reps.mean(), 2), round(tw_reps.std(), 2)) == (3.99, 0.08)
    assert (round(cl_reps.mean(), 2), round(cl_reps.std(), 2)) == (7.67, 0.14)
    assert tw_reps.max() < cl_reps.min(), "TWFE is below the clean estimator in every panel"


def synth_data(rng):
    """Factor model: region outcome = level + common trend * loading + noise.

    The treated region's loading is a mix of donors, so a weighted donor pool tracks it,
    but its loading differs from the donor average, so parallel trends fail.
    """
    j, pre, post = 20, 30, 10
    t = np.arange(pre + post)
    trend = 0.15 * t + np.sin(t / 3)
    loading = rng.uniform(0.5, 2.0, j)
    level = rng.normal(50, 3, j)
    donors = level[:, None] + loading[:, None] * trend[None, :] + rng.normal(0, 0.3, (j, t.size))
    w_true = np.zeros(j)
    steepest = np.argsort(loading)[-3:]  # the treated region trends like the steepest donors
    w_true[steepest] = [0.2, 0.3, 0.5]
    load_t = w_true @ loading
    lvl_t = w_true @ level
    treated = lvl_t + load_t * trend + rng.normal(0, 0.3, t.size)
    treated[pre:] += 3.0
    return donors, treated, pre, steepest


def synth_weights(donors_pre: np.ndarray, target_pre: np.ndarray) -> np.ndarray:
    j = donors_pre.shape[0]
    res = optimize.minimize(
        lambda w: np.sum((target_pre - w @ donors_pre) ** 2),
        np.full(j, 1 / j),
        method="SLSQP",
        bounds=[(0, 1)] * j,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x


def rmspe(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def example_4_synthetic_control():
    rng = np.random.default_rng(103)
    donors, treated, pre, true_donors = synth_data(rng)
    w = synth_weights(donors[:, :pre], treated[:pre])
    synth = w @ donors
    gap = treated - synth
    effect = gap[pre:].mean()
    did = (treated[pre:].mean() - treated[:pre].mean()) - (
        donors[:, pre:].mean() - donors[:, :pre].mean()
    )
    top = np.argsort(w)[::-1][:3]
    print(
        f"ex4 largest weights: {dict(zip(top.tolist(), np.round(w[top], 2).tolist(), strict=True))}"
    )
    print(f"ex4 pre RMSPE={rmspe(gap[:pre]):.3f} synthetic control effect={effect:.2f} (truth 3)")
    print(f"ex4 DiD against the donor average={did:.2f}")

    # Placebo-in-space: pretend each donor was treated.
    ratios = []
    for k in range(donors.shape[0]):
        others = np.delete(donors, k, axis=0)
        wk = synth_weights(others[:, :pre], donors[k, :pre])
        g = donors[k] - wk @ others
        ratios.append(rmspe(g[pre:]) / rmspe(g[:pre]))
    ratio_t = rmspe(gap[pre:]) / rmspe(gap[:pre])
    rank = 1 + sum(r >= ratio_t for r in ratios)
    p_value = rank / (len(ratios) + 1)
    print(f"ex4 post/pre RMSPE ratio treated={ratio_t:.1f}, max placebo={max(ratios):.1f}")
    print(f"ex4 placebo rank={rank} of {len(ratios) + 1}, p={p_value:.3f}")
    assert abs(effect - 3) < 0.3 and abs(did - 3) > 1
    assert abs(effect - 3.19) < 0.01 and round(did, 2) == 4.48
    assert abs(rmspe(gap[:pre]) - 0.33) < 0.005 and abs(ratio_t - 9.6) < 0.1
    assert abs(max(ratios) - 2.0) < 0.1
    w_on_true = w[true_donors].sum()
    print(f"ex4 true donors={sorted(true_donors.tolist())}, weight placed on them={w_on_true:.2f}")
    assert abs(w_on_true - 0.70) < 0.01
    assert rank == 1 and round(p_value, 3) == 0.048
    return treated, synth, pre


def figure(out: Path, good: pd.Series, bad: pd.Series, synth_parts) -> None:
    import matplotlib.pyplot as plt

    treated, synth, pre = synth_parts
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for s, lab, mk in [(good, "parallel pre-trends", "o"), (bad, "diverging pre-trends", "s")]:
        full = pd.concat([s, pd.Series({-1: 0.0})]).sort_index()
        ax[0].plot(full.index, full.values, marker=mk, label=lab)
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].axhline(5, color="grey", lw=0.8, ls=":")
    ax[0].axvline(-0.5, color="grey", ls="--")
    ax[0].set(
        xlabel="Weeks relative to policy start", ylabel="Effect estimate", title="Event study"
    )
    ax[0].legend()
    t = np.arange(treated.size)
    ax[1].plot(t, treated, color="black", label="treated region")
    ax[1].plot(t, synth, color="#DD8452", ls="--", label="synthetic control")
    ax[1].axvline(pre - 0.5, color="grey", ls="--")
    ax[1].set(xlabel="Week", ylabel="Outcome", title="Synthetic control (true effect 3)")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_did()
    g, b = example_2_event_study()
    example_3_staggered()
    parts = example_4_synthetic_control()
    if "--figures" in sys.argv:
        figure(
            Path(__file__).resolve().parents[1]
            / "assets"
            / "event-study-and-synthetic-control.png",
            g,
            b,
            parts,
        )
