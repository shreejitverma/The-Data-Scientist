"""Numbers quoted in 02-Decomposition-and-Exponential-Smoothing.md.

Run from this folder: python decomposition_and_exponential_smoothing.py [--figures]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.seasonal import STL, seasonal_decompose

warnings.simplefilter("ignore", ConvergenceWarning)


def example_1_ses_by_hand() -> None:
    """Simple exponential smoothing: the level update and the geometric weights."""
    y = np.array([10.0, 12.0, 11.0, 15.0, 14.0])
    alpha, level = 0.5, 10.0  # initial level l_0 = 10
    levels = []
    for obs in y:
        level = alpha * obs + (1 - alpha) * level
        levels.append(level)
    levels = [float(v) for v in levels]
    print(f"ex1 levels={levels} forecast for every future step={levels[-1]}")
    assert levels == [10.0, 11.0, 11.0, 13.0, 13.5]

    fit = SimpleExpSmoothing(y, initialization_method="known", initial_level=10.0).fit(
        smoothing_level=alpha, optimized=False
    )
    assert np.allclose(fit.forecast(3), 13.5)

    weights = alpha * (1 - alpha) ** np.arange(5)
    print(f"ex1 weights on y_t, y_t-1, ... = {weights.tolist()}")
    assert weights.tolist() == [0.5, 0.25, 0.125, 0.0625, 0.03125]
    for a in (0.1, 0.3, 0.8):
        half = np.log(0.5) / np.log(1 - a)
        print(f"ex1 alpha={a}: weight half-life={half:.2f} observations")
    assert round(np.log(0.5) / np.log(0.7), 2) == 1.94
    assert round(np.log(0.5) / np.log(0.9), 2) == 6.58


def monthly_series(seed: int = 0, outliers: bool = True) -> tuple[pd.Series, pd.Series]:
    """12 years of monthly data with growing trend, multiplicative seasonality and noise."""
    rng = np.random.default_rng(seed)
    n = 144
    t = np.arange(n)
    trend = 100 * 1.008**t
    season = 1 + 0.2 * np.sin(2 * np.pi * t / 12) + 0.08 * np.cos(4 * np.pi * t / 12)
    y = trend * season * np.exp(rng.normal(0, 0.03, n))
    if outliers:
        y[[30, 31, 75]] *= [1.6, 0.5, 1.7]  # a promotion spike, a stock-out, another spike
    idx = pd.date_range("2014-01-01", periods=n, freq="MS")
    return pd.Series(y, index=idx), pd.Series(season, index=idx)


def example_2_classical_vs_stl() -> None:
    """Seasonal factors from classical decomposition versus robust STL, against the truth."""
    y, season = monthly_series()
    lo, hi = round(float(season.min()), 2), round(float(season.max()), 2)
    below, above = round(100 * (1 - lo)), round(100 * (hi - 1))
    print(f"ex2 seasonal factor runs from {lo} to {hi}: {below}% below to {above}% above trend")
    assert (lo, hi) == (0.72, 1.14) and (below, above) == (28, 14)
    log_y = np.log(y)
    true_seasonal = np.log(season) - np.log(season).iloc[:12].mean()

    classical = seasonal_decompose(log_y, model="additive", period=12)
    stl = STL(log_y, period=12, robust=True).fit()
    stl_plain = STL(log_y, period=12, robust=False).fit()

    def err(est: pd.Series) -> float:
        return float(np.sqrt(np.mean((est - true_seasonal) ** 2)))

    e_classical = err(classical.seasonal)
    e_stl, e_plain = err(stl.seasonal), err(stl_plain.seasonal)
    missing_trend = int(classical.trend.isna().sum())
    print(f"ex2 seasonal RMSE (log scale) classical={e_classical:.4f}")
    print(f"ex2 seasonal RMSE STL non-robust={e_plain:.4f} STL robust={e_stl:.4f}")
    print(f"ex2 classical trend NaN at the ends={missing_trend} of {len(y)} months")
    lowest3 = sorted(stl.weights.nsmallest(3).index.strftime("%Y-%m"))
    print(f"ex2 three lowest robustness weights={lowest3}")
    print(f"ex2 their weights={np.round(stl.weights.nsmallest(3).to_numpy(), 3)}")
    fourth = float(stl.weights.nsmallest(4).iloc[3])
    print(f"ex2 fourth-lowest robustness weight={fourth:.4f}")
    assert e_stl < e_classical and e_stl < e_plain
    # Loess smoothing is floating-point arithmetic: allow one unit in the quoted fourth decimal.
    assert np.allclose([e_classical, e_plain, e_stl], [0.0226, 0.0368, 0.0157], atol=1e-4)
    assert missing_trend == 12
    assert lowest3 == ["2016-07", "2016-08", "2020-04"]
    assert (stl.weights.nsmallest(3) == 0.0).all() and fourth > 0.02

    strength = max(0.0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
    print(f"ex2 seasonal strength F_S={strength:.2f}")
    assert abs(strength - 0.81) < 0.005


def example_3_model_comparison() -> dict[str, float]:
    """SES, Holt, damped Holt and Holt-Winters on a 24-month holdout."""
    y, _ = monthly_series(outliers=False)
    train, test = y.iloc[:120], y.iloc[120:]
    h = len(test)
    fits = {
        "SES": ExponentialSmoothing(train, initialization_method="estimated").fit(),
        "Holt": ExponentialSmoothing(train, trend="add", initialization_method="estimated").fit(),
        "Holt damped": ExponentialSmoothing(
            train, trend="add", damped_trend=True, initialization_method="estimated"
        ).fit(),
        "HW additive": ExponentialSmoothing(
            train, trend="add", seasonal="add", seasonal_periods=12,
            initialization_method="estimated",
        ).fit(),
        "HW multiplicative": ExponentialSmoothing(
            train, trend="add", seasonal="mul", seasonal_periods=12,
            initialization_method="estimated",
        ).fit(),
    }  # fmt: skip
    snaive = train.iloc[-12:].to_numpy()
    snaive = np.tile(snaive, 2)[:h]
    mape = {"seasonal naive": float(np.mean(np.abs(snaive / test.to_numpy() - 1)))}
    for name, f in fits.items():
        mape[name] = float(np.mean(np.abs(f.forecast(h).to_numpy() / test.to_numpy() - 1)))
    for name, m in mape.items():
        print(f"ex3 {name:18s} test MAPE={m:.1%}")
    holt = fits["Holt"].params
    print(f"ex3 Holt alpha={holt['smoothing_level']:.2f} beta={holt['smoothing_trend']:.2f}")
    holt_end = fits["Holt"].forecast(h).iloc[-1]
    print(f"ex3 Holt forecast at h=24: {holt_end:.0f} vs actual {test.iloc[-1]:.0f}")
    assert holt["smoothing_level"] > 0.9 and holt["smoothing_trend"] > 0.9
    hw = fits["HW multiplicative"].params
    print(f"ex3 HW mult alpha={hw['smoothing_level']:.3f} beta={hw['smoothing_trend']:.3f}")
    print(f"ex3 HW mult gamma={hw['smoothing_seasonal']:.3f}")
    assert mape["HW multiplicative"] < mape["HW additive"] < mape["seasonal naive"]
    assert mape["HW multiplicative"] < 0.05
    # The smoothing parameters come from a numerical optimizer, whose end point moves in the
    # fourth or fifth decimal across platforms: compare within tolerances well above that.
    mape_pct = [100 * v for v in mape.values()]
    assert np.allclose(mape_pct, [12.9, 16.4, 189.4, 43.4, 4.6, 2.7], atol=0.05)
    assert abs(holt_end - 1315) < 2 and round(test.iloc[-1]) == 297
    assert abs(hw["smoothing_level"] - 0.168) < 0.003 and abs(hw["smoothing_trend"] - 0.078) < 0.003
    assert hw["smoothing_seasonal"] < 0.001
    assert min(mape["SES"], mape["Holt"], mape["Holt damped"]) > 0.10
    return mape


def example_4_ets_selection() -> None:
    """ETS state-space models: select by AICc, then read the prediction interval coverage."""
    y, _ = monthly_series(outliers=False)
    train, test = y.iloc[:120], y.iloc[120:]
    specs = {
        "ETS(A,A,A)": dict(error="add", trend="add", seasonal="add"),
        "ETS(M,A,M)": dict(error="mul", trend="add", seasonal="mul"),
        "ETS(M,Ad,M)": dict(error="mul", trend="add", damped_trend=True, seasonal="mul"),
        "ETS(M,N,M)": dict(error="mul", trend=None, seasonal="mul"),
    }
    results = {}
    for name, spec in specs.items():
        res = ETSModel(train, seasonal_periods=12, **spec).fit(disp=False, maxiter=2000)
        results[name] = res
        print(f"ex4 {name:12s} AICc={res.aicc:8.1f}")
    best = min(results, key=lambda k: results[k].aicc)
    print(f"ex4 lowest AICc: {best}")
    assert best == "ETS(M,A,M)"
    # ETS(A,A,A) is misspecified and its likelihood is flat near the optimum: restarting the
    # optimizer from start values perturbed by 1 percent ends anywhere from AICc 849.1 to 853.6
    # (852.14 from the default start on macOS arm64), so assert it within that band. The other
    # three move by a few thousandths under the same perturbation: compare them within 0.3.
    aicc = [r.aicc for r in results.values()]
    assert 847 < aicc[0] < 855
    assert np.allclose(aicc[1:], [746.33, 756.40, 779.77], atol=0.3)
    assert sorted(aicc)[1] - sorted(aicc)[0] > 5
    # Multiplicative-error intervals are simulated: fix the seed so the numbers are reproducible.
    pred = results[best].get_prediction(
        start=test.index[0],
        end=test.index[-1],
        simulate_repetitions=5000,
        rng=np.random.default_rng(0),
    )
    frame = pred.summary_frame(alpha=0.2)
    inside = ((test >= frame["pi_lower"]) & (test <= frame["pi_upper"])).mean()
    width_1 = (frame["pi_upper"] - frame["pi_lower"]).iloc[0] / frame["mean"].iloc[0]
    width_24 = (frame["pi_upper"] - frame["pi_lower"]).iloc[-1] / frame["mean"].iloc[-1]
    print(f"ex4 80% interval coverage on 24 test months={inside:.0%}")
    print(f"ex4 relative interval width h=1 {width_1:.1%}, h=24 {width_24:.1%}")
    assert inside >= 0.7
    assert width_24 > width_1
    # 20 of 24 months: the nearest test month sits 0.5% of the forecast inside its interval,
    # far more than the cross-platform drift of the fitted parameters.
    assert round(inside, 2) == 0.83
    assert abs(width_1 - 0.073) < 0.002 and abs(width_24 - 0.138) < 0.002


def example_5_damping() -> None:
    """How far a damped trend travels: phi + phi^2 + ... + phi^h."""
    for phi in (0.9, 0.98):
        total_12 = sum(phi**k for k in range(1, 13))
        limit = phi / (1 - phi)
        print(f"ex5 phi={phi}: trend steps added by h=12 is {total_12:.2f}, limit {limit:.1f}")
    assert round(sum(0.9**k for k in range(1, 13)), 2) == 6.46
    assert round(0.9 / 0.1, 1) == 9.0
    assert round(sum(0.98**k for k in range(1, 13)), 2) == 10.55 and round(0.98 / 0.02) == 49


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    y, _ = monthly_series()
    log_y = np.log(y)
    stl = STL(log_y, period=12, robust=True).fit()
    fig, ax = plt.subplots(4, 1, figsize=(9, 6.5), sharex=True)
    parts = [
        ("log y", log_y),
        ("trend", stl.trend),
        ("seasonal", stl.seasonal),
        ("remainder", stl.resid),
    ]
    for a, (name, s) in zip(ax, parts, strict=True):
        a.plot(s.index, s, lw=1)
        a.set_ylabel(name)
        a.grid(alpha=0.3)
    flagged = stl.weights.index.isin(stl.weights.nsmallest(3).index)
    ax[3].scatter(y.index[flagged], stl.resid[flagged], color="C3", zorder=3, label="down-weighted")
    ax[3].legend(loc="upper left")
    ax[0].set_title("Robust STL of a monthly series with two spikes and a stock-out")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_ses_by_hand()
    example_2_classical_vs_stl()
    example_3_model_comparison()
    example_4_ets_selection()
    example_5_damping()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "robust-stl-decomposition.png")
