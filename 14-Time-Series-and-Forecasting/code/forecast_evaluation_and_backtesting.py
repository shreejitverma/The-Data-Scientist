"""Numbers quoted in 05-Forecast-Evaluation-and-Backtesting.md.

Run from this folder: python forecast_evaluation_and_backtesting.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.simplefilter("ignore", ConvergenceWarning)


def mae(a, f) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(f))))


def rmse(a, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(f)) ** 2)))


def mape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.mean(np.abs((a - f) / a)))


def smape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.mean(2 * np.abs(f - a) / (np.abs(a) + np.abs(f))))


def mase(a, f, train, m: int = 1) -> float:
    """MAE scaled by the in-sample MAE of the (seasonal) naive forecast with period m."""
    train = np.asarray(train, float)
    scale = np.mean(np.abs(train[m:] - train[:-m]))
    return mae(a, f) / scale


def example_1_metric_failures() -> None:
    """Each percentage metric breaks in a specific, predictable way."""
    # Near-zero actuals dominate MAPE.
    a, f = [1.0, 100.0], [2.0, 100.0]
    print(f"ex1 MAPE with one actual of 1 (off by 1)={mape(a, f):.0%}")
    assert mape(a, f) == 0.5
    print(f"ex1 MAPE with a zero actual={mape([0.0, 100.0], [1.0, 100.0])}")
    assert np.isinf(mape([0.0, 100.0], [1.0, 100.0]))

    # The same 50-unit miss scores differently depending on which number is the actual.
    over, under = mape([100], [150]), mape([150], [100])
    print(f"ex1 MAPE actual 100 forecast 150={over:.1%}; actual 150 forecast 100={under:.1%}")
    assert round(over, 3) == 0.5 and round(under, 3) == 0.333

    # sMAPE for a fixed actual punishes under-forecasts more, and caps at 200%.
    s_over, s_under = smape([100], [150]), smape([100], [50])
    print(f"ex1 sMAPE actual 100: forecast 150={s_over:.1%}, forecast 50={s_under:.1%}")
    print(f"ex1 sMAPE actual 0 forecast 5={smape([0], [5]):.0%}")
    assert round(s_over, 3) == 0.4 and round(s_under, 3) == 0.667
    assert smape([0], [5]) == 2.0


def example_2_which_point_forecast() -> None:
    """The constant forecast that minimizes each metric on skewed (lognormal) demand."""
    rng = np.random.default_rng(0)
    y = rng.lognormal(mean=3.0, sigma=0.8, size=200_000)
    best = {}
    for name, fn in [("MAE", mae), ("RMSE", rmse), ("MAPE", mape)]:
        res = minimize_scalar(
            lambda c, fn=fn: fn(y, np.full(len(y), c)), bounds=(1, 80), method="bounded"
        )
        best[name] = res.x
    mean, median = y.mean(), np.median(y)
    print(f"ex2 demand mean={mean:.2f} median={median:.2f}")
    for k, v in best.items():
        print(f"ex2 constant forecast minimizing {k}={v:.2f}")
    assert abs(best["RMSE"] - mean) < 0.1
    assert abs(best["MAE"] - median) < 0.1
    # For a lognormal the MAPE-optimal constant is exp(mu - sigma^2), far below the median.
    theory = np.exp(3.0 - 0.8**2)
    print(f"ex2 MAPE-optimal theory exp(mu - sigma^2)={theory:.2f}")
    assert abs(best["MAPE"] - theory) < 0.3
    assert best["MAPE"] < 0.6 * median
    assert [round(v, 2) for v in (mean, median, theory)] == [27.68, 20.08, 10.59]
    fits = [best["RMSE"], best["MAE"], best["MAPE"]]
    assert np.allclose(fits, [27.68, 20.08, 10.55], rtol=0, atol=0.01), fits


def monthly_series(seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    n = 120
    t = np.arange(n)
    season = 1 + 0.25 * np.sin(2 * np.pi * t / 12)
    level = np.exp(np.cumsum(rng.normal(0.004, 0.02, n)))
    y = 200 * level * season * np.exp(rng.normal(0, 0.05, n))
    return pd.Series(y, index=pd.date_range("2016-01-01", periods=n, freq="MS"))


def rolling_origin(y: pd.Series, first: int, horizon: int, step: int = 1) -> pd.DataFrame:
    """Expanding-window evaluation: refit at each origin, forecast `horizon` steps."""
    rows = []
    for origin in range(first, len(y) - horizon + 1, step):
        train, test = y.iloc[:origin], y.iloc[origin : origin + horizon]
        naive = np.repeat(train.iloc[-1], horizon)
        snaive = np.array([train.iloc[-12 + (k % 12)] for k in range(horizon)])
        hw = ExponentialSmoothing(
            train, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12,
            initialization_method="estimated",
        ).fit()  # fmt: skip
        tr = train.to_numpy()
        scale = np.mean(np.abs(tr[12:] - tr[:-12]))  # in-sample seasonal naive MAE
        fc = {"naive": naive, "seasonal naive": snaive, "ETS damped HW": hw.forecast(horizon)}
        for name, f in fc.items():
            for k in range(horizon):
                rows.append(
                    dict(origin=origin, h=k + 1, method=name, actual=test.iloc[k],
                         forecast=float(np.asarray(f)[k]),
                         scale=scale))  # fmt: skip
    return pd.DataFrame(rows)


def example_3_rolling_origin() -> None:
    """24 origins, horizons 1 to 6, scored with MASE against the seasonal naive scale."""
    y = monthly_series()
    bt = rolling_origin(y, first=90, horizon=6)
    bt["ase"] = (bt["actual"] - bt["forecast"]).abs() / bt["scale"]
    n_origins = bt["origin"].nunique()
    table = bt.pivot_table(index="method", columns="h", values="ase", aggfunc="mean")
    overall = bt.groupby("method")["ase"].mean()
    print(f"ex3 origins={n_origins} forecasts per method={len(bt) // 3}")
    for m in overall.index:
        print(f"ex3 MASE {m:15s} overall={overall[m]:.3f} h=1 {table.loc[m, 1]:.3f} "
              f"h=6 {table.loc[m, 6]:.3f}")  # fmt: skip
    assert n_origins == 25
    assert overall["ETS damped HW"] < overall["seasonal naive"] < overall["naive"]

    per_origin = bt.groupby(["origin", "method"])["ase"].mean().unstack()
    wins = (per_origin["seasonal naive"] < per_origin["ETS damped HW"]).mean()
    spread = per_origin["ETS damped HW"].agg(["min", "max"])
    print(f"ex3 origins where seasonal naive beats ETS={wins:.0%}")
    print(f"ex3 ETS MASE across single origins ranges {spread['min']:.2f} to {spread['max']:.2f}")
    pt = bt.pivot_table(index=["origin", "h"], columns="method", values="ase")
    point_wins = (pt["seasonal naive"] < pt["ETS damped HW"]).mean()
    print(f"ex3 individual forecasts where seasonal naive is closer={point_wins:.0%}")
    assert wins == 0 and 0.15 < point_wins < 0.5
    assert spread["max"] / spread["min"] > 3

    fva = 1 - overall["ETS damped HW"] / overall["seasonal naive"]
    print(f"ex3 forecast value added of ETS over seasonal naive={fva:.0%} lower MASE")
    assert fva > 0 and abs(fva - 0.37) < 0.01
    # The baselines are plain arithmetic; the ETS forecasts come from 25 optimizer fits whose end
    # points move slightly across platforms (h=6 MASE 0.656 on macOS arm64, 0.655 on Linux
    # x86_64), so ETS numbers are compared to two decimals.
    baselines = ("naive", "seasonal naive")
    assert [round(overall[m], 3) for m in baselines] == [3.863, 1.040]
    assert [round(table.loc[m, 1], 3) for m in baselines] == [1.452, 1.057]
    assert [round(table.loc[m, 6], 3) for m in baselines] == [5.308, 0.976]
    ets = [overall["ETS damped HW"], table.loc["ETS damped HW", 1], table.loc["ETS damped HW", 6]]
    assert np.allclose(ets, [0.654, 0.639, 0.656], atol=0.005)
    # 38 of 150 forecasts; the closest pair differs by 0.003 MASE units, so allow a few to flip.
    assert abs(point_wins - 0.25) < 0.03
    assert abs(spread["min"] - 0.27) < 0.01 and abs(spread["max"] - 1.18) < 0.01


def example_4_fva_override() -> None:
    """Forecast value added of a judgmental override step that adds bias."""
    rng = np.random.default_rng(3)
    actual = rng.normal(1000, 80, 500)
    statistical = actual + rng.normal(0, 60, 500)
    override = statistical * 1.08 + rng.normal(0, 20, 500)  # planners round optimistically up
    naive_err = mae(actual[1:], actual[:-1])
    stat_err = mae(actual, statistical)
    over_err = mae(actual, override)
    print(f"ex4 MAE naive={naive_err:.1f} statistical={stat_err:.1f} after override={over_err:.1f}")
    print(f"ex4 FVA of model vs naive={1 - stat_err / naive_err:.0%}")
    print(f"ex4 FVA of override vs model={1 - over_err / stat_err:.0%}")
    assert stat_err < naive_err and over_err > stat_err
    assert [round(v, 1) for v in (naive_err, stat_err, over_err)] == [91.7, 48.1, 89.3]
    assert round(1 - stat_err / naive_err, 2) == 0.48 and round(1 - over_err / stat_err, 2) == -0.86


if __name__ == "__main__":
    example_1_metric_failures()
    example_2_which_point_forecast()
    example_3_rolling_origin()
    example_4_fva_override()
