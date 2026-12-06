"""Numbers quoted in 04-Case-Study-Demand-Forecasting.md.

Daily unit demand for 10 simulated store SKUs over three years, with weekly and yearly seasonality,
slow trends and a planned promotion calendar. Baselines, per-series ETS and a global LightGBM model
with horizon-safe lags are compared by rolling-origin evaluation (6 origins, 28-day horizon).

Run from this folder: python case_study_demand_forecasting.py
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SEED = 3
N_FAST, N_SLOW = 8, 2
START, END = "2023-01-01", "2025-12-31"
HORIZON = 28
N_ORIGINS = 6
PROMO_LIFT = 1.8
ETS_WINDOW = 365  # ETS sees the last year before each origin; it models only weekly seasonality


def simulate(seed: int = SEED) -> pd.DataFrame:
    """Long table: date, sku, promo, units. Units are negative binomial around a known mean."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    n = len(dates)
    t = np.arange(n)
    doy = dates.day_of_year.to_numpy()
    dow = dates.day_of_week.to_numpy()
    rows = []
    for i in range(N_FAST + N_SLOW):
        slow = i >= N_FAST
        level = rng.uniform(0.8, 2.0) if slow else rng.uniform(15, 40)
        trend = rng.uniform(-0.2, 0.4) / 365  # relative change per day
        weekly = 1 + rng.uniform(0.2, 0.6) * np.isin(dow, [4, 5])  # Friday and Saturday peaks
        yearly = 1 + rng.uniform(0.1, 0.3) * np.sin(2 * np.pi * (doy - rng.integers(0, 365)) / 365)
        promo = np.zeros(n, dtype=bool)
        for s in rng.choice(n - 7, size=30, replace=False):  # about 10 promotions a year
            promo[s : s + rng.integers(3, 8)] = True
        shock = np.zeros(n)  # persistent local demand shocks: AR(1) on the log scale
        eps = rng.normal(0, 0.03, n)
        for j in range(1, n):
            shock[j] = 0.95 * shock[j - 1] + eps[j]
        mu = level * (1 + trend * t) * weekly * yearly * np.exp(shock)
        mu = mu * np.where(promo, PROMO_LIFT, 1.0)
        k = 50.0  # negative binomial dispersion: var = mu + mu^2 / k
        units = rng.negative_binomial(k, k / (k + mu))
        rows.append(pd.DataFrame({"date": dates, "sku": i, "promo": promo, "units": units}))
    df = pd.concat(rows, ignore_index=True)
    assert df["units"].ge(0).all() and len(df) == n * (N_FAST + N_SLOW)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar, promotion and horizon-safe lag features: every lag is at least HORIZON days old."""
    g = df.groupby("sku")["units"]
    out = df.assign(
        dow=df["date"].dt.day_of_week,
        doy_sin=np.sin(2 * np.pi * df["date"].dt.day_of_year / 365.25),
        doy_cos=np.cos(2 * np.pi * df["date"].dt.day_of_year / 365.25),
        promo=df["promo"].astype(int),
        lag_28=g.shift(28),
        lag_35=g.shift(35),
        lag_364=g.shift(364),
        mean_28_at_lag_28=g.transform(lambda s: s.shift(28).rolling(28).mean()),
        same_dow_mean_4w_at_lag_28=g.transform(
            lambda s: (s.shift(28) + s.shift(35) + s.shift(42) + s.shift(49)) / 4
        ),
        promo_rate_28_at_lag_28=df.groupby("sku")["promo"].transform(
            lambda s: s.astype(float).shift(28).rolling(28).mean()
        ),
    )
    return out


FEATURES = [
    "sku",
    "dow",
    "doy_sin",
    "doy_cos",
    "promo",
    "lag_28",
    "lag_35",
    "lag_364",
    "mean_28_at_lag_28",
    "same_dow_mean_4w_at_lag_28",
    "promo_rate_28_at_lag_28",
]


def forecasts_for_origin(df: pd.DataFrame, feats: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Every method's 28-day forecast for every SKU from one origin, using data before it only."""
    horizon = pd.date_range(origin, periods=HORIZON, freq="D")
    out: dict[str, list[np.ndarray]] = {
        k: [] for k in ["naive", "seasonal_naive", "mean_28", "ets", "lightgbm"]
    }
    actual = []
    for _sku, s in df.groupby("sku"):
        hist = s.loc[s["date"] < origin, "units"].to_numpy(dtype=float)
        fut = s.loc[s["date"].isin(horizon), "units"].to_numpy(dtype=float)
        actual.append(fut)
        out["naive"].append(np.full(HORIZON, hist[-1]))
        out["seasonal_naive"].append(np.resize(hist[-7:], HORIZON))
        out["mean_28"].append(np.full(HORIZON, hist[-28:].mean()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ets = ExponentialSmoothing(
                hist[-ETS_WINDOW:],
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=7,
            ).fit()
        out["ets"].append(np.clip(ets.forecast(HORIZON), 0, None))

    train = feats[(feats["date"] < origin) & feats["lag_364"].notna()]
    test = feats[feats["date"].isin(horizon)]
    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    ).fit(train[FEATURES], train["units"], categorical_feature=["sku"])
    pred = model.predict(test[FEATURES])
    for sku in sorted(df["sku"].unique()):
        out["lightgbm"].append(pred[test["sku"].to_numpy() == sku])
    result = {k: np.stack(v) for k, v in out.items()}
    result["ets_lgbm_average"] = (result["ets"] + result["lightgbm"]) / 2
    result["actual"] = np.stack(actual)
    return result


def mase_scale(df: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    """Per-SKU in-sample MAE of the seasonal-naive (lag 7) forecast before the origin."""
    scales = []
    for _, s in df.groupby("sku"):
        y = s.loc[s["date"] < origin, "units"].to_numpy(dtype=float)
        scales.append(np.mean(np.abs(y[7:] - y[:-7])))
    return np.array(scales)


def evaluate(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    feats = add_features(df)
    last = pd.Timestamp(END) - pd.Timedelta(days=HORIZON - 1)
    origins = [last - pd.Timedelta(days=HORIZON * k) for k in range(N_ORIGINS)][::-1]
    print(f"origins: {origins[0].date()} .. {origins[-1].date()} ({N_ORIGINS} x {HORIZON} days)")
    errs: dict[str, list[np.ndarray]] = {}
    scaled: dict[str, list[np.ndarray]] = {}
    actuals = []
    for origin in origins:
        f = forecasts_for_origin(df, feats, origin)
        scale = mase_scale(df, origin)[:, None]
        actuals.append(f["actual"])
        for k, v in f.items():
            if k == "actual":
                continue
            errs.setdefault(k, []).append(v - f["actual"])
            scaled.setdefault(k, []).append(np.abs(v - f["actual"]) / scale)
    y = np.concatenate(actuals, axis=1)
    fast = slice(0, N_FAST)
    summary = {}
    for k in errs:
        e = np.concatenate(errs[k], axis=1)
        q = np.concatenate(scaled[k], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ape = np.abs(e) / y
        summary[k] = {
            "wape": np.abs(e).sum() / y.sum(),
            "rmse": float(np.sqrt(np.mean(e**2))),
            "mase": float(q.mean()),
            "bias": e.sum() / y.sum(),
            "mape_slow_finite": bool(np.isfinite(ape[N_FAST:]).all()),
        }
    summary["_meta"] = {
        "zero_days_slow": float((y[N_FAST:] == 0).mean()),
        "zero_days_fast": float((y[fast] == 0).mean()),
        "mean_units_fast": float(y[fast].mean()),
        "mean_units_slow": float(y[N_FAST:].mean()),
    }
    return summary


def leaky_rolling_demo(df: pd.DataFrame) -> tuple[float, float]:
    """The classic trap: a 7-day rolling mean computed without a shift includes the target day."""
    feats = add_features(df).assign(
        mean_7_leaky=lambda d: d.groupby("sku")["units"].transform(lambda s: s.rolling(7).mean())
    )
    origin = pd.Timestamp(END) - pd.Timedelta(days=HORIZON - 1)
    train = feats[(feats["date"] < origin) & feats["lag_364"].notna()]
    test = feats[feats["date"] >= origin]
    cols = FEATURES + ["mean_7_leaky"]
    params = dict(objective="poisson", n_estimators=400, learning_rate=0.03, n_jobs=1, verbose=-1)
    honest = lgb.LGBMRegressor(random_state=SEED, **params).fit(train[FEATURES], train["units"])
    leaky = lgb.LGBMRegressor(random_state=SEED, **params).fit(train[cols], train["units"])
    y = test["units"].to_numpy()
    w_honest = np.abs(honest.predict(test[FEATURES]) - y).sum() / y.sum()
    w_leaky = np.abs(leaky.predict(test[cols]) - y).sum() / y.sum()
    return float(w_honest), float(w_leaky)


if __name__ == "__main__":
    data = simulate()
    print(f"data rows={len(data)} skus={data['sku'].nunique()} days={data['date'].nunique()}")
    print(f"data promo share={data['promo'].mean():.3f}")
    res = evaluate(data)
    meta = res.pop("_meta")
    print(
        f"data mean units fast={meta['mean_units_fast']:.1f} slow={meta['mean_units_slow']:.2f} "
        f"zero days slow={meta['zero_days_slow']:.2f} fast={meta['zero_days_fast']:.3f}"
    )
    for name, m in res.items():
        print(
            f"{name:15s} WAPE={m['wape']:.3f} RMSE={m['rmse']:.2f} MASE={m['mase']:.3f} "
            f"bias={m['bias']:+.3f} MAPE(slow) finite={m['mape_slow_finite']}"
        )
    fva = 1 - res["lightgbm"]["wape"] / res["seasonal_naive"]["wape"]
    fva_ets = 1 - res["ets"]["wape"] / res["seasonal_naive"]["wape"]
    print(f"forecast value added vs seasonal naive: ets={fva_ets:.1%} lightgbm={fva:.1%}")
    honest, leaky = leaky_rolling_demo(data)
    print(f"leakage demo last origin WAPE honest={honest:.3f} unshifted rolling mean={leaky:.3f}")

    order = sorted(res, key=lambda k: res[k]["wape"])
    assert order[0] == "lightgbm", "the global model with the promo calendar wins"
    assert res["ets"]["wape"] < res["seasonal_naive"]["wape"] < res["naive"]["wape"]
    assert res["lightgbm"]["mase"] < 1 and res["seasonal_naive"]["mase"] > 1
    assert not any(m["mape_slow_finite"] for m in res.values()), "zeros make MAPE undefined"
    assert meta["zero_days_slow"] > 0.02 and meta["zero_days_fast"] == 0
    assert round(data["promo"].mean(), 3) == 0.129 and round(meta["zero_days_slow"], 2) == 0.04
    assert round(meta["mean_units_fast"], 1) == 37.3 and round(meta["mean_units_slow"], 2) == 3.76
    closed_form = {
        "naive": (0.420, 20.03, 1.155, -0.077),
        "seasonal_naive": (0.376, 18.58, 1.065, 0.011),
        "mean_28": (0.313, 14.97, 0.869, 0.022),
    }
    for k, (w, r, m, b) in closed_form.items():
        v = res[k]
        assert (round(v["wape"], 3), round(v["rmse"], 2), round(v["mase"], 3)) == (w, r, m)
        assert round(v["bias"], 3) == b
    fitted = {
        "ets": (0.318, 15.42, 0.875, 0.013),
        "lightgbm": (0.211, 9.61, 0.633, -0.006),
        "ets_lgbm_average": (0.236, 10.98, 0.690, 0.004),
    }
    for k, (w, r, m, b) in fitted.items():
        v = res[k]
        assert np.allclose([v["wape"], v["mase"], v["bias"]], [w, m, b], rtol=0, atol=0.001)
        assert abs(v["rmse"] - r) < 0.01
    assert res["ets_lgbm_average"]["wape"] > res["lightgbm"]["wape"], "averaging hurts here"
    assert max(abs(v["bias"]) for v in res.values()) < 0.08
    closest = sorted(res, key=lambda k: abs(res[k]["bias"]))[:2]
    assert set(closest) == {"lightgbm", "ets_lgbm_average"}
    assert abs(fva - 0.440) < 0.001 and abs(fva_ets - 0.155) < 0.001
    assert abs(honest - 0.219) < 0.001 and abs(leaky - 0.196) < 0.001
    assert fva > 0.15 and fva > 2 * fva_ets
    assert leaky < honest
