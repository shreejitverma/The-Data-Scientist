"""Numbers quoted in 04-Forecasting-with-Machine-Learning.md.

Run from this folder: python forecasting_with_machine_learning.py
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

H = 14  # forecast horizon in days
N_SERIES = 40
N_DAYS = 730
LGB = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=20, n_jobs=1)
LGB["verbose"] = -1


def make_panel(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily sales for many stores, returned wide (dates x series) with a promo calendar."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=N_DAYS, freq="D")
    dow = dates.day_of_week.to_numpy()
    t = np.arange(N_DAYS)
    ys, promos = [], []
    for _ in range(N_SERIES):
        level = rng.uniform(50, 500)
        growth = rng.uniform(-0.1, 0.4)  # yearly growth rate
        weekly = 1 + rng.uniform(0.05, 0.4) * np.array([-0.3, -0.2, -0.1, 0.0, 0.2, 0.6, 0.4])
        promo = (rng.random(N_DAYS) < 0.08).astype(float)
        noise = np.zeros(N_DAYS)
        for i in range(1, N_DAYS):
            noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 0.08)
        ys.append(level * (1 + growth * t / 365) * weekly[dow] * (1 + 0.3 * promo) * np.exp(noise))
        promos.append(promo)
    Y = pd.DataFrame(np.column_stack(ys), index=dates)
    P = pd.DataFrame(np.column_stack(promos), index=dates)
    return Y, P


def features(Y: pd.DataFrame, P: pd.DataFrame, min_lag: int) -> tuple[pd.DataFrame, list[str]]:
    """Long table of features that use only data at least `min_lag` days old.

    The target is y divided by a scale known at forecast time (the mean of the 28 days ending
    `min_lag` days ago), so one model serves stores of very different size and the trees never
    have to extrapolate a level they have not seen.
    """
    scale = Y.shift(min_lag).rolling(28).mean()
    cols: dict[str, np.ndarray] = {}
    for lag in range(min_lag, min_lag + 14):
        cols[f"lag_{lag}"] = (Y.shift(lag) / scale).to_numpy().ravel()
    for w in (7, 28):
        cols[f"roll_mean_{w}"] = (Y.shift(min_lag).rolling(w).mean() / scale).to_numpy().ravel()
    n_dates, n_series = Y.shape
    dates = np.repeat(Y.index.to_numpy(), n_series)
    out = pd.DataFrame(cols)
    out["dow"] = pd.DatetimeIndex(dates).day_of_week
    out["dayofyear"] = pd.DatetimeIndex(dates).day_of_year
    out["promo"] = P.to_numpy().ravel()
    out["series"] = np.tile(np.arange(n_series), n_dates)
    names = list(out.columns)
    out["date"] = dates
    out["y"] = Y.to_numpy().ravel()
    out["scale"] = scale.to_numpy().ravel()
    out["target"] = out["y"] / out["scale"]
    return out.dropna(subset=names + ["scale"]), names


def fit(X: pd.DataFrame, y: pd.Series) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**LGB).fit(X, y)


def example_1_shuffled_cv_leak() -> None:
    """Shuffled k-fold looks better than a forward split because neighbors leak."""
    Y, P = make_panel()
    df, cols = features(Y, P, min_lag=1)
    X, y = df[cols], df["target"]
    shuffled = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        pred = fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]) * df["scale"].iloc[te]
        shuffled.append(mean_absolute_error(df["y"].iloc[te], pred))
    cutoff = df["date"].max() - pd.Timedelta(days=89)
    tr, te = df["date"] < cutoff, df["date"] >= cutoff
    pred = fit(X[tr], y[tr]).predict(X[te]) * df.loc[te, "scale"]
    forward = mean_absolute_error(df.loc[te, "y"], pred)
    ratio = forward / np.mean(shuffled)
    print(f"ex1 one-step MAE shuffled 5-fold={np.mean(shuffled):.2f} forward 90 days={forward:.2f}")
    print(f"ex1 forward / shuffled={ratio:.2f}")
    assert ratio > 1.05 and abs(ratio - 1.12) < 0.03
    assert np.allclose([np.mean(shuffled), forward], [21.0, 23.5], rtol=0.02, atol=0)


def example_2_strategies() -> dict[str, np.ndarray]:
    """Recursive (one model, h=1, fed back) versus direct (one model per horizon)."""
    Y, P = make_panel()
    origin = len(Y) - H  # first forecast day (row index)
    Y_train = Y.iloc[:origin]
    actual = Y.iloc[origin:].to_numpy()

    # Recursive: one-step model; append each day's prediction and rebuild features.
    f1, c1 = features(Y_train, P.iloc[:origin], min_lag=1)
    one_step = fit(f1[c1], f1["target"])
    Y_rec = Y_train.copy()
    for k in range(H):
        day = Y.index[origin + k]
        Y_rec.loc[day] = np.nan  # placeholder row; features for `day` use only earlier rows
        f, _ = features(Y_rec, P.iloc[: origin + k + 1], min_lag=1)
        rows = f[f["date"] == day]
        Y_rec.loc[day] = one_step.predict(rows[c1]) * rows["scale"].to_numpy()
    recursive = Y_rec.iloc[origin:].to_numpy()

    # Direct: for horizon h, a model whose freshest feature is h days old.
    direct = np.zeros_like(actual)
    for h in range(1, H + 1):
        f, c = features(Y_train, P.iloc[:origin], min_lag=h)
        m = fit(f[c], f["target"])
        Y_ext = Y.copy()
        Y_ext.iloc[origin:] = np.nan  # nothing after the origin is known
        full, _ = features(Y_ext, P, min_lag=h)
        rows = full[full["date"] == Y.index[origin + h - 1]]
        direct[h - 1] = m.predict(rows[c]) * rows["scale"].to_numpy()

    # One model for all horizons, using only features at least H days old.
    fh, ch = features(Y_train, P.iloc[:origin], min_lag=H)
    m = fit(fh[ch], fh["target"])
    Y_ext = Y.copy()
    Y_ext.iloc[origin:] = np.nan
    full, _ = features(Y_ext, P, min_lag=H)
    rows = full[full["date"] >= Y.index[origin]]
    lag14_only = (m.predict(rows[ch]) * rows["scale"].to_numpy()).reshape(H, N_SERIES)

    snaive = Y.shift(14).iloc[origin:].to_numpy()
    out = {}
    for name, pred in [
        ("recursive", recursive),
        ("direct", direct),
        ("lag14_only", lag14_only),
        ("snaive", snaive),
    ]:
        by_h = np.abs(pred - actual).mean(axis=1)
        out[name] = by_h
        print(f"ex2 {name:10s} MAE all={by_h.mean():.2f} h=1 {by_h[0]:.2f} h=14 {by_h[-1]:.2f}")
    mae = {k: v.mean() for k, v in out.items()}
    assert out["recursive"][0] < out["lag14_only"][0]
    assert out["direct"][0] < out["lag14_only"][0]
    assert max(mae["recursive"], mae["direct"], mae["lag14_only"]) < mae["snaive"]
    assert abs(out["recursive"][0] - out["direct"][0]) < 1e-9  # same model at h=1
    assert abs(out["direct"][-1] - out["lag14_only"][-1]) < 1e-9  # same model at h=14
    assert mae["direct"] < mae["recursive"] and out["direct"][-1] < out["recursive"][-1]
    rec_vs_direct = out["recursive"][-1] / out["direct"][-1] - 1
    lag14_penalty = out["lag14_only"][0] / out["direct"][0] - 1
    print(f"ex2 recursive worse than direct at h=14 by {rec_vs_direct:.0%}")
    print(f"ex2 lag-14-only model worse than direct at h=1 by {lag14_penalty:.0%}")
    assert abs(rec_vs_direct - 0.15) < 0.03 and abs(lag14_penalty - 0.43) < 0.03
    table = {k: (v.mean(), v[0], v[-1]) for k, v in out.items()}
    assert [round(x, 2) for x in table["snaive"]] == [46.32, 44.74, 32.03]
    ref = {
        "recursive": (28.1, 15.4, 23.3),
        "direct": (25.8, 15.4, 20.2),
        "lag14_only": (26.0, 22.1, 20.2),
    }
    for k, vals in ref.items():
        assert np.allclose(table[k], vals, rtol=0.02, atol=0), (k, table[k])
    return out


def example_3_global_vs_local() -> None:
    """One model across all series versus one model per series, with short histories."""
    Y, P = make_panel(seed=1)
    feats, cols = features(Y, P, min_lag=H)
    cutoff = feats["date"].max() - pd.Timedelta(days=89)
    te = feats[feats["date"] >= cutoff]
    for history in (120, 365):
        start = cutoff - pd.Timedelta(days=history)
        tr = feats[(feats["date"] >= start) & (feats["date"] < cutoff)]
        rows_per_series = len(tr) // N_SERIES
        print(f"ex3 history={history}: training rows per series={rows_per_series}")
        assert rows_per_series == history
        g_pred = fit(tr[cols], tr["target"]).predict(te[cols]) * te["scale"]
        g_err = (g_pred - te["y"]).abs().mean()
        local_err = []
        for s, tr_i in tr.groupby("series"):
            te_i = te[te["series"] == s]
            pred = fit(tr_i[cols], tr_i["target"]).predict(te_i[cols]) * te_i["scale"]
            local_err.append((pred - te_i["y"]).abs())
        l_err = pd.concat(local_err).mean()
        print(f"ex3 history={history} days: global MAE={g_err:.2f} local MAE={l_err:.2f}")
        assert g_err < l_err
        expected = {120: (31.5, 40.9), 365: (30.4, 33.8)}[history]
        assert np.allclose([g_err, l_err], expected, rtol=0.02, atol=0), (g_err, l_err)


def example_4_trees_do_not_extrapolate() -> None:
    """A tree on the raw level cannot follow a trend past the training data."""
    rng = np.random.default_rng(5)
    n = 400
    t = np.arange(n)
    y = 100 + 0.5 * t + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 2, n)
    df = pd.DataFrame({"y": y, "dow": t % 7})
    for lag in range(H, H + 7):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    cols = [c for c in df.columns if c != "y"]
    tr, te = df.iloc[:-60], df.iloc[-60:]
    print(f"ex4 training rows={len(tr)} test rows={len(te)}")
    assert len(tr) == 320
    raw_pred = fit(tr[cols], tr["y"]).predict(te[cols])
    # Fix: predict the change relative to the most recent available value.
    base_tr, base_te = tr[f"lag_{H}"], te[f"lag_{H}"]
    diff_pred = fit(tr[cols], tr["y"] - base_tr).predict(te[cols]) + base_te
    lin = Ridge(alpha=1.0).fit(tr[cols], tr["y"])
    mae_raw = mean_absolute_error(te["y"], raw_pred)
    mae_diff = mean_absolute_error(te["y"], diff_pred)
    mae_lin = mean_absolute_error(te["y"], lin.predict(te[cols]))
    print(f"ex4 train max y={tr['y'].max():.1f} max raw-tree forecast={raw_pred.max():.1f}")
    print(f"ex4 test mean y={te['y'].mean():.1f}")
    print(f"ex4 MAE tree on level={mae_raw:.2f} tree on change={mae_diff:.2f} ridge={mae_lin:.2f}")
    assert raw_pred.max() <= tr["y"].max() + 1e-9
    assert mae_diff < mae_raw / 3
    assert [round(v, 1) for v in (tr["y"].max(), te["y"].mean())] == [276.1, 284.3]
    assert abs(raw_pred.max() - 268) < 1
    assert np.allclose([mae_raw, mae_diff], [18.0, 2.1], rtol=0.03, atol=0)
    assert abs(mae_lin - 1.78) < 0.01


if __name__ == "__main__":
    example_1_shuffled_cv_leak()
    example_2_strategies()
    example_3_global_vs_local()
    example_4_trees_do_not_extrapolate()
