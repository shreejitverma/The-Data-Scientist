"""Numbers quoted in 09-Regression-Metrics.md.

Run from this folder: python regression_metrics.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_pinball_loss,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def smape(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p))))


def example_1_by_hand() -> dict[str, float]:
    """Five deliveries: actual and predicted minutes."""
    y = np.array([30.0, 45.0, 25.0, 60.0, 40.0])
    p = np.array([35.0, 40.0, 25.0, 50.0, 45.0])
    e = y - p
    out = {
        "mae": float(np.mean(np.abs(e))),
        "mse": float(np.mean(e**2)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "r2": float(1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)),
        "mape": float(np.mean(np.abs(e) / y)),
    }
    print("ex1 " + " ".join(f"{k}={v:.4f}" for k, v in out.items()))
    assert np.isclose(out["mae"], mean_absolute_error(y, p))
    assert np.isclose(out["mse"], mean_squared_error(y, p))
    assert np.isclose(out["rmse"], root_mean_squared_error(y, p))
    assert np.isclose(out["r2"], r2_score(y, p))
    assert np.isclose(out["mape"], mean_absolute_percentage_error(y, p))
    return out


def example_2_outlier_sensitivity() -> dict[str, float]:
    """One 60-minute miss among 100 two-minute misses."""
    small = np.full(100, 2.0)
    with_big = np.r_[np.full(99, 2.0), 60.0]
    out = {
        "mae_small": float(np.mean(small)),
        "rmse_small": float(np.sqrt(np.mean(small**2))),
        "mae_big": float(np.mean(with_big)),
        "rmse_big": float(np.sqrt(np.mean(with_big**2))),
    }
    print(
        f"ex2 all small: MAE={out['mae_small']:.2f} RMSE={out['rmse_small']:.2f}; "
        f"one big miss: MAE={out['mae_big']:.2f} RMSE={out['rmse_big']:.2f}"
    )
    return out


def example_3_mape_problems() -> dict[str, float]:
    """MAPE explodes near zero, prefers under-forecasts, and sMAPE is asymmetric too."""
    y = np.array([100.0, 100.0, 1.0])
    p = np.array([110.0, 90.0, 5.0])
    per_case = np.abs(y - p) / y
    mape_small = float(np.mean(per_case))
    # Under- versus over-forecast by the same 50 units on an actual of 100.
    actual = np.array([100.0])
    under, over = smape(actual, np.array([50.0])), smape(actual, np.array([150.0]))
    mape_under = float(mean_absolute_percentage_error(actual, np.array([50.0])))
    mape_over = float(mean_absolute_percentage_error(actual, np.array([150.0])))
    # The constant that minimizes MAPE on a skewed sample is well below the median.
    rng = np.random.default_rng(0)
    sample = rng.lognormal(3.0, 0.8, 2_000)
    grid = np.linspace(1, 80, 7_901)
    mape_curve = np.array([np.mean(np.abs(sample - c) / sample) for c in grid])
    best_c = float(grid[np.argmin(mape_curve)])
    out = {
        "per_case": [float(v) for v in per_case],
        "mape_with_tiny_actual": mape_small,
        "smape_under": under,
        "smape_over": over,
        "mape_under": mape_under,
        "mape_over": mape_over,
        "best_const_mape": best_c,
        "median": float(np.median(sample)),
        "mean": float(sample.mean()),
    }
    print(f"ex3 per-case APE={np.round(per_case, 3).tolist()}")
    print(f"ex3 MAPE with one tiny actual={mape_small:.3f}")
    print(f"ex3 MAPE under by 50={mape_under:.3f} over by 50={mape_over:.3f}")
    print(f"ex3 sMAPE under by 50={under:.3f} over by 50={over:.3f}")
    med, mean = out["median"], out["mean"]
    print(f"ex3 MAPE-optimal constant={best_c:.2f} median={med:.2f} mean={mean:.2f}")
    return out


def example_4_r2_and_adjusted() -> dict[str, float]:
    """Pure-noise features raise training R2; adjusted R2 also rises here while test R2 falls."""
    rng = np.random.default_rng(1)
    n = 60
    x = rng.normal(size=(2 * n, 1))
    y = 2 * x[:, 0] + rng.normal(0, 2, 2 * n)
    noise = rng.normal(size=(2 * n, 20))
    out = {}
    for k in [0, 20]:
        X = np.c_[x, noise[:, :k]]
        m = LinearRegression().fit(X[:n], y[:n])
        r2_tr = r2_score(y[:n], m.predict(X[:n]))
        p = X.shape[1]
        adj = 1 - (1 - r2_tr) * (n - 1) / (n - p - 1)
        r2_te = r2_score(y[n:], m.predict(X[n:]))
        out[k] = (float(r2_tr), float(adj), float(r2_te))
        print(f"ex4 {k:2d} noise features: train R2={r2_tr:.3f} adj={adj:.3f} test R2={r2_te:.3f}")
    worse = r2_score(y[n:], np.full(n, y[:n].mean() + 3.0))
    print(f"ex4 a constant 3 above the mean scores test R2={worse:.3f}")
    out["worse"] = float(worse)
    return out


def example_5_quantile_and_newsvendor() -> dict[str, float]:
    """Asymmetric costs: understock costs 3, overstock costs 1 -> forecast the 0.75 quantile."""
    rng = np.random.default_rng(2)
    n = 6_000
    X = rng.uniform(0, 10, (n, 2))
    demand = 20 + 3 * X[:, 0] + rng.gamma(2.0, 1.0 + X[:, 1], n)  # right-skewed, heteroscedastic
    X_tr, X_te, y_tr, y_te = train_test_split(X, demand, test_size=0.5, random_state=0)
    c_under, c_over = 3.0, 1.0
    tau = c_under / (c_under + c_over)

    def cost(y, q):
        return float(np.mean(c_under * np.maximum(y - q, 0) + c_over * np.maximum(q - y, 0)))

    mean_model = HistGradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
    q_model = HistGradientBoostingRegressor(loss="quantile", quantile=tau, random_state=0)
    q_model.fit(X_tr, y_tr)
    p_mean, p_q = mean_model.predict(X_te), q_model.predict(X_te)
    out = {
        "tau": tau,
        "coverage": float(np.mean(y_te <= p_q)),
        "cost_mean_model": cost(y_te, p_mean),
        "cost_quantile_model": cost(y_te, p_q),
        "pinball_q": float(mean_pinball_loss(y_te, p_q, alpha=tau)),
        "rmse_mean": float(root_mean_squared_error(y_te, p_mean)),
        "rmse_q": float(root_mean_squared_error(y_te, p_q)),
    }
    print(f"ex5 tau={tau} coverage of q-forecast={out['coverage']:.3f}")
    print(
        f"ex5 expected cost: mean model={out['cost_mean_model']:.3f} "
        f"quantile model={out['cost_quantile_model']:.3f}"
    )
    print(f"ex5 RMSE: mean model={out['rmse_mean']:.3f} quantile model={out['rmse_q']:.3f}")
    # Pinball loss is the newsvendor cost divided by (c_under + c_over).
    assert np.isclose(out["pinball_q"] * (c_under + c_over), out["cost_quantile_model"])
    return out


def example_6_huber() -> dict[str, float]:
    """25 rows drawn for corruption; only those at x > 5 become gross outliers."""
    rng = np.random.default_rng(3)
    n = 500
    x = rng.uniform(0, 10, n)
    y = 2.0 * x + 5 + rng.normal(0, 1, n)
    idx = rng.choice(n, 25, replace=False)
    y[idx] += rng.uniform(40, 80, 25) * (x[idx] > 5)  # outliers only at large x
    n_outliers = int(np.sum(x[idx] > 5))
    ols = LinearRegression().fit(x[:, None], y)
    hub = HuberRegressor(epsilon=1.35).fit(x[:, None], y)
    out = {
        "n_outliers": n_outliers,
        "ols_slope": float(ols.coef_[0]),
        "huber_slope": float(hub.coef_[0]),
    }
    k = 1.35
    inside = 2 * norm.cdf(k) - 1
    psi_sq = inside - 2 * k * norm.pdf(k) + 2 * k**2 * norm.sf(k)
    out["efficiency"] = float(inside**2 / psi_sq)
    print(f"ex6 gross outliers={n_outliers}")
    print(f"ex6 true slope 2.0: OLS={out['ols_slope']:.3f} Huber={out['huber_slope']:.3f}")
    print(f"ex6 Huber k=1.35 asymptotic efficiency at the normal={out['efficiency']:.2f}")
    return out


def example_7_residual_analysis() -> dict[str, float]:
    """Heteroscedastic noise: residual spread grows with the prediction."""
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 10, 2_000)
    y = 3 * x + rng.normal(0, 0.5 * x)
    m = LinearRegression().fit(x[:, None], y)
    fitted = m.predict(x[:, None])
    resid = y - fitted
    corr = float(np.corrcoef(fitted, np.abs(resid))[0, 1])
    lo, hi = fitted < np.quantile(fitted, 0.2), fitted > np.quantile(fitted, 0.8)
    out = {
        "corr_abs_resid_fitted": corr,
        "sd_low": float(resid[lo].std()),
        "sd_high": float(resid[hi].std()),
    }
    print(
        f"ex7 corr(|resid|, fitted)={corr:.3f} residual sd bottom quintile={out['sd_low']:.2f} "
        f"top quintile={out['sd_high']:.2f}"
    )
    return out


if __name__ == "__main__":
    # One OpenMP thread: oversubscribed OpenMP barriers in histogram boosting can stall for
    # minutes on a busy machine. Results do not depend on the thread count.
    threadpool_limits(limits=1)
    e1 = example_1_by_hand()
    e2 = example_2_outlier_sensitivity()
    e3 = example_3_mape_problems()
    e4 = example_4_r2_and_adjusted()
    e5 = example_5_quantile_and_newsvendor()
    e6 = example_6_huber()
    e7 = example_7_residual_analysis()

    assert {k: round(v, 4) for k, v in e1.items()} == {
        "mae": 5.0,
        "mse": 35.0,
        "rmse": 5.9161,
        "r2": 0.7667,
        "mape": 0.1139,
    }
    assert (e2["mae_small"], e2["rmse_small"]) == (2.0, 2.0)
    assert (round(e2["mae_big"], 2), round(e2["rmse_big"], 2)) == (2.58, 6.32)
    assert [round(v, 3) for v in e3["per_case"]] == [0.1, 0.1, 4.0]
    assert round(e3["mape_with_tiny_actual"], 3) == 1.4
    assert (round(e3["mape_under"], 3), round(e3["mape_over"], 3)) == (0.5, 0.5)
    assert (round(e3["smape_under"], 3), round(e3["smape_over"], 3)) == (0.667, 0.4)
    assert (round(e3["best_const_mape"], 2), round(e3["median"], 2)) == (10.34, 19.55)
    assert round(e3["mean"], 2) == 26.9
    assert np.allclose(e4[0], [0.389, 0.379, 0.386], rtol=0, atol=0.001)
    assert np.allclose(e4[20], [0.699, 0.533, -0.076], rtol=0, atol=0.001)
    assert round(e4["worse"], 3) == -1.468
    assert e5["tau"] == 0.75 and abs(e5["coverage"] - 0.73) < 0.01
    assert np.allclose([e5["cost_mean_model"], e5["cost_quantile_model"]], [13.3, 12.0], rtol=0.02)
    assert np.allclose([e5["rmse_mean"], e5["rmse_q"]], [9.6, 10.7], rtol=0.02)
    assert e6["n_outliers"] == 11
    assert abs(e6["ols_slope"] - 2.281) < 0.001 and abs(e6["huber_slope"] - 2.0) < 0.01
    assert round(e6["efficiency"], 2) == 0.95
    assert abs(e7["corr_abs_resid_fitted"] - 0.493) < 0.001
    assert np.allclose([e7["sd_low"], e7["sd_high"]], [0.99, 4.47], rtol=0, atol=0.01)
    saving = 1 - e5["cost_quantile_model"] / e5["cost_mean_model"]
    print(f"ex5 quantile model cuts the newsvendor cost by {saving:.0%}")
    assert abs(saving - 0.09) < 0.02
