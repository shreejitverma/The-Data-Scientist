"""Numbers quoted in 03-ARIMA-and-SARIMA-in-Practice.md.

Run from this folder: python arima_and_sarima_in_practice.py
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", UserWarning)


def simulate_arima111(n: int = 600, phi: float = 0.6, theta: float = 0.3, seed: int = 0):
    """y is the cumulative sum of an ARMA(1,1): an ARIMA(1,1,1) with no drift."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n + 100)
    w = np.zeros(n + 100)
    for t in range(1, n + 100):
        w[t] = phi * w[t - 1] + e[t] + theta * e[t - 1]
    return pd.Series(50 + np.cumsum(w[100:]))


def example_1_box_jenkins() -> None:
    """Identify d with a unit-root test, choose (p, q) by AIC, check the estimates."""
    y = simulate_arima111()
    p_level = adfuller(y, autolag="AIC", result_object=True).pvalue
    p_diff = adfuller(y.diff().dropna(), autolag="AIC", result_object=True).pvalue
    print(f"ex1 ADF p level={p_level:.3f} first difference={p_diff:.4f}")
    assert p_level > 0.05 and p_diff < 0.01

    aic = {}
    for p, q in itertools.product(range(3), range(3)):
        aic[(p, q)] = ARIMA(y, order=(p, 1, q)).fit().aic
    ranked = sorted(aic, key=aic.get)
    best = ranked[0]
    print(f"ex1 AIC best (p,q)={best} AIC={aic[best]:.1f}")
    print(f"ex1 runner-up {ranked[1]} AIC={aic[ranked[1]]:.1f}")
    print(f"ex1 AIC of (0,0) random walk={aic[(0, 0)]:.1f}")
    assert best == (1, 1) and ranked[1] == (2, 1)
    # Likelihood fits are iterative: compare to one unit in the last quoted digit.
    top = [aic[k] for k in ((1, 1), (2, 1), (0, 0))]
    assert np.allclose(top, [1708.5, 1710.4, 2156.6], atol=0.1)
    assert abs(p_level - 0.299) < 0.001
    fit = ARIMA(y, order=(1, 1, 1)).fit()
    phi, theta = fit.params["ar.L1"], fit.params["ma.L1"]
    se_phi, se_theta = fit.bse["ar.L1"], fit.bse["ma.L1"]
    print(f"ex1 phi={phi:.3f} (se {se_phi:.3f}) theta={theta:.3f} (se {se_theta:.3f})")
    assert abs(phi - 0.6) < 2 * se_phi and abs(theta - 0.3) < 2 * se_theta
    assert np.allclose([phi, se_phi, theta, se_theta], [0.561, 0.044, 0.317, 0.055], atol=0.001)
    lb = acorr_ljungbox(fit.resid.iloc[1:], lags=[10], model_df=2)
    print(f"ex1 Ljung-Box Q(10) on residuals p={lb['lb_pvalue'].iloc[0]:.3f}")
    assert lb["lb_pvalue"].iloc[0] > 0.05 and abs(lb["lb_pvalue"].iloc[0] - 0.383) < 0.002


def example_2_overdifferencing() -> None:
    """Differencing a stationary series manufactures a lag-1 autocorrelation near -0.5."""
    rng = np.random.default_rng(1)
    n = 2_000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.3 * x[t - 1] + rng.normal()
    r_level = acf(x, nlags=1)[1]
    r_diff = acf(np.diff(x), nlags=1)[1]
    theory = -(1 - 0.3) / 2  # rho_1 of the difference of an AR(1) is -(1 - phi) / 2
    print(f"ex2 AR(1) phi=0.3 lag-1 acf level={r_level:.3f} after differencing={r_diff:.3f}")
    print(f"ex2 theory for the differenced series={theory:.3f}")
    assert abs(r_diff - theory) < 0.04
    assert (round(r_level, 3), round(r_diff, 3)) == (0.299, -0.347)
    ma = ARIMA(np.diff(x), order=(1, 0, 1)).fit().params
    print(f"ex2 ARMA(1,1) on the differenced series: ma.L1={ma[2]:.3f}")
    assert ma[2] < -0.9  # an MA root at the unit circle: the signature of over-differencing
    aic_d0 = ARIMA(x, order=(1, 0, 0)).fit().aic
    aic_d1 = ARIMA(x, order=(1, 1, 1)).fit().aic
    print(f"ex2 AIC ARIMA(1,0,0)={aic_d0:.1f} ARIMA(1,1,1)={aic_d1:.1f} (not comparable across d)")
    assert np.allclose([aic_d0, aic_d1], [5707.9, 5711.5], atol=0.1)


def airline_series(seed: int = 2) -> pd.Series:
    """Monthly series from the airline model (0,1,1)(0,1,1)_12 on the log scale."""
    rng = np.random.default_rng(seed)
    n, m = 168, 12
    theta, big_theta, sigma = -0.4, -0.6, 0.03
    e = rng.normal(0, sigma, n + 2 * m + 1)
    # w_t = (1 + theta B)(1 + Theta B^12) e_t is the doubly differenced series.
    w = e[m + 1 :] + theta * e[m:-1] + big_theta * e[1:-m] + theta * big_theta * e[: -m - 1]
    z = np.zeros(n + m + 1)
    season = 0.15 * np.sin(2 * np.pi * np.arange(m) / m)
    z[: m + 1] = 5 + np.r_[season, season[0]] + 0.01 * np.arange(m + 1)
    for t in range(m + 1, n + m + 1):
        z[t] = z[t - 1] + z[t - m] - z[t - m - 1] + w[t - m - 1]
    idx = pd.date_range("2012-01-01", periods=n, freq="MS")
    return pd.Series(np.exp(z[m + 1 :]), index=idx)


def example_3_sarima() -> None:
    """Airline model versus non-seasonal ARIMA and seasonal naive on a 24-month holdout."""
    y = airline_series()
    log_y = np.log(y)
    train, test = log_y.iloc[:-24], log_y.iloc[-24:]
    actual = np.exp(test.to_numpy())

    def mape(log_fc) -> float:
        return float(np.mean(np.abs(np.exp(np.asarray(log_fc)) / actual - 1)))

    airline = SARIMAX(train, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    plain = SARIMAX(train, order=(2, 1, 2)).fit(disp=False)
    snaive = np.tile(train.iloc[-12:].to_numpy(), 2)
    scores = {
        "seasonal naive": mape(snaive),
        "ARIMA(2,1,2)": mape(plain.forecast(24)),
        "SARIMA(0,1,1)(0,1,1)12": mape(airline.forecast(24)),
    }
    for k, v in scores.items():
        print(f"ex3 {k:24s} test MAPE={v:.1%}")
    th, big = airline.params["ma.L1"], airline.params["ma.S.L12"]
    print(f"ex3 airline estimates theta={th:.3f} Theta={big:.3f} (true -0.4, -0.6)")
    lb_air = acorr_ljungbox(airline.resid.iloc[13:], lags=[24], model_df=2)["lb_pvalue"].iloc[0]
    lb_plain = acorr_ljungbox(plain.resid.iloc[1:], lags=[24], model_df=4)["lb_pvalue"].iloc[0]
    print(f"ex3 Ljung-Box Q(24) p airline={lb_air:.3f} non-seasonal={lb_plain:.2e}")
    others = min(scores["seasonal naive"], scores["ARIMA(2,1,2)"])
    assert scores["SARIMA(0,1,1)(0,1,1)12"] < 0.5 * others
    assert lb_air > 0.05 and lb_plain < 1e-20
    assert abs(th + 0.4) < 0.15 and abs(big + 0.6) < 0.2
    assert np.allclose([100 * v for v in scores.values()], [13.6, 13.4, 4.6], atol=0.1)
    # The likelihood is flat in the MA directions (a change of 1e-5 in log-likelihood moves
    # Theta by 4e-4), so L-BFGS stops at slightly different points across platforms:
    # theta -0.4783, Theta -0.7769 on macOS arm64; -0.4780, -0.7765 on Linux x86_64.
    assert abs(th + 0.478) < 0.003 and abs(big + 0.777) < 0.003
    assert abs(lb_air - 0.27) < 0.01

    fc = airline.get_forecast(24).summary_frame(alpha=0.05)
    w1 = (np.exp(fc["mean_ci_upper"]) - np.exp(fc["mean_ci_lower"])).iloc[0]
    w24 = (np.exp(fc["mean_ci_upper"]) - np.exp(fc["mean_ci_lower"])).iloc[-1]
    print(f"ex3 95% interval width h=1 {w1:.1f}, h=24 {w24:.1f}")
    # w24 compounds the Theta difference: 352.7 on macOS arm64, 353.0 on Linux x86_64.
    assert w24 > 2 * w1 and abs(w1 - 101.2) < 0.5 and abs(w24 - 352.8) < 1.5


def example_4_exogenous() -> None:
    """Regression with ARIMA errors: a promotion effect recovered with SARIMAX(exog=...).

    The constant goes into exog, so it is the mean of y. With trend="c" the intercept is
    c = mean * (1 - phi), which couples it to phi; L-BFGS then stops at its 50-iteration
    default far from the optimum (phi 0.43 instead of 0.70), at a different point on each
    platform.
    """
    rng = np.random.default_rng(3)
    n = 400
    promo = (rng.random(n) < 0.15).astype(float)
    print(f"ex4 promotion days={int(promo.sum())} of {n}")
    assert promo.sum() == 54
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 5)
    y = pd.Series(200 + 25 * promo + noise)
    X = sm.add_constant(promo)
    with_x = SARIMAX(y, exog=X, order=(1, 0, 0)).fit(disp=False)
    beta, se = with_x.params["x1"], with_x.bse["x1"]
    ols = sm.OLS(y, X).fit()
    print(f"ex4 promo effect SARIMAX={beta:.2f} (se {se:.2f}), true 25")
    print(f"ex4 AR(1) coefficient phi={with_x.params['ar.L1']:.2f}, true 0.7")
    print(f"ex4 OLS ignoring autocorrelation={ols.params.iloc[1]:.2f} (se {ols.bse.iloc[1]:.2f})")
    assert abs(beta - 25) < 2 * se
    gain = 1 - se / ols.bse.iloc[1]
    print(f"ex4 standard error reduction vs OLS={gain:.0%}")
    without_x = SARIMAX(y, exog=np.ones(n), order=(1, 0, 0)).fit(disp=False)
    assert with_x.mle_retvals["converged"] and without_x.mle_retvals["converged"]
    print(f"ex4 AIC with promo={with_x.aic:.1f} without={without_x.aic:.1f}")
    assert with_x.aic < without_x.aic - 50
    assert abs(with_x.params["ar.L1"] - 0.70) < 0.01
    assert abs(beta - 24.71) < 0.01 and abs(se - 0.60) < 0.005 and abs(gain - 0.41) < 0.01
    assert abs(ols.params.iloc[1] - 25.13) < 0.01 and abs(ols.bse.iloc[1] - 1.00) < 0.01
    assert np.allclose([with_x.aic, without_x.aic], [2411.7, 3019.1], atol=0.1)


def example_5_underfit_diagnostics() -> None:
    """Ljung-Box catches an AR(1) fit to AR(2) data; the right model passes."""
    rng = np.random.default_rng(4)
    n = 800
    x = np.zeros(n)
    for t in range(2, n):
        x[t] = 0.5 * x[t - 1] + 0.3 * x[t - 2] + rng.normal()
    p_ar1 = acorr_ljungbox(ARIMA(x, order=(1, 0, 0)).fit().resid, lags=[10], model_df=1)
    p_ar2 = acorr_ljungbox(ARIMA(x, order=(2, 0, 0)).fit().resid, lags=[10], model_df=2)
    a, b = p_ar1["lb_pvalue"].iloc[0], p_ar2["lb_pvalue"].iloc[0]
    print(f"ex5 Ljung-Box Q(10) p AR(1) fit={a:.2e} AR(2) fit={b:.3f}")
    assert a < 0.001 and b > 0.05 and abs(b - 0.569) < 0.002 and abs(a / 3.9e-21 - 1) < 0.05


if __name__ == "__main__":
    example_1_box_jenkins()
    example_2_overdifferencing()
    example_3_sarima()
    example_4_exogenous()
    example_5_underfit_diagnostics()
