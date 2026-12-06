"""Numbers quoted in 01-Time-Series-Data-Fundamentals.md.

Run from this folder: python time_series_data_fundamentals.py [--figures]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

warnings.simplefilter("ignore", InterpolationWarning)


def example_1_resampling() -> None:
    """Irregular order events turned into a regular daily series."""
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2026-03-01")
    # 600 orders spread over 30 days, but the store is closed on days 10 and 20.
    day = rng.integers(0, 30, size=600)
    day = day[(day != 10) & (day != 20)]
    seconds = rng.integers(0, 86_400, size=day.size)
    ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(seconds, unit="s")
    amount = rng.gamma(2.0, 25.0, size=day.size).round(2)
    orders = pd.Series(amount, index=pd.DatetimeIndex(ts).sort_values(), name="amount")

    daily_sum = orders.resample("D").sum()
    daily_count = orders.resample("D").count()
    daily_mean = orders.resample("D").mean()
    n_orders = len(orders)
    n_days = len(daily_sum)
    zero_days = int((daily_count == 0).sum())
    nan_mean_days = int(daily_mean.isna().sum())
    print(f"ex1 orders={n_orders} days={n_days} zero-count days={zero_days}")
    print(f"ex1 days where mean is NaN={nan_mean_days} sum on closed day={daily_sum.iloc[10]:.1f}")
    assert n_days == 30 and zero_days == 2 and nan_mean_days == 2
    assert daily_sum.iloc[10] == 0.0 and np.isnan(daily_mean.iloc[10])

    # asfreq samples the value at each timestamp; resample aggregates the whole bin.
    # 2026-03-01 is a Sunday. "W-SUN" bins are labeled and closed on the right (Sunday), so the
    # first weekly bin holds that Sunday alone and the last holds only the trailing Monday, 03-30.
    weekly_last = daily_sum.resample("W-SUN").last()
    weekly_sum = daily_sum.resample("W-SUN").sum()
    weekly_days = daily_sum.resample("W-SUN").count()
    print(f"ex1 weekly bins={len(weekly_sum)} first bin label={weekly_sum.index[0].date()}")
    print(f"ex1 days per weekly bin={weekly_days.tolist()}")
    assert weekly_sum.index[0] == pd.Timestamp("2026-03-01")
    assert len(weekly_sum) == 6 and weekly_days.tolist() == [1, 7, 7, 7, 7, 1]
    assert weekly_last.iloc[1] != weekly_sum.iloc[1]
    stub_drop = 1 - weekly_sum.iloc[0] / weekly_sum.iloc[1:5].mean()
    print(f"ex1 first (one-day) bin vs full weeks: apparent drop={stub_drop:.0%}")
    assert 0.8 < stub_drop < 0.92 and round(stub_drop, 2) == 0.84
    assert n_orders == 557


def example_2_rolling_leak() -> None:
    """A rolling mean that includes today leaks the target into the feature."""
    rng = np.random.default_rng(2)
    n = 20_000
    y = pd.Series(rng.normal(size=n))  # pure noise: nothing is predictable
    leaky = y.rolling(7).mean()  # window ends at t, so it contains y_t
    honest = y.shift(1).rolling(7).mean()  # window ends at t-1
    corr_leaky = y.corr(leaky)
    corr_honest = y.corr(honest)
    print(f"ex2 corr(y, rolling mean incl. today)={corr_leaky:.3f}")
    print(f"ex2 corr(y, rolling mean of past only)={corr_honest:.3f}")
    # Theory: corr(y_t, mean of y_{t-6..t}) = sqrt(1/7) = 0.378 for white noise.
    assert abs(corr_leaky - np.sqrt(1 / 7)) < 0.02
    assert abs(corr_honest) < 0.03
    assert (round(corr_leaky, 3), round(corr_honest, 3)) == (0.382, 0.001)


def seasonal_series(n: int = 730, seed: int = 3) -> pd.Series:
    """Two years of daily data: AR(1) noise plus a weekly pattern."""
    rng = np.random.default_rng(seed)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    weekly = np.tile([0.0, 0.5, 0.8, 0.6, 0.4, 2.5, 3.0], n // 7 + 1)[:n]
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.Series(100 + weekly + e, index=idx)


def example_3_acf_pacf() -> None:
    """ACF and PACF of an AR(1) and of a series with a weekly cycle."""
    rng = np.random.default_rng(4)
    n = 1_000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + rng.normal()
    r = acf(x, nlags=5)
    p = pacf(x, nlags=5, method="ywm")
    band = 1.96 / np.sqrt(n)
    print(f"ex3 AR(1) phi=0.7 acf lags1-3={np.round(r[1:4], 3)} theory={[0.7, 0.49, 0.343]}")
    print(f"ex3 AR(1) pacf lags1-3={np.round(p[1:4], 3)} band=+-{band:.3f}")
    assert abs(r[1] - 0.7) < 0.05 and abs(r[2] - 0.49) < 0.06
    assert abs(p[1] - 0.7) < 0.05 and abs(p[2]) < band and abs(p[3]) < band
    assert round(band, 3) == 0.062
    assert np.round(r[1:4], 3).tolist() == [0.687, 0.495, 0.339]
    assert np.allclose(p[1:4], [0.687, 0.042, -0.030], rtol=0, atol=0.001), p[1:4]

    s = seasonal_series()
    rs = acf(s.to_numpy(), nlags=14)
    print(f"ex3 weekly series acf lag1={rs[1]:.3f} lag3={rs[3]:.3f} lag7={rs[7]:.3f}")
    print(f"ex3 weekly series acf lag14={rs[14]:.3f}")
    assert rs[7] > rs[3] and rs[14] > rs[10]
    assert np.round(rs[[1, 3, 7, 14]], 3).tolist() == [0.385, 0.044, 0.476, 0.396]
    d7 = s.diff(7).dropna()
    rd = acf(d7.to_numpy(), nlags=7)
    print(f"ex3 after seasonal difference acf lag7={rd[7]:.3f}")
    assert rd[7] < 0 and round(rd[7], 3) == -0.427


def adf_kpss(x: np.ndarray, regression: str) -> tuple[float, float]:
    adf_p = adfuller(x, regression=regression, autolag="AIC", result_object=True).pvalue
    kpss_p = kpss(x, regression=regression, nlags="auto", result_object=True).pvalue
    return adf_p, kpss_p


def example_4_stationarity_tests() -> dict[str, tuple[float, float]]:
    """ADF and KPSS on four series whose truth we know."""
    rng = np.random.default_rng(5)
    n = 500
    e = rng.normal(size=n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    series = {
        "stationary AR(1)": (ar, "c"),
        "random walk": (np.cumsum(rng.normal(size=n)), "c"),
        "trend + AR(1) noise, tested with c": (0.05 * np.arange(n) + ar, "c"),
        "trend + AR(1) noise, tested with ct": (0.05 * np.arange(n) + ar, "ct"),
    }
    out = {}
    for name, (x, reg) in series.items():
        a, k = adf_kpss(x, reg)
        out[name] = (a, k)
        print(f"ex4 {name:38s} ADF p={a:.3f}  KPSS p={k:.3f}")
    a, k = out["stationary AR(1)"]
    assert a < 0.01 and k > 0.05
    a, k = out["random walk"]
    assert a > 0.05 and k < 0.05
    a, k = out["trend + AR(1) noise, tested with c"]
    assert k < 0.05  # KPSS level-stationarity is rejected by the trend
    a, k = out["trend + AR(1) noise, tested with ct"]
    assert a < 0.01 and k > 0.05  # with a trend term both tests agree: trend-stationary
    ref = [(0.0, 0.051), (0.383, 0.01), (0.953, 0.01), (0.0, 0.1)]
    assert np.allclose(list(out.values()), ref, rtol=0, atol=0.001), out
    rw_diff = np.diff(series["random walk"][0])
    a, k = adf_kpss(rw_diff, "c")
    print(f"ex4 differenced random walk               ADF p={a:.3f}  KPSS p={k:.3f}")
    assert a < 0.01 and k > 0.05
    assert np.allclose((a, k), (0.0, 0.1), rtol=0, atol=0.001), (a, k)
    return out


def example_5_power() -> None:
    """ADF power on a slowly mean-reverting series with one year of daily data."""
    rng = np.random.default_rng(6)
    rejections = 0
    reps = 300
    for _ in range(reps):
        x = np.zeros(365)
        x[0] = rng.normal() / np.sqrt(1 - 0.97**2)
        for t in range(1, 365):
            x[t] = 0.97 * x[t - 1] + rng.normal()
        res = adfuller(x, regression="c", autolag="AIC", result_object=True)
        rejections += res.pvalue < 0.05
    rate = rejections / reps
    half_life = np.log(0.5) / np.log(0.97)
    print(f"ex5 half-life of phi=0.97: {half_life:.1f} days")
    assert round(half_life) == 23
    print(f"ex5 phi=0.97, T=365: ADF rejects in {rejections} of {reps} paths ({rate:.0%})")
    assert rejections == 127 and round(rate, 2) == 0.42


def figure(out: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    s = seasonal_series()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].plot(s.index[:120], s.iloc[:120], lw=1)
    ax[0].set(title="First 120 days", ylabel="value")
    ax[0].xaxis.set_major_locator(mdates.MonthLocator())
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    plot_acf(s, lags=28, ax=ax[1], title="ACF: spikes every 7 lags")
    plot_pacf(s, lags=28, ax=ax[2], method="ywm", title="PACF")
    for a in ax[1:]:
        a.set_xlabel("lag (days)")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_resampling()
    example_2_rolling_leak()
    example_3_acf_pacf()
    example_4_stationarity_tests()
    example_5_power()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "acf-pacf-weekly-series.png")
