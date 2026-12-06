"""Numbers quoted in 08-Time-Series-Anomaly-and-Change-Point-Detection.md.

Run from this folder: python time_series_anomaly_and_change_point_detection.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL

ANOMALY_DAYS = [40, 95, 150, 200, 260, 330]


def series_with_anomalies(seed: int = 0) -> tuple[pd.Series, np.ndarray]:
    """One year of daily data: trend, strong weekly cycle, noise, six injected anomalies."""
    rng = np.random.default_rng(seed)
    n = 364
    t = np.arange(n)
    weekly = np.array([0.0, 2.0, 3.0, 3.0, 4.0, 12.0, 14.0])[t % 7]
    y = 100 + 0.03 * t + weekly + rng.normal(0, 1.0, n)
    # Each anomaly is +-6 noise sd: invisible in the raw values next to the weekend peaks.
    y[ANOMALY_DAYS] += np.array([6.0, -6.0, 6.5, -6.5, 6.0, -6.0])
    truth = np.zeros(n, bool)
    truth[ANOMALY_DAYS] = True
    return pd.Series(y, index=pd.date_range("2025-01-06", periods=n, freq="D")), truth


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / mad


def precision_recall(flag: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    tp = int((flag & truth).sum())
    return tp, int((flag & ~truth).sum()), int((~flag & truth).sum())


def stl_resid(y: pd.Series, smooth: bool = True) -> np.ndarray:
    """Robust STL remainder. Default windows (seasonal=7) let the components absorb noise."""
    if smooth:
        return STL(y, period=7, robust=True, seasonal=35, trend=57).fit().resid.to_numpy()
    return STL(y, period=7, robust=True).fit().resid.to_numpy()


def example_1_raw_vs_residual() -> None:
    y, truth = series_with_anomalies()
    raw = np.abs(stats.zscore(y.to_numpy())) > 3
    flags = {
        "raw z > 3": raw,
        "STL default windows, robust z > 3.5": np.abs(robust_z(stl_resid(y, False))) > 3.5,
        "STL wider windows, robust z > 3.5": np.abs(robust_z(stl_resid(y))) > 3.5,
    }
    res = {}
    for name, flag in flags.items():
        res[name] = precision_recall(flag, truth)
        tp, fp, fn = res[name]
        print(f"ex1 {name:36s} caught={tp}/6 false alarms={fp} missed={fn}")
    for smooth in (False, True):
        r = stl_resid(y, smooth)
        mad_sd = 1.4826 * np.median(np.abs(r - np.median(r)))
        print(f"ex1 STL {'wider' if smooth else 'default'} windows: remainder MAD-sd={mad_sd:.2f}")
        assert round(mad_sd, 2) == (1.0 if smooth else 0.56)
    assert res["raw z > 3"] == (0, 0, 6)
    assert res["STL default windows, robust z > 3.5"] == (6, 21, 0)
    assert res["STL wider windows, robust z > 3.5"] == (6, 1, 0)
    false_days = np.nonzero(flags["STL wider windows, robust z > 3.5"] & ~truth)[0].tolist()
    print(f"ex1 wider-window false alarm on day {false_days}")
    assert false_days == [303]


def generalized_esd(x: np.ndarray, max_outliers: int, alpha: float = 0.05) -> list[int]:
    """Rosner's generalized ESD test; returns indices declared outliers."""
    x = x.astype(float).copy()
    idx = np.arange(len(x))
    removed, n_out = [], 0
    for i in range(1, max_outliers + 1):
        n = len(x)
        dev = np.abs(x - x.mean())
        j = int(np.argmax(dev))
        r = dev[j] / x.std(ddof=1)
        p = 1 - alpha / (2 * (n - i + 1))
        t = stats.t.ppf(p, n - i - 1)
        lam = (n - i) * t / np.sqrt((n - i - 1 + t**2) * (n - i + 1))
        removed.append(int(idx[j]))
        if r > lam:
            n_out = i
        x, idx = np.delete(x, j), np.delete(idx, j)
    return removed[:n_out]


def example_2_seasonal_esd() -> None:
    """ESD on the STL remainder: the seasonal-ESD recipe, with no threshold to tune."""
    y, truth = series_with_anomalies()
    resid = stl_resid(y)
    found = sorted(generalized_esd(resid, max_outliers=20))
    print(f"ex2 generalized ESD (alpha 0.05, up to 20) flags days {found}")
    assert found == [40, 95, 150, 200, 260, 303, 330]


def cusum_run_length(shift: float, k: float, h: float, rng, reps: int, cap: int = 20_000):
    """Average run length of a one-sided upper CUSUM on N(shift, 1) data (vectorized)."""
    s = np.zeros(reps)
    stopped = np.zeros(reps, bool)
    lengths = np.full(reps, cap)
    for t in range(1, cap + 1):
        s = np.maximum(0.0, s + rng.normal(shift, 1.0, reps) - k)
        newly = (s > h) & ~stopped
        lengths[newly] = t
        stopped |= newly
        if stopped.all():
            break
    return lengths.mean()


def shewhart_run_length(shift: float, limit: float = 3.0) -> float:
    """Average run length of a one-sided Shewhart chart: 1 / P(x > limit)."""
    return 1 / stats.norm.sf(limit - shift)


def example_3_cusum() -> None:
    rng = np.random.default_rng(1)
    arl0 = cusum_run_length(0.0, k=0.5, h=5.0, rng=rng, reps=20_000)
    arl1 = cusum_run_length(1.0, k=0.5, h=5.0, rng=rng, reps=2_000)
    sh0, sh1 = shewhart_run_length(0.0), shewhart_run_length(1.0)
    print(f"ex3 CUSUM k=0.5 h=5: ARL in control={arl0:.0f}, after a 1-sd shift={arl1:.1f}")
    print(f"ex3 Shewhart 3-sd (one-sided): ARL in control={sh0:.0f}, after a 1-sd shift={sh1:.1f}")
    assert 880 < arl0 < 980 and 9.5 < arl1 < 11  # one-sided: about 930 (2 x 465) and 10.4
    assert round(arl0) == 934 and round(arl1, 1) == 10.5
    assert round(sh0) == 741 and round(sh1, 1) == 44.0


def gaussian_cost(cs: np.ndarray, cs2: np.ndarray, a: int, b: int) -> float:
    """Sum of squared deviations from the mean of x[a:b], from cumulative sums."""
    n = b - a
    s, s2 = cs[b] - cs[a], cs2[b] - cs2[a]
    return s2 - s * s / n


def pelt(x: np.ndarray, penalty: float, min_size: int = 5) -> list[int]:
    """PELT (Killick et al. 2012) for changes in mean with a Gaussian cost."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, int)
    candidates = [0]
    for t in range(1, n + 1):
        valid = [s for s in candidates if t - s >= min_size]
        waiting = [s for s in candidates if t - s < min_size]
        if valid:
            costs = np.array([F[s] + gaussian_cost(cs, cs2, s, t) for s in valid])
            best = int(np.argmin(costs))
            F[t], last[t] = costs[best] + penalty, valid[best]
            # Prune: s can never be optimal again once F[s] + cost(s, t) exceeds F[t].
            valid = [s for s, c in zip(valid, costs, strict=True) if c <= F[t]]
        candidates = valid + waiting + [t]
    cps, t = [], n
    while t > 0:
        t = last[t]
        if t > 0:
            cps.append(int(t))
    return sorted(cps)


def binary_segmentation(x: np.ndarray, penalty: float, min_size: int = 5) -> list[int]:
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    segments, cps = [(0, len(x))], []
    while segments:
        a, b = segments.pop()
        whole = gaussian_cost(cs, cs2, a, b)
        best_gain, best_k = 0.0, None
        for k in range(a + min_size, b - min_size + 1):
            gain = whole - gaussian_cost(cs, cs2, a, k) - gaussian_cost(cs, cs2, k, b)
            if gain > best_gain:
                best_gain, best_k = gain, k
        if best_k is not None and best_gain > penalty:
            cps.append(best_k)
            segments += [(a, best_k), (best_k, b)]
    return sorted(cps)


def example_4_change_points() -> None:
    rng = np.random.default_rng(2)
    means = np.repeat([10.0, 12.0, 11.0, 14.0], [150, 100, 200, 150])
    x = means + rng.normal(0, 1.0, means.size)
    true_cps = [150, 250, 450]
    sigma = 1.0  # noise sd; in practice a robust estimate from first differences
    penalty = 4 * sigma**2 * np.log(len(x))  # a conservative BIC-type penalty per change
    found_pelt = pelt(x, penalty)
    found_bs = binary_segmentation(x, penalty)
    print(f"ex4 true change points={true_cps}")
    print(f"ex4 PELT={found_pelt} binary segmentation={found_bs} (penalty {penalty:.1f})")
    assert len(found_pelt) == 3 and all(
        abs(a - b) <= 5 for a, b in zip(found_pelt, true_cps, strict=True)
    )
    assert len(found_bs) == 3
    assert found_pelt == [151, 245, 450] and found_bs == [147, 245, 450]
    assert round(penalty, 1) == 25.6
    tiny = pelt(x, penalty=1.0)
    print(f"ex4 PELT with penalty 1.0 finds {len(tiny)} change points")
    assert len(tiny) == 71


def example_5_alert_budget() -> None:
    """False alerts from many monitored metrics, and two ways to cut them."""
    n_metrics = 1_000
    p_two_sided = 2 * stats.norm.sf(3.0)
    per_day = n_metrics * p_two_sided
    consecutive = n_metrics * p_two_sided**2
    bonf_z = stats.norm.isf(0.05 / n_metrics / 2)
    hours_between = 24 / per_day
    print(f"ex5 1,000 metrics at |z| > 3: {per_day:.1f} false alerts per day")
    print(f"ex5 one false alert every {hours_between:.1f} hours")
    print(f"ex5 requiring 2 consecutive breaches: {consecutive:.4f} per day")
    print(f"ex5 z threshold for a 5% daily family-wise false-alert rate={bonf_z:.2f}")
    assert round(per_day, 1) == 2.7 and round(bonf_z, 2) == 4.06
    assert round(consecutive, 4) == 0.0073 and round(hours_between) == 9


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    y, truth = series_with_anomalies()
    z = robust_z(stl_resid(y))
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(y.index, y, lw=0.8)
    ax[0].scatter(y.index[truth], y[truth], color="C3", zorder=3, label="injected anomaly")
    ax[0].set(ylabel="value", title="Raw series: anomalies hide inside the weekly cycle")
    ax[0].legend(loc="upper left")
    ax[1].plot(y.index, z, lw=0.8)
    ax[1].scatter(y.index[truth], z[truth], color="C3", zorder=3)
    for lim in (-3.5, 3.5):
        ax[1].axhline(lim, ls="--", color="grey")
    ax[1].set(ylabel="robust z of STL remainder", title="After removing trend and seasonality")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_raw_vs_residual()
    example_2_seasonal_esd()
    example_3_cusum()
    example_4_change_points()
    example_5_alert_budget()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "stl-residual-anomalies.png")
