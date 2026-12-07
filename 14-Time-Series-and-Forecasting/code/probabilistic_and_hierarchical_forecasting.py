"""Numbers quoted in 06-Probabilistic-and-Hierarchical-Forecasting.md.

Run from this folder: python probabilistic_and_hierarchical_forecasting.py [--figures]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small fits; avoid oversubscribing a busy CPU

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor


def pinball(y, q_hat, tau: float) -> float:
    """Average pinball (quantile) loss of quantile forecast q_hat at level tau."""
    diff = np.asarray(y, float) - np.asarray(q_hat, float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def example_1_pinball() -> None:
    """Pinball loss by hand, and the quantile minimizes it."""
    under, over = pinball([100], [90], 0.9), pinball([100], [110], 0.9)
    print(f"ex1 tau=0.9, y=100: forecast 90 costs {under:.1f}, forecast 110 costs {over:.1f}")
    assert np.isclose(under, 9.0) and np.isclose(over, 1.0)
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 50.0, 100_000)
    grid = np.linspace(50, 400, 701)
    losses = [pinball(y, np.full_like(y, c), 0.9) for c in grid[::5]]
    best = grid[::5][int(np.argmin(losses))]
    q90 = np.quantile(y, 0.9)
    print(f"ex1 gamma demand: empirical 90th percentile={q90:.1f}, pinball minimizer={best:.1f}")
    assert abs(best - q90) < 2.5 and round(q90, 1) == 194.4 and best == 195.0
    # Pinball at tau=0.5 is half the absolute error.
    assert np.isclose(pinball(y[:10], np.zeros(10), 0.5), 0.5 * np.mean(np.abs(y[:10])))


def conformal_quantile(scores: np.ndarray, coverage: float = 0.9) -> float:
    """Split-conformal threshold: the ceil((n + 1) * coverage)-th smallest calibration score."""
    k = int(np.ceil((len(scores) + 1) * coverage))
    return float(np.sort(scores)[k - 1])


def hetero_data(n: int, seed: int):
    """Noise grows with x and has heavy tails (Student t with 3 df)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 5 + 2 * x + (0.5 + 0.4 * x) * rng.standard_t(3, n)
    return x.reshape(-1, 1), y


def example_2_intervals() -> None:
    """Gaussian residual intervals versus quantile models versus conformal, all at 90 percent."""
    X_tr, y_tr = hetero_data(4_000, 1)
    X_cal, y_cal = hetero_data(2_000, 2)
    X_te, y_te = hetero_data(20_000, 3)
    lo_hi = {}

    mean_model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X_tr, y_tr)
    resid_sd = np.std(y_tr - mean_model.predict(X_tr))
    z = stats.norm.ppf(0.95)
    m_te = mean_model.predict(X_te)
    lo_hi["Gaussian +- 1.645 sd"] = (m_te - z * resid_sd, m_te + z * resid_sd)

    # Split conformal: absolute residuals on a separate calibration set.
    qhat = conformal_quantile(np.abs(y_cal - mean_model.predict(X_cal)))
    lo_hi["split conformal"] = (m_te - qhat, m_te + qhat)

    q_models = {
        a: HistGradientBoostingRegressor(
            loss="quantile", quantile=a, max_iter=200, random_state=0
        ).fit(X_tr, y_tr)
        for a in (0.05, 0.95)
    }
    q_lo, q_hi = q_models[0.05].predict(X_te), q_models[0.95].predict(X_te)
    lo_hi["quantile GBM"] = (q_lo, q_hi)

    # Conformalized quantile regression (Romano et al. 2019).
    c_lo, c_hi = q_models[0.05].predict(X_cal), q_models[0.95].predict(X_cal)
    s_cqr = np.maximum(c_lo - y_cal, y_cal - c_hi)
    q_cqr = conformal_quantile(s_cqr)
    lo_hi["CQR"] = (q_lo - q_cqr, q_hi + q_cqr)

    small, large = X_te[:, 0] < 2, X_te[:, 0] > 8
    out = {}
    for name, (lo, hi) in lo_hi.items():
        inside = (y_te >= lo) & (y_te <= hi)
        out[name] = (inside.mean(), inside[small].mean(), inside[large].mean(), np.mean(hi - lo))
        cov, c_s, c_l, w = out[name]
        print(f"ex2 {name:22s} coverage={cov:.3f} x<2: {c_s:.3f} x>8: {c_l:.3f} width={w:.2f}")
    g = out["Gaussian +- 1.645 sd"]
    assert g[1] > 0.97 and g[2] < 0.85  # right on average-ish, wrong everywhere
    sc = out["split conformal"]
    assert abs(sc[0] - 0.9) < 0.01 and sc[1] > 0.97 and sc[2] < 0.85
    cqr = out["CQR"]
    assert abs(cqr[0] - 0.9) < 0.015 and abs(cqr[1] - 0.9) < 0.05 and abs(cqr[2] - 0.9) < 0.05
    qg = out["quantile GBM"]
    assert qg[0] < 0.88  # uncalibrated quantile models under-cover
    ref = {
        "Gaussian +- 1.645 sd": (0.92, 1.00, 0.81, 14.5),
        "split conformal": (0.90, 0.99, 0.78, 13.0),
        "quantile GBM": (0.87, 0.86, 0.86, 11.2),
        "CQR": (0.90, 0.93, 0.88, 12.4),
    }
    for k, vals in ref.items():
        assert np.allclose(out[k][:3], vals[:3], rtol=0, atol=0.015), (k, out[k])
        assert abs(out[k][3] - vals[3]) < 0.02 * vals[3], (k, out[k])
    assert out["CQR"][3] < out["split conformal"][3] - 0.3


def example_3_conformal_under_drift() -> None:
    """Fixed calibration under-covers after a volatility jump; a rolling window recovers."""
    rng = np.random.default_rng(4)
    n = 2_000
    sigma = np.where(np.arange(n) < 1_000, 1.0, 2.0)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + sigma[t] * rng.normal()
    resid = e[1:] - 0.5 * e[:-1]  # one-step errors of the true AR(1) forecast
    fixed_q = conformal_quantile(np.abs(resid[:500]))
    window = 250
    cover_fixed, cover_roll = [], []
    for t in range(1_000, n - 1):
        cover_fixed.append(abs(resid[t]) <= fixed_q)
        roll_q = conformal_quantile(np.abs(resid[t - window : t]))
        cover_roll.append(abs(resid[t]) <= roll_q)
    cf, cr = np.array(cover_fixed), np.array(cover_roll)
    print(f"ex3 after the jump: fixed calibration coverage={cf.mean():.3f}")
    print(f"ex3 rolling 250-step calibration coverage={cr.mean():.3f}")
    print(f"ex3 rolling calibration, last 500 steps={cr[-500:].mean():.3f}")
    assert cf.mean() < 0.65 and abs(cr[-500:].mean() - 0.9) < 0.03
    assert (round(cf.mean(), 3), round(cr.mean(), 3)) == (0.623, 0.880)
    assert round(cr[-500:].mean(), 3) == 0.904


# Hierarchy: total = A + B, A = A1 + A2, B = B1 + B2. Rows of S map bottom to all nodes.
S = np.array(
    [
        [1, 1, 1, 1],  # total
        [1, 1, 0, 0],  # A
        [0, 0, 1, 1],  # B
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ],
    dtype=float,
)


def reconcile(base: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Project base forecasts onto coherent space: S (S' W^-1 S)^-1 S' W^-1 base."""
    Wi = np.linalg.inv(W)
    G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    return S @ G @ base


def ar1_one_step(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per replication and node: OLS AR(1) with intercept on all but the last point.

    nodes has shape (reps, T, k). Returns the one-step forecast of the last point and the
    in-sample residual variance, each of shape (reps, k).
    """
    x, y = nodes[:, :-2], nodes[:, 1:-1]
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    slope = ((x - xm) * (y - ym)).sum(axis=1) / ((x - xm) ** 2).sum(axis=1)
    intercept = ym[:, 0] - slope * xm[:, 0]
    resid = y - (intercept[:, None] + slope[:, None] * x)
    return intercept + slope * nodes[:, -2], resid.var(axis=1)


def example_4_reconciliation() -> dict[str, np.ndarray]:
    """Base forecasts per node versus bottom-up, OLS and WLS (MinT with diagonal W)."""
    rng = np.random.default_rng(5)
    reps, T = 3_000, 61
    noise_sd = np.array([3.0, 1.0, 2.0, 0.5])
    phi = np.array([0.3, 0.8, 0.5, 0.9])
    common = np.zeros((reps, T))
    bottom = np.zeros((reps, T, 4))
    for t in range(1, T):
        common[:, t] = 0.7 * common[:, t - 1] + rng.normal(size=reps)
        shocks = noise_sd * rng.normal(size=(reps, 4))
        bottom[:, t] = phi * bottom[:, t - 1] + shocks + common[:, t, None]
    bottom += np.array([20.0, 50.0, 30.0, 10.0])
    nodes = bottom @ S.T  # reps x T x 7
    base, var = ar1_one_step(nodes)
    truth = nodes[:, -1]
    incoherent = np.abs(base[:, 0] - base[:, 3:].sum(axis=1)).mean()
    ols_proj = S @ np.linalg.solve(S.T @ S, S.T)
    recs = {
        "base": base,
        "bottom-up": base[:, 3:] @ S.T,
        "OLS": base @ ols_proj.T,
        "WLS (MinT diagonal)": np.stack(
            [reconcile(b, np.diag(v)) for b, v in zip(base, var, strict=True)]
        ),
    }
    mse = {k: ((v - truth) ** 2).mean(axis=0) for k, v in recs.items()}
    print(f"ex4 mean |base total - sum of base bottoms|={incoherent:.2f}")
    for k, v in mse.items():
        print(f"ex4 MSE {k:20s} total={v[0]:.2f} middle={v[1:3].mean():.2f} "
              f"bottom={v[3:].mean():.2f} all={v.mean():.2f}")  # fmt: skip
    rel = {k: mse[k].mean() / mse["base"].mean() - 1 for k in mse}
    for k, v in rel.items():
        print(f"ex4 overall MSE vs base {k:20s} {v:+.1%}")
    assert mse["WLS (MinT diagonal)"].mean() < mse["base"].mean()
    assert mse["WLS (MinT diagonal)"].mean() < mse["bottom-up"].mean()
    assert mse["WLS (MinT diagonal)"][0] < mse["bottom-up"][0]
    assert mse["bottom-up"][0] > mse["base"][0]  # bottom-up is worst at the top
    assert abs(incoherent - 1.51) < 0.01
    rels = [rel[k] for k in ("bottom-up", "OLS", "WLS (MinT diagonal)")]
    assert np.allclose(rels, [-0.008, -0.014, -0.015], rtol=0, atol=0.001), rels
    table = [[v[0], v[1:3].mean(), v[3:].mean(), v.mean()] for v in mse.values()]
    ref = [
        [39.92, 14.65, 5.43, 12.99],
        [40.60, 13.97, 5.43, 12.89],
        [39.73, 14.08, 5.45, 12.81],
        [39.76, 13.93, 5.49, 12.80],
    ]
    assert np.allclose(table, ref, rtol=0, atol=0.01), table
    return mse


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X_tr, y_tr = hetero_data(4_000, 1)
    X_cal, y_cal = hetero_data(2_000, 2)
    X_te, y_te = hetero_data(1_500, 3)
    order = np.argsort(X_te[:, 0])
    xs, ys = X_te[order, 0], y_te[order]
    mean_model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X_tr, y_tr)
    qhat = conformal_quantile(np.abs(y_cal - mean_model.predict(X_cal)))
    qm = {
        a: HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=200,
                                         random_state=0).fit(X_tr, y_tr)
        for a in (0.05, 0.95)
    }  # fmt: skip
    s = np.maximum(qm[0.05].predict(X_cal) - y_cal, y_cal - qm[0.95].predict(X_cal))
    q_cqr = conformal_quantile(s)
    m = mean_model.predict(X_te[order])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, (title, lo, hi) in zip(
        ax,
        [
            ("Split conformal: constant width", m - qhat, m + qhat),
            (
                "Conformalized quantile regression",
                qm[0.05].predict(X_te[order]) - q_cqr,
                qm[0.95].predict(X_te[order]) + q_cqr,
            ),
        ],
        strict=True,
    ):
        a.scatter(xs, ys, s=3, alpha=0.3, color="grey")
        a.fill_between(xs, lo, hi, alpha=0.3, color="C0", label="90% interval")
        a.set(title=title, xlabel="x", ylim=(-20, 60))
        a.legend(loc="upper left")
    ax[0].set_ylabel("y")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_pinball()
    example_2_intervals()
    example_3_conformal_under_drift()
    example_4_reconciliation()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "conformal-vs-cqr-intervals.png")
