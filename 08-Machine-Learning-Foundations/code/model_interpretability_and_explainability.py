"""Numbers quoted in 13-Model-Interpretability-and-Explainability.md.

Run from this folder: python model_interpretability_and_explainability.py [--figures]
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def example_1_mdi_versus_permutation() -> dict[str, float]:
    """A random ID column gets MDI from an overfit forest but no held-out permutation importance."""
    rng = np.random.default_rng(0)
    n = 2_000
    X = rng.normal(size=(n, 3))
    row_id = rng.permutation(n).astype(float)  # high-cardinality noise
    y = 2 * X[:, 0] + X[:, 1] + rng.normal(0, 1, n)
    Xf = np.c_[X, row_id]  # columns: x0 strong, x1 medium, x2 noise, id noise
    X_tr, X_te, y_tr, y_te = train_test_split(Xf, y, test_size=0.3, random_state=0)
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    pi = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0)
    names = ["x0", "x1", "x2 (noise)", "row_id (noise)"]
    out = {}
    for i, nm in enumerate(names):
        out[f"mdi {nm}"] = float(rf.feature_importances_[i])
        out[f"perm {nm}"] = float(pi.importances_mean[i])
        print(
            f"ex1 {nm:15s} MDI={rf.feature_importances_[i]:.3f} "
            f"permutation (test R2 drop)={pi.importances_mean[i]:.3f}"
        )
    return out


def ice_data(n: int = 2_000, seed: int = 1):
    """y = x1 * sign(x2): the effect of x1 flips with x2, so its average effect is zero."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 3))
    y = 3 * X[:, 0] * np.sign(X[:, 1]) + rng.normal(0, 0.1, n)
    return X, y


def example_2_pdp_ice() -> dict[str, float]:
    X, y = ice_data()
    model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
    pd_res = partial_dependence(model, X, features=[0], kind="both", grid_resolution=21)
    grid = pd_res["grid_values"][0]
    avg = pd_res["average"][0]
    ice = pd_res["individual"][0]
    pdp_range = float(avg.max() - avg.min())
    slopes = (ice[:, -1] - ice[:, 0]) / (grid[-1] - grid[0])
    up = float(np.mean(slopes > 0))
    out = {
        "pdp_range": pdp_range,
        "share_up": up,
        "slope_up": float(np.median(slopes[slopes > 0])),
        "slope_down": float(np.median(slopes[slopes < 0])),
    }
    print(f"ex2 PDP of x1 varies by only {pdp_range:.3f} between its 5th and 95th percentiles")
    print(
        f"ex2 ICE: {up:.0%} of curves slope up (median {out['slope_up']:.2f}), "
        f"rest slope down (median {out['slope_down']:.2f})"
    )
    return out


def shapley_exact(f, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Interventional Shapley values by enumerating every coalition (fine for p <= 10)."""
    p = len(x)
    phi = np.zeros(p)

    def v(S: tuple[int, ...]) -> float:
        Z = background.copy()
        if S:
            Z[:, list(S)] = x[list(S)]
        return float(f(Z).mean())

    for i in range(p):
        others = [j for j in range(p) if j != i]
        for k in range(p):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
                phi[i] += w * (v(tuple(sorted(S + (i,)))) - v(S))
    return phi


def example_3_shapley() -> dict[str, float]:
    """Exact Shapley on a linear model equals w * (x - mean); efficiency holds for any model."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4)) + np.array([0.0, 1.0, -1.0, 2.0])
    y = X @ np.array([1.5, -2.0, 0.5, 0.0]) + rng.normal(0, 0.1, 500)
    lin = LinearRegression().fit(X, y)
    x = np.array([1.0, 0.0, 0.0, 3.0])
    background = X[:200]
    phi = shapley_exact(lin.predict, x, background)
    closed = lin.coef_ * (x - background.mean(axis=0))
    print(f"ex3 linear: Shapley={np.round(phi, 3).tolist()}")
    print(f"ex3 closed form w*(x-mean)={np.round(closed, 3).tolist()}")
    assert np.allclose(phi, closed, atol=1e-9)

    # A nonlinear model: efficiency, sum(phi) = f(x) - E[f(background)].
    gbm = HistGradientBoostingRegressor(random_state=0).fit(X, y + 2 * X[:, 0] * X[:, 1])
    phi_g = shapley_exact(gbm.predict, x, background)
    gap = float(gbm.predict(x[None, :])[0] - gbm.predict(background).mean())
    print(f"ex3 boosted model: sum(phi)={phi_g.sum():.4f} f(x)-E f={gap:.4f}")
    assert np.isclose(phi_g.sum(), gap)
    return {"phi_lin": phi.tolist(), "phi_gbm": phi_g.tolist(), "gap": gap}


def example_4_treeshap() -> dict[str, float]:
    """XGBoost's built-in TreeSHAP: contributions plus bias add up to the raw prediction."""
    X, y = ice_data(seed=3)
    booster = xgb.XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.1, random_state=0, n_jobs=1
    )
    booster.fit(X, y)
    dm = xgb.DMatrix(X[:5])
    contrib = booster.get_booster().predict(dm, pred_contribs=True)  # last column is the bias
    pred = booster.predict(X[:5])
    err = float(np.max(np.abs(contrib.sum(axis=1) - pred)))
    full = booster.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    mean_abs = np.abs(full[:, :3]).mean(axis=0)
    print(f"ex4 TreeSHAP additivity max error={err:.2e}")
    print(f"ex4 mean |SHAP| x1={mean_abs[0]:.3f} x2={mean_abs[1]:.3f} x3={mean_abs[2]:.3f}")
    return {"err": err, **{f"x{i + 1}": float(mean_abs[i]) for i in range(3)}}


def example_5_lime_style_surrogate() -> dict[str, float]:
    """Fit a kernel-weighted linear model to perturbations around one point."""
    X, y = ice_data(seed=4)
    model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
    x0 = np.array([0.2, 0.6, 0.0])  # x2 > 0, so the true local slope in x1 is +3
    rng = np.random.default_rng(5)
    Z = x0 + rng.normal(0, 0.15, (2_000, 3))
    w = np.exp(-np.sum((Z - x0) ** 2, axis=1) / (2 * 0.15**2))
    surrogate = Ridge(alpha=1e-3).fit(Z, model.predict(Z), sample_weight=w)
    coef = surrogate.coef_
    print(f"ex5 local surrogate coefficients near x0: {np.round(coef, 2).tolist()} (truth 3, 0, 0)")
    return {"c1": float(coef[0]), "c2": float(coef[1]), "c3": float(coef[2])}


def example_6_counterfactual() -> dict[str, float]:
    """Smallest change that flips a logistic decision: move to the boundary along w."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(3_000, 2))  # standardized income and debt ratio
    y = (rng.random(3_000) < 1 / (1 + np.exp(-(1.5 * X[:, 0] - 2.0 * X[:, 1])))).astype(int)
    clf = LogisticRegression().fit(X, y)
    w, b = clf.coef_[0], clf.intercept_[0]
    x = np.array([-0.5, 0.5])  # a declined applicant
    margin = w @ x + b
    delta = -margin * w / (w @ w)  # orthogonal projection onto the decision boundary
    x_cf = x + delta
    p_before = clf.predict_proba(x[None, :])[0, 1]
    p_after = clf.predict_proba(x_cf[None, :])[0, 1]
    dist = float(np.linalg.norm(delta))
    print(f"ex6 p(approve) before={p_before:.3f}; change={np.round(delta, 3).tolist()}")
    print(f"ex6 L2 distance={dist:.3f} = |margin|/||w|| = {abs(margin) / np.linalg.norm(w):.3f}")
    print(f"ex6 p(approve) after={p_after:.3f}")
    return {
        "p_before": float(p_before),
        "p_after": float(p_after),
        "dist": dist,
        "d_income": float(delta[0]),
        "d_debt": float(delta[1]),
    }


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X, y = ice_data()
    model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
    res = partial_dependence(model, X[:200], features=[0], kind="both", grid_resolution=21)
    grid, ice, avg = res["grid_values"][0], res["individual"][0], res["average"][0]
    fig, ax = plt.subplots(figsize=(6, 4))
    for row, x2 in zip(ice, X[:200, 1], strict=True):
        ax.plot(grid, row, color="C0" if x2 > 0 else "C1", alpha=0.15, lw=0.8)
    ax.plot(grid, avg, color="black", lw=3, label="PDP (average of ICE curves)")
    ax.plot([], [], color="C0", label="ICE, rows with x2 > 0")
    ax.plot([], [], color="C1", label="ICE, rows with x2 < 0")
    ax.set(xlabel="x1", ylabel="Prediction", title="PDP hides an interaction that ICE reveals")
    ax.legend(loc="lower center", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    # One OpenMP thread: sklearn and xgboost each bundle libomp, and oversubscribed barriers
    # can stall for minutes on a busy machine. Results do not depend on the thread count.
    threadpool_limits(limits=1)
    e1 = example_1_mdi_versus_permutation()
    e2 = example_2_pdp_ice()
    e3 = example_3_shapley()
    e4 = example_4_treeshap()
    e5 = example_5_lime_style_surrogate()
    e6 = example_6_counterfactual()
    names = ["x0", "x1", "x2 (noise)", "row_id (noise)"]
    mdi = [e1[f"mdi {k}"] for k in names]
    assert np.allclose(mdi, [0.71, 0.21, 0.04, 0.04], rtol=0, atol=0.02)
    assert abs(e1["perm x0"] - 1.30) < 0.03 and abs(e1["perm x1"] - 0.32) < 0.02
    assert abs(e1["perm x2 (noise)"]) < 0.005 and abs(e1["perm row_id (noise)"]) < 0.005
    assert abs(e2["pdp_range"] - 0.12) < 0.03 and abs(e2["share_up"] - 0.5) < 0.02
    assert abs(e2["slope_up"] - 2.9) < 0.06 and abs(e2["slope_down"] + 3.1) < 0.06
    assert np.allclose(e3["phi_lin"], [1.519, 1.884, 0.495, 0.005], rtol=0, atol=0.001)
    assert abs(e3["gap"] - 3.95) < 0.03
    assert e4["err"] < 1e-5
    assert np.allclose([e4["x1"], e4["x2"], e4["x3"]], [0.74, 0.73, 0.04], rtol=0, atol=0.02)
    assert abs(e4["x1"] - e4["x2"]) < 0.05 and e4["x2"] > 10 * e4["x3"]
    assert np.allclose([e5["c1"], e5["c2"], e5["c3"]], [2.99, 0.04, 0.06], rtol=0, atol=0.03)
    assert abs(e6["p_before"] - 0.150) < 0.001 and round(e6["p_after"], 3) == 0.5
    assert abs(e6["dist"] - 0.699) < 0.001
    assert np.allclose([e6["d_income"], e6["d_debt"]], [0.408, -0.567], rtol=0, atol=0.001)
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "pdp-versus-ice.png")
    noise_share = e1["mdi x2 (noise)"] + e1["mdi row_id (noise)"]
    print(f"ex1 MDI share of the two noise columns={noise_share:.1%}")
    assert abs(noise_share - 0.08) < 0.02
