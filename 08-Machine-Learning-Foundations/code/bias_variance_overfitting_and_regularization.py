"""Numbers quoted in 02-Bias-Variance-Overfitting-and-Regularization.md.

Run from this folder: python bias_variance_overfitting_and_regularization.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, learning_curve, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

NOISE_SD = 0.3


def truth(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * x)


def sample(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(0, 1, n)
    return x[:, None], truth(x) + rng.normal(0, NOISE_SD, n)


def poly(degree: int, alpha: float | None = None):
    last = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(PolynomialFeatures(degree), StandardScaler(), last)


def example_1_validation_curve() -> dict[int, tuple[float, float]]:
    """Polynomial degree as capacity: training error falls, validation error is U-shaped."""
    X, y = sample(60, np.random.default_rng(0))
    degrees = list(range(1, 16))
    train, valid = validation_curve(
        poly(1),
        X,
        y,
        param_name="polynomialfeatures__degree",
        param_range=degrees,
        cv=KFold(5, shuffle=True, random_state=0),
        scoring="neg_mean_squared_error",
    )
    out = {}
    for d, tr, va in zip(degrees, -train.mean(axis=1), -valid.mean(axis=1), strict=True):
        out[d] = (tr, va)
        print(f"ex1 degree={d:2d} train MSE={tr:.3f} validation MSE={va:.3f}")
    return out


def example_2_learning_curve() -> dict[str, list[tuple[int, float, float]]]:
    """Learning curves: a high-bias line versus a high-variance unpruned tree."""
    X, y = sample(2_000, np.random.default_rng(1))
    sizes = [50, 200, 800, 1600]
    out = {}
    for name, model in {
        "linear (high bias)": LinearRegression(),
        "deep tree (high variance)": DecisionTreeRegressor(random_state=0),
    }.items():
        n, tr, va = learning_curve(
            model,
            X,
            y,
            train_sizes=sizes,
            cv=KFold(5, shuffle=True, random_state=0),
            scoring="neg_mean_squared_error",
        )
        rows = list(zip(n.tolist(), -tr.mean(axis=1), -va.mean(axis=1), strict=True))
        out[name] = rows
        for size, t, v in rows:
            print(f"ex2 {name:26s} n={size:4d} train={t:.3f} validation={v:.3f} gap={v - t:.3f}")
    return out


def example_3_bias_variance_by_simulation() -> dict[int, tuple[float, float, float]]:
    """Refit on 300 fresh training sets of 30 points; measure bias^2 and variance on a grid."""
    rng = np.random.default_rng(2)
    x_grid = np.linspace(0.05, 0.95, 50)[:, None]
    f_grid = truth(x_grid.ravel())
    out = {}
    for degree in [1, 3, 9]:
        preds = []
        for _ in range(300):
            X, y = sample(30, rng)
            preds.append(poly(degree).fit(X, y).predict(x_grid))
        preds = np.array(preds)
        bias2 = np.mean((preds.mean(axis=0) - f_grid) ** 2)
        var = np.mean(preds.var(axis=0))
        expected = NOISE_SD**2 + bias2 + var
        out[degree] = (bias2, var, expected)
        print(f"ex3 degree={degree} bias^2={bias2:.4f} var={var:.4f} expected MSE={expected:.4f}")
    return out


def example_4_ridge_path() -> dict[float, float]:
    """Ridge on a degree-15 polynomial: the penalty, not the degree, controls capacity."""
    X, y = sample(60, np.random.default_rng(0))
    alphas = [1e-6, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    _, valid = validation_curve(
        poly(15, alpha=1.0),
        X,
        y,
        param_name="ridge__alpha",
        param_range=alphas,
        cv=KFold(5, shuffle=True, random_state=0),
        scoring="neg_mean_squared_error",
    )
    out = dict(zip(alphas, -valid.mean(axis=1), strict=True))
    for a, v in out.items():
        print(f"ex4 alpha={a:g} validation MSE={v:.3f}")
    return out


def example_5_early_stopping() -> tuple[int, float, float, int, float]:
    """Gradient boosting: validation error versus number of trees."""
    rng = np.random.default_rng(3)
    X, y = sample(400, rng)
    X_va, y_va = sample(2_000, rng)
    gbm = GradientBoostingRegressor(
        n_estimators=1_000, learning_rate=0.1, max_depth=3, random_state=0
    ).fit(X, y)
    errs = np.array([mean_squared_error(y_va, p) for p in gbm.staged_predict(X_va)])
    best = int(np.argmin(errs)) + 1
    print(f"ex5 best n_trees={best} val MSE={errs[best - 1]:.3f} at 1000 trees={errs[-1]:.3f}")

    auto = GradientBoostingRegressor(
        n_estimators=1_000,
        learning_rate=0.1,
        max_depth=3,
        validation_fraction=0.2,
        n_iter_no_change=20,
        random_state=0,
    ).fit(X, y)
    auto_mse = mean_squared_error(y_va, auto.predict(X_va))
    print(f"ex5 built-in early stopping kept {auto.n_estimators_} trees, val MSE={auto_mse:.3f}")
    return best, errs[best - 1], errs[-1], auto.n_estimators_, auto_mse


DD_WIDTHS = [10, 25, 50, 75, 90, 100, 110, 150, 200, 400, 1000, 3000]


def double_descent_curve(widths: list[int], n: int = 100, d: int = 20, reps: int = 20):
    """Min-norm least squares on random ReLU features of a 20-d input: error peaks at p = n."""
    rng = np.random.default_rng(4)
    beta = rng.normal(size=d) / np.sqrt(d)

    def f(Z: np.ndarray) -> np.ndarray:
        return Z @ beta + 0.5 * np.tanh(Z[:, 0] * Z[:, 1])

    curves = []
    for _ in range(reps):
        X, X_te = rng.normal(size=(n, d)), rng.normal(size=(1_000, d))
        y = f(X) + rng.normal(0, 0.5, n)
        W = rng.normal(size=(d, max(widths))) / np.sqrt(d)
        row = []
        for p in widths:
            phi, phi_te = np.maximum(0, X @ W[:, :p]), np.maximum(0, X_te @ W[:, :p])
            coef = np.linalg.pinv(phi) @ y  # least squares if p < n, minimum norm if p > n
            row.append(np.mean((phi_te @ coef - f(X_te)) ** 2))
        curves.append(row)
    return np.median(np.array(curves), axis=0)


def example_6_double_descent() -> dict[int, float]:
    med = double_descent_curve(DD_WIDTHS)
    out = dict(zip(DD_WIDTHS, med, strict=True))
    for p, e in out.items():
        print(f"ex6 features={p:4d} median test MSE vs truth={e:.3f}")
    return out


def figures(out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    X, y = sample(60, np.random.default_rng(0))
    degrees = list(range(1, 16))
    train, valid = validation_curve(
        poly(1),
        X,
        y,
        param_name="polynomialfeatures__degree",
        param_range=degrees,
        cv=KFold(5, shuffle=True, random_state=0),
        scoring="neg_mean_squared_error",
    )
    dd = double_descent_curve(DD_WIDTHS)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(degrees, -train.mean(axis=1), "o-", label="training")
    ax[0].plot(degrees, -valid.mean(axis=1), "o-", label="validation (5-fold)")
    ax[0].axhline(NOISE_SD**2, ls="--", color="grey", label="noise floor")
    ax[0].set(yscale="log", xlabel="Polynomial degree (capacity)", ylabel="MSE")
    ax[0].set_title("Validation curve")
    ax[1].plot(DD_WIDTHS, dd, "o-", color="C3")
    ax[1].axvline(100, ls="--", color="grey", label="features = training rows (100)")
    ax[1].set(
        xscale="log",
        yscale="log",
        xlabel="Random ReLU features",
        ylabel="MSE vs true function (test inputs)",
    )
    ax[1].set_title("Double descent, min-norm least squares")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "validation-curve-and-double-descent.png"
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


if __name__ == "__main__":
    vc = example_1_validation_curve()
    lc = example_2_learning_curve()
    bv = example_3_bias_variance_by_simulation()
    rp = example_4_ridge_path()
    es = example_5_early_stopping()
    dd = example_6_double_descent()

    # ex1: training error falls monotonically; validation error is U-shaped with its minimum at 7.
    train_mse = [vc[d][0] for d in sorted(vc)]
    assert all(a >= b - 1e-3 for a, b in zip(train_mse, train_mse[1:], strict=False))
    assert min(vc, key=lambda d: vc[d][1]) == 7
    table_degrees = [1, 3, 5, 7, 9, 15]
    assert np.allclose(
        [vc[d][0] for d in table_degrees],
        [0.294, 0.093, 0.077, 0.066, 0.063, 0.061],
        rtol=0,
        atol=0.001,
    )
    assert np.allclose(
        [vc[d][1] for d in table_degrees[:-1]],
        [0.315, 0.120, 0.102, 0.098, 0.114],
        rtol=0,
        atol=0.001,
    )
    assert abs(vc[15][1] - 0.15) < 0.008
    print(f"ex1 degree 15 is {vc[15][1] / vc[7][1] - 1:.0%} worse than degree 7")
    assert abs(vc[15][1] / vc[7][1] - 1 - 0.5) < 0.06
    flat = [vc[d][1] for d in (5, 6, 7)]
    print(f"ex1 validation MSE spread over degrees 5 to 7={np.ptp(flat):.4f}")
    assert np.ptp(flat) < 0.005
    assert max(d for d in vc if vc[d][0] > NOISE_SD**2) == 3  # below the noise floor from 4 on
    # ex2: the line's gap closes at a high error; the tree's gap stays open.
    lin, tree = lc["linear (high bias)"], lc["deep tree (high variance)"]
    assert np.allclose([r[1] for r in lin], [0.209, 0.272, 0.281, 0.284], rtol=0, atol=0.001)
    assert np.allclose([r[2] for r in lin], [0.291, 0.286, 0.285, 0.285], rtol=0, atol=0.001)
    assert lin[-1][2] - lin[-1][1] < 0.005
    assert all(abs(r[1]) < 5e-4 for r in tree)
    assert np.allclose([r[2] for r in tree], [0.18, 0.17, 0.16, 0.17], rtol=0, atol=0.01)
    # ex3: bias^2 falls and variance rises with degree; degree 3 has the lowest expected error.
    assert bv[1][0] > bv[3][0] > bv[9][0] and bv[9][1] > bv[1][1] > bv[3][1]
    assert np.allclose(bv[1], (0.155, 0.021, 0.266), rtol=0, atol=0.001)
    assert np.allclose(bv[3], (0.003, 0.013, 0.106), rtol=0, atol=0.001)
    assert abs(bv[9][0] - 0.0001) < 0.0001 and np.allclose(
        bv[9][1:], (0.099, 0.189), rtol=0, atol=0.001
    )
    assert min(bv, key=lambda d: bv[d][2]) == 3
    # ex4: ridge on degree 15 matches the best unpenalized degree.
    assert min(rp, key=rp.get) == 0.01 and abs(rp[1e-6] - 0.12) < 0.005
    ridge_alphas = [1e-3, 1e-2, 0.1, 1.0, 100.0]
    assert np.allclose(
        [rp[a] for a in ridge_alphas], [0.108, 0.105, 0.116, 0.160, 0.331], rtol=0, atol=0.001
    )
    assert rp[100.0] > vc[1][1] + 0.01
    # ex5: early stopping.
    best, best_mse, last_mse, auto_n, auto_mse = es
    assert 30 <= best <= 60 and abs(best_mse - 0.10) < 0.005 and abs(last_mse - 0.16) < 0.008
    assert 30 <= auto_n <= 60 and abs(auto_mse - 0.10) < 0.005 and last_mse > best_mse + 0.03
    # ex6: double descent peak at p = n = 100, and the wide model beats the best narrow one.
    assert max(dd, key=dd.get) == 100 and dd[100] > 100
    dd_table = {10: 1.15, 50: 0.82, 90: 3.8, 110: 4.3, 200: 0.72, 1000: 0.33, 3000: 0.28}
    assert all(abs(dd[p] / v - 1) < 0.05 for p, v in dd_table.items())
    narrow = {p: dd[p] for p in DD_WIDTHS if p < 100}
    assert min(narrow, key=narrow.get) in (25, 50) and abs(min(narrow.values()) - 0.82) < 0.02
    assert abs(dd[3000] / min(narrow.values()) - 1 / 3) < 0.03
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
