"""Numbers quoted in 01-Linear-and-Regularized-Regression-for-Prediction.md.

Run from this folder: python linear_and_regularized_regression_for_prediction.py [--figures]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def wiggly_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) + 0.3 * rng.normal(size=n)
    return x.reshape(-1, 1), y


def example_1_basis_expansions() -> None:
    """Polynomial versus spline bases on a sine curve with 20 noisy training points."""
    X_tr, y_tr = wiggly_data(20, seed=2)
    X_te, y_te = wiggly_data(2000, seed=99)
    cv = KFold(5, shuffle=True, random_state=0)

    linear = LinearRegression().fit(X_tr, y_tr)
    rmse_linear = root_mean_squared_error(y_te, linear.predict(X_te))

    poly15 = make_pipeline(PolynomialFeatures(15), StandardScaler(), LinearRegression())
    poly15.fit(X_tr, y_tr)
    rmse_poly15 = root_mean_squared_error(y_te, poly15.predict(X_te))

    poly_grid = GridSearchCV(
        make_pipeline(PolynomialFeatures(), StandardScaler(), LinearRegression()),
        {"polynomialfeatures__degree": range(1, 13)},
        cv=cv,
        scoring="neg_root_mean_squared_error",
    ).fit(X_tr, y_tr)
    best_degree = poly_grid.best_params_["polynomialfeatures__degree"]
    rmse_poly_cv = root_mean_squared_error(y_te, poly_grid.predict(X_te))

    spline = GridSearchCV(
        make_pipeline(SplineTransformer(n_knots=12, degree=3), Ridge()),
        {"ridge__alpha": np.logspace(-4, 2, 13)},
        cv=cv,
        scoring="neg_root_mean_squared_error",
    ).fit(X_tr, y_tr)
    rmse_spline = root_mean_squared_error(y_te, spline.predict(X_te))

    # Extrapolation just past the training range: the truth at x = 1.15 is sin(2.3 pi) = 0.81.
    x_out = np.array([[1.15]])
    truth_out = np.sin(2 * np.pi * 1.15)
    p15_out = poly15.predict(x_out)[0]
    spline_out = spline.predict(x_out)[0]

    print(f"ex1 test rmse linear={rmse_linear:.3f} poly15={rmse_poly15:.3f}")
    print(
        f"ex1 cv degree={best_degree} rmse={rmse_poly_cv:.3f} spline+ridge rmse={rmse_spline:.3f}"
    )
    print(f"ex1 x=1.15 truth={truth_out:.2f} poly15={p15_out:.1f} spline={spline_out:.2f}")
    assert abs(rmse_linear - 0.557) < 0.01 and abs(rmse_poly15 - 1.503) < 0.01
    assert best_degree == 4 and abs(rmse_poly_cv - 0.336) < 0.01
    assert abs(rmse_spline - 0.370) < 0.01
    assert round(truth_out, 2) == 0.81 and abs(p15_out - 472) < 1
    assert abs(spline_out + 0.15) < 0.01


def sparse_problem(seed: int = 0, n: int = 150, p: int = 100):
    """Ten true signals among 100 correlated features (corr 0.5^|i-j|), noise sd 3."""
    rng = np.random.default_rng(seed)
    idx = np.arange(p)
    cov = 0.5 ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    beta = np.zeros(p)
    beta[::10] = [3, -2, 1.5, 1, -1, 2, -1.5, 1, 0.5, -0.5]

    def draw(m):
        X = rng.normal(size=(m, p)) @ chol.T
        return X, X @ beta + 3 * rng.normal(size=m)

    X_tr, y_tr = draw(n)
    X_te, y_te = draw(5000)
    return X_tr, y_tr, X_te, y_te, beta


def example_2_cv_paths() -> None:
    """OLS versus ridge, lasso and elastic net, each with its penalty picked by 5-fold CV."""
    X_tr, y_tr, X_te, y_te, beta = sparse_problem()
    alphas_ridge = np.logspace(-2, 4, 61)
    models = {
        "ols": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_ridge)),
        "lasso": make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)),
        "enet": make_pipeline(
            StandardScaler(), ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 0.95, 1.0], cv=5)
        ),
    }
    r2 = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        r2[name] = r2_score(y_te, m.predict(X_te))
    lasso = models["lasso"][-1]
    enet = models["enet"][-1]
    nz_lasso = int(np.sum(lasso.coef_ != 0))
    true_found = int(np.sum((lasso.coef_ != 0) & (beta != 0)))
    nz_enet = int(np.sum(enet.coef_ != 0))
    # The 1-SE rule: the largest alpha whose mean CV MSE is within one SE of the minimum.
    mse_mean = lasso.mse_path_.mean(axis=1)
    mse_se = lasso.mse_path_.std(axis=1) / np.sqrt(lasso.mse_path_.shape[1])
    i_min = int(np.argmin(mse_mean))
    ok = mse_mean <= mse_mean[i_min] + mse_se[i_min]
    alpha_1se = lasso.alphas_[ok].max()
    lasso_1se = make_pipeline(StandardScaler(), Lasso(alpha=alpha_1se)).fit(X_tr, y_tr)
    nz_1se = int(np.sum(lasso_1se[-1].coef_ != 0))
    r2_1se = r2_score(y_te, lasso_1se.predict(X_te))
    noise_r2 = 1 - 9 / np.var(y_te)
    print(f"ex2 best achievable test r2 about {noise_r2:.2f}")
    print("ex2 test r2 " + " ".join(f"{k}={v:.3f}" for k, v in r2.items()))
    print(f"ex2 lasso alpha={lasso.alpha_:.3f} nonzero={nz_lasso} true found={true_found}/10")
    print(f"ex2 enet l1_ratio={enet.l1_ratio_} alpha={enet.alpha_:.3f} nonzero={nz_enet}")
    print(f"ex2 1-SE alpha={alpha_1se:.3f} nonzero={nz_1se} r2={r2_1se:.3f}")
    print(f"ex2 ridge alpha={models['ridge'][-1].alpha_:.1f}")
    assert round(noise_r2, 2) == 0.73
    assert abs(r2["ols"] - 0.179) < 0.01
    assert abs(r2["ridge"] - 0.603) < 0.01
    assert abs(r2["lasso"] - 0.697) < 0.01 and abs(r2["enet"] - 0.697) < 0.01
    assert abs(lasso.alpha_ - 0.225) < 0.001 and nz_lasso == 28 and true_found == 9
    assert enet.l1_ratio_ == 1.0 and abs(enet.alpha_ - 0.225) < 0.001 and nz_enet == 28
    assert abs(alpha_1se - 0.392) < 0.001 and nz_1se == 17 and abs(r2_1se - 0.690) < 0.01
    assert abs(noise_r2 - r2["lasso"] - 0.03) < 0.01 and r2["lasso"] - r2_1se < 0.02
    assert abs(models["ridge"][-1].alpha_ - 31.6) < 0.1


def example_3_standardization() -> None:
    """A lasso penalty depends on units: record one strong feature in thousands and it vanishes."""
    rng = np.random.default_rng(3)
    n = 500
    X = rng.normal(size=(n, 3))
    y = 2 * X[:, 0] + 1 * X[:, 1] + rng.normal(size=n)
    X_units = X.copy()
    X_units[:, 0] = X[:, 0] / 1000  # same information, recorded in thousands
    raw = Lasso(alpha=0.1).fit(X_units, y)
    scaled = make_pipeline(StandardScaler(), Lasso(alpha=0.1)).fit(X_units, y)
    r2_raw = raw.score(X_units, y)
    r2_scaled = scaled.score(X_units, y)
    print(f"ex3 unscaled coef={np.round(raw.coef_, 2)} r2={r2_raw:.2f}")
    print(f"ex3 scaled   coef={np.round(scaled[-1].coef_, 2)} r2={r2_scaled:.2f}")
    assert raw.coef_[0] == 0 and np.allclose(raw.coef_, [0, 0.88, 0], rtol=0, atol=0.01)
    assert abs(r2_raw - 0.16) < 0.01 and abs(r2_scaled - 0.81) < 0.01
    assert np.allclose(scaled[-1].coef_, [1.83, 0.92, 0], rtol=0, atol=0.01)


def example_4_lasso_instability(n_boot: int = 200) -> None:
    """Two near-duplicate features: lasso picks one at random, elastic net keeps both."""
    rng = np.random.default_rng(4)
    n = 100
    z = rng.normal(size=n)
    x1 = z + 0.07 * rng.normal(size=n)
    x2 = z + 0.07 * rng.normal(size=n)
    x3 = rng.normal(size=n)
    X = np.column_stack([x1, x2, x3])
    y = x1 + x2 + rng.normal(size=n)
    corr = np.corrcoef(x1, x2)[0, 1]
    lasso_only_one = enet_both = 0
    lasso_c1 = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        Xs = StandardScaler().fit_transform(X[i])
        c_l = Lasso(alpha=0.3).fit(Xs, y[i]).coef_
        c_e = ElasticNet(alpha=0.3, l1_ratio=0.2).fit(Xs, y[i]).coef_
        lasso_only_one += int((c_l[0] == 0) != (c_l[1] == 0))
        enet_both += int(c_e[0] != 0 and c_e[1] != 0)
        lasso_c1.append(c_l[0])
    frac_one = lasso_only_one / n_boot
    frac_enet = enet_both / n_boot
    sd_c1 = float(np.std(lasso_c1))
    mean_c1 = float(np.mean(lasso_c1))
    print(f"ex4 corr(x1,x2)={corr:.3f} lasso keeps exactly one in {frac_one:.0%} of bootstraps")
    print(f"ex4 elastic net keeps both in {frac_enet:.0%}")
    print(f"ex4 lasso coef on x1 mean={mean_c1:.2f} sd={sd_c1:.2f}")
    assert abs(corr - 0.995) < 0.001
    assert abs(frac_one - 0.34) < 0.03
    assert frac_enet == 1.0
    assert abs(sd_c1 - 0.65) < 0.02
    assert abs(mean_c1 - 0.8) < 0.03 and sd_c1 > 0.75 * mean_c1


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.linear_model import enet_path, lasso_path

    X_tr, y_tr, *_, beta = sparse_problem()
    Xs = StandardScaler().fit_transform(X_tr)
    yc = y_tr - y_tr.mean()
    alphas_l, coefs_l, _ = lasso_path(Xs, yc, alphas=100)
    ridge_alphas = np.logspace(-1, 5, 100)
    coefs_r = np.array([Ridge(alpha=a).fit(Xs, yc).coef_ for a in ridge_alphas]).T
    alphas_e, coefs_e, _ = enet_path(Xs, yc, l1_ratio=0.5, alphas=100)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, al, co, title in [
        (ax[0], ridge_alphas, coefs_r, "Ridge"),
        (ax[1], alphas_l, coefs_l, "Lasso"),
        (ax[2], alphas_e, coefs_e, "Elastic net (l1_ratio=0.5)"),
    ]:
        for j in range(co.shape[0]):
            color = "C0" if beta[j] != 0 else "0.75"
            a.plot(al, co[j], color=color, lw=1.2 if beta[j] != 0 else 0.6)
        a.set_xscale("log")
        a.invert_xaxis()
        a.set(title=title, xlabel="penalty alpha (strong to weak)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("coefficient (standardized x)")
    fig.suptitle("Coefficient paths: blue = 10 true signals, grey = 90 noise features")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_basis_expansions()
    example_2_cv_paths()
    example_3_standardization()
    example_4_lasso_instability()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "regularization-paths.png")
