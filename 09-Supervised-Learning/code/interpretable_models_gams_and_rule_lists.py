"""Numbers quoted in 10-Interpretable-Models-GAMs-and-Rule-Lists.md.

Run from this folder: python interpretable_models_gams_and_rule_lists.py [--figures]
pygam and interpret (EBM) are not installed; the note shows them as labeled snippets only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

HGB = dict(max_iter=2000, early_stopping=True, n_iter_no_change=30, random_state=0)
TRUE_SHAPES = {
    0: lambda x: np.sin(2 * x),
    1: lambda x: 0.5 * x**2 - 0.5,
    2: lambda x: np.where(x > 0.5, 1.0, -0.3),
    3: lambda x: 0.8 * x,
}


def additive_data(n: int, seed: int, interaction: float = 0.5):
    """y = sum of four shape functions + interaction * x4 * x5 + noise; x6, x7 are pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    y = sum(f(X[:, j]) for j, f in TRUE_SHAPES.items())
    y = y + interaction * X[:, 4] * X[:, 5] + 0.5 * rng.normal(size=n)
    return X, y


def mini_ebm(X, y, rounds: int = 300, lr: float = 0.1, leaves: int = 4):
    """Cyclic boosting, one feature at a time: the core idea of an explainable boosting machine."""
    p = X.shape[1]
    intercept = y.mean()
    resid = y - intercept
    shapes: list[list[DecisionTreeRegressor]] = [[] for _ in range(p)]
    for _ in range(rounds):
        for j in range(p):
            t = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=20)
            t.fit(X[:, [j]], resid)
            resid -= lr * t.predict(X[:, [j]])
            shapes[j].append(t)

    def shape(j: int, x: np.ndarray) -> np.ndarray:
        return lr * sum(t.predict(x.reshape(-1, 1)) for t in shapes[j])

    def predict(Xn: np.ndarray) -> np.ndarray:
        return intercept + sum(shape(j, Xn[:, j]) for j in range(p))

    return predict, shape


def example_1_gam_vs_black_box() -> None:
    X_tr, y_tr = additive_data(3000, seed=0)
    X_te, y_te = additive_data(10_000, seed=1)
    noise_ceiling = 1 - 0.25 / y_te.var()
    models = {
        "linear": LinearRegression(),
        "spline GAM (ridge)": make_pipeline(
            SplineTransformer(n_knots=10), RidgeCV(np.logspace(-3, 3, 13))
        ),
        "boosted GAM (no interactions)": HistGradientBoostingRegressor(
            interaction_cst="no_interactions", **HGB
        ),
        "GA2M (x4 by x5 allowed)": HistGradientBoostingRegressor(
            interaction_cst=[[0], [1], [2], [3], [4, 5], [6], [7]], **HGB
        ),
        "boosting, all interactions": HistGradientBoostingRegressor(**HGB),
    }
    r2 = {k: r2_score(y_te, m.fit(X_tr, y_tr).predict(X_te)) for k, m in models.items()}
    predict, _ = mini_ebm(X_tr, y_tr)
    r2["mini-EBM (cyclic stumps)"] = r2_score(y_te, predict(X_te))
    print(f"ex1 noise ceiling r2={noise_ceiling:.3f}")
    for k, v in r2.items():
        print(f"ex1 {k:30s} test r2={v:.3f}")
    assert round(noise_ceiling, 3) == 0.899
    ref = [0.360, 0.774, 0.750, 0.849, 0.844, 0.751]
    assert np.allclose(list(r2.values()), ref, rtol=0, atol=0.01)


def example_2_shape_recovery() -> None:
    """The fitted shape functions of an additive model are its explanation."""
    X_tr, y_tr = additive_data(3000, seed=0)
    X_te, _ = additive_data(10_000, seed=1)
    _, shape = mini_ebm(X_tr, y_tr)
    gam = make_pipeline(SplineTransformer(n_knots=10), RidgeCV(np.logspace(-3, 3, 13)))
    gam.fit(X_tr, y_tr)
    out = {}
    for j, f in TRUE_SHAPES.items():
        x = X_te[:, j]
        truth = f(x) - f(x).mean()
        e = shape(j, x)
        Z = np.zeros((len(x), 8))
        Z[:, j] = x
        g = gam.predict(Z)
        rmse_e = np.sqrt(np.mean((e - e.mean() - truth) ** 2))
        rmse_g = np.sqrt(np.mean((g - g.mean() - truth) ** 2))
        print(f"ex2 x{j}: shape rmse vs truth mini-EBM={rmse_e:.3f} spline GAM={rmse_g:.3f}")
        out[j] = (rmse_e, rmse_g)
    ebm, spline = np.array(list(out.values())).T
    assert np.allclose(ebm, [0.128, 0.165, 0.121, 0.126], rtol=0, atol=0.005)
    assert np.allclose(spline, [0.053, 0.067, 0.223, 0.034], rtol=0, atol=0.001)


def example_3_scorecard() -> None:
    """Points to double the odds (PDO) scaling, and a two-feature binned scorecard."""
    pdo, base_score, base_odds = 20, 600, 50
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    print(f"ex3 factor={factor:.3f} offset={offset:.2f}")
    assert round(factor, 3) == 28.854 and round(offset, 2) == 487.12
    scores = {odds: offset + factor * np.log(odds) for odds in (50, 100, 25)}
    for odds, s in scores.items():
        print(f"ex3 odds {odds}:1 -> score {s:.1f}")
    assert np.allclose(list(scores.values()), [600, 620, 580])

    rng = np.random.default_rng(7)
    n = 20_000
    util = rng.beta(2, 3, n)  # credit utilization in [0, 1]
    age = rng.uniform(21, 70, n)
    logit_bad = -3.0 + 3.0 * util**2 - 0.03 * (age - 40)
    bad = (rng.random(n) < 1 / (1 + np.exp(-logit_bad))).astype(int)
    X = np.column_stack([util, age])
    kbins = KBinsDiscretizer(
        n_bins=4,
        encode="ordinal",
        strategy="quantile",
        quantile_method="averaged_inverted_cdf",
    )
    binner = make_pipeline(kbins, OneHotEncoder(drop="first", sparse_output=False))
    Z = binner.fit_transform(X)
    lr = LogisticRegression(C=10.0, tol=1e-8, max_iter=1000).fit(Z, bad)
    w = -lr.coef_[0]  # sign flip: points reward good odds
    base_points = offset + factor * (-lr.intercept_[0])
    raw_points = factor * w
    points = np.round(raw_points).astype(int)
    edges = [np.round(e, 2) for e in kbins.bin_edges_]
    print(f"ex3 base points={base_points:.1f} solver iterations={lr.n_iter_[0]}")
    print(f"ex3 raw points={np.round(raw_points, 2).tolist()}")
    print(f"ex3 utilization edges={edges[0].tolist()} points={[0, *points[:3].tolist()]}")
    print(f"ex3 age edges={edges[1].tolist()} points={[0, *points[3:].tolist()]}")
    applicant = np.array([[0.75, 30.0]])
    za = binner.transform(applicant)[0]
    score = base_points + factor * (za @ w)
    p_bad = lr.predict_proba(binner.transform(applicant))[0, 1]
    implied = 1 / (1 + np.exp((score - offset) / factor))
    print(
        f"ex3 applicant util=0.75 age=30: score={score:.1f} p_bad={p_bad:.4f} implied={implied:.4f}"
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    auc_card = cross_val_score(make_pipeline(binner, lr), X, bad, cv=cv, scoring="roc_auc").mean()
    auc_gbm = cross_val_score(
        HistGradientBoostingClassifier(random_state=0), X, bad, cv=cv, scoring="roc_auc"
    ).mean()
    print(f"ex3 cv auc scorecard={auc_card:.4f} boosting={auc_gbm:.4f}")
    assert abs(base_points - 559.23) < 0.05
    assert np.allclose(raw_points, [-6.86, -12.41, -39.19, 10.65, 22.30, 33.67], rtol=0, atol=0.05)
    assert points.tolist() == [-7, -12, -39, 11, 22, 34]
    assert edges[0].tolist() == [0.01, 0.24, 0.39, 0.55, 0.96]
    assert np.round(kbins.bin_edges_[1], 1).tolist() == [21.0, 33.3, 45.7, 57.8, 70.0]
    assert abs(score - 520.04) < 0.05 and abs(p_bad - 0.2422) < 1e-3 and np.isclose(implied, p_bad)
    # The printed card uses whole points: rounded base plus the points of the applicant's bins.
    card = int(round(base_points)) + int(points[np.flatnonzero(za)].sum())
    card_p = 1 / (1 + np.exp((card - offset) / factor))
    print(f"ex3 integer card score={card} implied p_bad={card_p:.4f}")
    assert card == 520 and round(card_p, 3) == 0.242
    assert abs(auc_card - 0.687) < 0.01 and abs(auc_gbm - 0.684) < 0.01
    assert abs(auc_card - auc_gbm) < 0.01


def example_4_small_rules() -> None:
    """How much accuracy do tiny rule models give up on the breast-cancer data?"""
    X, y = load_breast_cancer(return_X_y=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    models = {
        "depth-1 tree": DecisionTreeClassifier(max_depth=1, random_state=0),
        "depth-2 tree": DecisionTreeClassifier(max_depth=2, random_state=0),
        "depth-3 tree": DecisionTreeClassifier(max_depth=3, random_state=0),
        "sparse logistic (L1)": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, l1_ratio=1.0, solver="liblinear", random_state=0),
        ),
        "gradient boosting": HistGradientBoostingClassifier(random_state=0),
    }
    accs = []
    for k, m in models.items():
        acc = cross_val_score(m, X, y, cv=cv).mean()
        extra = ""
        if "sparse" in k:
            extra = f" nonzero={int(np.sum(m.fit(X, y)[-1].coef_ != 0))}"
        elif "tree" in k:
            extra = f" leaves on the full data={m.fit(X, y).get_n_leaves()}"
        print(f"ex4 {k:24s} cv accuracy={acc:.3f}{extra}")
        accs.append(acc)
    assert np.allclose(accs, [0.896, 0.917, 0.930, 0.965, 0.970], rtol=0, atol=0.01)
    assert int(np.sum(models["sparse logistic (L1)"][-1].coef_ != 0)) == 7
    assert [models[f"depth-{d} tree"].get_n_leaves() for d in (1, 2, 3)] == [2, 4, 8]


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X_tr, y_tr = additive_data(3000, seed=0)
    _, shape = mini_ebm(X_tr, y_tr)
    gam = make_pipeline(SplineTransformer(n_knots=10), RidgeCV(np.logspace(-3, 3, 13))).fit(
        X_tr, y_tr
    )
    grid = np.linspace(-2, 2, 161)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, (j, f) in zip(ax, TRUE_SHAPES.items(), strict=True):
        truth = f(grid) - f(grid).mean()
        e = shape(j, grid)
        Z = np.zeros((len(grid), 8))
        Z[:, j] = grid
        g = gam.predict(Z)
        a.plot(grid, truth, color="k", lw=2, label="true shape")
        a.plot(grid, g - g.mean(), color="C0", label="spline GAM")
        a.plot(grid, e - e.mean(), color="C1", label="mini-EBM")
        a.set(title=f"x{j}", xlabel=f"x{j}")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("contribution to prediction")
    ax[0].legend(fontsize=8)
    fig.suptitle("Additive models explain themselves: one shape function per feature")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        example_1_gam_vs_black_box()
        example_2_shape_recovery()
        example_3_scorecard()
        example_4_small_rules()
        if "--figures" in sys.argv:
            figure(Path(__file__).resolve().parents[1] / "assets" / "gam-shape-functions.png")
