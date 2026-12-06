"""Numbers quoted in 07-Bagging-and-Random-Forests.md.

Run from this folder: python bagging_and_random_forests.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor


def example_1_variance_formula(n_sets: int = 40, B: int = 50) -> None:
    """Measure sigma^2 and rho across training sets and check rho s2 + (1 - rho) s2 / B."""
    X_te, f_te = make_friedman1(200, noise=0.0, random_state=999)
    results = {}
    for name, m_feat in (("bagging", 1.0), ("forest", 0.33)):
        tree0, tree1, ens = [], [], []
        for s in range(n_sets):
            X, y = make_friedman1(300, noise=1.0, random_state=s)
            rf = RandomForestRegressor(n_estimators=B, max_features=m_feat, random_state=s).fit(
                X, y
            )
            tree0.append(rf.estimators_[0].predict(X_te))
            tree1.append(rf.estimators_[1].predict(X_te))
            ens.append(rf.predict(X_te))
        tree0, tree1, ens = map(np.array, (tree0, tree1, ens))
        s2 = tree0.var(0).mean()
        rho = np.mean([np.corrcoef(tree0[:, j], tree1[:, j])[0, 1] for j in range(len(f_te))])
        predicted = rho * s2 + (1 - rho) * s2 / B
        measured = ens.var(0).mean()
        mse_tree = ((tree0 - f_te) ** 2).mean()
        mse_ens = ((ens - f_te) ** 2).mean()
        results[name] = (s2, rho, predicted, measured, mse_tree, mse_ens)
        print(
            f"ex1 {name:7s} tree var={s2:.2f} rho={rho:.2f} formula={predicted:.2f} "
            f"measured={measured:.2f} | mse: one tree={mse_tree:.2f} ensemble={mse_ens:.2f}"
        )
    bag, forest = results["bagging"], results["forest"]
    # Tree fits move slightly across platforms: variances and MSEs within 2 percent,
    # rho within 0.015, the small formula and measured variances within 0.04.
    assert abs(bag[2] - bag[3]) / bag[3] < 0.15 and abs(forest[2] - forest[3]) / forest[3] < 0.05
    assert np.allclose([bag[0], forest[0]], [9.33, 14.32], rtol=0.02)
    assert np.allclose([bag[1], forest[1]], [0.09, 0.04], atol=0.015)
    assert forest[1] < 0.6 * bag[1]  # feature subsets roughly halve rho
    assert np.allclose([bag[2], bag[3], forest[2], forest[3]], [1.03, 1.16, 0.80, 0.80], atol=0.04)
    assert 7 < bag[0] / bag[3] < 9 and 16 < forest[0] / forest[3] < 20  # variance cut factors
    assert np.allclose([bag[4], bag[5]], [13.32, 5.01], rtol=0.02)
    assert np.allclose([forest[4], forest[5]], [19.25, 5.60], rtol=0.02)
    assert forest[5] > bag[5] + 0.3  # on this problem the forest loses to bagging


def example_2_oob_vs_cv(n: int = 3000) -> None:
    """The OOB estimate tracks 5-fold CV and the held-out test score, for free."""
    X, y = make_classification(
        n_samples=n, n_features=20, n_informative=6, flip_y=0.05, random_state=0
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    cv = cross_val_score(
        RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        X_tr,
        y_tr,
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
    )
    m = len(X_tr)
    closed_form = (1 - 1 / m) ** m
    in_bag = np.array([np.bincount(idx, minlength=m) > 0 for idx in rf.estimators_samples_])
    oob_share = float(np.mean(~in_bag))
    print(
        f"ex2 rows={m} (1-1/n)^n={closed_form:.4f} 1/e={1 / np.e:.4f}"
        f" share of rows out of bag per tree={oob_share:.4f}"
        f" trees scoring each row={oob_share * len(in_bag):.1f} of {len(in_bag)}"
    )
    assert m == 2100 and round(closed_form, 3) == round(1 / np.e, 3) == 0.368
    assert round(oob_share, 3) == 0.368 and round(oob_share * len(in_bag)) == 110
    test = rf.score(X_te, y_te)
    print(f"ex2 oob={rf.oob_score_:.3f} cv={cv.mean():.3f} (sd {cv.std():.3f}) test={test:.3f}")
    scores = [rf.oob_score_, cv.mean(), test]
    assert np.allclose(scores, [0.891, 0.888, 0.880], atol=0.01) and abs(cv.std() - 0.014) < 0.005
    assert max(scores) - min(scores) < 0.02  # OOB, CV and test agree


def example_3_number_of_trees() -> None:
    """More trees never hurt: test error falls then flattens."""
    X, y = make_friedman1(1500, noise=1.0, random_state=1)
    X_tr, X_te, y_tr, y_te = X[:500], X[500:], y[:500], y[500:]
    rf = RandomForestRegressor(warm_start=True, max_features=0.33, random_state=0)
    out = {}
    for B in (1, 5, 25, 100, 400):
        rf.set_params(n_estimators=B).fit(X_tr, y_tr)
        out[B] = mean_squared_error(y_te, rf.predict(X_te))
    print("ex3 test mse by trees: " + ", ".join(f"{b}: {v:.2f}" for b, v in out.items()))
    mse = list(out.values())
    assert np.allclose(mse, [16.10, 8.81, 6.26, 5.99, 5.85], rtol=0.03)
    assert np.all(np.diff(mse) < 0)  # never turns back up


def example_4_max_features_and_extra_trees() -> None:
    """max_features trades tree strength for decorrelation; extra trees randomize thresholds too."""
    X, y = make_friedman1(1500, noise=1.0, random_state=2)
    X_tr, X_te, y_tr, y_te = X[:500], X[500:], y[:500], y[500:]
    out = {}
    for m in (1, 3, 5, 10):
        rf = RandomForestRegressor(300, max_features=m, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
        out[f"rf m={m}"] = mean_squared_error(y_te, rf.predict(X_te))
    et = ExtraTreesRegressor(300, max_features=1.0, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
    out["extra trees m=10"] = mean_squared_error(y_te, et.predict(X_te))
    for k, v in out.items():
        print(f"ex4 {k:16s} test mse={v:.2f}")
    mse = list(out.values())
    assert np.allclose(mse, [8.96, 5.23, 4.87, 4.97, 4.41], rtol=0.03)
    assert out["rf m=1"] > 1.5 * max(mse[1:])  # m = 1 collapses
    assert abs(out["rf m=5"] - out["rf m=10"]) < 0.3  # moderate m about as good as bagging
    assert out["extra trees m=10"] < min(mse[:4]) - 0.2


def example_5_bagging_a_stable_learner() -> None:
    """Bagging a linear regression barely changes it; bagging a deep tree helps a lot."""
    X, y = make_friedman1(1500, noise=1.0, random_state=3)
    X_tr, X_te, y_tr, y_te = X[:500], X[500:], y[:500], y[500:]
    lin = mean_squared_error(y_te, LinearRegression().fit(X_tr, y_tr).predict(X_te))
    bag_lin = BaggingRegressor(LinearRegression(), n_estimators=200, random_state=0)
    lin_b = mean_squared_error(y_te, bag_lin.fit(X_tr, y_tr).predict(X_te))
    single_tree = DecisionTreeRegressor(random_state=0).fit(X_tr, y_tr)
    tree = mean_squared_error(y_te, single_tree.predict(X_te))
    bag_tree = BaggingRegressor(DecisionTreeRegressor(), n_estimators=200, random_state=0)
    tree_b = mean_squared_error(y_te, bag_tree.fit(X_tr, y_tr).predict(X_te))
    print(f"ex5 linear: single={lin:.2f} bagged={lin_b:.2f}")
    print(f"ex5 tree: single={tree:.2f} bagged={tree_b:.2f}")
    assert abs(lin - 6.99) < 0.07 and abs(lin_b - lin) < 0.02  # bagging changes nothing
    assert np.allclose([tree, tree_b], [10.60, 4.36], rtol=0.03) and tree_b < 0.5 * tree


if __name__ == "__main__":
    example_1_variance_formula()
    example_2_oob_vs_cv()
    example_3_number_of_trees()
    example_4_max_features_and_extra_trees()
    example_5_bagging_a_stable_learner()
