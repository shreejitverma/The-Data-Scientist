"""Numbers quoted in 06-Decision-Trees.md.

Run from this folder: python decision_trees.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

CV = StratifiedKFold(5, shuffle=True, random_state=0)


def entropy(counts) -> float:
    p = np.asarray(counts, float) / np.sum(counts)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def example_1_information_gain() -> None:
    """Entropy version of the QP Gini example: 6 up / 4 down, split A (4,0)|(2,4), B (3,1)|(3,3)."""
    parent = entropy([6, 4])

    def weighted(left, right):
        n = sum(left) + sum(right)
        return sum(left) / n * entropy(left) + sum(right) / n * entropy(right)

    ig_a = parent - weighted([4, 0], [2, 4])
    ig_b = parent - weighted([3, 1], [3, 3])
    print(f"ex1 parent entropy={parent:.3f} bits; gain A={ig_a:.3f} gain B={ig_b:.3f}")
    assert round(parent, 3) == 0.971 and round(ig_a, 3) == 0.420 and round(ig_b, 3) == 0.046
    assert round(entropy([2, 4]), 3) == 0.918 and round(entropy([3, 1]), 3) == 0.811
    assert round(weighted([4, 0], [2, 4]), 3) == 0.551
    assert round(weighted([3, 1], [3, 3]), 3) == 0.925


def example_2_regression_split() -> None:
    """Brute-force the best squared-error split on eight points and match sklearn's stump."""
    x = np.arange(1, 9, dtype=float)
    y = np.array([5, 6, 5, 7, 15, 16, 14, 17], dtype=float)
    total_sse = float(((y - y.mean()) ** 2).sum())
    best = None
    for t in (x[:-1] + x[1:]) / 2:
        left, right = y[x <= t], y[x > t]
        sse = float(((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum())
        if best is None or sse < best[1]:
            best = (
                t,
                sse,
                left.mean(),
                right.mean(),
                float(((left - left.mean()) ** 2).sum()),
                float(((right - right.mean()) ** 2).sum()),
            )
    stump = DecisionTreeRegressor(max_depth=1).fit(x.reshape(-1, 1), y)
    t_sk = stump.tree_.threshold[0]
    print(f"ex2 root SSE={total_sse:.2f}; best split x<={best[0]} SSE={best[1]:.2f}")
    print(f"ex2 leaf means {best[2]:.2f} and {best[3]:.2f}; leaf SSEs {best[4]} and {best[5]}")
    print(f"ex2 sklearn threshold={t_sk}")
    assert y.mean() == 10.625
    assert round(total_sse, 2) == 197.88 and best[0] == 4.5 and best[1] == 7.75
    assert best[2] == 5.75 and best[3] == 15.5 and t_sk == 4.5
    assert best[4] == 2.75 and best[5] == 5.0


def example_3_cost_complexity_pruning() -> None:
    """Grow a full tree, then choose ccp_alpha by 5-fold CV along the pruning path."""
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    full = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
    path = full.cost_complexity_pruning_path(X_tr, y_tr)
    alphas = path.ccp_alphas[:-1]  # the last alpha prunes to the root
    grid = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": alphas}, cv=CV).fit(
        X_tr, y_tr
    )
    pruned = grid.best_estimator_
    print(f"ex3 pruning path has {len(path.ccp_alphas)} alphas; CV compares {len(alphas)}")
    print(
        f"ex3 full tree: leaves={full.get_n_leaves()} depth={full.get_depth()} "
        f"train={full.score(X_tr, y_tr):.3f} test={full.score(X_te, y_te):.3f}"
    )
    print(
        f"ex3 pruned alpha={grid.best_params_['ccp_alpha']:.4f}: leaves={pruned.get_n_leaves()} "
        f"depth={pruned.get_depth()} train={pruned.score(X_tr, y_tr):.3f} "
        f"test={pruned.score(X_te, y_te):.3f}"
    )
    names = list(load_breast_cancer().feature_names)
    print(export_text(pruned, feature_names=names))
    t = pruned.tree_
    rules = [
        (names[f], round(float(th), 2))
        for f, th in zip(t.feature, t.threshold, strict=True)
        if f >= 0
    ]
    leaf_classes = [int(np.argmax(v)) for v, f in zip(t.value, t.feature, strict=True) if f < 0]
    cv_full = cross_val_score(DecisionTreeClassifier(random_state=0), X_tr, y_tr, cv=CV).mean()
    print(f"ex3 5-fold cv accuracy full={cv_full:.3f} pruned={grid.best_score_:.3f}")
    assert len(path.ccp_alphas) == 12 and len(alphas) == 11 and full.score(X_tr, y_tr) == 1.0
    assert full.get_n_leaves() == 16 and full.get_depth() == 6
    assert abs(full.score(X_te, y_te) - 0.906) < 0.01
    assert abs(grid.best_params_["ccp_alpha"] - 0.0196) < 1e-4
    assert pruned.get_n_leaves() == 4 and pruned.get_depth() == 3
    assert rules == [
        ("worst perimeter", 106.10),
        ("worst perimeter", 115.35),
        ("mean texture", 19.48),
    ]
    assert leaf_classes == [1, 1, 0, 0]
    assert abs(pruned.score(X_tr, y_tr) - 0.962) < 0.01
    assert abs(pruned.score(X_te, y_te) - 0.901) < 0.01
    assert abs(cv_full - 0.917) < 0.01 and abs(grid.best_score_ - 0.925) < 0.01


def example_4_instability(n_boot: int = 200) -> None:
    """Bootstrap the breast-cancer data: which feature does the root split use?"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    rng = np.random.default_rng(0)
    roots = Counter()
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[i], y[i])
        roots[data.feature_names[t.tree_.feature[0]]] += 1
    top = roots.most_common(3)
    X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.5, stratify=y, random_state=1)
    t_a = DecisionTreeClassifier(random_state=0).fit(X_a, y_a)
    t_b = DecisionTreeClassifier(random_state=0).fit(X_b, y_b)
    disagree = float(np.mean(t_a.predict(X) != t_b.predict(X)))
    print(f"ex4 root feature over {n_boot} bootstraps: {top}, distinct={len(roots)}")
    print(f"ex4 two full trees on disjoint halves disagree on {disagree:.1%} of all rows")
    assert len(roots) == 5 and top[0][0] == "worst perimeter"
    ref = {"worst perimeter": 79, "worst concave points": 36, "worst radius": 33}
    assert all(abs(roots[k] - v) <= 5 for k, v in ref.items())
    assert abs(disagree - 0.058) < 0.01


def example_5_missing_values(n: int = 4000) -> None:
    """Missingness that carries signal: native NaN splits versus mean imputation."""
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n) > 0).astype(int)
    miss = rng.random(n) < np.where(y == 1, 0.4, 0.05)  # positives hide x1 far more often
    X = np.column_stack([x1, x2])
    X[miss, 0] = np.nan
    tree = DecisionTreeClassifier(max_depth=5, random_state=0)
    native = cross_val_score(tree, X, y, cv=CV).mean()
    mean_imp = cross_val_score(make_pipeline(SimpleImputer(), tree), X, y, cv=CV).mean()
    indicator = cross_val_score(
        make_pipeline(SimpleImputer(add_indicator=True), tree), X, y, cv=CV
    ).mean()
    print(f"ex5 missing share={miss.mean():.3f}")
    print(f"ex5 cv accuracy native NaN={native:.3f} mean-impute={mean_imp:.3f}")
    print(f"ex5 cv accuracy mean-impute + indicator={indicator:.3f}")
    assert round(miss.mean(), 3) == 0.245
    assert abs(native - 0.863) < 0.01 and abs(mean_imp - 0.854) < 0.01
    assert abs(indicator - 0.854) < 0.01
    assert native > mean_imp + 0.005 and abs(indicator - mean_imp) < 0.005


def example_6_extrapolation() -> None:
    """A regression tree on y = 2x over [0, 10] predicts a constant beyond 10."""
    x = np.linspace(0, 10, 101).reshape(-1, 1)
    tree = DecisionTreeRegressor(max_depth=4).fit(x, 2 * x[:, 0])
    pred = tree.predict([[10.0], [20.0], [100.0]])
    print(f"ex6 predictions at x=10, 20, 100: {np.round(pred, 2)} (truth 20, 40, 200)")
    assert np.allclose(pred, pred[0]) and abs(pred[0] - 19.4) < 0.01


if __name__ == "__main__":
    example_1_information_gain()
    example_2_regression_split()
    example_3_cost_complexity_pruning()
    example_4_instability()
    example_5_missing_values()
    example_6_extrapolation()
