"""Numbers quoted in 07-Feature-Selection.md.

Run from this folder: python feature_selection.py

Data: 50 standard-normal features and a binary label from a known logistic model.
x0..x3 act linearly, x4 acts only through x4**2 (a U-shape), x5 is a noisy proxy of x0,
and x6..x49 are pure noise.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    SequentialFeatureSelector,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

LINEAR = {0, 1, 2, 3}
U_SHAPED = 4
PROXY = 5
CV = StratifiedKFold(5, shuffle=True, random_state=0)


def data(n: int = 800, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 50))
    X[:, PROXY] = X[:, 0] + rng.normal(0, 0.3, n)
    logit = 1.5 * X[:, 0] - 1.2 * X[:, 1] + 1.0 * X[:, 2] + 0.8 * X[:, 3] + 1.2 * (X[:, 4] ** 2 - 1)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def summary(selected) -> dict[str, int | bool]:
    s = {int(i) for i in selected}
    return {
        "linear": len(s & LINEAR),
        "u": U_SHAPED in s,
        "proxy": PROXY in s,
        "noise": len({i for i in s if i > PROXY}),
    }


def fmt(d: dict) -> str:
    return f"linear={d['linear']}/4 u-shaped={d['u']} proxy={d['proxy']} noise={d['noise']}"


def example_1_filters() -> dict:
    X, y = data()
    Xv = np.c_[X, np.zeros(len(X)), (np.arange(len(X)) == 0).astype(float)]
    kept = int(VarianceThreshold(threshold=0.01).fit(Xv).get_support().sum())
    print(f"ex1 variance filter keeps {kept} of {Xv.shape[1]} columns")
    out: dict = {"variance_kept": kept}
    scores = {
        "anova_f": f_classif(X, y)[0],
        "mutual_info": mutual_info_classif(X, y, random_state=0),
        "chi2": chi2(MinMaxScaler().fit_transform(X), y)[0],  # chi2 needs non-negative X
    }
    for name, sc in scores.items():
        out[name] = summary(np.argsort(-sc)[:6])
        rank_u = int(np.flatnonzero(np.argsort(-sc) == U_SHAPED)[0]) + 1
        out[name]["rank_u"] = rank_u
        print(f"ex1 {name:11s} top 6: {fmt(out[name])}; x4 ranked {rank_u}")
    return out


def example_2_wrappers() -> dict:
    X, y = data()
    rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=6, step=1)
    rfe.fit(StandardScaler().fit_transform(X), y)
    sfs = SequentialFeatureSelector(
        LogisticRegression(max_iter=1000),
        n_features_to_select=6,
        direction="forward",
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
    ).fit(StandardScaler().fit_transform(X), y)  # scaling has no labels to leak
    out = {
        "rfe": summary(np.flatnonzero(rfe.support_)),
        "forward": summary(np.flatnonzero(sfs.get_support())),
    }
    for k, v in out.items():
        print(f"ex2 {k:8s} 6 features: {fmt(v)}")
    return out


def example_3_embedded() -> dict:
    X, y = data()
    Xs = StandardScaler().fit_transform(X)
    l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05, random_state=0).fit(Xs, y)
    nz = np.flatnonzero(l1.coef_[0])
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X, y)
    rf_top = np.argsort(-rf.feature_importances_)[:6]
    out = {"l1_count": len(nz), "l1": summary(nz), "rf": summary(rf_top)}
    print(f"ex3 L1 logistic (C=0.05) keeps {len(nz)}: {fmt(out['l1'])}")
    print(f"ex3 random forest MDI top 6: {fmt(out['rf'])}")
    return out


def example_4_stability_selection() -> dict:
    """Refit L1-logistic on 100 half-samples and count how often each feature survives."""
    X, y = data()
    rng = np.random.default_rng(0)
    counts = np.zeros(X.shape[1])
    for _ in range(100):
        idx = rng.choice(len(X), len(X) // 2, replace=False)
        Xs = StandardScaler().fit_transform(X[idx])
        coef = (
            LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05, random_state=0)
            .fit(Xs, y[idx])
            .coef_
        )
        counts += coef[0] != 0
    freq = counts / 100
    stable = np.flatnonzero(freq >= 0.8).tolist()
    print(f"ex4 selection frequency x0..x5={np.round(freq[:6], 2).tolist()}")
    print(f"ex4 stable set (>=80%)={stable} max noise frequency={freq[6:].max():.2f}")
    return {"freq": freq, "stable": stable, "noise_max": float(freq[6:].max())}


def example_5_selection_inside_cv() -> tuple[float, float, float]:
    X, y = data()
    lr = LogisticRegression(max_iter=1000)
    all50 = cross_val_score(make_pipeline(StandardScaler(), lr), X, y, cv=CV).mean()
    inside = cross_val_score(
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=6), lr), X, y, cv=CV
    ).mean()
    oracle = cross_val_score(make_pipeline(StandardScaler(), lr), X[:, :4], y, cv=CV).mean()
    print(f"ex5 CV accuracy all 50={all50:.3f} top-6 by F inside CV={inside:.3f}")
    print(f"ex5 oracle x0..x3 only={oracle:.3f}")
    return float(all50), float(inside), float(oracle)


def example_6_correlated_importance() -> dict[str, float]:
    """The proxy x5 shares x0's credit: permutation importance of x0 shrinks."""
    X, y = data(n=3_000)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    without = [i for i in range(50) if i != PROXY]
    rf_a = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=0, n_jobs=1)
    rf_a.fit(X_tr[:, without], y_tr)
    rf_b = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=0, n_jobs=1)
    rf_b.fit(X_tr, y_tr)
    pi_a = permutation_importance(rf_a, X_te[:, without], y_te, n_repeats=5, random_state=0)
    pi_b = permutation_importance(rf_b, X_te, y_te, n_repeats=5, random_state=0)
    out = {
        "pi_x0_alone": float(pi_a.importances_mean[0]),
        "pi_x0_with_proxy": float(pi_b.importances_mean[0]),
        "pi_proxy": float(pi_b.importances_mean[PROXY]),
        "acc_a": float(rf_a.score(X_te[:, without], y_te)),
        "acc_b": float(rf_b.score(X_te, y_te)),
    }
    print(
        f"ex6 permutation importance of x0 without proxy={out['pi_x0_alone']:.3f}; "
        f"with proxy x0={out['pi_x0_with_proxy']:.3f} proxy={out['pi_proxy']:.3f}"
    )
    print(f"ex6 test accuracy without proxy={out['acc_a']:.3f} with proxy={out['acc_b']:.3f}")
    return out


if __name__ == "__main__":
    e1 = example_1_filters()
    e2 = example_2_wrappers()
    e3 = example_3_embedded()
    e4 = example_4_stability_selection()
    e5 = example_5_selection_inside_cv()
    e6 = example_6_correlated_importance()

    def t(d: dict) -> tuple:
        return (d["linear"], d["u"], d["proxy"], d["noise"])

    assert e1["variance_kept"] == 50
    assert t(e1["anova_f"]) == (4, False, True, 1) and e1["anova_f"]["rank_u"] == 47
    assert t(e1["mutual_info"]) == (2, True, True, 2) and e1["mutual_info"]["rank_u"] == 1
    assert t(e1["chi2"]) == (4, False, True, 1) and e1["chi2"]["rank_u"] == 47
    assert t(e2["rfe"]) == (4, False, False, 2) and t(e2["forward"]) == (4, False, False, 2)
    assert e3["l1_count"] == 6 and t(e3["l1"]) == (4, False, False, 2)
    assert t(e3["rf"]) == (4, True, True, 0)
    # Stability frequencies, CV accuracies and permutation importances come from solvers and
    # forests whose last digits differ across platforms: assert within a tolerance.
    assert np.allclose(e4["freq"][:6], [0.99, 1.0, 1.0, 0.99, 0.0, 0.18], atol=0.03)
    assert e4["stable"] == [0, 1, 2, 3] and abs(e4["noise_max"] - 0.09) < 0.03
    all50, inside, oracle = e5
    assert 0.70 <= all50 <= 0.74 and 0.73 <= inside <= 0.77 and 0.74 <= oracle <= 0.78
    recovered = (inside - all50) / (oracle - all50)
    print(f"ex5 in-CV selection recovers {recovered:.0%} of the gap to the oracle")
    assert inside - all50 > 0.02 and oracle - all50 > 0.02 and recovered > 0.5
    assert abs(e6["pi_x0_alone"] - 0.112) < 0.01
    assert 0.02 <= e6["pi_x0_with_proxy"] <= 0.05 and 0.01 <= e6["pi_proxy"] <= 0.04
    assert e6["pi_x0_with_proxy"] < 0.5 * e6["pi_x0_alone"]  # x0 looks much weaker
    assert abs(e6["acc_a"] - 0.79) < 0.015 and abs(e6["acc_b"] - 0.773) < 0.015
    assert e6["acc_b"] <= e6["acc_a"]  # the redundant column did not help
    share = (e6["pi_x0_with_proxy"] + e6["pi_proxy"]) / e6["pi_x0_alone"]
    print(f"ex6 x0 + proxy importance={e6['pi_x0_with_proxy'] + e6['pi_proxy']:.3f} ({share:.0%})")
    assert 0.04 <= e6["pi_x0_with_proxy"] + e6["pi_proxy"] <= 0.07 and 0.4 < share < 0.6
