"""Numbers quoted in 09-Ensembles-Stacking-and-Blending.md.

Run from this folder: python ensembles_stacking_and_blending.py
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

CV = StratifiedKFold(5, shuffle=True, random_state=0)


def data():
    X, y = make_classification(
        n_samples=6000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        flip_y=0.05,
        class_sep=0.8,
        random_state=0,
    )
    return train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)


def base_models() -> dict:
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(), ensemble=False, cv=3)),
        "forest": RandomForestClassifier(100, random_state=0, n_jobs=1),
        "boosting": HistGradientBoostingClassifier(random_state=0),
    }


def example_1_leaky_stacking() -> None:
    """Meta-features from in-sample predictions make the meta-learner trust the overfitter."""
    X_tr, X_te, y_tr, y_te = data()
    bases = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "1-NN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)),
        "forest": RandomForestClassifier(100, random_state=0, n_jobs=1),
    }
    insample, oof, test = [], [], []
    for m in bases.values():
        m.fit(X_tr, y_tr)
        insample.append(m.predict_proba(X_tr)[:, 1])
        test.append(m.predict_proba(X_te)[:, 1])
        oof.append(cross_val_predict(m, X_tr, y_tr, cv=CV, method="predict_proba")[:, 1])
    insample, oof, test = (np.column_stack(a) for a in (insample, oof, test))
    out = {}
    for name, Z in (("in-sample", insample), ("out-of-fold", oof)):
        meta = LogisticRegression().fit(Z, y_tr)
        p = meta.predict_proba(test)[:, 1]
        out[name] = (meta.coef_[0], log_loss(y_te, p), roc_auc_score(y_te, p))
        w = ", ".join(f"{k}={c:.2f}" for k, c in zip(bases, meta.coef_[0], strict=True))
        print(f"ex1 {name:11s} meta weights: {w}")
        print(f"ex1 {name:11s} test log loss={out[name][1]:.3f} auc={out[name][2]:.3f}")
    # Fitted weights and scores move in the last digits across platforms: meta weights within
    # 0.05, log loss within 0.005, AUC within 0.003.
    w_in, ll_in, auc_in = out["in-sample"]
    w_oof, ll_oof, auc_oof = out["out-of-fold"]
    assert np.allclose(w_in, [1.19, 6.58, 4.72], atol=0.05)
    assert np.allclose(w_oof, [0.40, 0.83, 7.17], atol=0.05)
    assert abs(ll_in - 0.400) < 0.005 and abs(auc_in - 0.956) < 0.003
    assert abs(ll_oof - 0.211) < 0.005 and abs(auc_oof - 0.966) < 0.003
    assert w_in[1] > w_in[2] and w_oof[2] > 5 * w_oof[1]  # leak trusts 1-NN; OOF trusts forest
    assert ll_in > 1.7 * ll_oof  # the leaky stack's log loss is almost twice as bad
    base_auc = []
    for k, j in zip(bases, range(3), strict=True):
        base_auc += [roc_auc_score(y_tr, insample[:, j]), roc_auc_score(y_te, test[:, j])]
        print(f"ex1 base {k:8s} train auc={base_auc[-2]:.3f} test auc={base_auc[-1]:.3f}")
    assert np.allclose(base_auc, [0.936, 0.938, 1.0, 0.866, 1.0, 0.966], atol=0.003)


def example_2_stacking_vs_voting() -> None:
    """Individual models, soft voting and a stacked logistic meta-learner on the same split."""
    X_tr, X_te, y_tr, y_te = data()
    res = {}
    for name, m in base_models().items():
        p = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        res[name] = (log_loss(y_te, p), roc_auc_score(y_te, p))
    est = list(base_models().items())
    vote = VotingClassifier(est, voting="soft", n_jobs=1).fit(X_tr, y_tr)
    p = vote.predict_proba(X_te)[:, 1]
    res["soft vote"] = (log_loss(y_te, p), roc_auc_score(y_te, p))
    stack = StackingClassifier(est, final_estimator=LogisticRegression(), cv=CV).fit(X_tr, y_tr)
    p = stack.predict_proba(X_te)[:, 1]
    res["stacking"] = (log_loss(y_te, p), roc_auc_score(y_te, p))
    w = ", ".join(
        f"{k}={c:.2f}" for k, c in zip(dict(est), stack.final_estimator_.coef_[0], strict=True)
    )
    for k, (ll, auc) in res.items():
        print(f"ex2 {k:10s} test log loss={ll:.4f} auc={auc:.4f}")
    print(f"ex2 stacking weights: {w}")
    # Log loss within 0.003, AUC within 0.002, meta weights within 0.05 across platforms.
    expected = {
        "logistic": (0.319, 0.938),
        "knn": (0.354, 0.962),
        "svm": (0.213, 0.968),
        "forest": (0.269, 0.966),
        "boosting": (0.206, 0.970),
        "soft vote": (0.232, 0.968),
        "stacking": (0.188, 0.971),
    }
    for k, (ll, auc) in expected.items():
        assert abs(res[k][0] - ll) < 0.003 and abs(res[k][1] - auc) < 0.002, k
    assert np.allclose(stack.final_estimator_.coef_[0], [-1.69, 1.55, 3.33, 2.40, 2.05], atol=0.05)
    bases_only = [res[k] for k in dict(est)]
    assert res["soft vote"][0] > min(ll for ll, _ in bases_only) + 0.01  # voting dilutes
    assert res["stacking"][0] < min(ll for ll, _ in bases_only)  # stacking beats every base
    assert res["stacking"][1] > max(auc for _, auc in bases_only) - 0.004
    cut = 1 - res["stacking"][0] / res["boosting"][0]
    print(f"ex2 stacking log-loss cut relative to boosting={cut:.1%}")
    assert 0.06 < cut < 0.12

    # Blending: fit bases on 80 percent, meta-learner on a 20 percent holdout.
    X_a, X_h, y_a, y_h = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=1)
    Z_h, Z_te = [], []
    for m in base_models().values():
        m.fit(X_a, y_a)
        Z_h.append(m.predict_proba(X_h)[:, 1])
        Z_te.append(m.predict_proba(X_te)[:, 1])
    blend = LogisticRegression().fit(np.column_stack(Z_h), y_h)
    p = blend.predict_proba(np.column_stack(Z_te))[:, 1]
    ll, auc = log_loss(y_te, p), roc_auc_score(y_te, p)
    print(f"ex2 blending   test log loss={ll:.4f} auc={auc:.4f}")
    assert abs(ll - 0.194) < 0.003 and abs(auc - 0.971) < 0.002
    gain = (res["boosting"][0] - ll) / (res["boosting"][0] - res["stacking"][0])
    assert gain > 0.5  # blending keeps most of stacking's gain over boosting


def example_3_diversity() -> tuple[dict, dict]:
    """Averaging two models helps in proportion to how uncorrelated their errors are."""
    X, y = make_friedman1(4000, noise=1.0, random_state=0)
    X_tr, X_te, y_tr, y_te = X[:1000], X[1000:], y[:1000], y[1000:]
    models = {
        "forest": RandomForestRegressor(100, max_features=0.5, random_state=0, n_jobs=1),
        "extra": ExtraTreesRegressor(100, max_features=0.5, random_state=0, n_jobs=1),
        "boosting": HistGradientBoostingRegressor(random_state=0),
        "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
        "ridge": RidgeCV(),
    }
    pred = {k: m.fit(X_tr, y_tr).predict(X_te) for k, m in models.items()}
    err = {k: p - y_te for k, p in pred.items()}
    mse = {k: mean_squared_error(y_te, p) for k, p in pred.items()}
    summary: dict = {}
    thresholds: dict = {}
    for k, v in mse.items():
        print(f"ex3 {k:8s} test mse={v:.3f}")
    pairs = (
        ("forest", "extra"),
        ("forest", "boosting"),
        ("boosting", "knn"),
        ("boosting", "ridge"),
    )
    for a, b in pairs:
        rho = np.corrcoef(err[a], err[b])[0, 1]
        avg = mean_squared_error(y_te, (pred[a] + pred[b]) / 2)
        sa, sb = np.std(err[a]), np.std(err[b])
        formula = (sa**2 + sb**2 + 2 * rho * sa * sb) / 4 + np.mean((err[a] + err[b]) / 2) ** 2
        print(
            f"ex3 {a}+{b}: error corr={rho:.2f} mse of average={avg:.3f} "
            f"(formula {formula:.3f}) best single={min(mse[a], mse[b]):.3f}"
        )
        assert np.isclose(avg, formula)
        # Equal averaging beats the better model only if rho < (3 - k^2) / (2k), k = sd ratio.
        k = np.sqrt(max(mse[a], mse[b]) / min(mse[a], mse[b]))
        threshold = (3 - k**2) / (2 * k)
        print(f"ex3   averaging helps only if corr < {threshold:.2f}")
        summary[(a, b)] = (rho, avg)
        thresholds[(a, b)] = threshold
        # The threshold rule decides whether the average beats the better single model.
        assert (rho < threshold) == (avg < min(mse[a], mse[b]))

    stack = StackingRegressor(
        [(k, m) for k, m in models.items()],
        final_estimator=LinearRegression(positive=True),
        cv=KFold(5, shuffle=True, random_state=0),
    ).fit(X_tr, y_tr)
    st = mean_squared_error(y_te, stack.predict(X_te))
    w = dict(zip(models, np.round(stack.final_estimator_.coef_, 2), strict=True))
    print(f"ex3 stacked (non-negative linear meta) test mse={st:.3f} weights={w}")
    summary["stack"] = st
    # Tree and solver outputs move slightly across platforms: MSEs within 0.03, correlations
    # within 0.02, thresholds within 0.03, stacking weights within 0.03.
    assert abs(st - 2.117) < 0.03 and abs(st - mse["boosting"]) < 0.06  # on par with boosting
    assert np.allclose(list(w.values()), [0.0, 0.13, 0.87, 0.11, 0.0], atol=0.03)
    ref = {"forest": 3.652, "extra": 3.510, "boosting": 2.147, "knn": 7.006, "ridge": 7.065}
    assert all(abs(mse[k] - v) < 0.03 for k, v in ref.items())
    assert 3.1 < mse["knn"] / mse["boosting"] < 3.4
    pair_ref = {
        ("forest", "extra"): (0.93, 3.450, 0.96),
        ("forest", "boosting"): (0.81, 2.580, 0.50),
        ("boosting", "knn"): (0.57, 3.377, -0.07),
        ("boosting", "ridge"): (0.59, 3.444, -0.08),
    }
    for pair, (rho, avg, thr) in pair_ref.items():
        assert abs(summary[pair][0] - rho) < 0.02 and abs(summary[pair][1] - avg) < 0.03, pair
        assert abs(thresholds[pair] - thr) < 0.03, pair
    gain = mse["extra"] - summary[("forest", "extra")][1]
    assert abs(gain - 0.06) < 0.02
    return mse, summary


if __name__ == "__main__":
    with threadpool_limits(limits=1):  # deterministic and safe on a busy machine
        example_1_leaky_stacking()
        example_2_stacking_vs_voting()
        example_3_diversity()
