"""Numbers quoted in 03-Machine-Learning-Interview-Questions.md.

Run from this folder: python machine_learning_interview_questions.py
Functions are named after the problem number they support.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits


def r(x: float, d: int) -> float:
    return round(float(x), d)


def near(x: float, ref: float, tol: float) -> bool:
    """Fitted-model numbers differ across BLAS builds and CPUs; compare within a tolerance."""
    return abs(float(x) - ref) < tol


def p01_bias_variance() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 60)
    y = np.sin(3 * x) + rng.normal(0, 0.3, 60)
    x_val = rng.uniform(-1, 1, 2000)
    y_val = np.sin(3 * x_val) + rng.normal(0, 0.3, 2000)
    out = {}
    for deg in (1, 5, 15):
        model = make_pipeline(PolynomialFeatures(deg), LinearRegression()).fit(x[:, None], y)
        tr = np.mean((model.predict(x[:, None]) - y) ** 2)
        va = np.mean((model.predict(x_val[:, None]) - y_val) ** 2)
        out[deg] = (float(tr), float(va))
        print(f"p01 degree {deg:2d}: train MSE={tr:.2f} validation MSE={va:.2f}")
    ref = {1: (0.28, 0.26), 5: (0.08, 0.11), 15: (0.06, 0.13)}
    assert all(near(out[d][i], ref[d][i], 0.01) for d in ref for i in range(2))
    assert out[5][1] < out[1][1] and out[5][1] < out[15][1]
    assert out[15][0] < out[5][0] and out[15][1] > out[5][1], "degree 15 overfits"


def p02_lasso_sparsity() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 50))
    beta = np.zeros(50)
    beta[:5] = [3, -2, 1.5, 1, -1]
    y = X @ beta + rng.normal(0, 1, 200)
    lasso = Lasso(alpha=0.1).fit(X, y)
    ridge = Ridge(alpha=10).fit(X, y)
    nz_l, nz_r = int(np.sum(lasso.coef_ != 0)), int(np.sum(np.abs(ridge.coef_) > 1e-8))
    print(f"p02 nonzero coefficients: lasso={nz_l} ridge={nz_r} (true=5)")
    # The smallest surviving lasso coefficient is tiny, so the exact count (12) could move by one.
    assert nz_r == 50 and 10 <= nz_l <= 14 and all(lasso.coef_[:5] != 0)


def p03_group_leakage() -> None:
    rng = np.random.default_rng(2)
    users, per_user = 200, 10
    groups = np.repeat(np.arange(users), per_user)
    user_effect = rng.normal(0, 1, users)[groups]
    user_fingerprint = rng.normal(0, 1, (users, 5))[groups] + rng.normal(0, 0.05, (2000, 5))
    y = (user_effect + rng.normal(0, 0.5, 2000) > 0).astype(int)
    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
    random_cv = cross_val_score(
        model, user_fingerprint, y, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc"
    )
    group_cv = cross_val_score(
        model, user_fingerprint, y, cv=GroupKFold(5), groups=groups, scoring="roc_auc"
    )
    print(f"p03 AUC random KFold={random_cv.mean():.2f} GroupKFold={group_cv.mean():.2f}")
    assert near(random_cv.mean(), 0.90, 0.02) and near(group_cv.mean(), 0.50, 0.02)
    assert random_cv.mean() > group_cv.mean() + 0.3, "row-level CV inflates AUC"


def p04_selection_leakage() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 5000))
    y = rng.integers(0, 2, 100)
    leaky_X = SelectKBest(f_classif, k=20).fit_transform(X, y)
    leaky = cross_val_score(LogisticRegression(max_iter=1000), leaky_X, y, cv=5).mean()
    proper_pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
    proper = cross_val_score(proper_pipe, X, y, cv=5).mean()
    print(
        f"p04 pure-noise labels: CV accuracy selecting outside CV={leaky:.2f}, inside={proper:.2f}"
    )
    assert near(leaky, 0.89, 0.03) and near(proper, 0.44, 0.03)
    assert leaky > proper + 0.3, "selecting outside CV leaks the noise labels"


def p07_auc_by_pairs() -> None:
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.8, 0.6, 0.4, 0.3, 0.1])
    auc = roc_auc_score(y, s)
    print(f"p07 AUC={auc:.4f} (5 of 6 positive-negative pairs ordered correctly)")
    assert np.isclose(auc, 5 / 6)


def p08_calibration() -> None:
    X, y = make_classification(
        n_samples=20_000, n_features=20, n_informative=5, n_redundant=10, random_state=4
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=4)
    nb = GaussianNB().fit(X_tr, y_tr)
    cal = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_tr, y_tr)
    p_nb, p_cal = nb.predict_proba(X_te)[:, 1], cal.predict_proba(X_te)[:, 1]
    b_nb, b_cal = brier_score_loss(y_te, p_nb), brier_score_loss(y_te, p_cal)
    a_nb, a_cal = roc_auc_score(y_te, p_nb), roc_auc_score(y_te, p_cal)
    print(f"p08 naive Bayes Brier={b_nb:.3f} AUC={a_nb:.3f}")
    print(f"p08 isotonic-calibrated Brier={b_cal:.3f} AUC={a_cal:.3f}")
    assert near(b_nb, 0.088, 0.001) and near(b_cal, 0.081, 0.001) and b_cal < b_nb - 0.004
    assert near(a_nb, 0.953, 0.003) and near(a_cal, 0.953, 0.003)
    assert near(a_cal, a_nb, 0.002), "calibration roughly keeps the ranking"


def p09_odds_ratio() -> None:
    ratio = np.exp(0.7)
    print(f"p09 exp(0.7)={ratio:.3f}: odds multiply by about 2 per unit")
    assert r(ratio, 2) == 2.01

    def bump(p0: float) -> float:
        odds = p0 / (1 - p0) * ratio
        return odds / (1 + odds)

    print(f"p09 probability 0.05 -> {bump(0.05):.4f}, 0.50 -> {bump(0.50):.3f}")
    assert r(bump(0.05), 3) == 0.096 and r(bump(0.5), 3) == 0.668


def p10_vif() -> None:
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=2000)
    x2 = 0.95 * x1 + np.sqrt(1 - 0.95**2) * rng.normal(size=2000)
    x3 = rng.normal(size=2000)
    X = np.column_stack([x1, x2, x3])
    vifs = []
    for j in range(3):
        others = np.delete(X, j, axis=1)
        r2 = LinearRegression().fit(others, X[:, j]).score(others, X[:, j])
        vifs.append(1 / (1 - r2))
    print(f"p10 VIF x1={vifs[0]:.1f} x2={vifs[1]:.1f} x3={vifs[2]:.2f}")
    print(f"p10 population VIF 1/(1-0.95^2)={1 / (1 - 0.95**2):.1f}")
    assert near(vifs[0], 9.7, 0.05) and near(vifs[1], 9.7, 0.05) and near(vifs[2], 1.0, 0.005)
    assert r(1 / (1 - 0.95**2), 1) == 10.3


def p11_gini_split() -> None:
    def gini(pos, n):
        p = pos / n
        return 1 - p**2 - (1 - p) ** 2

    parent = gini(50, 100)
    left, right = gini(40, 50), gini(10, 50)
    weighted = 0.5 * left + 0.5 * right
    print(
        f"p11 Gini parent={parent:.2f} children={left:.2f},{right:.2f} gain={parent - weighted:.2f}"
    )
    assert parent == 0.5 and r(left, 2) == 0.32 and r(parent - weighted, 2) == 0.18


def p12_forest_variance() -> None:
    sigma2, rho = 1.0, 0.3
    for b in (1, 10, 100, 10_000):
        v = rho * sigma2 + (1 - rho) * sigma2 / b
        print(f"p12 trees={b:5d}: ensemble variance={v:.4f}")
    assert rho * sigma2 + (1 - rho) * sigma2 == 1.0 and r(rho * sigma2 + (1 - rho) / 10, 3) == 0.37
    assert r(rho * sigma2 + (1 - rho) / 100, 3) == 0.307


def p14_kmeans_scaling() -> None:
    rng = np.random.default_rng(6)
    labels = np.repeat([0, 1, 2], 300)
    centers_age = np.array([25.0, 45.0, 65.0])
    age = centers_age[labels] + rng.normal(0, 4, 900)
    income = rng.normal(60_000, 15_000, 900)  # unrelated to the clusters, but in dollars
    X = np.column_stack([age, income])
    raw = KMeans(3, n_init=10, random_state=0).fit_predict(X)
    scaled = KMeans(3, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(X))
    age_only = KMeans(3, n_init=10, random_state=0).fit_predict(age[:, None])
    ari_raw, ari_scaled = adjusted_rand_score(labels, raw), adjusted_rand_score(labels, scaled)
    ari_age = adjusted_rand_score(labels, age_only)
    print(f"p14 ARI unscaled={ari_raw:.3f} standardized={ari_scaled:.2f} age only={ari_age:.2f}")
    assert near(ari_raw, 0.0, 0.02) and near(ari_scaled, 0.42, 0.02) and near(ari_age, 0.98, 0.01)


def p15_pca_scaling() -> None:
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.normal(0, 1000, 500), rng.normal(0, 1, 500), rng.normal(0, 1, 500)])
    raw = PCA().fit(X).explained_variance_ratio_[0]
    std = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_[0]
    print(f"p15 first PC share: raw={raw:.4f} standardized={std:.2f}")
    assert raw > 0.999 and near(std, 0.35, 0.002)


def p16_distance_concentration() -> None:
    rng = np.random.default_rng(8)
    spreads = []
    for d in (2, 100, 1000):
        pts = rng.uniform(size=(500, d))
        q = rng.uniform(size=d)
        dist = np.linalg.norm(pts - q, axis=1)
        spreads.append((dist.max() - dist.min()) / dist.min())
        print(f"p16 d={d:4d}: (max - min) / min distance={spreads[-1]:.3f}")
    assert near(spreads[0], 57.8, 0.05) and np.allclose(spreads[1:], [0.381, 0.124], atol=0.001)


def p17_impurity_importance_bias() -> None:
    rng = np.random.default_rng(9)
    n = 3000
    signal = rng.normal(size=n)
    random_id = rng.permutation(n).astype(float)  # unique per row, no information
    y = (signal + rng.normal(0, 1, n) > 0).astype(int)
    X = np.column_stack([signal, random_id])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0)
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    mdi = rf.feature_importances_
    perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0).importances_mean
    print(f"p17 impurity importance signal={mdi[0]:.2f} random id={mdi[1]:.2f}")
    print(f"p17 permutation importance on test signal={perm[0]:.3f} random id={perm[1]:.3f}")
    assert near(mdi[0], 0.66, 0.02) and near(mdi[1], 0.34, 0.02)
    assert near(perm[0], 0.21, 0.015) and near(perm[1], 0.0, 0.005), "the ID carries nothing"


def p22_vanishing_gradient() -> None:
    factor = 0.25**10
    print(f"p22 max sigmoid derivative 0.25, through 10 layers: {factor:.2e}")
    assert r(factor * 1e7, 2) == 9.54


def p24_random_search() -> None:
    p = 1 - 0.95**60
    trials = int(np.ceil(np.log(0.05) / np.log(0.95)))
    print(f"p24 P(60 random trials hit the top 5%)={p:.3f}; trials for 95%={trials}")
    assert r(p, 3) == 0.954 and trials == 59


if __name__ == "__main__":
    with threadpool_limits(1):
        for name, fn in sorted(globals().items()):
            if name.startswith("p") and name[1:3].isdigit():
                fn()
