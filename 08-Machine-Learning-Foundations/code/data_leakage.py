"""Numbers quoted in 04-Data-Leakage.md.

Run from this folder: python data_leakage.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder


def example_1_selection_outside_cv() -> tuple[float, float]:
    """Pure noise: pick the 20 best of 5,000 features on all rows, then cross-validate."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5_000))
    y = rng.integers(0, 2, 100)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)  # sees every label
    leaky = cross_val_score(LogisticRegression(), X_sel, y, cv=cv).mean()
    pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
    honest = cross_val_score(pipe, X, y, cv=cv).mean()
    print(f"ex1 selection outside CV accuracy={leaky:.3f} inside CV={honest:.3f}")
    return leaky, honest


def example_2_scaling_outside_cv() -> tuple[float, float]:
    """Standardizing before CV leaks only means and variances: usually a tiny effect."""
    X, y = load_breast_cancer(return_X_y=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    leaky = cross_val_score(
        LogisticRegression(max_iter=5000), StandardScaler().fit_transform(X), y, cv=cv
    ).mean()
    honest = cross_val_score(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), X, y, cv=cv
    ).mean()
    print(f"ex2 scaling outside CV accuracy={leaky:.4f} inside CV={honest:.4f}")
    return leaky, honest


def example_3_target_encoding_outside_cv() -> tuple[float, float, float]:
    """A 2,000-level ID with no signal: in-sample target means look predictive."""
    rng = np.random.default_rng(0)
    n = 5_000
    ids = rng.integers(0, 2_000, n)
    y = rng.integers(0, 2, n)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    # Naive: replace each ID by the mean label of all rows with that ID, including the row itself.
    means = np.bincount(ids, weights=y, minlength=2_000) / np.maximum(np.bincount(ids), 1)
    naive = means[ids][:, None]
    auc_naive = cross_val_score(LogisticRegression(), naive, y, cv=cv, scoring="roc_auc").mean()
    # Honest: TargetEncoder inside the pipeline, which also cross-fits on the training fold.
    encoder = TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=0))
    pipe = make_pipeline(encoder, LogisticRegression())
    auc_pipe = cross_val_score(pipe, ids[:, None], y, cv=cv, scoring="roc_auc").mean()
    print(f"ex3 naive target encoding CV ROC AUC={auc_naive:.3f} in-pipeline={auc_pipe:.3f}")
    return auc_naive, auc_pipe, float(y.mean())


def example_4_target_leakage() -> tuple[float, float, float]:
    """Churn with a feature recorded after the outcome: 'account closure ticket opened'."""
    rng = np.random.default_rng(1)
    n = 10_000
    usage = rng.normal(size=n)
    tenure = rng.normal(size=n)
    logit = -2.0 - 1.0 * usage - 0.5 * tenure
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # The closure ticket is opened by 90 percent of churners and 1 percent of stayers,
    # and only after they have decided: it is unavailable at prediction time.
    ticket = np.where(churn == 1, rng.random(n) < 0.9, rng.random(n) < 0.01).astype(float)
    X_honest = np.c_[usage, tenure]
    X_leaky = np.c_[usage, tenure, ticket]
    Xh_tr, Xh_te, Xl_tr, Xl_te, y_tr, y_te = train_test_split(
        X_honest, X_leaky, churn, test_size=0.3, random_state=0, stratify=churn
    )
    leaky = roc_auc_score(y_te, LogisticRegression().fit(Xl_tr, y_tr).predict_proba(Xl_te)[:, 1])
    honest = roc_auc_score(y_te, LogisticRegression().fit(Xh_tr, y_tr).predict_proba(Xh_te)[:, 1])
    print(f"ex4 churn rate={churn.mean():.3f} AUC with ticket={leaky:.3f} without={honest:.3f}")
    return leaky, honest, float(churn.mean())


def example_5_duplicate_leakage() -> tuple[float, float]:
    """Each customer appears 3 times with tiny jitter: random splits put twins on both sides."""
    rng = np.random.default_rng(2)
    base_n = 600
    Xb = rng.normal(size=(base_n, 10))
    yb = (Xb[:, 0] + rng.normal(0, 2.0, base_n) > 0).astype(int)  # weak signal, noisy label
    X = np.repeat(Xb, 3, axis=0) + rng.normal(0, 0.01, (base_n * 3, 10))
    y = np.repeat(yb, 3)
    groups = np.repeat(np.arange(base_n), 3)
    knn = KNeighborsClassifier(n_neighbors=1)
    random_acc = cross_val_score(knn, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    group_acc = cross_val_score(knn, X, y, cv=GroupKFold(5), groups=groups).mean()
    print(f"ex5 1-NN accuracy random folds={random_acc:.3f} grouped by customer={group_acc:.3f}")
    bayes_acc = 0.5 + np.arctan(0.5) / np.pi
    print(f"ex5 Bayes accuracy of the label rule x0 + N(0, 2) > 0: {bayes_acc:.3f}")
    assert round(bayes_acc, 2) == 0.65 and group_acc < bayes_acc - 0.05
    return random_acc, group_acc


def example_6_temporal_leakage() -> tuple[float, float]:
    """A random-walk target with a time index feature: shuffled CV interpolates the past."""
    rng = np.random.default_rng(3)
    n = 1_000
    t = np.arange(n, dtype=float)
    y = np.cumsum(rng.normal(size=n))
    X = t[:, None]
    rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
    shuffled = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    forward = cross_val_score(rf, X, y, cv=TimeSeriesSplit(5)).mean()
    print(f"ex6 R2 shuffled KFold={shuffled:.3f} forward TimeSeriesSplit={forward:.3f}")
    return shuffled, forward


if __name__ == "__main__":
    sel_leaky, sel_honest = example_1_selection_outside_cv()
    sc_leaky, sc_honest = example_2_scaling_outside_cv()
    te_naive, te_pipe, base = example_3_target_encoding_outside_cv()
    tl_leaky, tl_honest, churn_rate = example_4_target_leakage()
    dup_random, dup_group = example_5_duplicate_leakage()
    ts_shuffled, ts_forward = example_6_temporal_leakage()

    assert abs(sel_leaky - 0.87) < 0.03 and abs(sel_honest - 0.50) < 0.03
    assert abs(sc_leaky - sc_honest) < 0.004 and abs(sc_honest - 0.98) < 0.01
    assert abs(te_naive - 0.837) < 0.001 and abs(te_pipe - 0.49) < 0.005 and abs(base - 0.5) < 0.02
    assert round(churn_rate, 3) == 0.162
    assert abs(tl_leaky - 0.97) < 0.01 and abs(tl_honest - 0.75) < 0.01
    assert abs(dup_random - 0.98) < 0.01 and abs(dup_group - 0.54) < 0.01
    assert ts_shuffled > 0.99 and ts_forward < -2
