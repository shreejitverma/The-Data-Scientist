"""Numbers quoted in 03-Train-Validation-Test-Splits-and-Cross-Validation.md.

Run from this folder: python train_validation_test_splits_and_cross_validation.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))


def example_1_holdout_variance() -> dict[str, float]:
    """How much does the score move with the random split? 100 holdouts versus 100 5-fold runs."""
    X, y = load_breast_cancer(return_X_y=True)
    holdout, cv = [], []
    for seed in range(100):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        holdout.append(model().fit(X_tr, y_tr).score(X_te, y_te))
        folds = KFold(5, shuffle=True, random_state=seed)
        cv.append(cross_val_score(model(), X, y, cv=folds).mean())
    out = {
        "holdout_mean": float(np.mean(holdout)),
        "holdout_sd": float(np.std(holdout)),
        "holdout_min": float(np.min(holdout)),
        "holdout_max": float(np.max(holdout)),
        "cv_mean": float(np.mean(cv)),
        "cv_sd": float(np.std(cv)),
    }
    print(
        f"ex1 holdout mean={out['holdout_mean']:.4f} sd={out['holdout_sd']:.4f} "
        f"range=[{out['holdout_min']:.3f}, {out['holdout_max']:.3f}]"
    )
    print(f"ex1 5-fold CV mean={out['cv_mean']:.4f} sd across reshuffles={out['cv_sd']:.4f}")
    return out


def example_2_stratification() -> tuple[list[int], list[int]]:
    """Rare positives: plain KFold lets the positive count per fold wander."""
    rng = np.random.default_rng(0)
    y = np.zeros(1_000, dtype=int)
    y[rng.choice(1_000, 30, replace=False)] = 1  # 3 percent positives
    X = np.zeros((1_000, 1))
    plain = [int(y[te].sum()) for _, te in KFold(10, shuffle=True, random_state=1).split(X)]
    strat = [
        int(y[te].sum()) for _, te in StratifiedKFold(10, shuffle=True, random_state=1).split(X, y)
    ]
    print(f"ex2 positives per fold, KFold={plain}")
    print(f"ex2 positives per fold, StratifiedKFold={strat}")
    return plain, strat


def example_3_group_kfold() -> tuple[float, float]:
    """Repeated measurements per patient: KFold leaks the patient identity, GroupKFold does not."""
    rng = np.random.default_rng(0)
    n_patients, per_patient = 100, 10
    groups = np.repeat(np.arange(n_patients), per_patient)
    patient_signature = rng.normal(size=(n_patients, 5))  # stable per-patient covariates
    patient_label = rng.integers(0, 2, n_patients)  # label is a patient trait, unrelated to X
    X = patient_signature[groups] + rng.normal(0, 0.3, (n_patients * per_patient, 5))
    y = patient_label[groups]
    clf = make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0))
    leaky = cross_val_score(clf, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    honest = cross_val_score(clf, X, y, cv=GroupKFold(5), groups=groups).mean()
    print(f"ex3 KFold accuracy={leaky:.3f} GroupKFold accuracy={honest:.3f}")
    return leaky, honest


def example_4_time_series_split() -> list[tuple[int, int, int, int]]:
    """Expanding-window folds on 20 time-ordered rows, with a gap of 1 row."""
    tss = TimeSeriesSplit(n_splits=4, test_size=3, gap=1)
    folds = []
    for tr, te in tss.split(np.arange(20)):
        folds.append((int(tr[0]), int(tr[-1]), int(te[0]), int(te[-1])))
        print(f"ex4 train rows {tr[0]}..{tr[-1]}  test rows {te[0]}..{te[-1]}")
    return folds


def example_5_nested_cv() -> tuple[float, float, float]:
    """Pure-noise labels: the best inner-CV score is optimistic, the nested score is honest."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 20))
    y = rng.integers(0, 2, 120)
    grid = {"C": np.logspace(-1, 3, 5), "gamma": np.logspace(-3, 1, 5)}
    inner = StratifiedKFold(5, shuffle=True, random_state=1)
    outer = StratifiedKFold(5, shuffle=True, random_state=2)
    search = GridSearchCV(SVC(), grid, cv=inner)
    non_nested = search.fit(X, y).best_score_
    nested = cross_val_score(search, X, y, cv=outer).mean()
    # Repeat over 10 noise datasets to show the bias is systematic, not luck.
    gaps = []
    for seed in range(1, 11):
        r = np.random.default_rng(seed)
        Xs, ys = r.normal(size=(120, 20)), r.integers(0, 2, 120)
        s = GridSearchCV(SVC(), grid, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
        nn = s.fit(Xs, ys).best_score_
        ne = cross_val_score(s, Xs, ys, cv=StratifiedKFold(5, shuffle=True, random_state=99)).mean()
        gaps.append(nn - ne)
    mean_gap = float(np.mean(gaps))
    print(f"ex5 non-nested best score={non_nested:.3f} nested score={nested:.3f}")
    print(f"ex5 mean optimism over 10 noise datasets={mean_gap:.3f}")
    return non_nested, nested, mean_gap


def example_6_spatial_cv() -> tuple[float, float]:
    """A smooth spatial field: random folds interpolate, spatial blocks must extrapolate."""
    rng = np.random.default_rng(0)
    n = 2_000
    xy = rng.uniform(0, 10, (n, 2))
    field = np.sin(xy[:, 0]) * np.cos(0.7 * xy[:, 1]) + 0.3 * np.sin(2.3 * xy[:, 1])
    y = field + rng.normal(0, 0.2, n)
    knn = KNeighborsRegressor(n_neighbors=10)
    random_r2 = cross_val_score(knn, xy, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    blocks = (xy[:, 0] // 2.5).astype(int) * 4 + (xy[:, 1] // 2.5).astype(int)  # 16 blocks
    spatial_r2 = cross_val_score(knn, xy, y, cv=GroupKFold(5), groups=blocks).mean()
    print(f"ex6 random KFold R2={random_r2:.3f} spatial block CV R2={spatial_r2:.3f}")
    return random_r2, spatial_r2


if __name__ == "__main__":
    hv = example_1_holdout_variance()
    plain, strat = example_2_stratification()
    leaky, honest = example_3_group_kfold()
    folds = example_4_time_series_split()
    non_nested, nested, gap = example_5_nested_cv()
    random_r2, spatial_r2 = example_6_spatial_cv()

    assert abs(hv["holdout_mean"] - 0.98) < 0.01 and abs(hv["holdout_sd"] - 0.013) < 0.002
    assert abs(hv["holdout_min"] - 0.92) < 0.01 and hv["holdout_max"] > 0.99
    assert abs(hv["cv_mean"] - 0.98) < 0.01 and abs(hv["cv_sd"] - 0.0025) < 0.0005
    assert abs(hv["holdout_sd"] / hv["cv_sd"] - 5) < 1
    assert plain == [4, 4, 1, 4, 2, 3, 5, 3, 1, 3] and strat == [3] * 10
    assert abs(leaky - 0.88) < 0.02 and abs(honest - 0.45) < 0.02
    assert folds == [(0, 6, 8, 10), (0, 9, 11, 13), (0, 12, 14, 16), (0, 15, 17, 19)]
    assert abs(non_nested - 0.53) < 0.02 and abs(nested - 0.47) < 0.02
    assert non_nested - nested > 0.02 and abs(gap - 0.04) < 0.015
    assert np.allclose([random_r2, spatial_r2], [0.856, 0.146], rtol=0, atol=0.001)
