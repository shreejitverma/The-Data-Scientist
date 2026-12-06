"""Numbers quoted in 11-Imbalanced-Data.md.

Run from this folder: python imbalanced_data.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight


def make_data(n: int = 60_000, seed: int = 0):
    """Labels from a true logistic model with about 3 percent positives."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    logit = X @ np.array([1.0, -0.8, 0.7, 0.5, -0.4, 0.3, 0.0, 0.0]) - 4.6
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=0
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def random_oversample(X, y, rng):
    pos = np.flatnonzero(y == 1)
    extra = rng.choice(pos, (y == 0).sum() - len(pos), replace=True)
    idx = np.r_[np.arange(len(y)), extra]
    return X[idx], y[idx]


def random_undersample(X, y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = rng.choice(neg, len(pos), replace=False)
    idx = np.r_[pos, keep]
    return X[idx], y[idx], len(keep) / len(neg)


def smote(X, y, rng, k: int = 5):
    """Minimal SMOTE: interpolate between a minority point and one of its k minority neighbors."""
    Xp = X[y == 1]
    n_new = (y == 0).sum() - len(Xp)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xp)
    neigh = nn.kneighbors(Xp, return_distance=False)[:, 1:]  # drop self
    base = rng.integers(0, len(Xp), n_new)
    mate = neigh[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    synth = Xp[base] + gap * (Xp[mate] - Xp[base])
    return np.r_[X, synth], np.r_[y, np.ones(n_new, dtype=int)]


def best_f1_threshold(y, p) -> float:
    grid = np.linspace(0.01, 0.99, 99)
    return float(grid[int(np.argmax([f1_score(y, p >= t) for t in grid]))])


def evaluate(name, y_te, p_te, threshold=0.5) -> dict[str, float]:
    pred = p_te >= threshold
    row = {
        "roc_auc": roc_auc_score(y_te, p_te),
        "pr_auc": average_precision_score(y_te, p_te),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "mean_p": float(p_te.mean()),
        "brier": brier_score_loss(y_te, p_te),
        "threshold": threshold,
    }
    print(
        f"ex2 {name:33s} t={threshold:.2f} ROC={row['roc_auc']:.3f} PR={row['pr_auc']:.3f} "
        f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
        f"mean p={row['mean_p']:.3f} Brier={row['brier']:.4f}"
    )
    return {k: float(v) for k, v in row.items()}


def example_1_class_weights() -> np.ndarray:
    y = np.r_[np.zeros(980, dtype=int), np.ones(20, dtype=int)]
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    print(f"ex1 balanced class weights for 980/20: {np.round(w, 4).tolist()}")
    assert np.allclose(w, [1000 / (2 * 980), 1000 / (2 * 20)])
    print(f"ex1 one positive counts as {w[1] / w[0]:.0f} negatives")
    assert np.isclose(w[1] / w[0], 49)
    return w


def example_2_compare() -> dict[str, dict[str, float]]:
    X_tr, y_tr, X_va, y_va, X_te, y_te = make_data()
    print(f"ex2 train rows={len(y_tr)} positives={y_tr.sum()} rate={y_tr.mean():.4f}")
    rng = np.random.default_rng(0)
    out: dict[str, dict[str, float]] = {"_rate": {"train": float(y_tr.mean())}}

    def lr(**kw):
        return LogisticRegression(max_iter=2000, **kw)

    base = lr().fit(X_tr, y_tr)
    p_va, p_te = base.predict_proba(X_va)[:, 1], base.predict_proba(X_te)[:, 1]
    out["baseline, t=0.5"] = evaluate("baseline, t=0.5", y_te, p_te)
    t_star = best_f1_threshold(y_va, p_va)
    out["baseline, tuned threshold"] = evaluate("baseline, tuned threshold", y_te, p_te, t_star)

    fitted = {
        "class_weight=balanced": lr(class_weight="balanced").fit(X_tr, y_tr),
        "random oversampling": lr().fit(*random_oversample(X_tr, y_tr, rng)),
    }
    Xu, yu, beta = random_undersample(X_tr, y_tr, rng)
    fitted["random undersampling"] = lr().fit(Xu, yu)
    fitted["SMOTE"] = lr().fit(*smote(X_tr, y_tr, rng))
    for name, model in fitted.items():
        out[name] = evaluate(name, y_te, model.predict_proba(X_te)[:, 1])
        t = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
        tuned = evaluate(f"{name}, tuned", y_te, model.predict_proba(X_te)[:, 1], t)
        out[name]["tuned_f1"] = tuned["f1"]
        out[name]["tuned_t"] = t

    # Undo the undersampling prior shift (Dal Pozzolo et al. 2015).
    p_u = fitted["random undersampling"].predict_proba(X_te)[:, 1]
    p_corr = beta * p_u / (beta * p_u - p_u + 1)
    out["undersampling + prior correction"] = evaluate(
        "undersampling + prior correction", y_te, p_corr
    )
    out["_rate"]["beta"] = beta
    out["_rate"]["test"] = float(y_te.mean())
    out["_rate"]["n_undersampled"] = len(yu)
    return out


if __name__ == "__main__":
    w = example_1_class_weights()
    res = example_2_compare()

    r = res
    assert int(round(r["_rate"]["train"] * 30_000)) == 897
    print(f"ex2 a 12 percent score is {0.12 / r['_rate']['train']:.2f} times the base rate")
    assert round(0.12 / r["_rate"]["train"]) == 4
    b, bt = r["baseline, t=0.5"], r["baseline, tuned threshold"]
    table = {  # name: (ROC AUC, PR AUC, precision, recall, F1, mean p)
        "baseline, t=0.5": (0.86, 0.26, 0.69, 0.04, 0.08, 0.03),
        "baseline, tuned threshold": (0.86, 0.26, 0.29, 0.35, 0.31, 0.03),
        "class_weight=balanced": (0.86, 0.26, 0.09, 0.78, 0.17, 0.31),
        "random oversampling": (0.86, 0.26, 0.09, 0.78, 0.17, 0.31),
        "random undersampling": (0.86, 0.26, 0.09, 0.77, 0.16, 0.32),
        "SMOTE": (0.86, 0.26, 0.10, 0.77, 0.17, 0.30),
    }
    keys = ["roc_auc", "pr_auc", "precision", "recall", "f1", "mean_p"]
    for name, vals in table.items():
        got = [r[name][k] for k in keys]
        tol = [0.01, 0.01, 0.03, 0.03, 0.03, 0.01] if name.startswith("baseline") else 0.01
        assert np.allclose(got, vals, rtol=0, atol=tol), (name, got)
    assert abs(bt["threshold"] - 0.16) < 0.03 and abs(b["brier"] - 0.025) < 0.001
    rebalanced = ["class_weight=balanced", "random oversampling", "random undersampling", "SMOTE"]
    for name in rebalanced:
        row = r[name]
        assert abs(row["roc_auc"] - b["roc_auc"]) < 0.002  # ranking barely changes
        assert abs(row["pr_auc"] - b["pr_auc"]) < 0.002
        assert abs(row["recall"] - 0.77) < 0.01 and abs(row["precision"] - 0.09) < 0.01
        assert abs(row["f1"] - 0.17) < 0.01 and bt["f1"] > row["f1"] + 0.1
        assert 0.78 <= row["tuned_t"] <= 0.92 and abs(row["tuned_f1"] - 0.32) < 0.03
        assert abs(row["tuned_f1"] - bt["f1"]) < 0.04
        assert abs(row["brier"] - 0.15) < 0.01
    pc = r["undersampling + prior correction"]
    assert abs(pc["mean_p"] - 0.03) < 0.005 and abs(pc["brier"] - b["brier"]) < 0.0005
    print(f"ex3 undersampling kept beta={r['_rate']['beta']:.4f} of negatives")
    assert round(r["_rate"]["beta"], 4) == 0.0308
    se_recall = (0.5 * 0.5 / 50) ** 0.5  # worst case p = 0.5 with 50 test positives
    print(f"checklist: recall standard error with 50 positives is at most {se_recall:.3f}")
    assert round(se_recall, 3) == 0.071
