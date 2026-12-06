"""Numbers quoted in 08-Classification-Metrics.md.

Run from this folder: python classification_metrics.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def example_1_confusion_matrix() -> None:
    """Fraud screen: 1,000 transactions, 20 frauds, model flags 50 and catches 15."""
    tp, fn = 15, 5
    fp = 50 - tp
    tn = 1000 - tp - fn - fp
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    accuracy = (tp + tn) / 1000
    always_negative_accuracy = (1000 - 20) / 1000
    print(f"ex1 tn={tn} fp={fp} precision={precision:.2f} recall={recall:.2f} f1={f1:.3f}")
    print(f"ex1 accuracy={accuracy:.3f} always-negative accuracy={always_negative_accuracy:.3f}")
    assert (tn, fp) == (945, 35)
    assert round(precision, 2) == 0.30 and recall == 0.75
    assert round(f1, 3) == 0.429
    assert accuracy == 0.96 and always_negative_accuracy == 0.98

    y_true = np.r_[np.ones(20), np.zeros(980)]
    y_pred = np.r_[np.ones(15), np.zeros(5), np.ones(35), np.zeros(945)]
    assert confusion_matrix(y_true, y_pred).ravel().tolist() == [945, 35, 5, 15]
    assert round(precision_score(y_true, y_pred), 2) == 0.30
    assert recall_score(y_true, y_pred) == 0.75
    assert round(f1_score(y_true, y_pred), 3) == 0.429


def example_2_auc_by_hand() -> None:
    """ROC AUC is the probability a random positive outranks a random negative."""
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.6, 0.4, 0.7, 0.3, 0.2, 0.1])
    pos, neg = s[y == 1], s[y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    auc = wins / (len(pos) * len(neg))
    print(f"ex2 pairs={len(pos) * len(neg)} wins={wins} auc={auc:.3f}")
    assert len(pos) * len(neg) == 12 and wins == 10
    assert round(auc, 3) == 0.833
    assert np.isclose(auc, roc_auc_score(y, s))


def logistic_data(n: int = 40_000, seed: int = 0):
    """Labels drawn from a true logistic model, so a fitted logistic regression is calibrated."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logits = X @ np.array([1.2, -0.8, 0.6, 0.0, 0.0]) - 3.8
    y = rng.random(n) < 1 / (1 + np.exp(-logits))
    return train_test_split(X, y.astype(int), test_size=0.5, stratify=y, random_state=seed)


def example_3_threshold_choice() -> None:
    """Pick the threshold that minimizes expected cost when a miss costs 10x a false alarm."""
    X_tr, X_te, y_tr, y_te = logistic_data()
    p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

    cost_fp, cost_fn = 1.0, 10.0
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        pred = p >= t
        fp = np.sum(pred & (y_te == 0))
        fn = np.sum(~pred & (y_te == 1))
        costs.append(cost_fp * fp + cost_fn * fn)
    best = thresholds[int(np.argmin(costs))]
    cost_at_half = costs[int(np.argmin(np.abs(thresholds - 0.5)))]
    theory = cost_fp / (cost_fp + cost_fn)
    cost_at_theory = costs[int(np.argmin(np.abs(thresholds - theory)))]
    print(f"ex3 positive rate={y_te.mean():.3f} roc_auc={roc_auc_score(y_te, p):.3f}")
    print(f"ex3 pr_auc={average_precision_score(y_te, p):.3f} log_loss={log_loss(y_te, p):.3f}")
    print(f"ex3 best threshold={best:.2f} theory={theory:.3f}")
    print(f"ex3 cost at 0.5={cost_at_half:.0f} cost at 0.09={cost_at_theory:.0f}")
    print(f"ex3 cost at best={min(costs):.0f} saving vs 0.5={1 - min(costs) / cost_at_half:.0%}")
    assert 0.04 < y_te.mean() < 0.07
    assert round(roc_auc_score(y_te, p), 2) == 0.85
    assert round(average_precision_score(y_te, p), 2) == 0.32
    assert round(1 - min(costs) / cost_at_half, 2) == 0.36
    assert round(log_loss(y_te, p), 3) == 0.162
    assert round(best, 2) == 0.10
    assert round(cost_at_half) == 9899
    assert round(cost_at_theory) == 6518
    assert round(min(costs)) == 6371
    assert abs(best - theory) <= 0.03, "calibrated model: optimal cutoff near c_fp/(c_fp+c_fn)"
    assert cost_at_theory <= 1.03 * min(costs)
    assert min(costs) < 0.8 * cost_at_half


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    X_tr, X_te, y_tr, y_te = logistic_data()
    p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p)
    prec, rec, _ = precision_recall_curve(y_te, p)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    ax[0].plot(fpr, tpr, label=f"model, AUC={roc_auc_score(y_te, p):.2f}")
    ax[0].plot([0, 1], [0, 1], "--", color="grey", label="random, AUC=0.50")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC")
    ax[1].plot(rec, prec, label=f"model, AP={average_precision_score(y_te, p):.2f}")
    ax[1].axhline(y_te.mean(), ls="--", color="grey", label=f"random, AP={y_te.mean():.2f}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "upper right")
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_confusion_matrix()
    example_2_auc_by_hand()
    example_3_threshold_choice()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "roc-vs-pr-imbalanced.png")
