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
    false_alarms = 0.01 * 999
    print(f"ex1 1 positive in 1,000 at FPR 1%: {false_alarms:.2f} false alarms per true catch")
    assert round(false_alarms) == 10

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
    """Labels drawn from a true logistic model, so a fitted logistic regression is calibrated.

    Returns a 50/25/25 train/validation/test split, stratified on the label.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logits = X @ np.array([1.2, -0.8, 0.6, 0.0, 0.0]) - 3.8
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=seed
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def expected_cost(y: np.ndarray, p: np.ndarray, t: float, cost_fp: float, cost_fn: float):
    pred = p >= t
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    return float(cost_fp * fp + cost_fn * fn)


def example_3_threshold_choice() -> None:
    """Pick the threshold that minimizes expected cost when a miss costs 10x a false alarm.

    The threshold is tuned on the validation split and scored once on the test split.
    """
    X_tr, y_tr, X_va, y_va, X_te, y_te = logistic_data()
    model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    p_va, p_te = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    cost_fp, cost_fn = 1.0, 10.0
    thresholds = np.round(np.linspace(0.01, 0.99, 99), 2)
    val_costs = [expected_cost(y_va, p_va, t, cost_fp, cost_fn) for t in thresholds]
    best = float(thresholds[int(np.argmin(val_costs))])
    theory = cost_fp / (cost_fp + cost_fn)
    rounded_theory = round(theory, 2)
    test_at_half = expected_cost(y_te, p_te, 0.5, cost_fp, cost_fn)
    test_at_theory = expected_cost(y_te, p_te, rounded_theory, cost_fp, cost_fn)
    test_at_best = expected_cost(y_te, p_te, best, cost_fp, cost_fn)
    test_oracle = min(expected_cost(y_te, p_te, t, cost_fp, cost_fn) for t in thresholds)
    saving = 1 - test_at_best / test_at_half
    sizes = (len(y_tr), len(y_va), len(y_te))
    roc, pr = roc_auc_score(y_te, p_te), average_precision_score(y_te, p_te)
    ll = log_loss(y_te, p_te)
    print(f"ex3 rows: train={sizes[0]} validation={sizes[1]} test={sizes[2]}")
    print(f"ex3 test positive rate={y_te.mean():.3f} roc_auc={roc:.3f}")
    print(f"ex3 test pr_auc={pr:.3f} ({pr / y_te.mean():.1f}x the positive rate) log_loss={ll:.3f}")
    print(f"ex3 best threshold on validation={best:.2f} theory={theory:.3f}")
    print(
        f"ex3 test cost at 0.5={test_at_half:.0f} at {rounded_theory}={test_at_theory:.0f} "
        f"at validation-tuned {best:.2f}={test_at_best:.0f}"
    )
    print(f"ex3 test cost at the best threshold chosen on test itself={test_oracle:.0f}")
    print(f"ex3 saving vs 0.5 on test={saving:.0%}")
    assert sizes == (20_000, 10_000, 10_000)
    assert 0.04 < y_te.mean() < 0.07
    assert abs(roc - 0.84) < 0.01
    assert abs(pr - 0.31) < 0.01 and round(pr / y_te.mean()) == 6
    assert abs(ll - 0.16) < 0.005
    assert round(theory, 3) == 0.091 and rounded_theory == 0.09
    assert best == 0.10
    assert np.allclose(
        [test_at_half, test_at_theory, test_at_best], [5_000, 3_300, 3_200], rtol=0.01
    )
    assert abs(saving - 0.36) < 0.02
    assert abs(best - theory) <= 0.03, "calibrated model: optimal cutoff near c_fp/(c_fp+c_fn)"
    assert test_at_best <= 1.03 * test_oracle


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    X_tr, y_tr, _, _, X_te, y_te = logistic_data()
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
