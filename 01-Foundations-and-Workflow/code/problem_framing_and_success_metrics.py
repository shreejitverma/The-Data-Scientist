"""Numbers quoted in 03-Problem-Framing-and-Success-Metrics.md.

A retention campaign framed as a decision: whom to send a retention offer to.
Churn probabilities come from a known logistic model, so the value of every targeting policy
can be computed exactly in expectation.

Run from this folder: python problem_framing_and_success_metrics.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

VALUE = 200.0  # value of a retained customer
SAVE = 0.3  # probability the offer keeps a customer who would otherwise churn
COST = 10.0  # cost of one offer
N = 40_000
COEF = np.array([-0.9, 0.7, 1.1, 0.4])  # tenure, support tickets, usage drop, price increase
INTERCEPT = -2.3


def simulate(seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 4))
    p = 1 / (1 + np.exp(-(X @ COEF + INTERCEPT)))
    y = (rng.random(N) < p).astype(int)
    return X, p, y


def expected_profit(p_true: np.ndarray, target: np.ndarray) -> float:
    """Expected campaign profit: each targeted customer is worth p * SAVE * VALUE - COST."""
    return float(np.sum((p_true * SAVE * VALUE - COST)[target]))


def example_1_break_even() -> None:
    t = COST / (SAVE * VALUE)
    print(f"ex1 break-even churn probability={t:.4f}")
    assert round(t, 4) == 0.1667


def fitted_scores(X, y, cols):
    half = N // 2
    model = LogisticRegression(max_iter=1000).fit(X[:half, cols], y[:half])
    return model.predict_proba(X[half:, cols])[:, 1]


def example_2_policies() -> dict[str, float]:
    X, p, y = simulate()
    half = N // 2
    p_te, y_te, X_te = p[half:], y[half:], X[half:]
    t = COST / (SAVE * VALUE)
    score_full = fitted_scores(X, y, [0, 1, 2, 3])
    score_weak = fitted_scores(X, y, [0, 1])

    policies = {
        "nobody": np.zeros(half, dtype=bool),
        "everybody": np.ones(half, dtype=bool),
        "rule: usage drop > 1 sd": X_te[:, 2] > 1.0,
        "weak model (2 features)": score_weak > t,
        "full model": score_full > t,
        "oracle (true p)": p_te > t,
    }
    profit = {k: expected_profit(p_te, v) for k, v in policies.items()}
    for k, v in policies.items():
        print(f"ex2 {k:26s} targeted={v.sum():6d} profit={profit[k]:10.0f}")
    auc_full, auc_weak = roc_auc_score(y_te, score_full), roc_auc_score(y_te, score_weak)
    print(f"ex2 churn rate={y_te.mean():.3f} auc full={auc_full:.3f} weak={auc_weak:.3f}")

    assert round(y_te.mean(), 3) == 0.166
    assert {k: int(v.sum()) for k, v in policies.items()} == {
        "nobody": 0,
        "everybody": 20_000,
        "rule: usage drop > 1 sd": 3_128,
        "weak model (2 features)": 7_769,
        "full model": 6_783,
        "oracle (true p)": 6_746,
    }
    assert round(profit["everybody"]) == -1_301
    assert round(profit["rule: usage drop > 1 sd"]) == 41_121
    assert round(profit["full model"]) == 84_845
    assert round(profit["oracle (true p)"]) == 84_911
    assert round(auc_full, 3) == 0.838 and round(auc_weak, 3) == 0.732
    assert round(profit["weak model (2 features)"]) == 56_230
    # Sending to everybody loses money; the rule earns 48 percent of the model's value.
    assert round(profit["rule: usage drop > 1 sd"] / profit["full model"], 2) == 0.48
    assert round(profit["full model"] - profit["rule: usage drop > 1 sd"]) == 43_724
    assert round(profit["full model"] - profit["weak model (2 features)"]) == 28_615
    # The fitted model captures over 99 percent of the oracle's value.
    assert profit["full model"] / profit["oracle (true p)"] > 0.99
    return profit


def example_3_capacity() -> None:
    """The retention team can call only 1,000 customers: rank and take the top 1,000."""
    X, p, y = simulate()
    half = N // 2
    p_te = p[half:]
    score = fitted_scores(X, y, [0, 1, 2, 3])
    top = np.zeros(half, dtype=bool)
    top[np.argsort(-score)[:1000]] = True
    unconstrained = score > COST / (SAVE * VALUE)
    prof_top, prof_all = expected_profit(p_te, top), expected_profit(p_te, unconstrained)
    print(f"ex3 top-1000 profit={prof_top:.0f} vs unconstrained {unconstrained.sum()} targeted")
    print(f"ex3 top-1000 share of unconstrained profit={prof_top / prof_all:.2f}")
    print(f"ex3 precision in top 1000 (mean true p)={p_te[top].mean():.3f}")
    assert round(prof_top) == 33_940 and unconstrained.sum() == 6783
    assert round(1000 / unconstrained.sum(), 2) == 0.15
    assert round(prof_top / prof_all, 2) == 0.40
    assert round(p_te[top].mean(), 3) == 0.732


if __name__ == "__main__":
    example_1_break_even()
    example_2_policies()
    example_3_capacity()
