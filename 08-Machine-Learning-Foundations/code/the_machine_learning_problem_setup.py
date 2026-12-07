"""Numbers quoted in 01-The-Machine-Learning-Problem-Setup.md.

Run from this folder: python the_machine_learning_problem_setup.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    ndcg_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def example_1_erm_constant_model() -> None:
    """The constant that minimizes empirical risk depends on the loss: mean, median, quantile."""
    rng = np.random.default_rng(0)
    y = rng.lognormal(mean=3.0, sigma=1.0, size=1_001)  # skewed, like order values
    grid = np.linspace(y.min(), y.max(), 200_001)
    # Evaluate the empirical risk of every constant on a fine grid (vectorized in chunks).
    best = {}
    for name, loss in {
        "squared": lambda c: ((y[:, None] - c[None, :]) ** 2).mean(axis=0),
        "absolute": lambda c: np.abs(y[:, None] - c[None, :]).mean(axis=0),
        "pinball_0.9": lambda c: np.maximum(
            0.9 * (y[:, None] - c[None, :]), (0.9 - 1) * (y[:, None] - c[None, :])
        ).mean(axis=0),
    }.items():
        risks = np.concatenate([loss(chunk) for chunk in np.array_split(grid, 200)])
        best[name] = grid[int(np.argmin(risks))]
    mean, median, q90 = y.mean(), np.median(y), np.quantile(y, 0.9)
    print(f"ex1 mean={mean:.2f} argmin squared={best['squared']:.2f}")
    print(f"ex1 median={median:.2f} argmin absolute={best['absolute']:.2f}")
    print(f"ex1 q90={q90:.2f} argmin pinball(0.9)={best['pinball_0.9']:.2f}")
    assert abs(best["squared"] - mean) < 0.01
    print(f"ex1 mean is {mean / median - 1:.0%} above the median")
    assert round(mean / median - 1, 2) == 0.64
    assert abs(best["absolute"] - median) < 0.02
    assert abs(best["pinball_0.9"] - q90) < 0.05
    assert round(mean, 2) == 30.67 and round(median, 2) == 18.65 and round(q90, 2) == 68.68


def example_2_regression_baselines() -> None:
    """Diabetes progression: a linear model versus the mean and median baselines."""
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
    rows = {}
    for name, model in {
        "dummy mean": DummyRegressor(strategy="mean"),
        "dummy median": DummyRegressor(strategy="median"),
        "linear regression": LinearRegression(),
    }.items():
        pred = model.fit(X_tr, y_tr).predict(X_te)
        rows[name] = (mean_absolute_error(y_te, pred), r2_score(y_te, pred))
        print(f"ex2 {name:18s} MAE={rows[name][0]:.1f} R2={rows[name][1]:.3f}")
    assert round(rows["dummy mean"][0], 1) == 58.3 and round(rows["dummy mean"][1], 3) == 0.0
    assert round(rows["dummy median"][0], 1) == 58.3 and round(rows["dummy median"][1], 3) == -0.038
    assert abs(rows["linear regression"][0] - 45.1) < 0.1
    assert abs(rows["linear regression"][1] - 0.359) < 0.001
    skill = 1 - rows["linear regression"][0] / rows["dummy median"][0]
    print(f"ex2 MAE skill vs median baseline={skill:.0%}")
    assert abs(skill - 0.23) < 0.01


def example_3_classification_baselines() -> None:
    """Breast cancer: majority class, class prior, and a scaled logistic regression."""
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    out = {}
    for name, model in {
        "most_frequent": DummyClassifier(strategy="most_frequent"),
        "prior": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }.items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        out[name] = (
            accuracy_score(y_te, model.predict(X_te)),
            log_loss(y_te, p),
            roc_auc_score(y_te, p),
        )
        acc, ll, auc = out[name]
        print(f"ex3 {name:14s} accuracy={acc:.3f} log_loss={ll:.3f} roc_auc={auc:.3f}")
    assert round(y_te.mean(), 3) == 0.629
    assert round(out["most_frequent"][0], 3) == 0.629
    assert round(out["most_frequent"][1], 3) == 13.359  # hard 0/1 probabilities, clipped
    assert round(out["prior"][1], 3) == 0.659  # close to the entropy of the base rate
    assert out["most_frequent"][2] == 0.5 and out["prior"][2] == 0.5
    assert abs(out["logistic"][0] - 0.96) < 0.01 and abs(out["logistic"][2] - 0.99) < 0.01
    assert abs(out["logistic"][1] - 0.09) < 0.006
    pi = y_tr.mean()
    entropy = -(pi * np.log(pi) + (1 - pi) * np.log(1 - pi))
    print(f"ex3 train base rate={pi:.3f} entropy={entropy:.3f}")
    assert round(entropy, 3) == 0.661 and abs(entropy - out["prior"][1]) < 0.005
    removed = 1 - out["logistic"][1] / out["prior"][1]
    print(f"ex3 share of prior log loss removed by the features={removed:.0%}")
    assert abs(removed - 0.87) < 0.02


def example_4_ranking_metric() -> None:
    """NDCG@3 by hand: graded relevance of 5 results, ranked by a model score."""
    rel = np.array([3, 2, 0, 0, 1])  # true relevance of documents A..E
    score = np.array([0.6, 0.9, 0.7, 0.1, 0.2])  # model ranks B, C, A, E, D
    order = np.argsort(-score)
    discounts = 1 / np.log2(np.arange(2, 5))  # positions 1..3
    dcg = np.sum(rel[order][:3] * discounts)
    idcg = np.sum(np.sort(rel)[::-1][:3] * discounts)
    ndcg = dcg / idcg
    print(f"ex4 order={order.tolist()} dcg={dcg:.3f} idcg={idcg:.3f} ndcg@3={ndcg:.3f}")
    assert order.tolist() == [1, 2, 0, 4, 3]
    assert round(dcg, 3) == 3.500 and round(idcg, 3) == 4.762 and round(ndcg, 3) == 0.735
    assert np.isclose(ndcg, ndcg_score(rel[None, :], score[None, :], k=3))


if __name__ == "__main__":
    example_1_erm_constant_model()
    example_2_regression_baselines()
    example_3_classification_baselines()
    example_4_ranking_metric()
