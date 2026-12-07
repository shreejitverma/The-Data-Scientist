"""Numbers quoted in 06-Take-Home-Assignments-and-Presentations.md.

Run from this folder: python take_home_assignments_and_presentations.py

A miniature take-home: a churn table with a planted leak, a baseline ladder, a time budget and a
grading rubric. The rubric weights are an illustrative assumption, not a published standard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def make_take_home(n: int = 12_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 60, n)
    monthly_fee = rng.choice([9.0, 19.0, 39.0], n, p=[0.5, 0.35, 0.15])
    logins_30d = rng.poisson(np.clip(12 - 0.1 * tenure + rng.normal(0, 3, n), 0.5, None))
    tickets_90d = rng.poisson(0.6, n)
    logit = -0.6 - 0.04 * tenure + 0.02 * monthly_fee - 0.12 * logins_30d + 0.45 * tickets_90d
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # Planted leak: the exit survey exists only for customers who already cancelled.
    exit_survey_sent = np.where(churned == 1, rng.random(n) < 0.9, rng.random(n) < 0.02).astype(int)
    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_fee": monthly_fee,
            "logins_30d": logins_30d,
            "tickets_90d": tickets_90d,
            "exit_survey_sent": exit_survey_sent,
            "churned": churned,
        }
    )


def example_1_leak_and_baselines() -> None:
    df = make_take_home()
    train, test = train_test_split(df, test_size=0.3, random_state=0, stratify=df["churned"])
    honest = ["tenure_months", "monthly_fee", "logins_30d", "tickets_90d"]
    leaky = honest + ["exit_survey_sent"]

    def auc(model, cols) -> float:
        model.fit(train[cols], train["churned"])
        return roc_auc_score(test["churned"], model.predict_proba(test[cols])[:, 1])

    results = {
        "dummy (prior)": auc(DummyClassifier(strategy="prior"), honest),
        "logistic, honest": auc(make_pipeline(StandardScaler(), LogisticRegression()), honest),
        "boosting, honest": auc(HistGradientBoostingClassifier(random_state=0), honest),
        "boosting, with leak": auc(HistGradientBoostingClassifier(random_state=0), leaky),
    }
    single = roc_auc_score(test["churned"], test["exit_survey_sent"])
    print(f"ex1 churn rate={df['churned'].mean():.3f}")
    for k, v in results.items():
        print(f"ex1 {k:22s} AUC={v:.4f}")
    print(f"ex1 the leak column alone scores AUC={single:.4f}")
    assert round(df["churned"].mean(), 3) == 0.114
    assert results["dummy (prior)"] == 0.5 and abs(results["logistic, honest"] - 0.73) < 0.01
    assert abs(results["boosting, honest"] - 0.67) < 0.02
    assert abs(results["boosting, with leak"] - 0.97) < 0.02
    assert results["logistic, honest"] - results["boosting, honest"] > 0.03
    assert round(single, 4) == 0.9493


def example_2_time_budget() -> None:
    hours = 8
    shares = {
        "scope and plan": 0.10,
        "data checks and EDA": 0.25,
        "baselines and modeling": 0.30,
        "write-up and slides": 0.30,
        "review and reproducibility check": 0.05,
    }
    alloc = {k: round(v * hours, 1) for k, v in shares.items()}
    print(f"ex2 8-hour budget: {alloc}")
    assert abs(sum(shares.values()) - 1) < 1e-12
    assert list(alloc.values()) == [0.8, 2.0, 2.4, 2.4, 0.4]


def example_3_rubric() -> None:
    weights = {
        "problem framing": 0.20,
        "data handling and validity": 0.25,
        "modeling and evaluation": 0.20,
        "communication": 0.25,
        "code quality and reproducibility": 0.10,
    }
    fancy = {"problem framing": 2, "data handling and validity": 2, "modeling and evaluation": 5,
             "communication": 2, "code quality and reproducibility": 3}  # fmt: skip
    clear = {"problem framing": 5, "data handling and validity": 5, "modeling and evaluation": 3,
             "communication": 5, "code quality and reproducibility": 4}  # fmt: skip
    submissions = {"fancy": fancy, "clear": clear}
    score = {name: sum(weights[k] * s[k] for k in weights) for name, s in submissions.items()}
    print(f"ex3 weighted scores out of 5: {score}")
    assert round(score["fancy"], 2) == 2.7 and round(score["clear"], 2) == 4.5
    assert weights["communication"] == 0.25 > weights["modeling and evaluation"] == 0.20


if __name__ == "__main__":
    with threadpool_limits(1):
        example_1_leak_and_baselines()
    example_2_time_budget()
    example_3_rubric()
