"""Numbers quoted in 01-End-to-End-Project-Checklist.md.

Three checklist gates made concrete on the archive churn data (90-Archive/Legacy/data/churn.csv):
the value ceiling of a model before building it, a single-feature leakage screen, and the spread of
a test metric across random splits.

Run from this folder: python end_to_end_project_checklist.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATA = Path(__file__).resolve().parents[2] / "90-Archive" / "Legacy" / "data" / "churn.csv"


def load() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA)
    y = df["Churn?"].eq("True.").astype(int).to_numpy()
    X = pd.DataFrame(
        {
            "account_length": df["Account Length"],
            "intl_plan": df["Int'l Plan"].eq("yes").astype(int),
            "vmail_plan": df["VMail Plan"].eq("yes").astype(int),
            "vmail_messages": df["VMail Message"],
            "day_mins": df["Day Mins"],
            "eve_mins": df["Eve Mins"],
            "night_mins": df["Night Mins"],
            "intl_mins": df["Intl Mins"],
            "intl_calls": df["Intl Calls"],
            "custserv_calls": df["CustServ Calls"],
        }
    )
    return X, y


def example_1_value_ceiling() -> None:
    """Before modeling: what is a perfect model worth, and what does a realistic one keep?"""
    customers, churn_rate = 100_000, 0.145
    monthly_bill, months, save_rate, offer_cost = 59.45, 12, 0.30, 50.0
    churners = customers * churn_rate
    value_per_save = monthly_bill * months
    perfect = churners * (save_rate * value_per_save - offer_cost)
    # A realistic model: contact 20 percent of the base and catch 70 percent of churners.
    contacted, caught = 0.20 * customers, 0.70 * churners
    realistic = caught * save_rate * value_per_save - contacted * offer_cost
    print(f"ex1 churners={churners:,.0f} value per save=${value_per_save:,.0f}")
    print(f"ex1 perfect-model ceiling=${perfect:,.0f} realistic=${realistic:,.0f}")
    print(f"ex1 realistic share of ceiling={realistic / perfect:.0%}")
    assert round(churners) == 14_500 and round(value_per_save) == 713
    assert round(perfect / 1e6, 2) == 2.38 and round(realistic / 1e6, 2) == 1.17
    assert round(realistic / perfect, 2) == 0.49


def example_2_leakage_screen() -> None:
    """Single-feature AUC screen: any one column that nearly separates the classes is a suspect."""
    X, y = load()
    rng = np.random.default_rng(0)
    # Injected leak: a field the CRM fills in when a customer asks to cancel, i.e. after the label.
    leak = np.where(y == 1, rng.integers(1, 30, len(y)), 0) * (rng.random(len(y)) < 0.9)
    X = X.assign(days_since_cancel_request=leak)
    aucs = {}
    for col in X.columns:
        a = roc_auc_score(y, X[col])
        aucs[col] = max(a, 1 - a)
    ranked = sorted(aucs.items(), key=lambda kv: -kv[1])
    for col, a in ranked[:4]:
        print(f"ex2 single-feature AUC {col:26s} {a:.3f}")
    assert ranked[0][0] == "days_since_cancel_request" and ranked[0][1] > 0.94
    assert ranked[1][1] < 0.70, "no honest single feature comes close"
    assert round(aucs["day_mins"], 3) == 0.640 and round(aucs["custserv_calls"], 3) == 0.608
    assert round(ranked[0][1], 3) == 0.944 and round(aucs["intl_plan"], 3) == 0.609


def example_3_split_variance(n_splits: int = 30) -> None:
    """The same model on 30 random 75/25 splits: how much does the test AUC move by luck?"""
    X, y = load()
    aucs, base_acc = [], []
    for seed in range(n_splits):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=seed
        )
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        p = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        aucs.append(roc_auc_score(y_te, p))
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        base_acc.append(accuracy_score(y_te, dummy.predict(X_te)))
    a = np.array(aucs)
    print(f"ex3 majority-class accuracy={np.mean(base_acc):.3f}")
    print(
        f"ex3 logistic test AUC over {n_splits} splits: mean={a.mean():.3f} sd={a.std(ddof=1):.3f} "
        f"min={a.min():.3f} max={a.max():.3f}"
    )
    assert round(np.mean(base_acc), 3) == 0.855
    assert round(a.mean(), 2) == 0.82 and 0.01 < a.std(ddof=1) < 0.03
    assert a.max() - a.min() > 0.05
    fitted = [a.mean(), a.std(ddof=1), a.min(), a.max()]
    assert np.allclose(fitted, [0.819, 0.016, 0.784, 0.843], rtol=0, atol=0.001)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        example_1_value_ceiling()
        example_2_leakage_screen()
        example_3_split_variance()
