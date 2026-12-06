"""Numbers quoted in 04-Testing-ML-Systems.md.

Run from this folder: python testing_ml_systems.py

The tests are written as plain functions returning results so the example can print them;
in a project each would be a pytest test asserting the same condition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

FEATURES = ["utilization", "late_payments", "income_k", "account_age_m"]


def make_data(n: int = 8000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "utilization": rng.beta(2, 4, n),
            "late_payments": rng.poisson(0.5, n),
            "income_k": rng.lognormal(4.0, 0.4, n),
            "account_age_m": rng.integers(1, 240, n),
        }
    )
    logit = (
        -2.0
        + 4.0 * df["utilization"]
        + 0.8 * df["late_payments"]
        - 0.025 * df["income_k"]
        - 0.006 * df["account_age_m"]
    )
    df["default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


# ---------------------------------------------------------------- data tests
def data_tests(df: pd.DataFrame) -> dict[str, bool]:
    return {
        "columns present": set(FEATURES + ["customer_id", "default"]) <= set(df.columns),
        "customer_id unique": df["customer_id"].is_unique,
        "no nulls in features": not df[FEATURES].isna().any().any(),
        "utilization in [0, 1]": df["utilization"].between(0, 1).all(),
        "late_payments non-negative int": (df["late_payments"] >= 0).all()
        and pd.api.types.is_integer_dtype(df["late_payments"]),
        "label is 0/1": set(df["default"].unique()) <= {0, 1},
        "default rate in [0.05, 0.40]": 0.05 <= df["default"].mean() <= 0.40,
    }


def example_1_data_tests() -> None:
    clean = make_data()
    broken = clean.copy()
    broken.loc[:99, "utilization"] *= 100  # a batch arrives in percent instead of a fraction
    broken = pd.concat([broken, broken.head(5)], ignore_index=True)  # duplicated rows
    ok_clean, ok_broken = data_tests(clean), data_tests(broken)
    failed = [k for k, v in ok_broken.items() if not v]
    lo, hi = broken.loc[:99, "utilization"].min(), broken.loc[:99, "utilization"].max()
    print(f"ex1 clean batch: {sum(ok_clean.values())}/{len(ok_clean)} checks pass")
    print(f"ex1 broken batch fails: {failed}")
    print(f"ex1 percent-scaled utilization range: {lo:.0f} to {hi:.0f}")
    assert all(ok_clean.values())
    assert (round(lo), round(hi)) == (3, 73)
    assert failed == ["customer_id unique", "utilization in [0, 1]"]


# ---------------------------------------------------------------- model tests
def fit(train: pd.DataFrame, monotone: bool, features: list[str] = FEATURES) -> Pipeline:
    """The pipeline takes the whole record and selects its own columns, as in serving."""
    cst = [1, 1, -1, -1] if monotone else None
    model = Pipeline(
        [
            ("select", ColumnTransformer([("keep", "passthrough", features)], remainder="drop")),
            (
                "gbm",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.1,
                    max_leaf_nodes=31,
                    monotonic_cst=cst,
                    random_state=0,
                ),
            ),
        ]
    )
    return model.fit(train.drop(columns="default"), train["default"])


def directional_violation_rate(model, X: pd.DataFrame, col: str, delta: float) -> float:
    """Share of rows whose predicted risk falls when `col` rises by `delta` (should be 0)."""
    p0 = model.predict_proba(X)[:, 1]
    p1 = model.predict_proba(X.assign(**{col: X[col] + delta}))[:, 1]
    return float(np.mean(p1 < p0 - 1e-9))


def invariance_max_change(model, X: pd.DataFrame) -> float:
    """Shuffling customer_id in the full record must not change any prediction."""
    shuffled = X.assign(customer_id=np.random.default_rng(1).permutation(X["customer_id"]))
    p0 = model.predict_proba(X)[:, 1]
    p1 = model.predict_proba(shuffled)[:, 1]
    return float(np.max(np.abs(p1 - p0)))


def minimum_functionality(model) -> tuple[float, float]:
    """Hand-built prototypes: an obviously safe and an obviously risky applicant."""
    safe = pd.DataFrame([[0.05, 0, 120.0, 200]], columns=FEATURES)
    risky = pd.DataFrame([[0.95, 4, 20.0, 3]], columns=FEATURES)
    return model.predict_proba(safe)[0, 1], model.predict_proba(risky)[0, 1]


def example_2_behavioral_tests() -> dict:
    df = make_data()
    train, test = train_test_split(df, test_size=0.3, random_state=0, stratify=df["default"])
    free, mono = fit(train, monotone=False), fit(train, monotone=True)
    X_test = test.drop(columns="default")
    out = {}
    for name, model in (("unconstrained", free), ("monotone", mono)):
        auc = roc_auc_score(test["default"], model.predict_proba(X_test)[:, 1])
        dir_util = directional_violation_rate(model, X_test, "utilization", 0.05)
        dir_late = directional_violation_rate(model, X_test, "late_payments", 1)
        inv = invariance_max_change(model, X_test)
        p_safe, p_risky = minimum_functionality(model)
        out[name] = (auc, dir_util, dir_late)
        print(
            f"ex2 {name:13s} auc={auc:.4f} DIR util={dir_util:.3f} late={dir_late:.3f} "
            f"INV max change={inv:.1e} MFT safe={p_safe:.3f} risky={p_risky:.3f}"
        )
        assert inv == 0.0
        assert p_safe < 0.10 and p_risky > 0.50
    leaky = fit(train, monotone=False, features=FEATURES + ["customer_id"])
    inv_leaky = invariance_max_change(leaky, X_test)
    print(f"ex2 model that also reads customer_id: INV max change={inv_leaky:.2f}")
    assert inv_leaky > 0.5
    print(f"ex2 test default rate={test['default'].mean():.3f}")
    assert round(test["default"].mean(), 3) == 0.122
    assert np.allclose(out["unconstrained"], [0.69, 0.38, 0.11], rtol=0, atol=0.02)
    assert abs(out["monotone"][0] - 0.75) < 0.02 and out["monotone"][1:] == (0.0, 0.0)
    assert out["monotone"][0] - out["unconstrained"][0] > 0.03
    return {"out": out, "test": test, "mono": mono}


# ---------------------------------------------------------------- regression test
def bootstrap_se_auc(y, p, n_boot: int = 500, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals.append(roc_auc_score(y[idx], p[idx]))
    return float(np.std(vals, ddof=1))


def example_3_metric_regression_test(state: dict) -> None:
    test, mono = state["test"], state["mono"]
    X_test = test.drop(columns="default")
    p = mono.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(test["default"], p)
    se = bootstrap_se_auc(test["default"], p)
    baseline_auc = round(auc, 3)  # value stored in the repo when this model was accepted
    tolerance = 2 * se
    print(f"ex3 baseline auc={baseline_auc:.3f} bootstrap se={se:.4f} tolerance={tolerance:.4f}")
    fresh = make_data(seed=1)
    fresh_train, _ = train_test_split(
        fresh, test_size=0.3, random_state=0, stratify=fresh["default"]
    )
    retrain_auc = roc_auc_score(
        test["default"], fit(fresh_train, monotone=True).predict_proba(X_test)[:, 1]
    )
    print(
        f"ex3 healthy retrain on a fresh batch auc={retrain_auc:.4f} "
        f"passes={retrain_auc >= baseline_auc - tolerance}"
    )
    broken_auc = {}
    for col in ("utilization", "account_age_m"):
        broken = X_test.assign(**{col: test[col].mean()})  # feature pipeline broke
        broken_auc[col] = roc_auc_score(test["default"], mono.predict_proba(broken)[:, 1])
        passes = broken_auc[col] >= baseline_auc - tolerance
        print(f"ex3 {col} frozen at its mean: auc={broken_auc[col]:.4f} passes={passes}")
    gate = baseline_auc - tolerance
    assert abs(baseline_auc - 0.75) < 0.01 and abs(se - 0.014) < 0.001
    assert abs(tolerance - 0.028) < 0.002 and abs(gate - 0.72) < 0.01
    assert abs(retrain_auc - 0.75) < 0.01 and retrain_auc > gate + 0.01
    assert abs(broken_auc["utilization"] - 0.71) < 0.01
    assert broken_auc["utilization"] < gate - 0.005, "the gate catches a key feature"
    assert abs(broken_auc["account_age_m"] - 0.73) < 0.01
    assert broken_auc["account_age_m"] > gate + 0.005, "a minor break slips through"


# ---------------------------------------------------------------- ML test score
def ml_test_score(sections: dict[str, list[float]]) -> tuple[dict[str, float], float]:
    """Breck et al. 2017: 0.5 per test done manually, 1 if automated; final = min over sections."""
    totals = {k: sum(v) for k, v in sections.items()}
    return totals, min(totals.values())


def example_4_ml_test_score() -> None:
    team = {
        "data": [1, 1, 0.5, 0.5, 0, 1, 0],
        "model": [1, 1, 1, 0.5, 0.5, 1, 0.5],
        "infrastructure": [1, 0.5, 1, 1, 0, 0.5, 1],
        "monitoring": [0.5, 0, 0, 0.5, 0, 0.5, 0],
    }
    totals, score = ml_test_score(team)
    print(f"ex4 section totals={totals} final ML Test Score={score}")
    assert all(len(v) == 7 for v in team.values())
    assert totals == {"data": 4.0, "model": 5.5, "infrastructure": 5.0, "monitoring": 1.5}
    assert score == 1.5


if __name__ == "__main__":
    with threadpool_limits(1):
        example_1_data_tests()
        state = example_2_behavioral_tests()
        example_3_metric_regression_test(state)
        example_4_ml_test_score()
