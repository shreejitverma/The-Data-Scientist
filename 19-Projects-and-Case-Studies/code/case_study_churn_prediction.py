"""Numbers quoted in 02-Case-Study-Churn-Prediction.md.

Telecom churn (90-Archive/Legacy/data/churn.csv, 3,333 customers) analyzed end to end: data audit,
EDA, cross-validated model comparison, a retention-offer threshold chosen from costs on
out-of-fold predictions, one final test-set read, and permutation importance.

Run from this folder: python case_study_churn_prediction.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATA = Path(__file__).resolve().parents[2] / "90-Archive" / "Legacy" / "data" / "churn.csv"
SEED = 0

# Business assumptions for the retention campaign, stated up front and varied in step 5.
OFFER_COST = 50.0  # dollars per contacted customer: a bill credit plus agent time
SAVE_RATE = 0.30  # share of would-be churners who stay because of the offer
HORIZON_MONTHS = 12  # revenue a saved customer brings, in months of their current bill
SPLIT_SD = 0.016  # test-AUC SD across 30 splits, from end_to_end_project_checklist.py


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    assert df.shape == (3333, 21)
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Base features, base plus two engineered ones, the label and each customer's monthly bill.

    Dropped on purpose: Phone (an identifier), the four Charge columns (an exact linear function of
    minutes), State and Area Code (inconsistent with each other, see the audit).
    """
    base = pd.DataFrame(
        {
            "account_length": df["Account Length"],
            "intl_plan": df["Int'l Plan"].eq("yes").astype(int),
            "vmail_plan": df["VMail Plan"].eq("yes").astype(int),
            "vmail_messages": df["VMail Message"],
            "day_mins": df["Day Mins"],
            "day_calls": df["Day Calls"],
            "eve_mins": df["Eve Mins"],
            "eve_calls": df["Eve Calls"],
            "night_mins": df["Night Mins"],
            "night_calls": df["Night Calls"],
            "intl_mins": df["Intl Mins"],
            "intl_calls": df["Intl Calls"],
            "custserv_calls": df["CustServ Calls"],
        }
    )
    monthly = df[["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"]].sum(axis=1)
    engineered = base.assign(
        monthly_charge=monthly, service_calls_4plus=(base["custserv_calls"] >= 4).astype(int)
    )
    y = df["Churn?"].eq("True.").astype(int).to_numpy()
    assert base.notna().all().all() and set(np.unique(y)) == {0, 1}
    charges = ["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"]
    dropped = [*charges, "State", "Area Code"]
    assert len(df.columns) == len(base.columns) + len(dropped) + 2  # plus Phone and the label
    print(f"features kept={base.shape[1]} redundant or unreliable dropped={len(dropped)} of 21")
    assert set(dropped) <= set(df.columns) and len(set(dropped)) == 6
    return base, engineered, y, monthly.to_numpy()


def step_1_audit(df: pd.DataFrame) -> None:
    y = df["Churn?"].eq("True.")
    print(f"audit rows={len(df)} cols={df.shape[1]} churners={y.sum()} rate={y.mean():.3f}")
    print(f"audit missing={df.isna().sum().sum()} duplicate rows={df.duplicated().sum()}")
    assert y.sum() == 483 and round(y.mean(), 3) == 0.145
    assert df.isna().sum().sum() == 0 and df.duplicated().sum() == 0
    assert df["Phone"].is_unique, "Phone is a row identifier, never a feature"

    medians = {}
    for period in ["Day", "Eve", "Night", "Intl"]:
        rate = df[f"{period} Charge"] / df[f"{period} Mins"].replace(0, np.nan)
        print(f"audit {period} charge per minute median={rate.median():.3f} sd={rate.std():.5f}")
        assert rate.std() < 1e-3, "charge is a fixed tariff times minutes: redundant column"
        medians[period] = round(rate.median(), 3)
        if period == "Day":
            assert round(rate.std(), 5) == 0.00003
    assert medians == {"Day": 0.17, "Eve": 0.085, "Night": 0.045, "Intl": 0.27}

    codes = df["Area Code"].value_counts()
    states_per_code = df.groupby("Area Code")["State"].nunique()
    print(f"audit area codes={codes.to_dict()} states per code={states_per_code.to_dict()}")
    assert len(codes) == 3 and (states_per_code >= 50).all(), "three California codes, all states"
    assert df["State"].nunique() == 51 and (states_per_code == 51).all()


def step_2_eda(df: pd.DataFrame) -> None:
    y = df["Churn?"].eq("True.")
    intl = y.groupby(df["Int'l Plan"]).mean()
    service = y.groupby(df["CustServ Calls"] >= 4).mean()
    vmail = y.groupby(df["VMail Plan"]).mean()
    monthly = df[["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"]].sum(axis=1)
    decile = pd.qcut(monthly, 10, labels=False)
    top = y[decile == 9].mean()
    rest = y[decile < 9].mean()
    print(f"eda churn intl plan yes={intl['yes']:.3f} no={intl['no']:.3f}")
    print(f"eda churn service calls >=4 {service[True]:.3f} <4 {service[False]:.3f}")
    print(f"eda churn vmail plan yes={vmail['yes']:.3f} no={vmail['no']:.3f}")
    print(f"eda monthly bill mean={monthly.mean():.2f} top-decile churn={top:.3f} rest={rest:.3f}")
    print(f"eda top-decile bill starts at {monthly[decile == 9].min():.2f}")
    assert round(intl["yes"], 3) == 0.424 and round(intl["no"], 3) == 0.115
    assert round(service[True], 3) == 0.517 and round(service[False], 3) == 0.113
    assert round(vmail["yes"], 3) == 0.087 and round(vmail["no"], 3) == 0.167
    assert round(top, 2) == 0.63 and rest < 0.12
    assert (round(top, 3), round(rest, 3)) == (0.63, 0.091)
    assert round(monthly[decile == 9].min(), 2) == 73.01
    assert round(monthly.mean(), 2) == 59.45


def models() -> dict:
    return {
        "dummy (prior)": (DummyClassifier(strategy="prior"), "base"),
        "logistic": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), "base"),
        "logistic + 2 features": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "engineered",
        ),
        "gradient boosting": (
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=SEED),
            "base",
        ),
    }


def profit(y: np.ndarray, contact: np.ndarray, monthly: np.ndarray, save_rate: float) -> float:
    """Expected campaign profit: saved revenue from contacted churners minus every offer's cost."""
    saved = (y == 1) & contact
    return float(np.sum(saved * save_rate * HORIZON_MONTHS * monthly) - OFFER_COST * contact.sum())


def ev_contact(p: np.ndarray, monthly: np.ndarray, save_rate: float) -> np.ndarray:
    """Contact a customer when expected saved revenue exceeds the offer cost."""
    return p * save_rate * HORIZON_MONTHS * monthly > OFFER_COST


def step_3_to_5(base: pd.DataFrame, eng: pd.DataFrame, y: np.ndarray, monthly: np.ndarray) -> None:
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=SEED)
    frames = {"base": base, "engineered": eng}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Step 3: compare candidates on out-of-fold predictions inside the training set only.
    oof = {}
    metrics = {}
    for name, (est, feats) in models().items():
        X = frames[feats].iloc[tr]
        p = cross_val_predict(est, X, y[tr], cv=cv, method="predict_proba")[:, 1]
        oof[name] = p
        auc, ap, brier = (
            roc_auc_score(y[tr], p),
            average_precision_score(y[tr], p),
            brier_score_loss(y[tr], p),
        )
        print(f"cv {name:22s} roc_auc={auc:.3f} pr_auc={ap:.3f} brier={brier:.4f}")
        metrics[name] = (auc, ap, brier)
    cv_auc = {k: roc_auc_score(y[tr], v) for k, v in oof.items()}
    cv_ap = {k: average_precision_score(y[tr], v) for k, v in oof.items()}
    assert round(cv_auc["dummy (prior)"], 2) == 0.50
    assert cv_ap["gradient boosting"] > cv_ap["logistic + 2 features"] > cv_ap["logistic"]
    assert cv_ap["gradient boosting"] > 1.8 * cv_ap["logistic"]
    dummy = metrics.pop("dummy (prior)")
    assert (round(dummy[0], 3), round(dummy[1], 3), round(dummy[2], 4)) == (0.498, 0.144, 0.1239)
    expected = {
        "logistic": (0.806, 0.444, 0.1010),
        "logistic + 2 features": (0.845, 0.458, 0.0994),
        "gradient boosting": (0.905, 0.845, 0.0435),
    }
    for name, (auc, ap, brier) in expected.items():
        got = metrics[name]
        assert np.allclose(got[:2], (auc, ap), rtol=0, atol=0.001) and abs(got[2] - brier) < 1e-4

    # Step 4: choose the decision rule on out-of-fold predictions, then read the test set once.
    p_oof = oof["gradient boosting"]
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    oof_profit = [profit(y[tr], p_oof >= t, monthly[tr], SAVE_RATE) for t in grid]
    best_t = float(grid[int(np.argmax(oof_profit))])
    breakeven = OFFER_COST / (SAVE_RATE * HORIZON_MONTHS * monthly.mean())
    print(f"threshold best global on OOF={best_t:.2f} break-even at mean bill={breakeven:.3f}")
    assert abs(best_t - 0.14) < 0.015 and round(breakeven, 3) == 0.234

    est = models()["gradient boosting"][0].fit(base.iloc[tr], y[tr])
    p_te = est.predict_proba(base.iloc[te])[:, 1]
    yt, mt = y[te], monthly[te]
    auc_te, ap_te = roc_auc_score(yt, p_te), average_precision_score(yt, p_te)
    print(f"test n={len(te)} churners={yt.sum()} roc_auc={auc_te:.3f} pr_auc={ap_te:.3f}")

    raw = load().iloc[te]
    rule = (raw["Int'l Plan"].eq("yes") | (raw["CustServ Calls"] >= 4)).to_numpy()
    strategies = {
        "contact nobody": np.zeros(len(te), dtype=bool),
        "contact everybody": np.ones(len(te), dtype=bool),
        "rule: intl plan or 4+ calls": rule,
        "model, threshold 0.5": p_te >= 0.5,
        f"model, OOF threshold {best_t:.2f}": p_te >= best_t,
        "model, per-customer EV rule": ev_contact(p_te, mt, SAVE_RATE),
    }
    results = {}
    counts = {}
    for name, contact in strategies.items():
        pr = profit(yt, contact, mt, SAVE_RATE)
        caught = int(((yt == 1) & contact).sum())
        results[name] = pr
        counts[name] = (int(contact.sum()), caught)
        print(
            f"test {name:30s} contacted={contact.sum():4d} churners hit={caught:3d} "
            f"profit=${pr:,.0f}"
        )
    best_model = max(v for k, v in results.items() if k.startswith("model"))
    assert results["contact everybody"] < 0, "blanket offers lose money"
    assert results["rule: intl plan or 4+ calls"] > 0
    assert best_model > 1.5 * results["rule: intl plan or 4+ calls"]
    assert results["model, per-customer EV rule"] > results["model, threshold 0.5"]
    assert round(results["rule: intl plan or 4+ calls"]) == 7004
    assert counts["rule: intl plan or 4+ calls"] == (146, 69)
    assert round(results["contact everybody"]) == -13_235 and counts["contact everybody"] == (
        834,
        121,
    )
    model_rows = {
        "model, threshold 0.5": (110, 102, 18_661),
        f"model, OOF threshold {best_t:.2f}": (135, 109, 19_066),
        "model, per-customer EV rule": (125, 108, 19_367),
    }
    for name, (n_contact, n_hit, pr) in model_rows.items():
        assert abs(counts[name][0] - n_contact) <= 1 and abs(counts[name][1] - n_hit) <= 1
        assert abs(results[name] - pr) < 100
    assert abs(auc_te - 0.956) < 0.001 and abs(ap_te - 0.924) < 0.001
    gap = auc_te - cv_auc["gradient boosting"]
    print(f"test ROC AUC minus CV ROC AUC={gap:.3f}, {gap / SPLIT_SD:.1f} split-noise SDs")
    assert abs(gap - 0.051) < 0.002 and 2.5 < gap / SPLIT_SD < 3.5
    model_profits = [results[name] for name in model_rows]
    print(
        f"test best model / rule profit={best_model / results['rule: intl plan or 4+ calls']:.2f}, "
        f"model rules max/min - 1={max(model_profits) / min(model_profits) - 1:.3f}"
    )
    assert 2.5 < best_model / results["rule: intl plan or 4+ calls"] < 3
    assert max(model_profits) / min(model_profits) - 1 < 0.05

    # Step 5: sensitivity of the decision rule to the least certain assumption, the save rate.
    for s, n_contact, pr in [(0.15, 116, 6_689), (0.30, 125, 19_367), (0.50, 135, 36_277)]:
        c = ev_contact(p_te, mt, s)
        print(
            f"sensitivity save_rate={s:.2f} contacted={c.sum():3d} "
            f"profit=${profit(yt, c, mt, s):,.0f}"
        )
        assert profit(yt, c, mt, s) > 0
        assert abs(c.sum() - n_contact) <= 1 and abs(profit(yt, c, mt, s) - pr) < 100

    imp = permutation_importance(
        est, base.iloc[te], yt, scoring="average_precision", n_repeats=5, random_state=SEED
    )
    order = np.argsort(imp.importances_mean)[::-1]
    top = [base.columns[i] for i in order[:4]]
    for i in order[:5]:
        print(f"importance {base.columns[i]:16s} drop in PR AUC={imp.importances_mean[i]:.3f}")
    assert set(top[:3]) <= {"day_mins", "custserv_calls", "intl_plan", "eve_mins", "intl_calls"}
    top5 = [base.columns[i] for i in order[:5]]
    assert top5 == ["day_mins", "intl_plan", "custserv_calls", "intl_calls", "vmail_plan"]
    drops = imp.importances_mean[order[:5]]
    assert np.allclose(drops, [0.457, 0.303, 0.267, 0.138, 0.135], rtol=0, atol=0.001)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        raw_df = load()
        step_1_audit(raw_df)
        step_2_eda(raw_df)
        step_3_to_5(*build_features(raw_df))
