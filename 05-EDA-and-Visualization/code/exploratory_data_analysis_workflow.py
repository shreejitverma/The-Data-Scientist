"""Numbers quoted in 01-Exploratory-Data-Analysis-Workflow.md.

A synthetic subscription dataset with planted problems (duplicates, a sentinel code, messy
category labels, a constant column, a leaking column) and a first-look profile that finds them.

Run from this folder: python exploratory_data_analysis_workflow.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_CUSTOMERS = 5_000
N_DUPLICATES = 40


def make_customers(seed: int = 7) -> pd.DataFrame:
    """Customers of a subscription product; churned is the target."""
    rng = np.random.default_rng(seed)
    n = N_CUSTOMERS
    plan = rng.choice(["basic", "pro", "enterprise"], size=n, p=[0.6, 0.3, 0.1])
    tenure = rng.integers(1, 61, size=n)
    tickets = rng.poisson(1.2, size=n)
    spend = np.round(rng.lognormal(mean=3.5, sigma=0.6, size=n), 2)
    days_idle = rng.exponential(10, size=n).round()
    age = rng.integers(18, 80, size=n).astype(float)

    logit = -2.2 + 0.35 * tickets - 0.03 * tenure + 0.04 * days_idle - 0.4 * (plan == "enterprise")
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))

    # Planted problems.
    messy = plan.astype(object)
    flip = rng.random(n) < 0.08
    messy[flip & (plan == "pro")] = "Pro"
    messy[flip & (plan == "basic")] = "basic "
    age[rng.random(n) < 0.015] = -1  # sentinel code for "unknown"
    spend[rng.random(n) < 0.03] = np.nan  # missing at random
    # Leak: the cancellation reason is only recorded once a customer has churned.
    reason = np.where(
        churned & (rng.random(n) < 0.95),
        rng.choice(["price", "missing feature", "moved to competitor"], size=n),
        None,
    )

    df = pd.DataFrame(
        {
            "customer_id": np.arange(100_000, 100_000 + n),
            "plan": messy,
            "tenure_months": tenure,
            "support_tickets": tickets,
            "monthly_spend": spend,
            "days_since_login": days_idle,
            "age": age,
            "country": "US",
            "cancellation_reason": reason,
            "churned": churned.astype(int),
        }
    )
    dupes = df.sample(N_DUPLICATES, random_state=seed)
    return pd.concat([df, dupes], ignore_index=True)


def first_look(df: pd.DataFrame, target: str) -> dict:
    """The mechanical part of a first look: structure, quality, and leakage screens."""
    n = len(df)
    out: dict = {"rows": n, "cols": df.shape[1]}
    out["duplicate_rows"] = int(df.duplicated().sum())
    out["missing_frac"] = df.isna().mean().round(4).to_dict()
    nunique = df.nunique(dropna=True)
    out["constant_cols"] = nunique[nunique <= 1].index.tolist()
    out["id_like_cols"] = [c for c in df.columns if nunique[c] >= 0.95 * n]
    numeric = df.select_dtypes("number").drop(columns=[target])
    out["negative_where_impossible"] = {
        c: int((numeric[c] < 0).sum()) for c in numeric.columns if (numeric[c] < 0).any()
    }
    out["target_rate"] = float(df[target].mean())
    # Leakage screen: how well does each column alone rank the target?
    # Missingness itself is a feature, because leaks often appear as "filled only for positives".
    auc = {}
    for c in df.columns.drop([target]):
        col = df[c]
        if col.dtype.kind in "if":
            x = col.fillna(col.median())
        else:
            x = col.notna().astype(int) if col.isna().any() else col.astype("category").cat.codes
        if x.nunique() > 1:
            a = roc_auc_score(df[target], x)
            auc[c] = round(max(a, 1 - a), 3)
    out["single_feature_auc"] = dict(sorted(auc.items(), key=lambda kv: -kv[1]))
    return out


def example_1_first_look() -> None:
    df = make_customers()
    prof = first_look(df, "churned")
    print(f"ex1 rows={prof['rows']} cols={prof['cols']} duplicates={prof['duplicate_rows']}")
    print(f"ex1 constant={prof['constant_cols']} id_like={prof['id_like_cols']}")
    print(f"ex1 negative values={prof['negative_where_impossible']}")
    print(f"ex1 missing spend={prof['missing_frac']['monthly_spend']:.3f}")
    print(f"ex1 missing reason={prof['missing_frac']['cancellation_reason']:.3f}")
    print(f"ex1 target rate={prof['target_rate']:.3f}")
    print(f"ex1 single-feature AUC={prof['single_feature_auc']}")
    churner = df["churned"] == 1
    reason_filled = df["cancellation_reason"].notna()
    filled_churners = float(reason_filled[churner].mean())
    filled_stayers = int(reason_filled[~churner].sum())
    print(f"ex1 reason filled: churners={filled_churners:.3f} stayers={filled_stayers}")
    assert prof["rows"] == 5040 and prof["cols"] == 10
    assert prof["duplicate_rows"] == 40
    assert prof["constant_cols"] == ["country"]
    assert prof["id_like_cols"] == ["customer_id"]
    assert list(prof["negative_where_impossible"]) == ["age"]
    assert prof["negative_where_impossible"]["age"] == 82
    assert round(prof["missing_frac"]["monthly_spend"], 3) == 0.025
    assert round(prof["missing_frac"]["cancellation_reason"], 3) == 0.902
    assert round(prof["target_rate"], 3) == 0.104
    aucs = prof["single_feature_auc"]
    assert next(iter(aucs)) == "cancellation_reason", "the leak ranks first"
    assert aucs["cancellation_reason"] >= 0.97
    honest = [v for k, v in aucs.items() if k not in {"cancellation_reason", "customer_id"}]
    assert max(honest) < 0.75, "no honest feature comes close to the leak"
    assert aucs["cancellation_reason"] == 0.972
    assert aucs["tenure_months"] == 0.642
    assert aucs["support_tickets"] == 0.620
    assert aucs["days_since_login"] == 0.600
    rest = [aucs[c] for c in ("plan", "monthly_spend", "age", "customer_id")]
    assert sorted({round(v, 2) for v in rest}) == [0.50, 0.51]
    assert round(max(honest), 2) == 0.64
    assert round(filled_churners, 2) == 0.94 and filled_stayers == 0


def example_2_messy_labels() -> None:
    df = make_customers()
    raw = df["plan"].nunique()
    clean = df["plan"].str.strip().str.lower()
    print(f"ex2 plan labels raw={raw} after strip+lower={clean.nunique()}")
    print(f"ex2 raw counts={df['plan'].value_counts().to_dict()}")
    assert raw == 5 and clean.nunique() == 3


def example_3_question_driven() -> None:
    """Question: do customers who contact support more often churn more?"""
    df = make_customers().drop_duplicates()
    df = df.assign(age=df["age"].mask(df["age"] < 0))  # sentinel to missing before any summary
    bucket = pd.cut(df["support_tickets"], [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
    table = df.groupby(bucket, observed=True)["churned"].agg(["mean", "size"]).round(3)
    print("ex3 churn by tickets\n" + table.to_string())
    rates = table["mean"].to_numpy()
    assert np.all(np.diff(rates) > 0), "churn rises with every ticket bucket"
    assert rates.tolist() == [0.067, 0.080, 0.143, 0.193]
    assert table["size"].tolist() == [1470, 1802, 1118, 610]
    # The sentinel distorts a naive mean age.
    raw_mean = make_customers().drop_duplicates()["age"].mean()
    clean_mean = df["age"].mean()
    print(f"ex3 mean age raw={raw_mean:.1f} after sentinel->NaN={clean_mean:.1f}")
    assert round(raw_mean, 1) == 47.8 and round(clean_mean, 1) == 48.6
    assert round(clean_mean - raw_mean, 1) == 0.8


if __name__ == "__main__":
    example_1_first_look()
    example_2_messy_labels()
    example_3_question_driven()
