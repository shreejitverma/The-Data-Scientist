"""Numbers quoted in 08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md.

Run from this folder: python gradient_boosting_xgboost_lightgbm_and_catboost.py
CatBoost is not installed in this environment; the note shows it only as a labeled snippet.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, TargetEncoder
from threadpoolctl import threadpool_limits

N_LEVELS = 200


def make_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Nonlinear effects, an interaction, and a 200-level categorical with real signal."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    level_effect = np.random.default_rng(42).normal(scale=1.0, size=N_LEVELS)
    cat = rng.integers(0, N_LEVELS, n)
    logit = (
        1.5 * np.sin(2 * X[:, 0])
        + X[:, 1] * X[:, 2]
        + 0.8 * X[:, 3]
        + 0.5 * np.maximum(X[:, 4], 0)
        + level_effect[cat]
        - 0.3
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    df["shop"] = pd.Categorical(cat, categories=range(N_LEVELS))
    return df, y


def splits():
    X_tr, y_tr = make_data(10_000, seed=1)
    X_va, y_va = make_data(5_000, seed=2)
    X_te, y_te = make_data(20_000, seed=3)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def example_1_three_libraries() -> None:
    """Same data, native categorical handling, early stopping on the validation set."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits()
    res = {}

    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=2000,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=50,
        random_state=0,
    ).fit(X_tr, y_tr)
    res["sklearn HistGradientBoosting"] = (hgb.predict_proba(X_te)[:, 1], hgb.n_iter_)

    lgbm = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0, n_jobs=1
    ).fit(
        X_tr,
        y_tr,
        eval_X=(X_va,),
        eval_y=(y_va,),
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    res["LightGBM"] = (lgbm.predict_proba(X_te)[:, 1], lgbm.best_iteration_)

    xgbm = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=50,
        eval_metric="logloss",
        random_state=0,
        n_jobs=1,
    ).fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    res["XGBoost"] = (xgbm.predict_proba(X_te)[:, 1], xgbm.best_iteration + 1)

    num = [f"x{i}" for i in range(8)]
    linear = make_pipeline(
        ColumnTransformer(
            [
                ("spline", SplineTransformer(n_knots=8), num),
                ("onehot", OneHotEncoder(handle_unknown="ignore"), ["shop"]),
            ]
        ),
        LogisticRegression(C=1.0, max_iter=2000),
    ).fit(X_tr, y_tr)
    res["Logistic + splines (no interaction)"] = (linear.predict_proba(X_te)[:, 1], None)

    got = {}
    for name, (p, it) in res.items():
        got[name] = (it, round(log_loss(y_te, p), 4), round(roc_auc_score(y_te, p), 4))
        print(f"ex1 {name:36s} rounds={it} test log loss={got[name][1]} auc={got[name][2]}")
    # Boosted fits move slightly across platforms: log loss within 0.003, AUC within 0.002,
    # and the early-stopped round counts (which can jump) within a range.
    expected = {
        "sklearn HistGradientBoosting": ((250, 380), 0.561, 0.798),
        "LightGBM": ((170, 260), 0.538, 0.807),
        "XGBoost": ((35, 65), 0.588, 0.754),
        "Logistic + splines (no interaction)": (None, 0.556, 0.787),
    }
    for name, (rounds, ll, auc) in expected.items():
        it, got_ll, got_auc = got[name]
        assert rounds is None or rounds[0] <= it <= rounds[1], name
        assert abs(got_ll - ll) < 0.003 and abs(got_auc - auc) < 0.002, name
    ll = {k: v[1] for k, v in got.items()}
    gbdt = ["sklearn HistGradientBoosting", "LightGBM", "XGBoost"]
    assert min(gbdt, key=ll.get) == "LightGBM" and max(gbdt, key=ll.get) == "XGBoost"
    spline = ll["Logistic + splines (no interaction)"]
    assert spline < ll["XGBoost"] - 0.02 and abs(spline - ll["sklearn HistGradientBoosting"]) < 0.01


def example_2_learning_rate_and_rounds() -> None:
    """Smaller learning rate needs more rounds; no early stopping overfits."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits()
    got = {}
    for lr in (0.3, 0.1, 0.03):
        m = lgb.LGBMClassifier(
            n_estimators=5000, learning_rate=lr, num_leaves=31, verbose=-1, random_state=0, n_jobs=1
        ).fit(
            X_tr,
            y_tr,
            eval_X=(X_va,),
            eval_y=(y_va,),
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        p = m.predict_proba(X_te)[:, 1]
        got[lr] = (m.best_iteration_, round(log_loss(y_te, p), 4))
        print(f"ex2 lr={lr} best round={got[lr][0]} test log loss={got[lr][1]}")
    m = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.3, num_leaves=31, verbose=-1, random_state=0, n_jobs=1
    ).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    print(f"ex2 lr=0.3 1000 rounds no early stopping: test log loss={log_loss(y_te, p):.4f}")
    # Best rounds can jump across platforms: assert ranges and the rounds-versus-rate trade.
    assert 15 <= got[0.3][0] <= 30 and 50 <= got[0.1][0] <= 90 and 230 <= got[0.03][0] <= 370
    assert 2.5 < got[0.1][0] / got[0.3][0] < 5.5 and 2.5 < got[0.03][0] / got[0.1][0] < 5.5
    assert np.allclose([got[lr][1] for lr in (0.3, 0.1, 0.03)], [0.555, 0.543, 0.539], atol=0.003)
    assert got[0.3][1] > got[0.1][1] + 0.005 and abs(got[0.1][1] - got[0.03][1]) < 0.01
    no_stop = log_loss(y_te, p)
    assert abs(no_stop - 1.148) < 0.03 and no_stop > 2 * got[0.3][1]


def example_3_categoricals() -> None:
    """A 200-level category: native handling versus one-hot versus arbitrary integer codes."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits()
    common = dict(
        learning_rate=0.05,
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=50,
        random_state=0,
    )
    native = HistGradientBoostingClassifier(**common).fit(X_tr, y_tr)
    codes_tr, codes_te = X_tr.copy(), X_te.copy()
    codes_tr["shop"] = codes_tr["shop"].cat.codes.astype(float)
    codes_te["shop"] = codes_te["shop"].cat.codes.astype(float)
    ordinal = HistGradientBoostingClassifier(**common, categorical_features=None).fit(
        codes_tr, y_tr
    )
    num = [f"x{i}" for i in range(8)]
    onehot = make_pipeline(
        ColumnTransformer(
            [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["shop"])],
            remainder="passthrough",
        ),
        HistGradientBoostingClassifier(**common),
    ).fit(X_tr[num + ["shop"]], y_tr)
    target_enc = make_pipeline(
        ColumnTransformer(
            [("te", TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0)), ["shop"])],
            remainder="passthrough",
        ),
        HistGradientBoostingClassifier(**common),
    ).fit(X_tr[num + ["shop"]], y_tr)
    dropped = HistGradientBoostingClassifier(**common).fit(X_tr[num], y_tr)
    got = {}
    for name, p in [
        ("native categorical", native.predict_proba(X_te)[:, 1]),
        ("integer codes as numeric", ordinal.predict_proba(codes_te)[:, 1]),
        ("one-hot (200 columns)", onehot.predict_proba(X_te[num + ["shop"]])[:, 1]),
        ("target encoding (cross-fit)", target_enc.predict_proba(X_te[num + ["shop"]])[:, 1]),
        ("category dropped", dropped.predict_proba(X_te[num])[:, 1]),
    ]:
        got[name] = (round(log_loss(y_te, p), 4), round(roc_auc_score(y_te, p), 4))
        print(f"ex3 {name:27s} test log loss={got[name][0]} auc={got[name][1]}")
    # Log loss within 0.003 and AUC within 0.002 across platforms, plus the orderings taught.
    expected = {
        "native categorical": (0.561, 0.798),
        "integer codes as numeric": (0.541, 0.802),
        "one-hot (200 columns)": (0.522, 0.817),
        "target encoding (cross-fit)": (0.526, 0.816),
        "category dropped": (0.558, 0.786),
    }
    for name, (ll, auc) in expected.items():
        assert abs(got[name][0] - ll) < 0.003 and abs(got[name][1] - auc) < 0.002, name
    native, dropped = got["native categorical"], got["category dropped"]
    onehot_ll, target_ll = got["one-hot (200 columns)"][0], got["target encoding (cross-fit)"][0]
    assert abs(dropped[0] - onehot_ll - 0.037) < 0.006  # the category carries real signal
    assert abs(native[0] - dropped[0]) < 0.006 and native[1] > dropped[1] + 0.005  # AUC better
    others = ["native categorical", "integer codes as numeric", "category dropped"]
    assert max(onehot_ll, target_ll) < min(got[k][0] for k in others)
    assert abs(onehot_ll - target_ll) < 0.006  # the best two, close together
    rows_per_level = (1 - common["validation_fraction"]) * len(X_tr) / N_LEVELS
    print(f"ex3 boosting rows per category level={rows_per_level:g}")
    assert len(X_tr) == 10_000 and rows_per_level == 40.0


def example_4_monotonic_constraint() -> None:
    """x3 truly raises risk; a constraint makes the fitted effect monotone everywhere."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits()
    num = [f"x{i}" for i in range(8)]
    out = {}
    for name, cst in (("free", None), ("monotone in x3", [0, 0, 0, 1, 0, 0, 0, 0])):
        m = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=63,
            min_samples_leaf=5,
            monotonic_cst=cst,
            early_stopping=False,
            random_state=0,
        ).fit(X_tr[num].to_numpy(), y_tr)
        grid = np.linspace(-2.5, 2.5, 101)
        base = X_te[num].iloc[:300].to_numpy()
        drops = 0
        for row in base:
            rows = np.repeat(row[None], len(grid), 0)
            rows[:, 3] = grid
            f = m.decision_function(rows)
            drops += int(np.any(np.diff(f) < -1e-9))
        p = m.predict_proba(X_te[num].to_numpy())[:, 1]
        out[name] = (drops, log_loss(y_te, p), roc_auc_score(y_te, p))
        print(
            f"ex4 {name:15s} rows with a decreasing x3 curve={drops}/300 "
            f"test log loss={out[name][1]:.4f} auc={out[name][2]:.4f}"
        )
    free, mono = out["free"], out["monotone in x3"]
    assert free[0] == 300 and mono[0] == 0
    assert abs(free[1] - 0.573) < 0.003 and abs(free[2] - 0.775) < 0.002
    assert abs(mono[1] - 0.570) < 0.003 and abs(mono[2] - 0.780) < 0.002
    assert abs(mono[1] - free[1]) < 0.006 and abs(mono[2] - free[2]) < 0.01  # no accuracy cost


if __name__ == "__main__":
    # One thread everywhere: deterministic results and no oversubscription on busy machines.
    with threadpool_limits(limits=1):
        example_1_three_libraries()
        example_2_learning_rate_and_rounds()
        example_3_categoricals()
        example_4_monotonic_constraint()
