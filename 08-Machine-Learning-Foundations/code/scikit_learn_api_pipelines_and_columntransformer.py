"""Numbers quoted in 05-scikit-learn-API-Pipelines-and-ColumnTransformer.md.

Run from this folder: python scikit_learn_api_pipelines_and_columntransformer.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clip each column to quantiles learned in fit; a minimal, contract-following transformer."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower  # store hyperparameters unchanged; no logic in __init__
        self.upper = upper

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan")  # sets n_features_in_
        self.lo_ = np.nanquantile(X, self.lower, axis=0)  # learned state ends in "_"
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self  # fit returns self so calls chain

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", None)
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def make_data(n: int = 2_000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """A churn-like table with numeric and categorical columns and missing values."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 72, n).astype(float),
            "monthly_spend": rng.lognormal(4, 0.6, n),
            "support_calls": rng.poisson(1.5, n).astype(float),
            "plan": rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2]),
            "region": rng.choice(["north", "south", "east", "west"], n),
        }
    )
    logit = (
        -1.0
        - 0.04 * df["tenure_months"]
        + 0.5 * df["support_calls"]
        + df["plan"].map({"basic": 0.6, "plus": 0.0, "pro": -0.6})
    )
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="churn")
    df.loc[rng.random(n) < 0.05, "monthly_spend"] = np.nan
    df.loc[rng.random(n) < 0.05, "plan"] = np.nan
    return df, y


def build_pipeline() -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("clip", Winsorizer()),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ]
    )
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))])


def example_1_contract() -> None:
    """get_params, set_params, clone and the fitted-state convention."""
    w = Winsorizer(lower=0.05)
    print(f"ex1 params={w.get_params()}")
    assert w.get_params() == {"lower": 0.05, "upper": 0.99}
    w2 = clone(w).set_params(upper=0.9)
    assert w2.get_params() == {"lower": 0.05, "upper": 0.9} and w.upper == 0.99
    try:
        w.transform(np.zeros((2, 1)))
        raise AssertionError("an unfitted transformer must refuse to transform")
    except Exception as e:  # NotFittedError
        assert type(e).__name__ == "NotFittedError"
    X = np.arange(100, dtype=float)[:, None]
    out = w.fit(X).transform(np.array([[-50.0], [50.0], [500.0]]))
    print(f"ex1 learned bounds lo={w.lo_[0]:.2f} hi={w.hi_[0]:.2f} clipped={out.ravel().tolist()}")
    assert np.allclose(w.lo_, 4.95) and np.allclose(w.hi_, 98.01)
    assert out.ravel().tolist() == [4.95, 50.0, 98.01]


def example_2_column_transformer() -> None:
    """Feature names, pandas output and the nested parameter names of a full pipeline."""
    X, y = make_data()
    pipe = build_pipeline().fit(X, y)
    names = pipe[:-1].get_feature_names_out().tolist()
    print(f"ex2 {len(names)} output columns: {names}")
    assert len(names) == 10
    assert names[:3] == ["num__tenure_months", "num__monthly_spend", "num__support_calls"]
    pre = clone(pipe.named_steps["pre"]).set_output(transform="pandas")
    Xt = pre.fit_transform(X)
    assert isinstance(Xt, pd.DataFrame) and Xt.shape == (2_000, 10)
    assert Xt.isna().sum().sum() == 0
    nested = [k for k in pipe.get_params() if k.startswith("pre__cat__onehot__handle")]
    print(f"ex2 nested parameter name example: {nested[0]}")
    assert nested == ["pre__cat__onehot__handle_unknown"]
    # An unseen category at predict time is encoded as all zeros, not an error.
    new = X.head(1).copy()
    new["region"] = "antarctica"
    p = pipe.predict_proba(new)[0, 1]
    print(f"ex2 unseen region handled, p(churn)={p:.3f}")
    assert 0 < p < 1 and abs(p - 0.087) < 0.001


def example_3_search_over_pipeline() -> None:
    """Tune preprocessing and model together; every fold refits the imputer and scaler."""
    X, y = make_data()
    grid = {
        "pre__num__clip": ["passthrough", Winsorizer(0.01, 0.99)],
        "model__C": [0.01, 0.1, 1.0],
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    search = GridSearchCV(build_pipeline(), grid, cv=cv, scoring="roc_auc").fit(X, y)
    best_c = search.best_params_["model__C"]
    print(f"ex3 churn rate={y.mean():.3f} best C={best_c} CV ROC AUC={search.best_score_:.3f}")
    print(f"ex3 best clip step={search.best_params_['pre__num__clip']}")
    params = search.cv_results_["params"]
    n_fits = cv.get_n_splits() * len(params)
    clip_fits = cv.get_n_splits() * sum(isinstance(p["pre__num__clip"], Winsorizer) for p in params)
    print(f"ex3 candidates={len(params)} fits={n_fits} fits that refit the clipper={clip_fits}")
    assert len(params) == 6 and n_fits == 30 and clip_fits == 15
    assert f"{y.mean():.3f}" == "0.209"
    scores = search.cv_results_["mean_test_score"]
    assert abs(search.best_score_ - 0.75) < 0.01 and scores.max() - scores.min() < 0.005
    baseline = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="roc_auc").mean()
    assert abs(baseline - search.best_score_) < 0.002
    try:
        build_pipeline().set_params(pre__num__clip="passthrough", pre__num__clip__lower=0.05)
        raised = ""
    except AttributeError as exc:
        raised = type(exc).__name__
    print(f"ex3 tuning a parameter of a passthrough step raises {raised or 'nothing'}")
    assert raised == "AttributeError"


def example_4_caching_and_persistence() -> None:
    """Pipeline(memory=...) caches fitted transformers; joblib round-trips the fitted pipeline."""
    X, y = make_data()
    with tempfile.TemporaryDirectory() as tmp:
        pipe = build_pipeline().set_params(memory=str(Path(tmp) / "cache"))
        pipe.fit(X, y)
        cached = sum(1 for _ in (Path(tmp) / "cache").rglob("output.pkl"))
        path = Path(tmp) / "churn_pipeline.joblib"
        joblib.dump(pipe.set_params(memory=None), path)
        loaded = joblib.load(path)
        same = np.array_equal(pipe.predict_proba(X), loaded.predict_proba(X))
    print(f"ex4 cached transformer outputs={cached} predictions identical after load={same}")
    assert cached == 1 and same


if __name__ == "__main__":
    example_1_contract()
    example_2_column_transformer()
    example_3_search_over_pipeline()
    example_4_caching_and_persistence()
