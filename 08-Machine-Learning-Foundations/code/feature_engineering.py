"""Numbers quoted in 06-Feature-Engineering.md.

Run from this folder: python feature_engineering.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    SplineTransformer,
    TargetEncoder,
)

CV = KFold(5, shuffle=True, random_state=0)


def r2(model, X, y) -> float:
    return float(cross_val_score(model, X, y, cv=CV, scoring="r2").mean())


def example_1_log_and_box_cox() -> dict[str, float]:
    """A skewed income-like feature whose effect is multiplicative."""
    rng = np.random.default_rng(0)
    income = rng.lognormal(mean=10.5, sigma=0.8, size=3_000)
    y = 3.0 * np.log(income) + rng.normal(0, 1.0, 3_000)
    X = income[:, None]
    raw = r2(LinearRegression(), X, y)
    logged = r2(make_pipeline(FunctionTransformer(np.log), LinearRegression()), X, y)
    pt = PowerTransformer(method="box-cox", standardize=False).fit(X)
    lam = float(pt.lambdas_[0])
    out = {
        "raw": raw,
        "log": logged,
        "lambda": lam,
        "skew_raw": float(skew(income)),
        "skew_log": float(skew(np.log(income))),
    }
    print(f"ex1 CV R2 raw={raw:.3f} log={logged:.3f} box-cox lambda={lam:.4f}")
    print(f"ex1 skewness raw={out['skew_raw']:.2f} after log={out['skew_log']:.3f}")
    return out


def example_2_splines_versus_bins() -> tuple[dict[str, float], dict[str, int]]:
    """A smooth nonlinear effect: raw linear, 10 one-hot bins, cubic splines with 8 knots."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 2_000)
    y = np.sin(x) + 0.1 * x + rng.normal(0, 0.3, 2_000)
    X = x[:, None]
    features = {
        "bins10": KBinsDiscretizer(10, encode="onehot", strategy="uniform"),
        "spline8": SplineTransformer(n_knots=8, degree=3),
    }
    out = {
        "linear": r2(LinearRegression(), X, y),
        "bins10": r2(make_pipeline(features["bins10"], Ridge(1e-3)), X, y),
        "spline8": r2(make_pipeline(features["spline8"], Ridge(1e-3)), X, y),
    }
    columns = {"linear": X.shape[1]}
    columns |= {k: clone(t).fit_transform(X).shape[1] for k, t in features.items()}
    for k, v in out.items():
        print(f"ex2 {k:8s} columns={columns[k]:2d} CV R2={v:.3f}")
    return out, columns


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Replace each level by its share of the training rows; unseen levels get 0."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.freqs_ = [X[c].value_counts(normalize=True) for c in X.columns]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        pairs = zip(X.columns, self.freqs_, strict=True)
        return np.column_stack([X[c].map(f).fillna(0.0).to_numpy(float) for c, f in pairs])


def city_data(n: int = 20_000, levels: int = 1_000, seed: int = 2):
    """A high-cardinality category with real effects and a long tail of rare levels."""
    rng = np.random.default_rng(seed)
    weights = 1 / np.arange(1, levels + 1) ** 1.1  # Zipf-like popularity
    city = rng.choice(levels, n, p=weights / weights.sum())
    effect = rng.normal(0, 1.0, levels)
    x_num = rng.normal(size=n)
    y = effect[city] + 0.5 * x_num + rng.normal(0, 1.0, n)
    df = pd.DataFrame({"city": pd.Series(city).map(lambda c: f"c{c:04d}"), "x": x_num})
    return df, y


def example_3_categorical_encodings() -> dict[str, float]:
    df, y = city_data()
    n_levels = df["city"].nunique()
    singletons = int((df["city"].value_counts() == 1).sum())

    def with_city(encoder) -> ColumnTransformer:
        return ColumnTransformer([("city", encoder, ["city"])], remainder="passthrough")

    hashed = FeatureHasher(n_features=64, input_type="string").transform([[c] for c in df["city"]])
    hashed = np.c_[hashed.toarray(), df["x"].to_numpy()]
    out = {
        "numeric only": r2(Ridge(1.0), df[["x"]].to_numpy(), y),
        "ordinal codes": r2(
            make_pipeline(
                with_city(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                Ridge(1.0),
            ),
            df,
            y,
        ),
        "frequency": r2(make_pipeline(with_city(FrequencyEncoder()), Ridge(1.0)), df, y),
        "hashing (64)": r2(Ridge(1.0), hashed, y),
        "one-hot": r2(
            make_pipeline(with_city(OneHotEncoder(handle_unknown="ignore")), Ridge(1.0)), df, y
        ),
        "target (cross-fit)": r2(
            make_pipeline(with_city(TargetEncoder(target_type="continuous", cv=CV)), Ridge(1.0)),
            df,
            y,
        ),
    }
    print(f"ex3 levels={n_levels} singletons={singletons}")
    for k, v in out.items():
        print(f"ex3 {k:18s} CV R2={v:.3f}")
    out["levels"], out["singletons"] = n_levels, singletons
    return out


def example_4_smoothing_by_hand() -> tuple[float, float]:
    """m-estimate smoothing: shrink a small category's mean toward the global mean."""
    global_mean, m = 0.10, 20  # 10 percent base conversion rate, prior worth 20 rows
    n_cat, mean_cat = 5, 0.60  # a new category: 3 conversions out of 5
    smoothed = (n_cat * mean_cat + m * global_mean) / (n_cat + m)
    big = (500 * 0.60 + m * global_mean) / (500 + m)
    print(f"ex4 smoothed encoding n=5: {smoothed:.3f}; n=500: {big:.3f}")
    return smoothed, big


def example_5_cyclical_time() -> dict[str, float]:
    """Demand peaks at 18:00 and is lowest at 06:00: hour as an integer, one-hot, or sin/cos."""
    rng = np.random.default_rng(3)
    hour = rng.integers(0, 24, 5_000)
    y = 10 + 3 * np.cos(2 * np.pi * (hour - 18) / 24) + rng.normal(0, 1, 5_000)
    h = hour[:, None].astype(float)
    sincos = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
    out = {
        "integer hour": r2(LinearRegression(), h, y),
        "one-hot hour (24 columns)": r2(
            make_pipeline(OneHotEncoder(), LinearRegression()), hour[:, None], y
        ),
        "sin and cos (2 columns)": r2(LinearRegression(), sincos, y),
    }
    for k, v in out.items():
        print(f"ex5 {k:26s} CV R2={v:.3f}")
    gap = abs(np.hypot(*(sincos[hour == 23][0] - sincos[hour == 0][0])))
    far = abs(np.hypot(*(sincos[hour == 12][0] - sincos[hour == 0][0])))
    print(f"ex5 distance 23h-0h={gap:.3f} vs 12h-0h={far:.3f}")
    out["gap"], out["far"] = float(gap), float(far)
    return out


def example_6_interaction() -> tuple[float, float]:
    """Price elasticity that depends on segment: y = x1 * x2."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3_000, 2))
    y = X[:, 0] * X[:, 1] + rng.normal(0, 0.5, 3_000)
    plain = r2(LinearRegression(), X, y)
    inter = r2(
        make_pipeline(PolynomialFeatures(2, interaction_only=True), LinearRegression()), X, y
    )
    print(f"ex6 CV R2 without interaction={plain:.3f} with x1*x2={inter:.3f}")
    return plain, inter


def example_7_point_in_time_aggregate() -> list[float]:
    """Customer's mean past order value, using only earlier orders (shift before expanding)."""
    orders = pd.DataFrame(
        {
            "customer": ["a", "a", "a", "b", "b", "a"],
            "ts": pd.to_datetime(
                ["2024-01-01", "2024-01-05", "2024-02-01", "2024-01-03", "2024-01-09", "2024-03-01"]
            ),
            "amount": [10.0, 30.0, 20.0, 100.0, 50.0, 40.0],
        }
    ).sort_values(["customer", "ts"])
    orders["past_mean_amount"] = orders.groupby("customer")["amount"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    vals = orders["past_mean_amount"].round(2).fillna(-1).tolist()
    print(f"ex7 past-only mean per order={vals} (-1 marks no history)")
    return vals


if __name__ == "__main__":
    e1 = example_1_log_and_box_cox()
    e2, e2_columns = example_2_splines_versus_bins()
    e3 = example_3_categorical_encodings()
    e4 = example_4_smoothing_by_hand()
    e5 = example_5_cyclical_time()
    e6 = example_6_interaction()
    e7 = example_7_point_in_time_aggregate()

    assert np.allclose([e1["raw"], e1["log"]], [0.644, 0.851], rtol=0, atol=0.001)
    assert abs(e1["lambda"]) < 0.001  # Box-Cox picks lambda ~ 0, which is the log
    assert round(e1["skew_raw"], 2) == 2.61 and round(e1["skew_log"], 3) == 0.001
    assert np.allclose(
        [e2["linear"], e2["bins10"], e2["spline8"]], [0.091, 0.778, 0.849], rtol=0, atol=0.001
    )
    assert e2_columns == {"linear": 1, "bins10": 10, "spline8": 10}
    print(f"ex3 cities per hashed column={e3['levels'] / 64:.1f}")
    assert (e3["levels"], e3["singletons"]) == (962, 132) and round(e3["levels"] / 64) == 15
    expected = {
        "numeric only": 0.128,
        "ordinal codes": 0.128,
        "frequency": 0.145,
        "hashing (64)": 0.268,
        "one-hot": 0.478,
        "target (cross-fit)": 0.466,
    }
    assert np.allclose([e3[k] for k in expected], list(expected.values()), rtol=0, atol=0.001)
    assert (round(e4[0], 3), round(e4[1], 3)) == (0.2, 0.581)
    hour_r2 = [
        e5[k] for k in ["integer hour", "one-hot hour (24 columns)", "sin and cos (2 columns)"]
    ]
    assert np.allclose(hour_r2, [0.483, 0.810, 0.811], rtol=0, atol=0.001)
    assert (round(e5["gap"], 3), round(e5["far"], 3)) == (0.261, 2.0)
    assert np.allclose(e6, [-0.004, 0.797], rtol=0, atol=0.001)
    assert e7 == [-1.0, 10.0, 20.0, 20.0, -1.0, 100.0]
