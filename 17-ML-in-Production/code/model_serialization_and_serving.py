"""Numbers quoted in 03-Model-Serialization-and-Serving.md.

Run from this folder: python model_serialization_and_serving.py
"""

from __future__ import annotations

import io
import math
import pickle
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PWNED = False


class Payload:
    """Any object can tell pickle to call an arbitrary function when it is loaded."""

    def __reduce__(self):
        return (exec, ("import __main__; __main__.PWNED = True",))


def example_1_pickle_executes_code() -> None:
    blob = pickle.dumps({"model": "looks harmless", "extra": Payload()})
    assert PWNED is False
    pickle.loads(blob)
    print(f"ex1 after pickle.loads: PWNED={PWNED}; blob mentions exec: {b'exec' in blob}")
    assert PWNED is True, "loading the bytes ran code chosen by whoever wrote them"


def make_data(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.5, 0.5, n)
    utilization = rng.beta(2, 5, n)
    late = rng.poisson(0.4, n).astype(float)
    late[rng.random(n) < 0.3] = np.nan  # 30 percent of late-payment counts missing
    logit = -2.0 - 0.00002 * income + 3.0 * utilization + 0.8 * np.nan_to_num(late, nan=0.4)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"income": income, "utilization": utilization, "late": late, "y": y})


def example_2_versioned_artifact() -> None:
    """joblib dump with metadata; refuse to load under a different library version."""
    df = make_data()
    X, y = df.drop(columns="y"), df["y"]
    pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression())
    pipe.fit(X, y)
    bundle = {
        "model": pipe,
        "sklearn_version": sklearn.__version__,
        "features": list(X.columns),
        "train_rows": len(X),
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    size_kb = buf.tell() / 1024
    buf.seek(0)
    loaded = joblib.load(buf)

    def check_compatible(b: dict, running: str) -> bool:
        return b["sklearn_version"].split(".")[:2] == running.split(".")[:2]

    same = check_compatible(loaded, sklearn.__version__)
    other = check_compatible(loaded, "1.4.2")
    p_orig = pipe.predict_proba(X.head(5))[:, 1]
    p_load = loaded["model"].predict_proba(X.head(5)[loaded["features"]])[:, 1]
    print(f"ex2 bundle size={size_kb:.1f} KB, version={loaded['sklearn_version']}")
    print(f"ex2 compatible with running version={same}, with 1.4.2={other}")
    assert np.array_equal(p_orig, p_load) and same and not other
    assert abs(size_kb - 2) < 0.5, "a fitted linear pipeline is about 2 KB; the data is not in it"


def example_3_batch_vs_online_latency() -> None:
    """Per-row cost of one-at-a-time calls versus one vectorized batch call."""
    df = make_data()
    X, y = df.drop(columns="y"), df["y"]
    pipe = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()).fit(X, y)
    rows = X.to_numpy()
    pipe.set_output(transform="default")
    single_times = []
    for i in range(300):
        t0 = time.perf_counter()
        pipe.predict_proba(X.iloc[[i]])
        single_times.append(time.perf_counter() - t0)
    batch_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        pipe.predict_proba(X)
        batch_times.append(time.perf_counter() - t0)
    batch_total = min(batch_times)
    per_row_batch = batch_total / len(rows)
    p50, p99 = np.percentile(single_times, [50, 99])
    ratio = p50 / per_row_batch
    print(f"ex3 single-row p50={p50 * 1e3:.3f} ms p99={p99 * 1e3:.3f} ms")
    print(f"ex3 batch of {len(rows)}, fastest of 5 calls: {batch_total * 1e3:.1f} ms")
    print(f"ex3 batched per-row cost {per_row_batch * 1e6:.2f} us")
    print(f"ex3 single-call overhead / batched per-row cost = {ratio:.0f}x")
    assert p99 >= p50
    assert ratio > 100, "per-call overhead dominates a tiny model; batch when latency allows"


def example_4_capacity_arithmetic() -> None:
    """Replicas from Little's law and a utilization cap; fan-out tail amplification."""
    rps, service_s, max_util = 2000, 0.008, 0.7
    busy_workers = rps * service_s
    replicas = math.ceil(busy_workers / max_util)
    p_slow, fanout = 0.01, 10
    p_any_slow = 1 - (1 - p_slow) ** fanout
    budget = {"network and gateway": 15, "feature lookups": 40, "model": 20, "headroom": 25}
    print(f"ex4 busy workers={busy_workers:.0f}, replicas at 70% utilization={replicas}")
    print(f"ex4 P(request waits on a slow lookup) with fan-out {fanout} = {p_any_slow:.3f}")
    print(f"ex4 p99 budget 100 ms split: {budget}")
    assert busy_workers == 16 and replicas == 23
    assert round(p_any_slow, 3) == 0.096
    assert sum(budget.values()) == 100


def example_5_training_serving_skew() -> None:
    """Training imputes missing 'late' with the train mean; serving code fills 0 instead."""
    df = make_data()
    train, test = train_test_split(df, test_size=0.5, random_state=0, stratify=df["y"])
    X_tr, y_tr = train.drop(columns="y"), train["y"]
    X_te, y_te = test.drop(columns="y"), test["y"]
    pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression())
    pipe.fit(X_tr, y_tr)
    p_parity = pipe.predict_proba(X_te)[:, 1]

    # A re-implemented serving path: someone hand-wrote the scaler and fills NaN with 0.
    scaler = pipe.named_steps["standardscaler"]
    clf = pipe.named_steps["logisticregression"]
    X_serving = X_te.fillna({"late": 0.0}).to_numpy()
    p_skewed = clf.predict_proba((X_serving - scaler.mean_) / scaler.scale_)[:, 1]

    missing = X_te["late"].isna().to_numpy()
    shift = np.abs(p_parity - p_skewed)
    auc_parity, auc_skewed = roc_auc_score(y_te, p_parity), roc_auc_score(y_te, p_skewed)
    mean_rate_parity, mean_rate_skewed = p_parity.mean(), p_skewed.mean()
    print(f"ex5 missing share={missing.mean():.3f} train mean late={X_tr['late'].mean():.3f}")
    print(f"ex5 rows whose score moved={np.mean(shift > 1e-12):.3f} max move={shift.max():.3f}")
    print(f"ex5 auc parity={auc_parity:.4f} skewed={auc_skewed:.4f}")
    print(f"ex5 mean predicted rate parity={mean_rate_parity:.4f} skewed={mean_rate_skewed:.4f}")
    print(f"ex5 observed positive rate={y_te.mean():.4f}")
    assert np.allclose(shift[~missing], 0), "rows without NaN are unaffected"
    assert np.all(shift[missing] > 0)
    assert round(missing.mean(), 3) == 0.298 and abs(shift.max() - 0.08) < 0.01
    assert abs(auc_parity - 0.70) < 0.01 and abs(auc_skewed - 0.69) < 0.01
    assert abs(auc_parity - auc_skewed) < 0.01, "an offline ranking check would pass"
    assert abs(mean_rate_parity - 0.18) < 0.01 and abs(mean_rate_skewed - 0.17) < 0.01
    assert round(y_te.mean(), 3) == 0.183 and round(X_tr["late"].mean(), 3) == 0.395
    assert abs(1 - mean_rate_skewed / mean_rate_parity - 0.06) < 0.01


if __name__ == "__main__":
    example_1_pickle_executes_code()
    example_2_versioned_artifact()
    example_3_batch_vs_online_latency()
    example_4_capacity_arithmetic()
    example_5_training_serving_skew()
