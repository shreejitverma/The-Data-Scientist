"""Numbers quoted in 05-Reproducible-Data-Science-Projects.md.

Run from this folder: python reproducible_data_science_projects.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def helper_that_uses_global_rng() -> float:
    """A library call deep in your code that draws from the legacy global RNG."""
    return float(np.random.rand())


def example_1_global_vs_local_rng() -> None:
    np.random.seed(0)
    a = np.random.rand()
    np.random.seed(0)
    helper_that_uses_global_rng()
    b = np.random.rand()
    print(f"ex1 global RNG: first draw {a:.4f}, after an unrelated helper call {b:.4f}")
    assert a != b and (round(a, 4), round(b, 4)) == (0.5488, 0.7152)

    rng1, rng2 = np.random.default_rng(0), np.random.default_rng(0)
    x1 = rng1.random()
    helper_that_uses_global_rng()
    x2 = rng2.random()
    print(f"ex1 local Generator: {x1:.4f} and {x2:.4f}")
    assert x1 == x2 and round(x1, 4) == 0.637

    # Independent child streams for parallel workers, all derived from one root seed.
    children = np.random.SeedSequence(2026).spawn(3)
    draws = [np.random.default_rng(c).random() for c in children]
    again = [np.random.default_rng(c).random() for c in np.random.SeedSequence(2026).spawn(3)]
    print(f"ex1 spawned streams: {np.round(draws, 4).tolist()}")
    assert draws == again and np.round(draws, 4).tolist() == [0.3827, 0.6711, 0.5508]


def example_2_seed_variance() -> None:
    """How much does the score move with the split seed and with the model seed alone?"""
    X, y = load_breast_cancer(return_X_y=True)
    split_scores, model_scores = [], []
    for seed in range(20):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
        rf = RandomForestClassifier(n_estimators=50, random_state=0, n_jobs=1)
        split_scores.append(rf.fit(X_tr, y_tr).score(X_te, y_te))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
    for seed in range(20):
        rf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)
        model_scores.append(rf.fit(X_tr, y_tr).score(X_te, y_te))
    s, m = np.array(split_scores), np.array(model_scores)
    for name, v in [("split", s), ("model", m)]:
        print(f"ex2 {name} seed: mean={v.mean():.4f} sd={v.std(ddof=1):.4f}", end=" ")
        print(f"range={v.min():.4f}-{v.max():.4f}")
    # Even with every seed fixed, tree building sums floats in a platform-dependent order, so
    # the model-seed mean is 0.9699 on macOS and 0.9696 on Linux: assert within a tolerance.
    # One test row is 1/143 of accuracy; the model-seed extremes may move by one row.
    n_test = len(y_te)
    one_row = 1 / n_test
    expected = {
        "split": (0.955, 0.019),
        "model": (0.970, 0.007),
    }
    for name, v in [("split", s), ("model", m)]:
        mean, sd = expected[name]
        assert abs(v.mean() - mean) < 0.002 and abs(v.std(ddof=1) - sd) < 0.002
    split_lo, split_hi = round(s.min() * n_test), round(s.max() * n_test)
    print(f"ex2 split seed: {split_lo} to {split_hi} of {n_test} test rows correct")
    print(f"ex2 split seed range: {100 * (s.max() - s.min()):.1f} points")
    assert n_test == 143
    assert abs(s.min() - 131 / n_test) <= one_row and abs(s.max() - 141 / n_test) <= one_row
    assert f"{131 / n_test:.3f} {141 / n_test:.3f}" == "0.916 0.986"
    assert abs((s.max() - s.min()) - 10 / n_test) <= 2 * one_row
    assert abs(m.min() - 137 / n_test) <= one_row and abs(m.max() - 141 / n_test) <= one_row
    assert f"{137 / n_test:.2f} {141 / n_test:.2f}" == "0.96 0.99"
    assert s.std(ddof=1) > 2 * m.std(ddof=1)
    assert 2.2 < s.std(ddof=1) / m.std(ddof=1) < 3.6


def content_hash(df: pd.DataFrame) -> str:
    """Hash of the values, independent of row order and file format."""
    canon = df.sort_values(list(df.columns)).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(canon, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:12]


def example_3_data_fingerprints() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"user": np.arange(1000), "spend": rng.gamma(2.0, 30.0, 1000).round(2)})
    shuffled = df.sample(frac=1.0, random_state=1)
    edited = df.copy()
    edited.loc[500, "spend"] += 0.01
    csv_a = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:12]
    csv_b = hashlib.sha256(shuffled.to_csv(index=False).encode()).hexdigest()[:12]
    h = {k: content_hash(v) for k, v in [("orig", df), ("shuf", shuffled), ("edit", edited)]}
    print(f"ex3 file hash original={csv_a} shuffled={csv_b}")
    print(f"ex3 content hash original={h['orig']} shuffled={h['shuf']}", end=" ")
    print(f"one cent edited={h['edit']}")
    assert csv_a != csv_b  # same data, different bytes
    assert (csv_a, csv_b) == ("6a7855d38f62", "fdaed3c1a999")
    assert (h["orig"], h["edit"]) == ("f74a6a42acd8", "d6709fdc47db")
    assert h["orig"] == h["shuf"]  # content hash ignores row order
    assert h["orig"] != h["edit"]  # and catches a one-cent change


def example_4_hash_seed() -> None:
    """String-set iteration order depends on PYTHONHASHSEED, so derived column order does too."""
    code = "print(','.join(list({'age', 'income', 'tenure', 'region', 'plan'})))"
    orders = set()
    for seed in ["1", "2", "3", "4"]:
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        orders.add(out.stdout.strip())
    fixed = sorted({"age", "income", "tenure", "region", "plan"})
    print(f"ex4 distinct set orders across 4 hash seeds={len(orders)}; sorted gives {fixed}")
    assert len(orders) == 4


if __name__ == "__main__":
    example_1_global_vs_local_rng()
    example_2_seed_variance()
    example_3_data_fingerprints()
    example_4_hash_seed()
