"""Numbers quoted in 05-Building-a-Data-Science-Portfolio.md.

Two ways portfolio projects overclaim, measured: picking the best of many models on one small test
set, and quoting a test metric without its sampling uncertainty. Plus the baseline arithmetic that
turns "92 percent accuracy" into an honest headline.

Run from this folder: python building_a_data_science_portfolio.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney rank formula (ties get average ranks)."""
    r = rankdata(s)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def example_1_test_set_reuse(n_test: int = 200, n_models: int = 100, reps: int = 500) -> None:
    """Labels are coin flips, so every model's true accuracy is 0.5. Report the best of 100."""
    rng = np.random.default_rng(0)
    best_test, fresh = [], []
    for _ in range(reps):
        y_test = rng.random(n_test) < 0.5
        preds = rng.random((n_models, n_test)) < 0.5
        acc = (preds == y_test).mean(axis=1)
        best_test.append(acc.max())
        y_fresh = rng.random(n_test) < 0.5
        fresh.append((preds[acc.argmax()] == y_fresh).mean())
    bt, fr = np.mean(best_test), np.mean(fresh)
    print(f"ex1 best-of-{n_models} test accuracy={bt:.3f} same model on fresh data={fr:.3f}")
    assert round(bt, 2) == 0.59 and abs(fr - 0.5) < 0.01
    assert (round(bt, 3), round(fr, 3)) == (0.588, 0.498)


def example_2_metric_uncertainty(n_boot: int = 2000) -> None:
    """Bootstrap 95 percent intervals for a test AUC of about 0.80 at two test-set sizes."""
    rng = np.random.default_rng(1)
    widths = {}
    summary = {}
    for n in (300, 3000):
        y = (rng.random(n) < 0.2).astype(int)
        s = rng.normal(size=n) + 1.2 * y  # separation chosen to give an AUC near 0.80
        point = auc(y, s)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            if 0 < y[i].sum() < n:
                boots.append(auc(y[i], s[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        widths[n] = hi - lo
        summary[n] = (round(point, 3), round(lo, 3), round(hi, 3))
        print(f"ex2 n={n:5d} AUC={point:.3f} 95% CI=({lo:.3f}, {hi:.3f}) width={hi - lo:.3f}")
    ratio = widths[300] / widths[3000]
    print(f"ex2 width ratio={ratio:.2f} (sqrt(10)={np.sqrt(10):.2f})")
    assert round(widths[300], 3) == 0.122 and round(widths[3000], 3) == 0.041
    assert abs(ratio - np.sqrt(10)) < 0.6 and round(ratio, 2) == 2.95
    assert summary == {300: (0.797, 0.735, 0.857), 3000: (0.793, 0.771, 0.813)}


def example_3_baseline_headline() -> None:
    """A 92 percent accurate model on data that is 90 percent one class."""
    acc_model, majority = 0.92, 0.90
    err_model, err_base = 1 - acc_model, 1 - majority
    reduction = (err_base - err_model) / err_base
    print(f"ex3 error rate baseline={err_base:.2f} model={err_model:.2f} reduction={reduction:.0%}")
    assert round(reduction, 2) == 0.20


if __name__ == "__main__":
    example_1_test_set_reuse()
    example_2_metric_uncertainty()
    example_3_baseline_headline()
