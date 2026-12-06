"""Answers for 14-Machine-Learning-Problem-Set.md, one function per problem.

Run from this folder: python machine_learning_problem_set.py
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def p01_baselines() -> None:
    n_neg, n_pos = 1_200, 300
    pi = n_pos / (n_neg + n_pos)
    acc = n_neg / (n_neg + n_pos)
    entropy = -(pi * math.log(pi) + (1 - pi) * math.log(1 - pi))
    brier = pi * (1 - pi)
    print(f"p01 majority accuracy={acc:.3f} prior log loss={entropy:.4f} prior Brier={brier:.3f}")
    assert acc == 0.8 and round(entropy, 4) == 0.5004 and round(brier, 2) == 0.16


def p02_constant_minimizers() -> None:
    y = np.array([2.0, 3.0, 3.0, 4.0, 100.0])
    med, mean = float(np.median(y)), float(y.mean())
    mae_med, mae_mean = np.abs(y - med).mean(), np.abs(y - mean).mean()
    rmse_med, rmse_mean = np.sqrt(((y - med) ** 2).mean()), np.sqrt(((y - mean) ** 2).mean())
    print(f"p02 median={med} mean={mean} MAE at median={mae_med:.2f} at mean={mae_mean:.2f}")
    print(f"p02 RMSE at median={rmse_med:.2f} at mean={rmse_mean:.2f}")
    assert (med, mean) == (3.0, 22.4)
    assert round(mae_med, 2) == 19.8 and round(mae_mean, 2) == 31.04
    assert round(rmse_med, 2) == 43.38 and round(rmse_mean, 2) == 38.81


def p03_newsvendor() -> None:
    c_under, c_over = 4.0, 1.0
    tau = c_under / (c_under + c_over)
    q = 100 * tau  # demand uniform on [0, 100]
    print(f"p03 tau={tau} order quantity={q:.0f}")
    assert tau == 0.8 and q == 80


def p04_knn_variance() -> None:
    sigma2, k = 4.0, 4
    var = sigma2 / k
    expected_mse = sigma2 + var  # zero bias assumed at this point
    print(f"p04 variance of k-NN prediction={var} expected test MSE={expected_mse}")
    assert var == 1.0 and expected_mse == 5.0


def p05_out_of_bag() -> None:
    n = 1_000
    oob = (1 - 1 / n) ** n
    print(f"p05 P(row out of bag)={oob:.4f} limit 1/e={math.exp(-1):.4f} in-bag={1 - oob:.4f}")
    assert round(oob, 4) == 0.3677 and round(math.exp(-1), 4) == 0.3679


def p06_cv_counts() -> None:
    n = 1_000
    train5, train10 = n * 4 // 5, n * 9 // 10
    candidates = 4 * 5
    nested_fits = 5 * (3 * candidates + 1)  # inner CV per candidate, plus one refit per outer fold
    print(f"p06 rows per fit 5-fold={train5} 10-fold={train10}; nested fits={nested_fits}")
    assert (train5, train10, nested_fits) == (800, 900, 305)


def p07_max_noise_correlation() -> None:
    rng = np.random.default_rng(0)
    n, p = 100, 5_000
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, n).astype(float)
    Xc = (X - X.mean(0)) / X.std(0)
    yc = (y - y.mean()) / y.std()
    corr = np.abs(Xc.T @ yc / n)
    approx = math.sqrt(2 * math.log(p) / n)
    print(f"p07 max |corr| of 5,000 noise features={corr.max():.3f}; sqrt(2 ln p / n)={approx:.3f}")
    print(f"p07 features with |corr| > 0.25: {int((corr > 0.25).sum())}")
    assert round(corr.max(), 3) == 0.399 and round(approx, 3) == 0.413
    assert int((corr > 0.25).sum()) == 50


def p08_one_hot_width() -> None:
    levels = [3, 4, 12]
    full, dropped = sum(levels), sum(k - 1 for k in levels)
    print(f"p08 one-hot columns={full}, with drop='first'={dropped}")
    assert (full, dropped) == (19, 16)


def p09_target_encoding() -> None:
    n_c, mean_c, global_mean, m = 4, 0.75, 0.20, 10
    enc = (n_c * mean_c + m * global_mean) / (n_c + m)
    print(f"p09 smoothed encoding={enc:.4f}")
    assert round(enc, 4) == 0.3571


def p10_adjusted_r2() -> None:
    r2, n, p = 0.40, 50, 10
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    print(f"p10 adjusted R2={adj:.4f}")
    assert round(adj, 4) == 0.2462


def p11_mape_smape() -> None:
    y, f = 80.0, 100.0
    mape = abs(y - f) / y
    smape = 2 * abs(y - f) / (abs(y) + abs(f))
    f_under = 60.0
    mape_u, smape_u = abs(y - f_under) / y, 2 * abs(y - f_under) / (y + f_under)
    print(f"p11 over by 20: MAPE={mape:.3f} sMAPE={smape:.3f}; under: {mape_u:.3f} {smape_u:.3f}")
    assert (mape, round(smape, 3), mape_u, round(smape_u, 3)) == (0.25, 0.222, 0.25, 0.286)


def p12_random_search_trials() -> None:
    n = math.ceil(math.log(0.01) / math.log(0.99))
    print(f"p12 trials for 99% chance of a top-1% configuration={n}")
    assert n == 459


def p13_successive_halving() -> None:
    n, eta, r = 64, 4, 100
    rounds = []
    while n >= 1:
        rounds.append((n, r))
        if n == 1:
            break
        n, r = n // eta, r * eta
    total = sum(c * rr for c, rr in rounds)
    full = 64 * rounds[-1][1]
    print(f"p13 rounds={rounds} total row-evaluations={total} vs all at full={full}")
    print(f"p13 share={total / full:.4f}")
    assert rounds == [(64, 100), (16, 400), (4, 1600), (1, 6400)]
    assert total == 25_600 and full == 409_600 and total / full == 0.0625


def p14_ppv_from_prevalence() -> None:
    sens, spec, prev = 0.90, 0.95, 0.01
    tp, fp = sens * prev, (1 - spec) * (1 - prev)
    ppv = tp / (tp + fp)
    print(f"p14 precision at 1% prevalence={ppv:.4f}")
    assert round(ppv, 4) == 0.1538


def p15_class_weights() -> None:
    y = np.r_[np.zeros(9_500, dtype=int), np.ones(500, dtype=int)]
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    print(f"p15 balanced weights={np.round(w, 4).tolist()}")
    print(f"p15 one positive weighs as much as {w[1] / w[0]:.1f} negatives")
    assert np.allclose(w, [10_000 / 19_000, 10.0]) and round(w[1] / w[0], 9) == 19


def p16_prior_correction() -> None:
    beta, p_s = 0.1, 0.5
    p = beta * p_s / (beta * p_s - p_s + 1)
    print(f"p16 corrected probability={p:.4f}")
    assert round(p, 4) == 0.0909


def p17_ece_table() -> None:
    bins = [(0.1, 0.05, 400), (0.5, 0.60, 200), (0.9, 0.80, 400)]
    n = sum(c for *_, c in bins)
    ece = sum(c / n * abs(o - p) for p, o, c in bins)
    print(f"p17 ECE={ece:.3f}")
    assert round(ece, 3) == 0.08


def p18_shapley_product() -> None:
    def f(x1: float, x2: float) -> float:
        return x1 * x2

    x, base = (2.0, 3.0), (0.0, 0.0)

    def v(S: frozenset[int]) -> float:
        z = [x[i] if i in S else base[i] for i in range(2)]
        return f(*z)

    phi = []
    for i in range(2):
        other = 1 - i
        total = 0.0
        for k in range(2):
            for S in itertools.combinations([other], k):
                w = math.factorial(k) * math.factorial(2 - k - 1) / math.factorial(2)
                total += w * (v(frozenset(S) | {i}) - v(frozenset(S)))
        phi.append(total)
    print(f"p18 Shapley values={phi} sum={sum(phi)} f(x)-f(base)={f(*x) - f(*base)}")
    assert phi == [3.0, 3.0]


def p19_cost_threshold() -> None:
    c_fp, c_fn = 1.0, 4.0
    t = c_fp / (c_fp + c_fn)
    print(f"p19 cost-optimal threshold={t}")
    assert t == 0.2


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("p") and k[1:3].isdigit()]:
        fn()
