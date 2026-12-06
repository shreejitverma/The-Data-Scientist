"""Numbers quoted in 10-Hyperparameter-Optimization.md.

Run from this folder: python hyperparameter_optimization.py
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.stats import loguniform, norm
from sklearn.datasets import load_digits
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.model_selection import (
    GridSearchCV,
    HalvingRandomSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.svm import SVC


def example_1_random_search_probability() -> dict[str, float]:
    """P(at least one of n random trials lands in the top 5 percent) = 1 - 0.95**n."""
    p9 = 1 - 0.95**9
    p60 = 1 - 0.95**60
    n_needed = math.ceil(math.log(0.05) / math.log(0.95))
    print(f"ex1 P(top 5%) with 9 trials={p9:.3f}, 60 trials={p60:.3f}; trials for 95%={n_needed}")
    assert round(p9, 3) == 0.370 and round(p60, 3) == 0.954 and n_needed == 59
    return {"p9": p9, "p60": p60, "n_needed": n_needed}


def objective(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Only `a` matters much: a narrow peak at a = 0.37; `b` barely moves the score."""
    return np.exp(-(((a - 0.37) / 0.05) ** 2)) + 0.02 * b


def example_2_grid_versus_random() -> dict[str, float]:
    """Same budget of 25 trials on [0, 1]^2: a 5x5 grid versus 25 uniform random points."""
    levels = np.linspace(0, 1, 5)
    ga, gb = np.meshgrid(levels, levels)
    grid_best = float(objective(ga.ravel(), gb.ravel()).max())
    rng = np.random.default_rng(0)
    rand_best = []
    for _ in range(1_000):
        a, b = rng.random(25), rng.random(25)
        rand_best.append(objective(a, b).max())
    rand_best = np.array(rand_best)
    out = {
        "grid_distinct_a": len(np.unique(ga)),
        "grid_best": grid_best,
        "random_median_best": float(np.median(rand_best)),
        "random_beats_grid": float(np.mean(rand_best > grid_best)),
    }
    print(f"ex2 grid tries {out['grid_distinct_a']} values of a; best={grid_best:.3f}")
    print(
        f"ex2 random search median best={out['random_median_best']:.3f}; "
        f"beats the grid in {out['random_beats_grid']:.0%} of 1,000 runs"
    )
    return out


def example_3_sklearn_searches() -> dict[str, float]:
    """RBF SVM on digits: grid (36), random (36) and successive halving (many cheap candidates)."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    grid = GridSearchCV(
        SVC(), {"C": np.logspace(-2, 3, 6), "gamma": np.logspace(-4, 1, 6)}, cv=cv
    ).fit(X_tr, y_tr)
    space = {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 1e1)}
    rand = RandomizedSearchCV(SVC(), space, n_iter=36, cv=cv, random_state=0).fit(X_tr, y_tr)
    halving = HalvingRandomSearchCV(
        SVC(),
        space,
        n_candidates=108,
        factor=3,
        resource="n_samples",
        min_resources=40,
        cv=cv,
        random_state=0,
    ).fit(X_tr, y_tr)
    out = {}
    for name, s in {"grid": grid, "random": rand, "halving": halving}.items():
        n_fits = 3 * len(s.cv_results_["params"])
        rows = (
            int(np.sum(np.array(s.n_resources_) * np.array(s.n_candidates_)))
            if name == "halving"
            else len(s.cv_results_["params"]) * len(X_tr)
        )
        out[name] = (float(s.best_score_), float(s.score(X_te, y_te)), n_fits, rows)
        print(
            f"ex3 {name:8s} best CV={s.best_score_:.4f} test={out[name][1]:.4f} "
            f"fits={n_fits} candidate-rows={rows}"
        )
    print(f"ex3 halving rounds: candidates={halving.n_candidates_} rows={halving.n_resources_}")
    print(f"ex3 test images={len(y_te)} halving row budget share={17_280 / 45_252:.0%}")
    assert len(y_te) == 540 and round(out["halving"][3] / out["grid"][3], 2) == 0.38
    out["halving_candidates"] = list(halving.n_candidates_)
    out["halving_resources"] = list(halving.n_resources_)
    return out


def f1d(x: np.ndarray) -> np.ndarray:
    """A smooth 1-d score on [0, 1]: one interior peak near 0.81, a lower maximum at 0."""
    return np.sin(3 * np.pi * x) * x + 0.3 * np.cos(9 * x)


def bayes_opt(seed: int, budget: int = 15) -> float:
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 2_001)[:, None]
    X = rng.random(3)[:, None]
    y = f1d(X.ravel())
    kernel = ConstantKernel(1.0) * Matern(length_scale=0.1, nu=2.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(budget - 3):
            gp = GaussianProcessRegressor(kernel, normalize_y=True, alpha=1e-6, random_state=0)
            gp.fit(X, y)
            mu, sd = gp.predict(grid, return_std=True)
            best = y.max()
            z = (mu - best) / np.maximum(sd, 1e-9)
            ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)  # expected improvement
            x_next = grid[int(np.argmax(ei))]
            X = np.vstack([X, x_next])
            y = np.append(y, f1d(x_next))
    return float(y.max())


def example_4_bayesian_optimization() -> dict[str, float]:
    grid = np.linspace(0, 1, 200_001)
    true_max = float(f1d(grid).max())
    x_peak = float(grid[np.argmax(f1d(grid))])
    print(f"ex4 objective: peak {true_max:.2f} at x={x_peak:.2f}, value {f1d(0.0):.1f} at x=0")
    assert round(x_peak, 2) == 0.81 and round(true_max, 2) == 0.95 and f1d(0.0) == 0.3
    bo = np.array([bayes_opt(s) for s in range(20)])
    rng = np.random.default_rng(1)
    rand = np.array([f1d(rng.random(15)).max() for _ in range(20)])
    out = {
        "true_max": true_max,
        "bo_median_regret": float(np.median(true_max - bo)),
        "random_median_regret": float(np.median(true_max - rand)),
        "bo_solved": float(np.mean(true_max - bo < 0.01)),
        "random_solved": float(np.mean(true_max - rand < 0.01)),
    }
    print(
        f"ex4 15 evaluations: median regret BO={out['bo_median_regret']:.4f} "
        f"random={out['random_median_regret']:.4f}"
    )
    print(
        f"ex4 within 0.01 of the max: BO {out['bo_solved']:.0%} of runs, "
        f"random {out['random_solved']:.0%}"
    )
    return out


def example_5_overfitting_validation() -> dict[str, float]:
    """200 configurations that are all truly 70 percent accurate, scored on a validation set."""
    rng = np.random.default_rng(2)
    out = {}
    for n_val in [200, 2_000]:
        best = rng.binomial(n_val, 0.70, size=(2_000, 200)).max(axis=1) / n_val
        out[n_val] = float(best.mean())
        print(f"ex5 validation n={n_val}: mean best-of-200 accuracy={best.mean():.3f} (truth 0.7)")
    return out


if __name__ == "__main__":
    e1 = example_1_random_search_probability()
    e2 = example_2_grid_versus_random()
    e3 = example_3_sklearn_searches()
    e4 = example_4_bayesian_optimization()
    e5 = example_5_overfitting_validation()

    assert e2["grid_distinct_a"] == 5 and round(e2["grid_best"], 3) == 0.023
    assert round(e2["random_median_best"], 3) == 0.947 and round(e2["random_beats_grid"], 2) == 0.99
    names = ["grid", "random", "halving"]
    assert np.allclose([e3[k][0] for k in names], [0.98] * 3, rtol=0, atol=0.01)
    test_acc = [e3[k][1] for k in names]
    assert np.allclose(test_acc, [0.99] * 3, rtol=0, atol=0.01) and np.ptp(test_acc) < 0.01
    assert [e3[k][3] for k in ["grid", "random", "halving"]] == [45_252, 45_252, 17_280]
    assert e3["halving_candidates"] == [108, 36, 12, 4]
    assert e3["halving_resources"] == [40, 120, 360, 1080]
    assert e4["bo_median_regret"] < 0.001 and round(e4["random_median_regret"], 4) == 0.0209
    assert round(20 * e4["bo_solved"]) >= 17 and e4["random_solved"] == 0.40
    assert e4["bo_solved"] > e4["random_solved"] + 0.3
    assert (round(e5[200], 3), round(e5[2_000], 3)) == (0.786, 0.728)
    share_above_1 = (1_000 - 1) / (1_000 - 0.01)  # uniform C on [0.01, 1000]
    print(f"pitfall: uniform C on [0.01, 1000] puts {share_above_1:.1%} of samples above 1")
    assert round(share_above_1, 3) == 0.999
