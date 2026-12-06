"""Numbers quoted in 03-k-Nearest-Neighbors.md.

Run from this folder: python k_nearest_neighbors.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine, make_classification
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, validation_curve
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CV = StratifiedKFold(5, shuffle=True, random_state=0)


def example_1_scaling() -> None:
    """Wine: proline runs into the thousands, hue sits near 1, so proline dominates distance."""
    X, y = load_wine(return_X_y=True)
    knn = KNeighborsClassifier(n_neighbors=5)
    raw = cross_val_score(knn, X, y, cv=CV).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), knn), X, y, cv=CV).mean()
    share = X.var(0).max() / X.var(0).sum()
    print(f"ex1 wine 5-NN cv accuracy raw={raw:.3f} standardized={scaled:.3f}")
    print(f"ex1 largest feature's share of total variance={share:.4f}")
    assert abs(raw - 0.663) < 0.01 and abs(scaled - 0.961) < 0.01
    assert round(share, 3) == 0.998


def example_2_choosing_k() -> None:
    """Validation curve over k on a noisy 2-class problem."""
    X, y = make_classification(
        n_samples=600,
        n_features=8,
        n_informative=4,
        n_redundant=2,
        flip_y=0.1,
        class_sep=0.8,
        random_state=0,
    )
    expected_changed = 0.1 * (1 - 1 / 2)
    print(f"ex2 flip_y=0.1 with 2 classes: expected share of labels changed={expected_changed:.2f}")
    assert expected_changed == 0.05
    ks = np.array([1, 3, 5, 9, 15, 25, 41, 61, 101, 201])
    model = make_pipeline(StandardScaler(), KNeighborsClassifier())
    tr, va = validation_curve(
        model, X, y, param_name="kneighborsclassifier__n_neighbors", param_range=ks, cv=CV
    )
    tr, va = tr.mean(1), va.mean(1)
    best = int(ks[np.argmax(va)])
    for k, a, b in zip(ks, tr, va, strict=True):
        print(f"ex2 k={k:3d} train={a:.3f} cv={b:.3f}")
    n_train = len(next(CV.split(X, y))[0])
    print(f"ex2 best k={best} training fold rows={n_train} sqrt(n_train)={np.sqrt(n_train):.0f}")
    assert tr[0] == 1.0
    assert n_train == 480 and round(np.sqrt(n_train)) == 22 and ks[4] < 22 < ks[5]
    print(f"ex2 k={ks[-1]} is {ks[-1] / n_train:.0%} of a training fold")
    assert round(100 * ks[-1] / n_train) == 42
    cols = [0, 1, 2, 4, 5, 7, 8, 9]
    tr_ref = [1.000, 0.916, 0.905, 0.871, 0.859, 0.820, 0.785, 0.671]
    va_ref = [0.828, 0.868, 0.865, 0.850, 0.850, 0.805, 0.773, 0.640]
    assert np.allclose(tr[cols], tr_ref, rtol=0, atol=0.01)
    assert np.allclose(va[cols], va_ref, rtol=0, atol=0.01)
    assert best in (3, 5) and va[1:6].max() - va[1:6].min() < 0.03


def example_3_curse_of_dimensionality() -> None:
    """Neighborhoods stop being local as the dimension grows."""
    edge = {d: 0.01 ** (1 / d) for d in (1, 2, 10, 100)}
    print("ex3 edge of a cube holding 1% of the data:", [round(e, 3) for e in edge.values()])
    assert [round(e, 3) for e in edge.values()] == [0.01, 0.1, 0.631, 0.955]

    rng = np.random.default_rng(0)
    contrast = {}
    for d in (2, 10, 100, 1000):
        pts = rng.uniform(size=(1000, d))
        q = rng.uniform(size=d)
        dist = np.linalg.norm(pts - q, axis=1)
        contrast[d] = (dist.max() - dist.min()) / dist.min()
    print("ex3 relative contrast (max-min)/min:", [round(float(c), 2) for c in contrast.values()])
    assert round(contrast[2]) == 135 and round(contrast[10], 2) == 3.48
    assert round(contrast[100], 2) == 0.39 and round(contrast[1000], 2) == 0.11

    acc = {}
    base_rng = np.random.default_rng(1)
    n = 500
    X_inf = base_rng.normal(size=(n, 2))
    y = (X_inf[:, 0] + X_inf[:, 1] > 0).astype(int)
    for extra in (0, 10, 100):
        X = np.hstack([X_inf, base_rng.normal(size=(n, extra))])
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
        acc[extra] = cross_val_score(model, X, y, cv=CV).mean()
    print("ex3 15-NN cv acc, 0/10/100 noise dims:", [round(float(a), 3) for a in acc.values()])
    assert np.allclose(list(acc.values()), [0.970, 0.858, 0.620], rtol=0, atol=0.01)


def example_4_regression() -> None:
    """kNN regression on a noisy sine: k trades variance for bias."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 200).reshape(-1, 1)
    y = np.sin(2 * np.pi * x[:, 0]) + 0.3 * rng.normal(size=200)
    x_te = rng.uniform(0, 1, 5000).reshape(-1, 1)
    y_te = np.sin(2 * np.pi * x_te[:, 0]) + 0.3 * rng.normal(size=5000)
    out = {}
    for k in (1, 10, 50, 150):
        for w in ("uniform", "distance"):
            m = KNeighborsRegressor(n_neighbors=k, weights=w).fit(x, y)
            out[(k, w)] = root_mean_squared_error(y_te, m.predict(x_te))
    for (k, w), r in out.items():
        print(f"ex4 k={k:3d} weights={w:8s} test rmse={r:.3f}")
    edge = KNeighborsRegressor(n_neighbors=10).fit(x, y).predict([[1.5]])[0]
    print(f"ex4 prediction at x=1.5 (outside data)={edge:.2f}, the mean of the 10 rightmost y")
    ref = [0.450, 0.450, 0.322, 0.352, 0.357, 0.339, 0.622, 0.349]
    assert np.allclose(list(out.values()), ref, rtol=0, atol=0.01)
    assert round(edge, 2) == -0.17
    rightmost = y[np.argsort(x[:, 0])[-10:]].mean()
    assert np.isclose(edge, rightmost)


def example_5_index_structures() -> None:
    """KD-tree, ball tree and brute force return identical neighbors; only speed differs."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20_000, 5))
    Q = rng.normal(size=(200, 5))
    idx = {
        alg: NearestNeighbors(n_neighbors=10, algorithm=alg).fit(X).kneighbors(Q)[1]
        for alg in ("brute", "kd_tree", "ball_tree")
    }
    same = all(np.array_equal(idx["brute"], v) for v in idx.values())
    print(f"ex5 identical neighbor sets across brute, kd_tree, ball_tree: {same}")
    assert same


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_moons

    X, y = make_moons(300, noise=0.3, random_state=0)
    xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, k in zip(ax, (1, 15, 101), strict=True):
        m = KNeighborsClassifier(n_neighbors=k).fit(X, y)
        z = m.predict_proba(grid)[:, 1].reshape(xx.shape)
        a.contourf(xx, yy, z, levels=20, cmap="RdBu_r", alpha=0.5)
        a.contour(xx, yy, z, levels=[0.5], colors="k", linewidths=1)
        a.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", s=10, edgecolor="k", linewidth=0.3)
        a.set(title=f"k = {k}", xticks=[], yticks=[])
    fig.suptitle("kNN decision boundary: small k overfits, large k underfits")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_scaling()
    example_2_choosing_k()
    example_3_curse_of_dimensionality()
    example_4_regression()
    example_5_index_structures()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "knn-decision-boundaries.png")
