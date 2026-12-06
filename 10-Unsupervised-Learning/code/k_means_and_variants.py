"""Numbers quoted in 02-k-Means-and-Variants.md.

Run from this folder: python k_means_and_variants.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int = 100):
    """Plain Lloyd iterations; returns labels, centers and the SSE after each assignment step."""
    centers = centers.astype(float).copy()
    history = []
    for _ in range(max_iter):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(1)
        history.append(float(d2[np.arange(len(X)), labels].sum()))
        new = np.array([X[labels == j].mean(0) for j in range(len(centers))])
        if np.allclose(new, centers):
            break
        centers = new
    return labels, centers, history


def kmedoids(X: np.ndarray, k: int, seed: int, max_iter: int = 100):
    """Alternating k-medoids with Euclidean (not squared) distance."""
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    medoids = np.random.default_rng(seed).choice(len(X), k, replace=False)
    for _ in range(max_iter):
        labels = D[:, medoids].argmin(1)
        new = np.array(
            [
                np.flatnonzero(labels == j)[D[np.ix_(labels == j, labels == j)].sum(1).argmin()]
                for j in range(k)
            ]
        )
        if set(new) == set(medoids):
            break
        medoids = new
    labels = D[:, medoids].argmin(1)
    return labels, medoids, float(D[np.arange(len(X)), medoids[labels]].sum())


def example_1_lloyd_by_hand() -> None:
    """Six points on a line, k=2, starting centers 1 and 4."""
    x = np.array([1.0, 2.0, 3.0, 8.0, 9.0, 10.0]).reshape(-1, 1)
    labels, centers, history = lloyd(x, np.array([[1.0], [4.0]]))
    print(f"ex1 SSE after each assignment: {history}; final centers {centers.ravel().tolist()}")
    assert history == [79.0, 11.5, 4.0]
    assert centers.ravel().tolist() == [2.0, 9.0]
    sk = KMeans(2, init=np.array([[1.0], [4.0]]), n_init=1, algorithm="lloyd").fit(x)
    assert sk.inertia_ == 4.0 and (sk.labels_ == labels).all()

    X, _ = make_blobs(n_samples=500, centers=5, random_state=1)
    init = X[:5]
    mine, _, hist = lloyd(X, init)
    sk = KMeans(5, init=init, n_init=1, algorithm="lloyd", tol=0).fit(X)
    assert np.all(np.diff(hist) <= 1e-9), "Lloyd never increases the objective"
    assert np.isclose(hist[-1], sk.inertia_) and adjusted_rand_score(mine, sk.labels_) == 1.0
    print(f"ex1 numpy Lloyd matches sklearn on 500 points: inertia={hist[-1]:.1f}")
    assert abs(hist[-1] - 894.5) < 0.1


def example_2_initialization() -> None:
    """100 single-start runs on 12 blobs: random init versus k-means++."""
    X, _ = make_blobs(
        n_samples=2000, centers=12, cluster_std=0.6, random_state=3, center_box=(-15, 15)
    )
    best = KMeans(12, n_init=50, random_state=0).fit(X).inertia_
    out = {}
    for init in ("random", "k-means++"):
        ratio = np.array(
            [KMeans(12, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(100)]
        )
        ratio /= best
        out[init] = (np.mean(ratio <= 1.01), np.median(ratio), ratio.max())
        hit, med, worst = out[init]
        print(f"ex2 {init}: within 1% of best={hit:.0%} median={med:.2f}x worst={worst:.2f}x")
    assert out["random"][0] < 0.03 and abs(out["random"][1] - 3.6) < 0.1
    assert abs(out["random"][2] / 16 - 1) < 0.03
    assert abs(out["k-means++"][0] - 0.30) < 0.03 and abs(out["k-means++"][1] - 1.05) < 0.02
    assert abs(out["k-means++"][2] - 1.6) < 0.05


def example_3_scaling() -> None:
    """Segments differ in age and visits; income (in dollars) is pure noise."""
    rng = np.random.default_rng(0)
    n = 600
    g = rng.integers(0, 3, n)
    age = np.array([25, 45, 65])[g] + rng.normal(0, 5, n)
    visits = np.array([2, 6, 10])[g] + rng.normal(0, 1.5, n)
    income = rng.normal(60_000, 15_000, n)
    X = np.c_[age, visits, income]
    var = X.var(axis=0, ddof=1)
    print(f"ex3 income variance / age: {var[2] / var[0]:,.0f}; / visits: {var[2] / var[1]:,.0f}")
    assert round(var[2] / var[0], -5) == 800_000 and round(var[2] / var[1] / 1e6) == 18
    variants = {
        "raw": X,
        "standardized, all three": StandardScaler().fit_transform(X),
        "standardized, age and visits": StandardScaler().fit_transform(X[:, :2]),
    }
    ari = {}
    for name, Z in variants.items():
        ari[name] = adjusted_rand_score(g, KMeans(3, n_init=10, random_state=0).fit_predict(Z))
        print(f"ex3 {name}: ARI={ari[name]:.2f}")
    assert abs(ari["raw"]) < 0.02
    assert abs(ari["standardized, all three"] - 0.44) < 0.03
    assert abs(ari["standardized, age and visits"] - 0.97) < 0.02


def example_4_elbow_and_minibatch() -> None:
    X, _ = make_blobs(n_samples=600, centers=4, cluster_std=1.0, random_state=7)
    inertia = [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)]
    print("ex4 inertia k=1..8: " + ", ".join(f"{v:,.0f}" for v in inertia))
    ref = [44_500, 18_400, 5_240, 1_130, 1_020, 920, 810, 730]
    assert np.allclose(inertia, ref, rtol=0.01, atol=0)

    Xb, _ = make_blobs(n_samples=200_000, centers=8, n_features=10, random_state=0)
    full = KMeans(8, n_init=3, random_state=0).fit(Xb)
    mini = MiniBatchKMeans(8, n_init=3, batch_size=2048, random_state=0).fit(Xb)
    gap = mini.inertia_ / full.inertia_ - 1
    agree = adjusted_rand_score(full.labels_, mini.labels_)
    print(f"ex4 mini-batch on 200k rows: inertia gap={gap:.4%} ARI vs full={agree:.3f}")
    assert 0 <= gap < 1e-4 and agree > 0.9995


def example_5_kmedoids_outlier() -> None:
    """Two tight groups plus one wild point."""
    rng = np.random.default_rng(0)
    pts = np.r_[rng.normal([0, 0], 0.5, (30, 2)), rng.normal([4, 0], 0.5, (30, 2)), [[40.0, 40.0]]]
    truth = np.r_[np.zeros(30), np.ones(30)]
    km = KMeans(2, n_init=10, random_state=0).fit_predict(pts)
    best = min((kmedoids(pts, 2, seed=s) for s in range(10)), key=lambda r: r[2])
    ari_km = adjusted_rand_score(truth, km[:60])
    ari_kmed = adjusted_rand_score(truth, best[0][:60])
    print(f"ex5 cluster sizes k-means={np.bincount(km).tolist()}")
    print(f"ex5 ARI on the 60 inliers: k-means={ari_km:.2f} k-medoids={ari_kmed:.2f}")
    assert sorted(np.bincount(km).tolist()) == [1, 60]
    assert abs(ari_km) < 0.005 and ari_kmed == 1.0


def failure_datasets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    Xa, ya = make_blobs(600, centers=3, random_state=170)
    Xa = Xa @ np.array([[0.6, -0.6], [-0.4, 0.8]])
    Xv, yv = make_blobs(
        n_samples=[500, 50, 50],
        centers=[[0, 0], [4, 4], [5, -1]],
        cluster_std=[2.0, 0.5, 0.5],
        random_state=0,
    )
    return {
        "two moons": make_moons(600, noise=0.05, random_state=0),
        "concentric circles": make_circles(600, factor=0.5, noise=0.05, random_state=0),
        "anisotropic blobs": (Xa, ya),
        "unequal size and spread": (Xv, yv),
    }


def example_6_failures() -> None:
    res = {}
    for name, (X, y) in failure_datasets().items():
        k = len(np.unique(y))
        km = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        gm = GaussianMixture(k, n_init=5, random_state=0).fit(X).predict(X)
        res[name] = (adjusted_rand_score(y, km), adjusted_rand_score(y, gm))
        a_km, a_gm = (round(v, 2) + 0.0 for v in res[name])
        print(f"ex6 {name}: ARI k-means={a_km:.2f} full-covariance GMM={a_gm:.2f}")
    ref = {
        "two moons": (0.25, 0.50),
        "concentric circles": (0.00, 0.00),
        "anisotropic blobs": (0.58, 1.00),
        "unequal size and spread": (0.26, 0.94),
    }
    assert all(np.allclose(res[k], ref[k], rtol=0, atol=0.03) for k in ref)
    assert res["anisotropic blobs"][1] > 0.99


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (name, (X, y)) in zip(axes, failure_datasets().items(), strict=True):
        k = len(np.unique(y))
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        ax.scatter(X[:, 0], X[:, 1], c=km.labels_, cmap="viridis", s=6)
        ax.scatter(*km.cluster_centers_.T, c="red", marker="x", s=80)
        ax.set_title(
            f"{name}\nk-means ARI={round(adjusted_rand_score(y, km.labels_), 2) + 0.0:.2f}",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    # Hundreds of small k-means fits: one thread avoids OpenMP oversubscription on busy machines.
    with threadpool_limits(limits=1):
        example_1_lloyd_by_hand()
        example_2_initialization()
        example_3_scaling()
        example_4_elbow_and_minibatch()
        example_5_kmedoids_outlier()
        example_6_failures()
        if "--figures" in sys.argv:
            figure(Path(__file__).resolve().parents[1] / "assets" / "k-means-failure-modes.png")
