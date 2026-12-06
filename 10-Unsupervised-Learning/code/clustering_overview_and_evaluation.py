"""Numbers quoted in 01-Clustering-Overview-and-Evaluation.md.

Run from this folder: python clustering_overview_and_evaluation.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from threadpoolctl import threadpool_limits

KS = range(2, 8)


def blobs() -> tuple[np.ndarray, np.ndarray]:
    """Four Gaussian blobs in 2-D; two of them sit close together."""
    return make_blobs(n_samples=600, centers=4, cluster_std=1.0, random_state=7)


def uniform_square() -> np.ndarray:
    """600 points uniform on the unit square: no cluster structure at all."""
    return np.random.default_rng(0).uniform(size=(600, 2))


def kmeans_labels(X: np.ndarray, k: int) -> np.ndarray:
    return KMeans(k, n_init=10, random_state=0).fit_predict(X)


def log_wk(X: np.ndarray, k: int) -> float:
    """Log of the within-cluster sum of squares for the best of 10 k-means runs."""
    if k == 1:
        return float(np.log(((X - X.mean(0)) ** 2).sum()))
    return float(np.log(KMeans(k, n_init=10, random_state=0).fit(X).inertia_))


def gap_statistic(X: np.ndarray, ks: range, n_ref: int = 10, seed: int = 0):
    """Tibshirani, Walther and Hastie (2001) gap against a uniform box reference."""
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    gaps, sds = [], []
    for k in ks:
        ref = [log_wk(rng.uniform(lo, hi, size=X.shape), k) for _ in range(n_ref)]
        gaps.append(np.mean(ref) - log_wk(X, k))
        sds.append(np.std(ref) * np.sqrt(1 + 1 / n_ref))
    return np.array(gaps), np.array(sds)


def gap_choice(gaps: np.ndarray, sds: np.ndarray, ks: range) -> int:
    """Smallest k with Gap(k) >= Gap(k+1) - s(k+1)."""
    ks = list(ks)
    for i in range(len(ks) - 1):
        if gaps[i] >= gaps[i + 1] - sds[i + 1]:
            return ks[i]
    return ks[-1]


def stability(X: np.ndarray, k: int, n_pairs: int = 20, seed: int = 0) -> float:
    """Mean ARI between k-means fits on two random 80 percent subsamples, on their overlap."""
    rng = np.random.default_rng(seed)
    n = len(X)
    scores = []
    for b in range(n_pairs):
        i1 = rng.choice(n, int(0.8 * n), replace=False)
        i2 = rng.choice(n, int(0.8 * n), replace=False)
        m1 = KMeans(k, n_init=1, random_state=b).fit(X[i1])
        m2 = KMeans(k, n_init=1, random_state=1000 + b).fit(X[i2])
        common = np.intersect1d(i1, i2)
        scores.append(adjusted_rand_score(m1.predict(X[common]), m2.predict(X[common])))
    return float(np.mean(scores))


def example_1_silhouette_by_hand() -> None:
    """Five points on a line, clusters {1, 2, 3} and {8, 9}."""
    x = np.array([1.0, 2.0, 3.0, 8.0, 9.0]).reshape(-1, 1)
    lab = np.array([0, 0, 0, 1, 1])
    a = np.mean([abs(3 - 1), abs(3 - 2)])
    b = np.mean([abs(3 - 8), abs(3 - 9)])
    s3 = (b - a) / max(a, b)
    s_all = silhouette_samples(x, lab)
    print(f"ex1 point 3: a={a} b={b} s={s3:.3f}; mean silhouette={s_all.mean():.3f}")
    assert (a, b) == (1.5, 5.5)
    assert round(s3, 3) == 0.727 and np.isclose(s3, s_all[2])
    assert round(silhouette_score(x, lab), 3) == 0.813


def example_2_choosing_k() -> None:
    """Internal indices and the gap statistic on four blobs."""
    X, y = blobs()
    rows = []
    for k in KS:
        lab = kmeans_labels(X, k)
        rows.append(
            (
                k,
                silhouette_score(X, lab),
                calinski_harabasz_score(X, lab),
                davies_bouldin_score(X, lab),
                adjusted_rand_score(y, lab),
            )
        )
        print(
            f"ex2 k={k} silhouette={rows[-1][1]:.3f} CH={rows[-1][2]:.0f} "
            f"DB={rows[-1][3]:.3f} ARI={rows[-1][4]:.3f}"
        )
    table = [(k, round(s, 3), round(c), round(d, 3), round(a, 3)) for k, s, c, d, a in rows]
    assert table == [
        (2, 0.588, 851, 0.796, 0.499),
        (3, 0.762, 2236, 0.343, 0.713),
        (4, 0.811, 7642, 0.27, 1.0),
        (5, 0.68, 6341, 0.603, 0.92),
        (6, 0.577, 5620, 0.821, 0.82),
        (7, 0.446, 5304, 0.988, 0.722),
    ]
    sil = {r[0]: r[1] for r in rows}
    ch = {r[0]: r[2] for r in rows}
    db = {r[0]: r[3] for r in rows}
    ari = {r[0]: r[4] for r in rows}
    assert max(sil, key=sil.get) == 4 and round(sil[4], 2) == 0.81
    assert max(ch, key=ch.get) == 4 and round(ch[4], -2) == 7600
    assert min(db, key=db.get) == 4 and round(db[4], 2) == 0.27
    assert round(ari[4], 3) == 1.0
    assert round(sil[3], 2) == 0.76 and round(ari[3], 2) == 0.71

    gaps, sds = gap_statistic(X, range(1, 8))
    k_gap = gap_choice(gaps, sds, range(1, 8))
    print(f"ex2 gap statistic picks k={k_gap}")
    assert k_gap == 4


def example_3_external_indices() -> None:
    """ARI and AMI are chance-corrected; NMI rewards many small clusters."""
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 4, 600)
    perm = np.array([2, 0, 3, 1])[truth]
    assert adjusted_rand_score(truth, perm) == 1.0
    assert np.isclose(normalized_mutual_info_score(truth, perm), 1.0)
    out = {}
    for n_clusters in (4, 50, 200):
        rand = rng.integers(0, n_clusters, 600)
        out[n_clusters] = (
            adjusted_rand_score(truth, rand),
            normalized_mutual_info_score(truth, rand),
            adjusted_mutual_info_score(truth, rand),
        )
        a, n, m = out[n_clusters]
        print(f"ex3 random labels, {n_clusters} clusters: ARI={a:.3f} NMI={n:.3f} AMI={m:.3f}")
    assert all(abs(v[0]) < 0.01 and abs(v[2]) < 0.02 for v in out.values())
    assert round(out[200][1], 2) == 0.18 and round(out[4][1], 3) == 0.005
    table = {n: tuple(round(v, 3) + 0.0 for v in vals) for n, vals in out.items()}
    assert table == {
        4: (-0.001, 0.005, -0.001),
        50: (0.0, 0.054, 0.002),
        200: (0.001, 0.177, 0.01),
    }


def example_4_silhouette_prefers_convex() -> None:
    """On two moons, k-means beats the true labels on silhouette while getting them wrong."""
    X, y = make_moons(500, noise=0.06, random_state=0)
    lab = kmeans_labels(X, 2)
    s_true, s_km = silhouette_score(X, y), silhouette_score(X, lab)
    ari = adjusted_rand_score(y, lab)
    print(f"ex4 moons: silhouette(true)={s_true:.2f} silhouette(k-means)={s_km:.2f} ARI={ari:.2f}")
    assert round(s_true, 2) == 0.33 and round(s_km, 2) == 0.49 and round(ari, 2) == 0.25


def example_5_no_structure() -> None:
    """Uniform noise: silhouette and stability both look fine; the gap statistic says k=1."""
    U = uniform_square()
    sil = {k: silhouette_score(U, kmeans_labels(U, k)) for k in KS}
    stab = {k: stability(U, k) for k in KS}
    gaps, sds = gap_statistic(U, range(1, 8))
    k_gap = gap_choice(gaps, sds, range(1, 8))
    print(f"ex5 uniform: best silhouette={max(sil.values()):.2f} at k={max(sil, key=sil.get)}")
    print(f"ex5 uniform: stability at k=4 = {stab[4]:.2f}; gap picks k={k_gap}")
    assert max(sil, key=sil.get) == 4 and round(sil[4], 2) == 0.41
    assert round(stab[4], 2) == 0.94 and max(stab, key=stab.get) == 4
    assert k_gap == 1

    X, _ = blobs()
    stab_b = {k: stability(X, k) for k in KS}
    print("ex5 blobs stability: " + " ".join(f"k={k}:{v:.2f}" for k, v in stab_b.items()))
    assert round(stab_b[3], 2) == 1.0 and round(stab_b[4], 2) == 1.0
    assert stab_b[5] < 0.9 and round(stab_b[5], 2) == 0.85


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt

    assets.mkdir(exist_ok=True)
    X, y = make_moons(500, noise=0.06, random_state=0)
    lab = kmeans_labels(X, 2)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for a, labels, name in [(ax[0], y, "True moons"), (ax[1], lab, "k-means, k=2")]:
        a.scatter(X[:, 0], X[:, 1], c=labels, cmap="coolwarm", s=10)
        a.set_title(
            f"{name}\nsilhouette={silhouette_score(X, labels):.2f}, "
            f"ARI={adjusted_rand_score(y, labels):.2f}"
        )
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(assets / "silhouette-moons-trap.png", dpi=110)
    plt.close(fig)

    Xb, _ = blobs()
    U = uniform_square()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for data, name in [(Xb, "four blobs"), (U, "uniform noise")]:
        sil = [silhouette_score(data, kmeans_labels(data, k)) for k in KS]
        ax[0].plot(list(KS), sil, "o-", label=name)
        g, s = gap_statistic(data, range(1, 8))
        ax[1].errorbar(range(1, 8), g, yerr=s, marker="o", capsize=3, label=name)
    ax[0].set(xlabel="k", ylabel="mean silhouette", title="Silhouette: both look clustered")
    ax[1].set(xlabel="k", ylabel="gap(k)", title="Gap statistic: only blobs beat the null")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(assets / "choosing-k-blobs-vs-uniform.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    # Hundreds of small k-means fits: one thread avoids OpenMP oversubscription on busy machines.
    with threadpool_limits(limits=1):
        example_1_silhouette_by_hand()
        example_2_choosing_k()
        example_3_external_indices()
        example_4_silhouette_prefers_convex()
        example_5_no_structure()
        if "--figures" in sys.argv:
            figures(Path(__file__).resolve().parents[1] / "assets")
