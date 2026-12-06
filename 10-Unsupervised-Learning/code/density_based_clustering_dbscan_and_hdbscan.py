"""Numbers quoted in 04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md.

Run from this folder: python density_based_clustering_dbscan_and_hdbscan.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, cluster_optics_dbscan
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors


def ari_noise_as_singletons(y: np.ndarray, labels: np.ndarray) -> float:
    """ARI where every noise point (-1) is its own cluster, so 'all noise' is not rewarded."""
    lab = labels.copy()
    noise = lab == -1
    lab[noise] = lab.max() + 1 + np.arange(noise.sum())
    return adjusted_rand_score(y, lab)


def n_clusters(labels: np.ndarray) -> int:
    return len(set(labels.tolist()) - {-1})


def noisy_moons() -> tuple[np.ndarray, np.ndarray]:
    """600 moon points plus 30 uniform background points (label -1)."""
    Xm, ym = make_moons(600, noise=0.06, random_state=0)
    noise = np.random.default_rng(0).uniform([-1.5, -1.0], [2.5, 1.5], (30, 2))
    return np.r_[Xm, noise], np.r_[ym, -np.ones(30, dtype=int)]


def two_densities() -> tuple[np.ndarray, np.ndarray]:
    """Two tight clusters 1 unit apart next to one wide cluster."""
    return make_blobs(
        n_samples=[200, 200, 300],
        centers=[[0, 0], [1.0, 0], [6, 0]],
        cluster_std=[0.15, 0.15, 1.0],
        random_state=0,
    )


def k_distance(X: np.ndarray, k: int) -> np.ndarray:
    """Sorted distance from each point to its k-th neighbor, counting the point itself."""
    return np.sort(NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1])


def knee(curve: np.ndarray) -> float:
    """Point of the sorted curve farthest from the chord joining its ends."""
    i = np.arange(len(curve))
    x0, y0, x1, y1 = 0, curve[0], len(curve) - 1, curve[-1]
    dist = np.abs((x1 - x0) * (y0 - curve) - (x0 - i) * (y1 - y0)) / np.hypot(x1 - x0, y1 - y0)
    return float(curve[dist.argmax()])


def example_1_core_border_noise() -> None:
    x = np.array([0, 1, 2, 3, 6, 10, 11, 12, 20.0]).reshape(-1, 1)
    db = DBSCAN(eps=1.5, min_samples=3).fit(x)
    print(f"ex1 labels={db.labels_.tolist()} core indices={db.core_sample_indices_.tolist()}")
    assert db.labels_.tolist() == [0, 0, 0, 0, -1, 1, 1, 1, -1]
    assert db.core_sample_indices_.tolist() == [1, 2, 6]


def example_2_k_distance_and_eps() -> None:
    X, y = noisy_moons()
    k = 5
    eps = knee(k_distance(X, k))
    print(f"ex2 k-distance knee (k={k}): eps={eps:.3f}")
    assert abs(eps - 0.116) < 0.001
    rows = {}
    for e in (0.05, 0.12, 0.2, 0.3):
        lab = DBSCAN(eps=e, min_samples=k).fit_predict(X)
        rows[e] = (
            n_clusters(lab),
            np.mean(lab == -1),
            ari_noise_as_singletons(y[:600], lab[:600]),
            np.mean(lab[600:] == -1),
        )
        c, fn, a, caught = rows[e]
        print(f"ex2 eps={e}: clusters={c} noise={fn:.1%} ARI(moons)={a:.3f} flagged={caught:.0%}")
    assert abs(rows[0.05][0] - 36) <= 2
    assert [rows[e][0] for e in (0.12, 0.2, 0.3)] == [2, 2, 1]
    ref = {
        0.05: (0.38, 0.03, 0.93),
        0.12: (0.035, 1.0, 0.73),
        0.2: (0.025, 1.0, 0.53),
        0.3: (0.016, 0.0, 0.33),
    }
    for e, (fn, a, caught) in ref.items():
        assert abs(rows[e][1] - fn) < 0.003 and abs(rows[e][2] - a) < 0.01, e
        assert abs(rows[e][3] - caught) < 0.04, e

    hd = HDBSCAN(min_cluster_size=15, copy=True).fit(X)
    a = ari_noise_as_singletons(y[:600], hd.labels_[:600])
    caught = np.mean(hd.labels_[600:] == -1)
    print(f"ex2 HDBSCAN: clusters={n_clusters(hd.labels_)} ARI(moons)={a:.3f} flagged={caught:.0%}")
    assert n_clusters(hd.labels_) == 2 and a > 0.99 and abs(caught - 0.63) < 0.04


def example_3_varying_density() -> None:
    X, y = two_densities()
    sweep = {}
    for e in np.round(np.arange(0.05, 2.0, 0.05), 2):
        lab = DBSCAN(eps=e, min_samples=10).fit_predict(X)
        sweep[float(e)] = (ari_noise_as_singletons(y, lab), n_clusters(lab), np.mean(lab == -1))
    best_eps = max(sweep, key=lambda e: sweep[e][0])
    for e in (0.2, 0.5, best_eps):
        print(
            f"ex3 DBSCAN eps={e}: clusters={sweep[e][1]} noise={sweep[e][2]:.0%} "
            f"ARI={sweep[e][0]:.3f}"
        )
    small = DBSCAN(eps=0.2, min_samples=10).fit_predict(X)
    large = DBSCAN(eps=0.5, min_samples=10).fit_predict(X)
    assert sweep[0.2][1] == 4 and abs(sweep[0.2][2] - 0.41) < 0.01
    tight, wide = y < 2, y == 2
    sparse_noise_small = np.mean(small[wide] == -1)
    sparse_found_large = np.mean(large[wide] != -1)
    print(f"ex3 eps=0.2 marks {sparse_noise_small:.0%} of the wide cluster as noise")
    print(f"ex3 eps=0.5 merges the tight pair and keeps {sparse_found_large:.0%} of the wide one")
    assert np.unique(large[tight]).size == 1, "eps=0.5 merges the two tight clusters"
    assert n_clusters(small[tight]) == 2
    assert abs(sparse_noise_small - 0.95) < 0.01 and abs(sparse_found_large - 0.92) < 0.01
    ties = [e for e in sweep if sweep[e][0] > sweep[best_eps][0] - 1e-9]
    print(f"ex3 best ARI is shared by eps from {min(ties)} to {max(ties)}")
    assert abs(sweep[best_eps][0] - 0.67) < 0.01 and (min(ties), max(ties)) == (1.35, 1.95)
    assert sweep[0.5][1] == 2 and sweep[best_eps][1] == 2
    assert abs(sweep[0.2][0] - 0.54) < 0.01 and abs(sweep[0.5][0] - 0.61) < 0.01

    hd = HDBSCAN(min_cluster_size=20, copy=True).fit(X)
    a_hd = ari_noise_as_singletons(y, hd.labels_)
    op = OPTICS(min_samples=10, xi=0.1, min_cluster_size=50).fit(X)
    a_op = ari_noise_as_singletons(y, op.labels_)
    print(f"ex3 HDBSCAN: clusters={n_clusters(hd.labels_)} ARI={a_hd:.3f}")
    print(f"ex3 OPTICS xi=0.1: clusters={n_clusters(op.labels_)} ARI={a_op:.3f}")
    assert n_clusters(hd.labels_) == 3 and a_hd > 0.99
    assert len(X) == 700 and np.mean(hd.labels_ == -1) < 0.01
    assert n_clusters(op.labels_) == 3 and np.mean(op.labels_ == -1) < 0.01
    assert sweep[best_eps][2] < 0.01 and abs(sweep[0.5][2] - 0.03) < 0.01
    assert a_op > 0.99

    ref = DBSCAN(eps=0.5, min_samples=10).fit_predict(X)
    cut = cluster_optics_dbscan(
        reachability=op.reachability_,
        core_distances=op.core_distances_,
        ordering=op.ordering_,
        eps=0.5,
    )
    same = adjusted_rand_score(ref, cut)
    print(f"ex3 OPTICS cut at eps=0.5 versus DBSCAN eps=0.5: ARI={same:.3f}")
    assert same > 0.99


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt

    assets.mkdir(exist_ok=True)
    X, _ = noisy_moons()
    kd = k_distance(X, 5)
    eps = knee(kd)
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax[0].plot(kd)
    ax[0].axhline(eps, ls="--", color="red", label=f"knee eps={eps:.2f}")
    ax[0].set(xlabel="points sorted by distance", ylabel="distance to 5th neighbor")
    ax[0].set_title("k-distance plot")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    core = lab != -1
    ax[1].scatter(X[core, 0], X[core, 1], c=lab[core], cmap="coolwarm", s=6)
    ax[1].scatter(X[~core, 0], X[~core, 1], c="black", marker="x", s=18, label="noise")
    ax[1].set_title(f"DBSCAN, eps={eps:.2f}, min_samples=5")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(assets / "dbscan-k-distance.png", dpi=110)
    plt.close(fig)

    X, _ = two_densities()
    panels = [
        ("DBSCAN eps=0.2", DBSCAN(eps=0.2, min_samples=10).fit_predict(X)),
        ("DBSCAN eps=0.5", DBSCAN(eps=0.5, min_samples=10).fit_predict(X)),
        ("HDBSCAN min_cluster_size=20", HDBSCAN(min_cluster_size=20, copy=True).fit_predict(X)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (name, lab) in zip(axes, panels, strict=True):
        keep = lab != -1
        ax.scatter(X[keep, 0], X[keep, 1], c=lab[keep], cmap="tab10", s=5, vmin=0, vmax=9)
        ax.scatter(X[~keep, 0], X[~keep, 1], c="lightgrey", s=5)
        ax.set_title(f"{name}\n{n_clusters(lab)} clusters, {np.mean(~keep):.0%} noise (grey)")
    fig.tight_layout()
    fig.savefig(assets / "dbscan-vs-hdbscan-densities.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    example_1_core_border_noise()
    example_2_k_distance_and_eps()
    example_3_varying_density()
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
