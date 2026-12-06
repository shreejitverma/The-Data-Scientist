"""Numbers quoted in 03-Hierarchical-Clustering.md.

Run from this folder: python hierarchical_clustering.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

LINKAGES = ("single", "complete", "average", "ward")


def bridge_data() -> tuple[np.ndarray, np.ndarray]:
    """Two round blobs joined by a thin chain of 15 points."""
    rng = np.random.default_rng(0)
    a = rng.normal([0, 0], 0.7, (150, 2))
    b = rng.normal([6, 0], 0.7, (150, 2))
    xs = np.linspace(0.8, 5.2, 15)
    chain = np.c_[xs, rng.normal(0, 0.05, 15)]
    return np.r_[a, b, chain], np.r_[np.zeros(150), np.ones(150), (xs > 3).astype(float)]


def datasets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "blobs": make_blobs(300, centers=3, cluster_std=1.0, random_state=4),
        "moons": make_moons(300, noise=0.05, random_state=0),
        "bridged blobs": bridge_data(),
    }


def example_1_merges_by_hand() -> None:
    """Points 0, 1, 4, 5, 11: merge heights under each linkage."""
    x = np.array([0.0, 1.0, 4.0, 5.0, 11.0]).reshape(-1, 1)
    heights = {m: linkage(x, m)[:, 2].round(3).tolist() for m in LINKAGES}
    for m, h in heights.items():
        print(f"ex1 {m}: merge heights {h}")
    assert heights["single"] == [1.0, 1.0, 3.0, 6.0]
    assert heights["complete"] == [1.0, 1.0, 5.0, 11.0]
    assert heights["average"] == [1.0, 1.0, 4.0, 8.5]
    assert heights["ward"] == [1.0, 1.0, 5.657, 10.752]
    # Ward height is sqrt(2 * increase in within-cluster SSE): {0,1} with {4,5} adds 2*1*4^2/4=16.
    assert np.isclose(np.sqrt(2 * 16), heights["ward"][2], atol=1e-3)


def example_2_linkage_comparison() -> None:
    res = {}
    for name, (X, y) in datasets().items():
        k = len(np.unique(y))
        d = pdist(X)
        for m in LINKAGES:
            Z = linkage(X, m)
            lab = fcluster(Z, k, "maxclust")
            res[name, m] = (
                adjusted_rand_score(y, lab),
                cophenet(Z, d)[0],
                sorted(np.bincount(lab)[1:].tolist()),
            )
        print(
            f"ex2 {name}: "
            + " ".join(f"{m} ARI={res[name, m][0]:.2f} c={res[name, m][1]:.2f}" for m in LINKAGES)
        )
    r = {key: round(v[0], 2) for key, v in res.items()}
    c = {key: round(v[1], 2) for key, v in res.items()}
    assert (r["blobs", "single"], r["blobs", "complete"]) == (0.57, 0.92)
    assert (r["blobs", "average"], r["blobs", "ward"]) == (0.91, 0.91)
    assert res["blobs", "single"][2] == [1, 100, 199]
    assert r["moons", "single"] == 1.0 and r["moons", "ward"] == 0.24
    assert (r["moons", "complete"], r["moons", "average"]) == (0.30, 0.43)
    assert r["bridged blobs", "single"] == 0.0 and res["bridged blobs", "single"][2] == [1, 314]
    assert r["bridged blobs", "average"] == 0.97 and r["bridged blobs", "ward"] == 0.95
    assert [c["blobs", m] for m in LINKAGES] == [0.91, 0.92, 0.93, 0.93]
    assert [c["moons", m] for m in LINKAGES] == [0.47, 0.71, 0.71, 0.71]
    assert [c["bridged blobs", m] for m in LINKAGES] == [0.45, 0.91, 0.94, 0.92]
    assert r["bridged blobs", "complete"] == 0.97
    assert c["blobs", "average"] == 0.93 and max(LINKAGES, key=lambda m: c["blobs", m]) == "average"
    assert c["moons", "single"] == 0.47 and c["bridged blobs", "average"] == 0.94

    X, _ = datasets()["blobs"]
    sk = AgglomerativeClustering(3, linkage="ward").fit_predict(X)
    assert adjusted_rand_score(sk, fcluster(linkage(X, "ward"), 3, "maxclust")) == 1.0


def example_3_cutting() -> None:
    """Read candidate cuts from the jumps in Ward merge heights."""
    X, y = datasets()["blobs"]
    Z = linkage(X, "ward")
    h = Z[:, 2]
    order = np.argsort(np.diff(h))[::-1]
    k_first, k_second = (len(X) - (i + 1) for i in order[:2])
    top = h[-4:].round(1).tolist()
    print(f"ex3 last four Ward heights {top}; largest jump k={k_first}, next k={k_second}")
    assert top == [10.8, 12.0, 36.3, 114.5]
    assert (k_first, k_second) == (2, 3)
    threshold = (h[-3] + h[-2]) / 2
    lab3 = fcluster(Z, threshold, "distance")
    lab2 = fcluster(Z, 2, "maxclust")
    pair = np.bincount(y[lab2 == np.bincount(lab2).argmax()]).nonzero()[0].tolist()
    ari3 = adjusted_rand_score(y, lab3)
    print(f"ex3 cut at {threshold:.1f}: {len(np.unique(lab3))} clusters, ARI={ari3:.2f}")
    print(f"ex3 the k=2 cut merges true blobs {pair}")
    assert len(np.unique(lab3)) == 3 and round(adjusted_rand_score(y, lab3), 2) == 0.91
    assert round(threshold, 1) == 24.2
    assert len(pair) == 2


def example_4_memory() -> None:
    """Condensed distance matrix: n(n-1)/2 float64 values."""
    gb = {n: n * (n - 1) / 2 * 8 / 1e9 for n in (10_000, 20_000, 50_000, 100_000)}
    print("ex4 distance matrix GB: " + ", ".join(f"n={n:,}: {v:.1f}" for n, v in gb.items()))
    assert [round(v, 1) for v in gb.values()] == [0.4, 1.6, 10.0, 40.0]


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    assets.mkdir(exist_ok=True)
    X, _ = make_blobs(30, centers=3, cluster_std=1.0, random_state=4)
    Z = linkage(X, "ward")
    cut = (Z[-3, 2] + Z[-2, 2]) / 2
    fig, ax = plt.subplots(figsize=(8, 3.6))
    dendrogram(Z, color_threshold=cut, ax=ax, above_threshold_color="grey")
    ax.axhline(cut, ls="--", color="black")
    ax.text(1, cut * 1.04, "cut: 3 clusters", fontsize=9)
    ax.set(title="Ward dendrogram of 30 points", xlabel="point index", ylabel="merge height")
    fig.tight_layout()
    fig.savefig(assets / "ward-dendrogram-cut.png", dpi=110)
    plt.close(fig)

    data = datasets()
    fig, axes = plt.subplots(3, 4, figsize=(8.4, 6.0))
    for row, (name, (Xd, y)) in zip(axes, data.items(), strict=True):
        k = len(np.unique(y))
        for ax, m in zip(row, LINKAGES, strict=True):
            lab = fcluster(linkage(Xd, m), k, "maxclust")
            ax.scatter(Xd[:, 0], Xd[:, 1], c=lab, cmap="viridis", s=3, linewidths=0)
            ax.set_title(f"{name}, {m}\nARI={adjusted_rand_score(y, lab):.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(assets / "linkage-comparison.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    example_1_merges_by_hand()
    example_2_linkage_comparison()
    example_3_cutting()
    example_4_memory()
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
