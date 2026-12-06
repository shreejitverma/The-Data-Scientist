"""Numbers quoted in 07-Manifold-Learning-t-SNE-and-UMAP.md.

Run from this folder: python manifold_learning_t_sne_and_umap.py [--figures]
UMAP is not installed in this environment; the note shows it as a non-executed snippet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier


def tsne(X: np.ndarray) -> np.ndarray:
    return TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)


def spread(M: np.ndarray) -> float:
    """Root-mean-square distance of points to their centroid."""
    return float(np.sqrt(((M - M.mean(0)) ** 2).sum(1).mean()))


def two_spreads() -> np.ndarray:
    """Two 10-D Gaussian clusters, 300 points each, standard deviations 1 and 10, far apart."""
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (300, 10))
    b = rng.normal(0, 10, (300, 10))
    b[:, 0] += 200
    return np.r_[a, b]


def three_distances() -> np.ndarray:
    """Three unit clusters in 10-D on a line at 0, 20 and 200."""
    rng = np.random.default_rng(1)
    shift = np.zeros(10)
    parts = []
    for c in (0, 20, 200):
        shift[0] = c
        parts.append(rng.normal(0, 1, (150, 10)) + shift)
    return np.vstack(parts)


def perplexity_of_point(d2: np.ndarray, target: float, tol: float = 1e-6):
    """Bisect the Gaussian precision beta = 1/(2 sigma^2) until 2**entropy hits the target."""
    lo, hi, beta = 0.0, np.inf, 1.0
    for _ in range(200):
        p = np.exp(-(d2 - d2.min()) * beta)
        p /= p.sum()
        perp = 2 ** -(p[p > 0] * np.log2(p[p > 0])).sum()
        if abs(perp - target) < tol:
            break
        if perp > target:  # too flat: sharpen
            lo = beta
            beta = beta * 2 if hi == np.inf else (beta + hi) / 2
        else:  # too peaked: widen
            hi = beta
            beta = (beta + lo) / 2
    return beta, p, perp


def example_1_perplexity() -> None:
    k = 30
    uniform = np.full(k, 1 / k)
    perp_uniform = 2 ** (-(uniform * np.log2(uniform)).sum())
    D, _ = load_digits(return_X_y=True)
    d2 = ((D[1:] - D[0]) ** 2).sum(1)
    beta, p, perp = perplexity_of_point(d2, 30.0)
    sigma = np.sqrt(1 / (2 * beta))
    top30 = np.sort(p)[::-1][:30].sum()
    nn_dist = np.sqrt(np.sort(d2)[[0, 29]])
    print(f"ex1 uniform over {k} neighbors has perplexity {perp_uniform:.1f}")
    print(f"ex1 digit 0: sigma={sigma:.1f} gives perplexity {perp:.2f}; top 30 hold {top30:.0%}")
    print(f"ex1 digit 0: 1st and 30th neighbor distances {nn_dist.round(1).tolist()}")
    assert round(perp_uniform, 6) == 30.0 and abs(perp - 30) < 1e-4
    assert abs(sigma - 6.0) < 0.03 and abs(top30 - 0.87) < 0.005
    assert nn_dist.round(1).tolist() == [11.0, 18.8]


def example_2_digits_embeddings() -> None:
    D, y = load_digits(return_X_y=True)
    emb = {
        "PCA": PCA(2).fit_transform(D),
        "Isomap": Isomap(n_neighbors=10, n_components=2).fit_transform(D),
        "t-SNE": tsne(D),
    }
    res = {}
    for name, Z in emb.items():
        tw = trustworthiness(D, Z, n_neighbors=10)
        knn = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
        res[name] = (float(tw), float(knn))
        print(f"ex2 {name}: trustworthiness={tw:.2f} 5-NN accuracy in 2-D={knn:.2f}")
    raw = cross_val_score(KNeighborsClassifier(5), D, y, cv=5).mean()
    print(f"ex2 5-NN accuracy on all 64 pixels={raw:.3f}")
    # Embeddings come from eigensolvers and gradient descent: 0.01 tolerance across platforms.
    ref = {"PCA": (0.83, 0.60), "Isomap": (0.84, 0.70), "t-SNE": (0.99, 0.98)}
    assert all(abs(res[k][i] - ref[k][i]) < 0.01 for k in ref for i in range(2))
    assert all(res["t-SNE"][i] > res[k][i] + 0.1 for k in ("PCA", "Isomap") for i in range(2))
    assert abs(raw - 0.96) < 0.01 and res["t-SNE"][1] > raw - 0.01
    evr2 = PCA(2).fit(D).explained_variance_ratio_.sum()
    print(f"ex2 the two PCA components explain {evr2:.1%} of the variance")
    assert abs(evr2 - 0.285) < 0.001 and len(D) == 1797


def example_3_what_tsne_distorts() -> None:
    X = two_spreads()
    Z = tsne(X)
    orig = spread(X[300:]) / spread(X[:300])
    emb = spread(Z[300:]) / spread(Z[:300])
    print(f"ex3 spread ratio wide/tight: original {orig:.1f}, t-SNE {emb:.2f}")
    assert round(orig, 1) == 10.0 and abs(emb - 1.0) < 0.05, "t-SNE shows both at the same size"

    X = three_distances()
    Z = tsne(X)
    m = [Z[i * 150 : (i + 1) * 150].mean(0) for i in range(3)]
    ratio = np.linalg.norm(m[0] - m[2]) / np.linalg.norm(m[0] - m[1])
    print(f"ex3 distance 0-to-200 over 0-to-20: original 10.0, t-SNE {ratio:.2f}")
    assert abs(ratio - 1.0) < 0.1, "the 10x distance ratio is gone"
    pairs = {(0, 20): (0, 1), (0, 200): (0, 2), (20, 200): (1, 2)}
    gaps = {k: np.linalg.norm(m[i] - m[j]) for k, (i, j) in pairs.items()}
    farthest = max(gaps, key=gaps.get)
    print(f"ex3 farthest pair in t-SNE: clusters at {farthest} (originally (0, 200))")
    assert farthest == (20, 200) and gaps[(20, 200)] > 1.5 * max(gaps[(0, 20)], gaps[(0, 200)])


def example_4_swiss_roll() -> None:
    X, t = make_swiss_roll(1500, noise=0.05, random_state=0)
    models = {
        "PCA": PCA(2),
        "Isomap": Isomap(n_neighbors=10, n_components=2),
        "LLE": LocallyLinearEmbedding(n_neighbors=12, n_components=2, random_state=0),
    }
    rho = {}
    for name, model in models.items():
        Z = model.fit_transform(X)
        rho[name] = max(abs(spearmanr(Z[:, j], t)[0]) for j in range(2))
        print(f"ex4 swiss roll {name}: best |Spearman| with the roll position = {rho[name]:.3f}")
    assert abs(rho["PCA"] - 0.21) < 0.01
    assert rho["Isomap"] > 0.999 and rho["LLE"] > 0.999


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt

    assets.mkdir(exist_ok=True)
    X, t = make_swiss_roll(1500, noise=0.05, random_state=0)
    fig = plt.figure(figsize=(9.5, 3.1))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=2, linewidths=0)
    ax.set_title("Swiss roll in 3-D", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for i, (name, model) in enumerate(
        [("PCA", PCA(2)), ("Isomap", Isomap(n_neighbors=10, n_components=2))], start=2
    ):
        Z = model.fit_transform(X)
        ax = fig.add_subplot(1, 3, i)
        ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap="viridis", s=2, linewidths=0)
        ax.set_title(f"{name}: color = position on roll", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(assets / "swiss-roll-pca-vs-isomap.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    Z = tsne(two_spreads())
    axes[0].scatter(Z[:300, 0], Z[:300, 1], s=4, label="sd 1")
    axes[0].scatter(Z[300:, 0], Z[300:, 1], s=4, label="sd 10")
    axes[0].set_title("Clusters with 10x different spread\nlook the same size")
    axes[0].legend()
    Z = tsne(three_distances())
    for i, c in enumerate((0, 20, 200)):
        axes[1].scatter(Z[i * 150 : (i + 1) * 150, 0], Z[i * 150 : (i + 1) * 150, 1], s=4)
        axes[1].annotate(f"at {c}", Z[i * 150 : (i + 1) * 150].mean(0), fontsize=10)
    axes[1].set_title("Clusters at 0, 20 and 200: 0-to-200\nis no longer 10x as far as 0-to-20")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(assets / "tsne-distorts-size-and-distance.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    example_1_perplexity()
    example_2_digits_embeddings()
    example_3_what_tsne_distorts()
    example_4_swiss_roll()
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
