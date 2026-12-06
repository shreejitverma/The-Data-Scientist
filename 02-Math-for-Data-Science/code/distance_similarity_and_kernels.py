"""Numbers quoted in 03-Distance-Similarity-and-Kernels.md.

Run from this folder: python distance_similarity_and_kernels.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, hamming, jaccard, mahalanobis
from sklearn.datasets import load_wine, make_circles
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def example_1_norms() -> None:
    v = np.array([1.0, -2.0, 2.0])
    norms = {p: float(np.linalg.norm(v, p)) for p in [1, 2, np.inf]}
    print(f"ex1 v={v.tolist()} L1={norms[1]} L2={norms[2]} Linf={norms[np.inf]}")
    assert norms == {1: 5.0, 2: 3.0, np.inf: 2.0}


def example_2_cosine_vs_euclidean() -> None:
    """Word counts over the vocabulary [model, data, train, recipe, oven]."""
    a = np.array([[3, 2, 1, 0, 0]])  # short ML document
    b = 4 * a  # the same document, four times as long
    c = np.array([[0, 0, 1, 3, 2]])  # short baking document
    d_ab, d_ac = float(np.linalg.norm(a - b)), float(np.linalg.norm(a - c))
    cos_ab, cos_ac = float(cosine_similarity(a, b)[0, 0]), float(cosine_similarity(a, c)[0, 0])
    print(f"ex2 euclidean A-B={d_ab:.2f} A-C={d_ac:.2f}; cosine A-B={cos_ab:.3f} A-C={cos_ac:.3f}")
    assert d_ac < d_ab  # Euclidean: the baking doc is "closer"
    assert round(d_ab, 2) == 11.22 and round(d_ac, 2) == 5.1
    assert np.isclose(cos_ab, 1.0) and round(cos_ac, 3) == 0.071


def example_3_mahalanobis() -> None:
    rho = 0.9
    cov = np.array([[1.0, rho], [rho, 1.0]])
    vi = np.linalg.inv(cov)
    u, w, o = np.array([1.0, 1.0]), np.array([1.0, -1.0]), np.zeros(2)
    du, dw = mahalanobis(u, o, vi), mahalanobis(w, o, vi)
    print(f"ex3 euclidean both={np.linalg.norm(u):.3f}; mahalanobis (1,1)={du:.3f} (1,-1)={dw:.3f}")
    assert np.isclose(du, math.sqrt(2 / (1 + rho))) and np.isclose(dw, math.sqrt(2 / (1 - rho)))
    assert round(du, 3) == 1.026 and round(dw, 3) == 4.472


def levenshtein(s: str, t: str) -> int:
    prev = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        cur = [i]
        for j, ct in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != ct)))
        prev = cur
    return prev[-1]


def example_4_sets_and_strings() -> None:
    s1, s2 = {"milk", "bread", "eggs", "butter"}, {"milk", "bread", "jam"}
    jac = len(s1 & s2) / len(s1 | s2)
    vocab = sorted(s1 | s2)
    b1 = np.array([w in s1 for w in vocab])
    b2 = np.array([w in s2 for w in vocab])
    ham = int(hamming(list("karolin"), list("kathrin")) * 7)
    lev = levenshtein("kitten", "sitting")
    print(f"ex4 jaccard={jac:.2f} hamming(karolin,kathrin)={ham} levenshtein(kitten,sitting)={lev}")
    assert jac == 0.4 and np.isclose(1 - jaccard(b1, b2), jac)
    assert ham == 3 and lev == 3
    assert levenshtein("flaw", "lawn") == 2


def example_5_scaling() -> None:
    X, y = load_wine(return_X_y=True)
    raw = cross_val_score(KNeighborsClassifier(5), X, y, cv=5).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, y, cv=5)
    spread = X.std(axis=0)
    print(f"ex5 wine kNN accuracy raw={raw:.3f} standardized={scaled.mean():.3f}")
    print(f"ex5 feature sd range {spread.min():.3f} to {spread.max():.1f}")
    assert round(raw, 3) == 0.691 and round(scaled.mean(), 3) == 0.949
    assert round(spread.min(), 3) == 0.124 and round(spread.max()) == 314


def relative_contrast(d: int, n: int = 1000, queries: int = 20, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    pts = rng.random((n, d))
    q = rng.random((queries, d))
    dist = cdist(q, pts)
    return float(np.mean((dist.max(1) - dist.min(1)) / dist.min(1)))


def example_6_curse_of_dimensionality() -> None:
    dims = [2, 10, 100, 1000]
    rc = {d: relative_contrast(d) for d in dims}
    print("ex6 relative contrast (max-min)/min:", {d: round(v, 3) for d, v in rc.items()})
    vol = {d: math.pi ** (d / 2) / math.gamma(d / 2 + 1) * 0.5**d for d in [2, 10, 20]}
    print("ex6 inscribed-ball share of the unit cube:", {d: f"{v:.3g}" for d, v in vol.items()})
    assert rc[2] > 30 and rc[1000] < 0.2
    assert [round(rc[d], 1 if d == 2 else 2) for d in [2, 10, 100, 1000]] == [
        84.5,
        2.91,
        0.43,
        0.12,
    ]
    assert round(vol[2], 3) == 0.785 and f"{vol[10]:.3g}" == "0.00249"
    assert f"{vol[20]:.3g}" == "2.46e-08"


def example_7_kernels() -> None:
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=2), rng.normal(size=2)

    def phi(v):
        r2 = math.sqrt(2)
        return np.array([1, r2 * v[0], r2 * v[1], v[0] ** 2, v[1] ** 2, r2 * v[0] * v[1]])

    k_direct = (x @ z + 1) ** 2
    k_explicit = phi(x) @ phi(z)
    print(f"ex7 (x.z+1)^2={k_direct:.6f} phi(x).phi(z)={k_explicit:.6f} (6 explicit features)")
    assert np.isclose(k_direct, k_explicit)

    K = rbf_kernel(rng.normal(size=(200, 5)), gamma=0.5)
    min_eig = np.linalg.eigvalsh(K).min()
    print(f"ex7 RBF Gram matrix 200x200 min eigenvalue={min_eig:.2e} (PSD)")
    assert min_eig > 0 and f"{min_eig:.2e}" == "3.68e-03"

    X, y = make_circles(n_samples=600, noise=0.08, factor=0.4, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0)
    acc_lin = SVC(kernel="linear").fit(X_tr, y_tr).score(X_te, y_te)
    acc_rbf = SVC(kernel="rbf", gamma=1.0).fit(X_tr, y_tr).score(X_te, y_te)
    print(f"ex7 concentric circles: linear SVM={acc_lin:.3f} RBF SVM={acc_rbf:.3f}")
    assert acc_lin < 0.7 and acc_rbf > 0.97
    assert round(acc_lin, 3) == 0.543 and acc_rbf == 1.0


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    for d in [2, 10, 100, 1000]:
        pts = rng.random((500, d))
        dist = cdist(pts[:50], pts[50:]).ravel()
        ax.hist(dist / dist.mean(), bins=80, density=True, histtype="step", lw=1.6, label=f"d={d}")
    ax.set(xlabel="pairwise distance / mean distance", ylabel="density", xlim=(0, 2))
    ax.set_title("Distances concentrate around their mean as dimension grows")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_norms()
    example_2_cosine_vs_euclidean()
    example_3_mahalanobis()
    example_4_sets_and_strings()
    example_5_scaling()
    example_6_curse_of_dimensionality()
    example_7_kernels()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "distance-concentration.png")
