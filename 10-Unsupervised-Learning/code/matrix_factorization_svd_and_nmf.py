"""Numbers quoted in 08-Matrix-Factorization-SVD-and-NMF.md.

Run from this folder: python matrix_factorization_svd_and_nmf.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

DOCS = [
    "the car engine needs oil",
    "truck engine and wheels",
    "automobile wheels and tires",
    "car tires and engine repair",
    "the doctor treats the patient",
    "nurse and doctor at the hospital",
    "physician sees the patient",
    "hospital patient care by nurse",
    "car crash sends patient to hospital",
]
SIDE = 8


def bars_data() -> tuple[np.ndarray, np.ndarray]:
    """500 8x8 images, each a nonnegative mix of a few of 16 horizontal and vertical bars."""
    rng = np.random.default_rng(0)
    parts = []
    for i in range(SIDE):
        img = np.zeros((SIDE, SIDE))
        img[i, :] = 1
        parts.append(img.ravel())
    for j in range(SIDE):
        img = np.zeros((SIDE, SIDE))
        img[:, j] = 1
        parts.append(img.ravel())
    B = np.array(parts)
    W = (rng.random((500, 2 * SIDE)) < 0.2) * rng.uniform(0.5, 1.5, (500, 2 * SIDE))
    return W @ B + rng.uniform(0, 0.05, (500, SIDE * SIDE)), B


def best_match(true_parts: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """For each true part, the highest cosine with any learned component."""
    a = true_parts / np.linalg.norm(true_parts, axis=1, keepdims=True)
    b = comps / np.linalg.norm(comps, axis=1, keepdims=True)
    return (a @ b.T).max(1)


def hard_impute(Y: np.ndarray, mask: np.ndarray, rank: int, iters: int = 200) -> np.ndarray:
    """Fill missing cells with the current rank-r SVD fit, refit, repeat (hard impute)."""
    Z = np.where(mask, Y, Y[mask].mean())
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        low = (U[:, :rank] * s[:rank]) @ Vt[:rank]
        Z = np.where(mask, Y, low)
    return low


def example_1_lsa_synonymy() -> None:
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(DOCS)
    raw = cosine_similarity(X)
    Z = TruncatedSVD(2, random_state=0).fit_transform(X)
    lsa = cosine_similarity(Z)
    print(f"ex1 {X.shape[0]} docs x {X.shape[1]} terms, {X.nnz} nonzeros")
    print(f"ex1 car/automobile docs: raw cosine {raw[0, 2]:.3f} -> LSA {lsa[0, 2]:.3f}")
    print(f"ex1 doctor/physician docs: raw cosine {raw[4, 6]:.3f} -> LSA {lsa[4, 6]:.3f}")
    crash = lsa[8, 4:8].round(2).tolist()
    print(f"ex1 car vs doctor in LSA: {lsa[0, 4]:.3f}; crash doc vs medical docs {crash}")
    assert X.shape == (9, 19) and X.nnz == 32
    # Raw TF-IDF cosines are exact; LSA cosines come from a randomized SVD: 0.002 tolerance.
    assert round(raw[0, 2], 3) == 0.0 and abs(lsa[0, 2] - 0.986) < 0.002
    assert round(raw[4, 6], 3) == 0.185 and abs(lsa[4, 6] - 0.998) < 0.002
    assert abs(lsa[0, 4] - 0.029) < 0.002
    assert np.allclose(lsa[8, 4:8], [0.9, 0.9, 0.92, 0.91], atol=0.006)

    Z3 = TruncatedSVD(3, random_state=0).fit_transform(X)
    lsa3 = cosine_similarity(Z3)
    print(f"ex1 with 3 components car/automobile drops to {lsa3[0, 2]:.3f}")
    assert abs(lsa3[0, 2] - 0.003) < 0.002


def example_2_sparse_svd_vs_pca() -> None:
    """Centering a sparse matrix destroys sparsity: TruncatedSVD skips it."""
    X = sparse.random(10_000, 5_000, density=0.001, random_state=0, format="csr")
    dense_mb = X.shape[0] * X.shape[1] * 8 / 1e6
    sparse_mb = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6
    print(f"ex2 10,000 x 5,000 at 0.1%: sparse {sparse_mb:.1f} MB, centered {dense_mb:.0f} MB")
    assert round(sparse_mb, 1) == 0.6 and round(dense_mb) == 400
    svd = TruncatedSVD(20, random_state=0).fit(X)
    assert svd.components_.shape == (20, 5_000)


def example_3_nmf_parts() -> None:
    X, B = bars_data()
    nmf = NMF(2 * SIDE, init="nndsvda", max_iter=2000, random_state=0).fit(X)
    svd = TruncatedSVD(2 * SIDE, random_state=0).fit(X)
    pca = PCA(2 * SIDE).fit(X)
    m_nmf = best_match(B, nmf.components_)
    m_svd = best_match(B, np.abs(svd.components_))
    m_pca = best_match(B, np.abs(pca.components_))
    neg = np.mean(svd.components_ < -1e-6)
    zero = np.mean(nmf.components_ < 1e-6)
    err_nmf = np.linalg.norm(X - nmf.inverse_transform(nmf.transform(X)))
    err_svd = np.linalg.norm(X - svd.inverse_transform(svd.transform(X)))
    print(f"ex3 bars: mean best cosine NMF={m_nmf.mean():.3f} (min {m_nmf.min():.3f})")
    print(f"ex3 bars: mean best cosine SVD={m_svd.mean():.2f} PCA={m_pca.mean():.2f}")
    print(f"ex3 SVD components negative: {neg:.0%}; NMF components exactly zero: {zero:.0%}")
    extra = err_nmf / err_svd - 1
    print(f"ex3 reconstruction error NMF={err_nmf:.2f} SVD={err_svd:.2f} (+{extra:.1%})")
    assert m_nmf.min() > 0.999
    # The 15 smaller singular values are nearly tied, so the SVD and PCA axes within that
    # subspace (and every number derived from them) can rotate across BLAS builds.
    assert abs(m_svd.mean() - 0.55) < 0.03 and abs(m_pca.mean() - 0.55) < 0.03
    assert abs(neg - 0.5) < 0.05 and abs(zero - 0.20) < 0.03
    assert abs(err_nmf - 2.22) < 0.01 and abs(err_svd - 2.19) < 0.01
    assert err_svd <= err_nmf and abs(extra - 0.017) < 0.003


def example_4_choosing_rank() -> None:
    """Rank-4 signal plus noise, half the entries held out."""
    rng = np.random.default_rng(0)
    M = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 100))
    Y = M + rng.normal(0, 1.0, M.shape)
    mask = rng.random(M.shape) < 0.5
    rows = {}
    for rank in range(1, 9):
        L = hard_impute(Y, mask, rank)
        train = np.sqrt(((L - Y)[mask] ** 2).mean())
        held = np.sqrt(((L - Y)[~mask] ** 2).mean())
        rows[rank] = (float(train), float(held))
    shown = {k: (round(tr, 2), round(ho, 2)) for k, (tr, ho) in rows.items()}
    print(f"ex4 rank: (train RMSE, held-out RMSE) {shown}")
    assert min(rows, key=lambda r: rows[r][1]) == 4, "held-out error is lowest at the true rank"
    assert all(rows[r][0] > rows[r + 1][0] for r in range(1, 8)), "training error always falls"
    ref = {
        1: (1.78, 1.86),
        2: (1.47, 1.57),
        3: (1.16, 1.28),
        4: (0.94, 1.07),
        5: (0.91, 1.11),
        6: (0.88, 1.15),
        7: (0.85, 1.20),
        8: (0.82, 1.25),
    }
    assert all(np.allclose(rows[k], ref[k], atol=0.01) for k in ref)


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X, _ = bars_data()
    nmf = NMF(2 * SIDE, init="nndsvda", max_iter=2000, random_state=0).fit(X)
    svd = TruncatedSVD(2 * SIDE, random_state=0).fit(X)
    fig, axes = plt.subplots(3, 8, figsize=(9, 3.9))
    for j in range(8):
        axes[0, j].imshow(X[j].reshape(SIDE, SIDE), cmap="Greys")
        axes[1, j].imshow(nmf.components_[j].reshape(SIDE, SIDE), cmap="Greys")
        c = svd.components_[j].reshape(SIDE, SIDE)
        lim = np.abs(c).max()
        axes[2, j].imshow(c, cmap="RdBu", vmin=-lim, vmax=lim)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for row, label in enumerate(("data", "NMF parts", "SVD axes")):
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.suptitle("NMF recovers the bars; SVD components mix them with signed weights", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    # These matrices are too small to gain from BLAS threads.
    # Threaded OpenBLAS makes each 200 x 100 SVD in example 4 about 75 times slower
    # under amd64 emulation (1,600 of them took over 30 minutes), so pin one thread.
    with threadpool_limits(1):
        example_1_lsa_synonymy()
        example_2_sparse_svd_vs_pca()
        example_3_nmf_parts()
        example_4_choosing_rank()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "nmf-vs-svd-bars.png")
