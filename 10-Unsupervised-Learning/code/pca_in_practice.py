"""Numbers quoted in 06-PCA-in-Practice.md.

Run from this folder: python pca_in_practice.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_wine, make_circles
from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIGIT_KS = (5, 10, 20, 30, 40)


def trap_data() -> tuple[np.ndarray, np.ndarray]:
    """The class signal lives in the low-variance direction."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    X = np.c_[rng.normal(0, 5, 1000), (2 * y - 1) * 1.0 + rng.normal(0, 0.5, 1000)]
    return X, y


def digits_cv() -> dict[int, float]:
    D, y = load_digits(return_X_y=True)
    out = {}
    for k in (*DIGIT_KS, 64):
        steps = [StandardScaler()] + ([PCA(k)] if k < 64 else [])
        pipe = make_pipeline(*steps, LogisticRegression(max_iter=3000))
        out[k] = float(cross_val_score(pipe, D, y, cv=5).mean())
    return out


def example_1_standardize_or_not() -> None:
    X, y = load_wine(return_X_y=True)
    names = load_wine().feature_names
    raw = PCA().fit(X)
    std = PCA().fit(StandardScaler().fit_transform(X))
    top = names[int(np.abs(raw.components_[0]).argmax())]
    print(f"ex1 wine raw: PC1 explains {raw.explained_variance_ratio_[0]:.2%}, dominated by {top}")
    sd_proline, sd_hue = X[:, names.index("proline")].std(), X[:, names.index("hue")].std()
    print(f"ex1 wine raw: proline sd={sd_proline:.0f}, hue sd={sd_hue:.2f}")
    assert round(sd_proline) == 314 and round(sd_hue, 2) == 0.23
    cum = np.cumsum(std.explained_variance_ratio_)
    print(f"ex1 wine standardized: PC1={cum[0]:.1%} PC1-2={cum[1]:.1%} PC1-5={cum[4]:.1%}")
    assert abs(raw.explained_variance_ratio_[0] - 0.9981) < 1e-4 and top == "proline"
    assert np.abs(raw.components_[0]).max() > 0.999
    assert np.allclose(cum[[0, 1, 4]], [0.362, 0.554, 0.802], rtol=0, atol=1e-3)

    acc = {}
    for name, pre in (("raw", []), ("standardized", [StandardScaler()])):
        pipe = make_pipeline(*pre, PCA(2), LogisticRegression(max_iter=5000))
        acc[name] = cross_val_score(pipe, X, y, cv=5).mean()
        print(f"ex1 2 PCs from {name} features -> logistic CV accuracy {acc[name]:.3f}")
    assert abs(acc["raw"] - 0.70) < 0.03 and abs(acc["standardized"] - 0.96) < 0.02


def example_2_choosing_components() -> None:
    D, _ = load_digits(return_X_y=True)
    full = PCA().fit(D)
    cum = np.cumsum(full.explained_variance_ratio_)
    need = {t: int(np.searchsorted(cum, t) + 1) for t in (0.8, 0.9, 0.95, 0.99)}
    print(f"ex2 digits: components for 80/90/95/99% variance = {list(need.values())}")
    print(f"ex2 digits: first two PCs explain {cum[1]:.1%}")
    assert list(need.values()) == [13, 21, 29, 41] and abs(cum[1] - 0.285) < 1e-3

    errs = {}
    for k in (10, 20):
        pk = PCA(k).fit(D)
        recon = pk.inverse_transform(pk.transform(D))
        err = ((D - recon) ** 2).sum() / (len(D) - 1)
        tail = full.explained_variance_[k:].sum()
        print(f"ex2 k={k}: reconstruction error {err:.1f} = sum of dropped eigenvalues {tail:.1f}")
        assert np.isclose(err, tail)
        errs[k] = err
    assert abs(errs[10] - 314.7) < 0.05 and abs(errs[20] - 127.1) < 0.05
    varying = D.std(axis=0) > 0
    mle = PCA("mle").fit(D[:, varying]).n_components_
    print(f"ex2 Minka MLE dimension on the {varying.sum()} non-constant digit pixels: {mle}")
    assert varying.sum() == 61 and mle == 60

    cv = digits_cv()
    print("ex2 logistic CV accuracy by k: " + ", ".join(f"{k}:{v:.3f}" for k, v in cv.items()))
    ref = [0.77, 0.84, 0.90, 0.91, 0.91, 0.92]
    assert np.allclose([cv[k] for k in (*DIGIT_KS, 64)], ref, rtol=0, atol=0.01)
    assert all(cv[k] < cv[64] for k in DIGIT_KS)


def example_3_whitening() -> None:
    D, _ = load_digits(return_X_y=True)
    W = PCA(10, whiten=True).fit_transform(D)
    dev = np.abs(np.cov(W.T) - np.eye(10)).max()
    ev = PCA().fit(D).explained_variance_
    amp = np.sqrt(ev[0] / ev[39])
    print(f"ex3 whitened covariance deviates from I by {dev:.1e}")
    print(f"ex3 whitening with 40 PCs scales PC40 up {amp:.1f}x relative to PC1")
    assert dev < 1e-12 and abs(amp - 8.4) < 0.1


def example_4_solvers() -> None:
    D, _ = load_digits(return_X_y=True)
    full = PCA(10, svd_solver="full").fit(D)
    rnd = PCA(10, svd_solver="randomized", random_state=0).fit(D)
    inc = IncrementalPCA(10, batch_size=200).fit(D)
    d_rnd = np.abs(full.explained_variance_ratio_ - rnd.explained_variance_ratio_).max()
    d_inc = np.abs(full.explained_variance_ratio_ - inc.explained_variance_ratio_).max()
    cos = np.abs((full.components_ * inc.components_).sum(1))
    print(f"ex4 max |EVR difference|: randomized {d_rnd:.1e}, incremental {d_inc:.1e}")
    print(f"ex4 incremental components: min |cosine| with exact = {cos.min():.3f}")
    assert d_rnd < 1e-6 and abs(d_inc - 8.2e-4) < 1e-5
    assert abs(cos.min() - 0.99) < 0.005


def example_5_pca_ignores_labels() -> None:
    X, y = trap_data()
    evr = PCA().fit(X).explained_variance_ratio_
    pca_acc = cross_val_score(make_pipeline(PCA(1), LogisticRegression()), X, y, cv=5).mean()
    lda = make_pipeline(LinearDiscriminantAnalysis(n_components=1), LogisticRegression())
    lda_acc = cross_val_score(lda, X, y, cv=5).mean()
    print(f"ex5 PC1 has {evr[0]:.0%} of variance; accuracy PC1={pca_acc:.3f}, LDA={lda_acc:.3f}")
    assert abs(evr[0] - 0.95) < 0.01 and abs(pca_acc - 0.55) < 0.02 and abs(lda_acc - 0.98) < 0.01


def example_6_kernel_pca() -> None:
    X, y = make_circles(500, factor=0.3, noise=0.05, random_state=0)
    lin = cross_val_score(make_pipeline(PCA(1), LogisticRegression()), X, y, cv=5).mean()
    acc = {}
    for g in (1, 2, 5, 15):
        pipe = make_pipeline(KernelPCA(1, kernel="rbf", gamma=g), LogisticRegression())
        acc[g] = cross_val_score(pipe, X, y, cv=5).mean()
    print(f"ex6 circles: linear PC1 accuracy={lin:.3f}; RBF kernel PC1 by gamma {acc}")
    assert abs(lin - 0.48) < 0.02
    assert acc[2] > 0.99 and acc[5] > 0.99
    assert abs(acc[1] - 0.49) < 0.03 and abs(acc[15] - 0.73) < 0.03


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt

    assets.mkdir(exist_ok=True)
    D, _ = load_digits(return_X_y=True)
    cum = np.cumsum(PCA().fit(D).explained_variance_ratio_)
    cv = digits_cv()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot(range(1, 65), cum, "-")
    for t in (0.9, 0.95):
        k = int(np.searchsorted(cum, t) + 1)
        ax[0].axhline(t, ls=":", color="grey")
        ax[0].plot(k, cum[k - 1], "o", label=f"{t:.0%} at k={k}")
    ax[0].set(xlabel="number of components", ylabel="cumulative explained variance")
    ax[0].set_title("Digits (64 pixels): explained variance")
    ax[0].legend()
    ax[1].plot(list(cv), list(cv.values()), "o-")
    ax[1].set(xlabel="components kept (64 = no PCA)", ylabel="5-fold CV accuracy")
    ax[1].set_title("Logistic regression after PCA")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(assets / "pca-digits-variance-and-accuracy.png", dpi=110)
    plt.close(fig)

    X, y = trap_data()
    p = PCA().fit(X)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=5)
    for j, (vec, name) in enumerate(zip(p.components_, ("PC1", "PC2"), strict=True)):
        end = p.mean_ + vec * (8 if j == 0 else 1.8)
        ax.annotate("", end, p.mean_, arrowprops={"arrowstyle": "->", "lw": 2})
        label = f"{name} ({p.explained_variance_ratio_[j]:.0%})"
        box = {"facecolor": "white", "alpha": 0.85, "edgecolor": "none"}
        ax.text(end[0] + 0.3, end[1] + 0.1, label, fontsize=10, bbox=box)
    ax.set(xlabel="x1 (high variance, no signal)", ylabel="x2 (class signal)", ylim=(-3, 3.2))
    ax.set_title("PCA keeps the direction of largest variance, not of the label")
    fig.tight_layout()
    fig.savefig(assets / "pca-discards-signal.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    example_1_standardize_or_not()
    example_2_choosing_components()
    example_3_whitening()
    example_4_solvers()
    example_5_pca_ignores_labels()
    example_6_kernel_pca()
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
