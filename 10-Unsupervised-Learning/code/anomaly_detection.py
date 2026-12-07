"""Numbers quoted in 09-Anomaly-Detection.md.

Run from this folder: python anomaly_detection.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2
from sklearn.covariance import EllipticEnvelope, EmpiricalCovariance, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

EULER_GAMMA = 0.5772156649


def c_factor(n: int) -> float:
    """Average path length of an unsuccessful search in a binary search tree of n points."""
    return 2 * (np.log(n - 1) + EULER_GAMMA) - 2 * (n - 1) / n


def scores(X: np.ndarray, n_pcs: int) -> dict[str, np.ndarray]:
    """Higher score = more anomalous, for every detector."""
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_pcs).fit(Xs)
    return {
        "max abs z-score": np.abs(Xs).max(1),
        "Isolation forest": -IsolationForest(random_state=0).fit(Xs).score_samples(Xs),
        "LOF": -LocalOutlierFactor(n_neighbors=20).fit(Xs).negative_outlier_factor_,
        "One-class SVM": -OneClassSVM(nu=0.05, gamma="scale").fit(Xs).score_samples(Xs),
        "Elliptic envelope": -EllipticEnvelope(random_state=0).fit(Xs).score_samples(Xs),
        "PCA reconstruction": ((Xs - pca.inverse_transform(pca.transform(Xs))) ** 2).sum(1),
    }


def correlated_data() -> tuple[np.ndarray, np.ndarray]:
    """2,000 inliers on a 2-factor structure in 10-D; 40 anomalies with the same marginal spread."""
    rng = np.random.default_rng(0)
    loadings = rng.normal(size=(2, 10))
    inliers = rng.normal(size=(2000, 2)) @ loadings + rng.normal(0, 0.3, (2000, 10))
    anomalies = rng.normal(size=(40, 10)) * inliers.std(0)
    return np.r_[inliers, anomalies], np.r_[np.zeros(2000), np.ones(40)]


def local_data() -> tuple[np.ndarray, np.ndarray]:
    """A tight cluster, a loose cluster, and 10 points just outside the tight one."""
    rng = np.random.default_rng(1)
    tight = rng.normal(0, 0.3, (500, 2))
    loose = rng.normal(0, 3, (500, 2)) + [12, 0]
    ang = rng.uniform(0, 2 * np.pi, 10)
    near = np.c_[1.6 * np.cos(ang), 1.6 * np.sin(ang)]
    return np.r_[tight, loose, near], np.r_[np.zeros(1000), np.ones(10)]


def evaluate(name: str, X: np.ndarray, y: np.ndarray, n_pcs: int) -> dict[str, tuple]:
    out = {}
    for det, s in scores(X, n_pcs).items():
        out[det] = (float(roc_auc_score(y, s)), float(average_precision_score(y, s)))
        print(f"{name} {det}: ROC AUC={out[det][0]:.2f} AP={out[det][1]:.2f}")
    return out


def near(got: tuple, ref: tuple, tol: float = 0.01) -> bool:
    """Solver- and BLAS-dependent scores differ across platforms in the third decimal."""
    return all(abs(g - r) < tol for g, r in zip(got, ref, strict=True))


def example_1_isolation_depth() -> None:
    c256 = c_factor(256)
    s_half = 2 ** (-c256 / c256)
    s_short = 2 ** (-3 / c256)
    print(f"ex1 c(256)={c256:.2f}; score at average depth={s_half:.2f}, at depth 3={s_short:.2f}")
    assert round(c256, 2) == 10.24 and s_half == 0.5 and round(s_short, 2) == 0.82


def example_2_global_structure() -> None:
    X, y = correlated_data()
    res = evaluate("ex2", X, y, n_pcs=2)
    print(f"ex2 anomaly rate (AP of a random ranking): {y.mean():.3f}")
    assert round(y.mean(), 2) == 0.02
    ref = {
        "max abs z-score": (0.69, 0.04),
        "Isolation forest": (0.77, 0.05),
        "LOF": (0.98, 0.87),
        "One-class SVM": (0.91, 0.40),
        "PCA reconstruction": (0.96, 0.65),
    }
    assert all(near(res[det], r) for det, r in ref.items())
    ee_auc, ee_ap = res["Elliptic envelope"]
    assert ee_auc > 0.99 and near((ee_ap,), (0.96,))
    # The joint-structure detectors win clearly; isolation forest is barely above random AP.
    assert all(ee_auc > res[d][0] + 0.01 and ee_ap > res[d][1] + 0.05 for d in ref)
    assert res["Isolation forest"][1] < 3 * y.mean()
    by_auc = sorted(res, key=lambda d: res[d][0])
    assert (
        by_auc[:2] == ["max abs z-score", "Isolation forest"] and by_auc[-1] == "Elliptic envelope"
    )


def example_3_local_outliers() -> None:
    X, y = local_data()
    res = evaluate("ex3", X, y, n_pcs=1)
    det = scores(X, 1)
    hits = {name: int(y[np.argsort(-det[name])[:10]].sum()) for name in det}
    print(f"ex3 planted outliers among each detector's top 10: {hits}")
    assert (hits["Elliptic envelope"], hits["Isolation forest"], hits["LOF"]) == (0, 0, 8)
    ref = {
        "max abs z-score": (0.26, 0.01),
        "Isolation forest": (0.91, 0.06),
        "One-class SVM": (0.64, 0.06),
        "Elliptic envelope": (0.50, 0.01),
        "PCA reconstruction": (0.34, 0.01),
    }
    assert all(near(res[det], r) for det, r in ref.items())
    lof_auc, lof_ap = res["LOF"]
    assert lof_auc > 0.99 and near((lof_ap,), (0.68,))
    assert all(lof_ap > 10 * res[d][1] for d in ref), "LOF wins by an order of magnitude in AP"
    assert sorted(res, key=lambda d: -res[d][0])[:2] == ["LOF", "Isolation forest"]


def example_4_masking() -> None:
    """15 percent of points form a tight clump off the main correlated cloud."""
    rng = np.random.default_rng(0)
    inliers = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 850, method="cholesky")
    clump = rng.normal([2.5, -2.5], 0.3, (150, 2))
    X = np.r_[inliers, clump]
    y = np.r_[np.zeros(850), np.ones(150)]
    cut = chi2.ppf(0.975, 2)
    d_classic = EmpiricalCovariance().fit(X).mahalanobis(X)
    d_robust = MinCovDet(random_state=0).fit(X).mahalanobis(X)
    flag_c, flag_r = np.mean(d_classic[y == 1] > cut), np.mean(d_robust[y == 1] > cut)
    fp_c, fp_r = np.mean(d_classic[y == 0] > cut), np.mean(d_robust[y == 0] > cut)
    print(f"ex4 clump flagged at the chi2 97.5% cut: classical {flag_c:.0%}, MCD {flag_r:.0%}")
    print(f"ex4 inliers flagged: classical {fp_c:.1%}, MCD {fp_r:.1%}")
    # Counts of points past a cut from a randomized robust fit: allow a few points of slack.
    assert abs(flag_c - 0.01) < 0.02 and flag_r == 1.0
    assert abs(fp_c - 0.016) < 0.006 and abs(fp_r - 0.016) < 0.006


def example_5_few_labels() -> None:
    """How precisely can 10 labeled anomalies measure a detector?"""
    X, y = correlated_data()
    s = scores(X, 2)["LOF"]
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aps = []
    for _ in range(500):
        idx = np.r_[rng.choice(pos, 10, replace=False), rng.choice(neg, 1000, replace=False)]
        aps.append(average_precision_score(y[idx], s[idx]))
    lo, med, hi = np.percentile(aps, [5, 50, 95])
    full_ap = average_precision_score(y, s)
    rate = 10 / (10 + 1000)
    top = np.argsort(-s)[:40]
    p_at_40 = y[top].mean()
    print(f"ex5 anomaly rate per draw={rate:.3f} versus {y.mean():.3f} in the full data")
    print(f"ex5 LOF AP with 10 labeled anomalies: 90% of draws in [{lo:.2f}, {hi:.2f}]")
    print(f"ex5 median AP over draws={med:.2f}; AP on the full data={full_ap:.2f}")
    print(f"ex5 LOF precision at the top 40 (review capacity): {p_at_40:.2f}")
    assert round(rate, 2) == 0.01 and round(y.mean(), 2) == 0.02
    assert abs(lo - 0.68) < 0.02 and abs(hi - 0.96) < 0.02
    assert abs(med - 0.84) < 0.02 and abs(full_ap - 0.87) < 0.01 and med < full_ap
    assert abs(p_at_40 - 0.80) < 0.03


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X, y = local_data()
    det = scores(X, 1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, name in zip(axes, ("Elliptic envelope", "Isolation forest", "LOF"), strict=True):
        s = det[name]
        top = np.argsort(-s)[:10]
        ax.scatter(X[:, 0], X[:, 1], c="lightgrey", s=4)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], facecolors="none", edgecolors="black", s=40)
        ax.scatter(X[top, 0], X[top, 1], c="red", marker="x", s=30)
        hits = int(y[top].sum())
        ax.set_title(f"{name}: {hits} of top 10 are planted", fontsize=10)
    axes[0].set_ylabel("circles = planted local outliers, x = top 10 scores", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_isolation_depth()
    example_2_global_structure()
    example_3_local_outliers()
    example_4_masking()
    example_5_few_labels()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "anomaly-local-outliers.png")
