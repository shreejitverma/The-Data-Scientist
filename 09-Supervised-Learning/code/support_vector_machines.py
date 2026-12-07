"""Numbers quoted in 05-Support-Vector-Machines.md.

Run from this folder: python support_vector_machines.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.metrics.pairwise import polynomial_kernel
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

CV = StratifiedKFold(5, shuffle=True, random_state=0)


def example_1_max_margin() -> None:
    """Hard margin on eight points: two support vectors fix the whole boundary."""
    pos = np.array([[1, 1], [2, 2], [3, 1], [1, 3]])
    neg = -pos
    X = np.vstack([pos, neg]).astype(float)
    y = np.r_[np.ones(4), -np.ones(4)]
    svm = SVC(kernel="linear", C=1e6).fit(X, y)
    w, b = svm.coef_[0], svm.intercept_[0]
    width = 2 / np.linalg.norm(w)
    margins = y * (X @ w + b)
    print(f"ex1 w={np.round(w, 3)} b={b:.3f} margin width={width:.3f}")
    print(f"ex1 support vectors={svm.support_vectors_.tolist()} y*f(x)={np.round(margins, 2)}")
    assert np.allclose(w, [0.5, 0.5], atol=1e-3) and abs(b) < 1e-3
    assert abs(width - 2.828) < 0.001
    assert sorted(map(tuple, svm.support_vectors_.tolist())) == [(-1.0, -1.0), (1.0, 1.0)]
    assert np.allclose(margins, [1, 2, 2, 2, 1, 2, 2, 2], rtol=0, atol=1e-3)


def example_2_hinge_vs_log() -> None:
    """Hinge loss is exactly zero beyond the margin; log loss never is."""
    m = np.array([2.0, 1.0, 0.5, -0.5])
    hinge = np.maximum(0, 1 - m)
    logl = np.log1p(np.exp(-m))
    print(f"ex2 margins y*f={m.tolist()} hinge={hinge.tolist()} log loss={np.round(logl, 3)}")
    assert hinge.tolist() == [0.0, 0.0, 0.5, 1.5]
    assert np.allclose(np.round(logl, 3), [0.127, 0.313, 0.474, 0.974])


def example_3_kernel_trick() -> None:
    """(x.z + 1)^2 equals an inner product of explicit 6-dimensional features."""
    x, z = np.array([1.0, 2.0]), np.array([3.0, -1.0])

    def phi(v):
        r2 = np.sqrt(2)
        return np.array([1, r2 * v[0], r2 * v[1], v[0] ** 2, v[1] ** 2, r2 * v[0] * v[1]])

    k = (x @ z + 1) ** 2
    explicit = phi(x) @ phi(z)
    sk = polynomial_kernel(x[None], z[None], degree=2, gamma=1, coef0=1)[0, 0]
    print(f"ex3 kernel={k:.1f} explicit features={explicit:.1f} sklearn={sk:.1f}")
    assert k == 4.0 and np.isclose(explicit, 4.0) and np.isclose(sk, 4.0)


def example_4_scaling_and_c() -> None:
    """Breast cancer: RBF SVM needs scaling; C trades margin violations for width."""
    X, y = load_breast_cancer(return_X_y=True)
    raw = cross_val_score(SVC(), X, y, cv=CV).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), SVC()), X, y, cv=CV).mean()
    print(f"ex4 RBF SVC cv accuracy raw={raw:.3f} standardized={scaled:.3f}")
    rows = []
    for C in (0.01, 0.1, 1, 10, 100, 1000):
        model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))
        acc = cross_val_score(model, X, y, cv=CV).mean()
        n_sv = int(model.fit(X, y)[-1].n_support_.sum())
        rows.append((C, acc, n_sv))
        print(f"ex4 linear C={C:>6} cv accuracy={acc:.3f} support vectors={n_sv}")
    assert abs(raw - 0.921) < 0.01 and abs(scaled - 0.977) < 0.01 and scaled > raw + 0.03
    accs = [r[1] for r in rows]
    svs = [r[2] for r in rows]
    assert np.allclose(accs, [0.970, 0.977, 0.975, 0.963, 0.961, 0.953], rtol=0, atol=0.01)
    assert max(accs[:3]) > accs[-1] + 0.015
    assert np.allclose(svs, [118, 60, 40, 37, 31, 32], rtol=0, atol=3)


def example_5_gamma() -> None:
    """RBF gamma on two moons: too small underfits, too large memorizes."""
    X, y = make_moons(600, noise=0.3, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0)
    out = {}
    for g in (0.01, 0.1, 1, 10, 100):
        m = SVC(gamma=g, C=1).fit(X_tr, y_tr)
        out[g] = (m.score(X_tr, y_tr), m.score(X_te, y_te), int(m.n_support_.sum()))
        print(f"ex5 gamma={g:>6} train={out[g][0]:.3f} test={out[g][1]:.3f} sv={out[g][2]}")
    train, test, svs = np.array(list(out.values())).T
    assert np.allclose(train, [0.843, 0.883, 0.937, 0.940, 0.990], rtol=0, atol=0.01)
    assert np.allclose(test, [0.827, 0.850, 0.880, 0.883, 0.857], rtol=0, atol=0.01)
    assert np.allclose(svs, [198, 125, 79, 126, 256], rtol=0, atol=3)
    assert np.argmin(svs) == 2 and np.argmax(test) in (2, 3) and abs(test[2] - test[3]) < 0.01


def example_6_svr_epsilon() -> None:
    """SVR: at the optimum, points inside the epsilon tube cost nothing and are not SVs."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200).reshape(-1, 1)
    y = np.sin(2 * np.pi * x[:, 0]) + 0.2 * rng.normal(size=200)
    out = {}
    for eps in (0.01, 0.1, 0.3, 0.5):
        m = SVR(C=10, gamma=10, epsilon=eps).fit(x, y)
        resid = np.abs(y - m.predict(x))
        inside = resid < eps - 1e-6
        sv_inside = inside[m.support_]
        gap = eps - resid[m.support_][sv_inside]
        out[eps] = (len(m.support_), float(np.mean(inside)))
        print(
            f"ex6 epsilon={eps} support vectors={out[eps][0]} share inside tube={out[eps][1]:.2f}"
            f" support vectors inside tube={int(sv_inside.sum())}"
            f" max depth inside={gap.max(initial=0):.5f}"
        )
        assert sv_inside.sum() <= 5 and gap.max(initial=0) < 1e-3
    svs, inside = np.array(list(out.values())).T
    assert np.allclose(svs, [192, 132, 27, 9], rtol=0, atol=3)
    assert np.allclose(inside, [0.05, 0.36, 0.88, 0.97], rtol=0, atol=0.02)


def figure(out: Path) -> None:
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    X, y = make_moons(600, noise=0.3, random_state=0)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.5, random_state=0)
    xx, yy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for a, g in zip(ax, (0.1, 1, 100), strict=True):
        m = SVC(gamma=g, C=1).fit(X_tr, y_tr)
        z = m.decision_function(grid).reshape(xx.shape)
        a.contourf(
            xx,
            yy,
            z,
            levels=[-99, -1, 0, 1, 99],
            colors=["#9ecae1", "#deebf7", "#fee0d2", "#fc9272"],
        )
        a.contour(
            xx, yy, z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1
        )
        a.scatter(
            X_tr[:, 0], X_tr[:, 1], c=np.where(y_tr == 1, "#cb181d", "#2171b5"), s=8, linewidth=0
        )
        sv = m.support_vectors_
        a.scatter(sv[:, 0], sv[:, 1], s=30, facecolors="none", edgecolors="k", linewidth=0.5)
        a.set(title=f"gamma = {g}: {len(sv)} support vectors", xticks=[], yticks=[])
    fig.suptitle(
        "RBF SVM: solid line is the boundary, dashed lines the margin, circles the support vectors"
    )
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=110)
    # A 64-color palette keeps the many contour edges under the vault's 200 KB figure budget.
    Image.open(buf).convert("RGB").quantize(colors=64).save(out, optimize=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_max_margin()
    example_2_hinge_vs_log()
    example_3_kernel_trick()
    example_4_scaling_and_c()
    example_5_gamma()
    example_6_svr_epsilon()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "svm-rbf-gamma.png")
