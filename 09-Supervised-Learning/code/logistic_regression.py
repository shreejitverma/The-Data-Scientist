"""Numbers quoted in 02-Logistic-Regression.md.

Run from this folder: python logistic_regression.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, softmax
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def example_1_reading_coefficients() -> None:
    """log-odds = -2 + 0.7 x: odds ratios are constant, probability changes are not."""
    b0, b1 = -2.0, 0.7
    p = {x: expit(b0 + b1 * x) for x in (0, 1, 3, 4)}
    odds_ratio = np.exp(b1)
    odds3 = p[3] / (1 - p[3])
    odds4 = p[4] / (1 - p[4])
    print(f"ex1 p(0)={p[0]:.3f} p(1)={p[1]:.3f} p(3)={p[3]:.3f} p(4)={p[4]:.3f}")
    print(f"ex1 odds ratio per unit={odds_ratio:.3f} check={odds4 / odds3:.3f}")
    print(f"ex1 boundary at p=0.5: x={-b0 / b1:.3f}; at p=0.2: x={(logit(0.2) - b0) / b1:.3f}")
    assert round(p[0], 3) == 0.119 and round(p[1], 3) == 0.214
    assert round(p[3], 3) == 0.525 and round(p[4], 3) == 0.690
    assert round(p[1] - p[0], 3) == 0.095 and round(p[4] - p[3], 3) == 0.165
    assert round(odds_ratio, 3) == 2.014 and np.isclose(odds4 / odds3, odds_ratio)
    assert round(-b0 / b1, 3) == 2.857 and round(logit(0.2), 3) == -1.386
    assert round((logit(0.2) - b0) / b1, 3) == 0.877


def simulate(n: int, beta: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(beta) - 1))
    y = (rng.random(n) < expit(beta[0] + X @ beta[1:])).astype(int)
    return X, y


def newton_logistic(X: np.ndarray, y: np.ndarray, iters: int = 25) -> tuple[np.ndarray, int]:
    """Unpenalized logistic regression by Newton's method (IRLS)."""
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    for it in range(1, iters + 1):
        p = expit(A @ w)
        grad = A.T @ (p - y)  # gradient of the summed cross-entropy
        hess = A.T @ (A * (p * (1 - p))[:, None])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            return w, it
    return w, iters


def example_2_mle_from_scratch() -> None:
    """Newton's method on the cross-entropy reproduces scikit-learn's unpenalized fit."""
    beta = np.array([-1.0, 1.5, -2.0, 0.5])
    X, y = simulate(2000, beta, seed=0)
    w, iters = newton_logistic(X, y)
    sk = LogisticRegression(C=np.inf, max_iter=1000, tol=1e-10).fit(X, y)
    w_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
    ce = log_loss(y, expit(w[0] + X @ w[1:]))
    print(f"ex2 newton converged in {iters} iterations: {np.round(w, 3)}")
    print(f"ex2 sklearn C=inf: {np.round(w_sk, 3)} max diff={np.max(np.abs(w - w_sk)):.1e}")
    print(f"ex2 mean cross-entropy at the MLE={ce:.4f}")
    assert iters == 7
    assert np.allclose(w, w_sk, atol=1e-4)
    assert np.allclose(w, [-0.955, 1.46, -2.116, 0.483], rtol=0, atol=1e-3)
    assert abs(ce - 0.3775) < 1e-4


def example_3_separation() -> None:
    """Perfectly separable data: the unpenalized MLE does not exist; coefficients grow with C."""
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-3, -0.2, 50), rng.uniform(0.2, 3, 50)].reshape(-1, 1)
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    rows = []
    for C in (1, 100, 10_000, 1_000_000):
        m = LogisticRegression(C=C, max_iter=10_000, tol=1e-12).fit(x, y)
        rows.append((C, m.coef_[0, 0], log_loss(y, m.predict_proba(x)[:, 1])))
    for C, coef, ll in rows:
        print(f"ex3 C={C:>9,} slope={coef:8.2f} train log loss={ll:.2e}")
    slopes = [r[1] for r in rows]
    assert all(b > a for a, b in zip(slopes, slopes[1:], strict=False))
    assert np.allclose(slopes, [3.0, 11.3, 25.6, 42.0], rtol=0, atol=0.1)
    assert np.allclose([r[2] for r in rows], [0.062, 0.0041, 0.0001, 0.0000017], rtol=0.05, atol=0)


def example_4_regularization() -> None:
    """5 real signals plus 95 noise features, 300 rows: unpenalized versus CV-tuned penalties."""
    beta = np.r_[-0.5, [1.0, -1.0, 0.8, -0.6, 0.5], np.zeros(95)]
    X, y = simulate(300, beta, seed=2)
    X_te, y_te = simulate(20_000, beta, seed=3)
    models = {
        "none": make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000)),
        "l2_cv": make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=np.logspace(-3, 2, 11),
                cv=5,
                l1_ratios=(0.0,),
                scoring="neg_log_loss",
                use_legacy_attributes=False,
            ),
        ),
        "l1_cv": make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=np.logspace(-3, 2, 11),
                cv=5,
                l1_ratios=(1.0,),
                solver="liblinear",
                random_state=0,
                scoring="neg_log_loss",
                use_legacy_attributes=False,
            ),
        ),
    }
    out = {}
    for name, m in models.items():
        m.fit(X, y)
        p = m.predict_proba(X_te)[:, 1]
        nz = int(np.sum(m[-1].coef_ != 0))
        out[name] = (log_loss(y_te, p), roc_auc_score(y_te, p), nz)
        print(f"ex4 {name:6s} test log loss={out[name][0]:.3f} auc={out[name][1]:.3f} nonzero={nz}")
    l1_coef = models["l1_cv"][-1].coef_[0]
    signal_kept = int(np.sum(l1_coef[:5] != 0))
    noise_dropped = int(np.sum(l1_coef[5:] == 0))
    print(f"ex4 L1 keeps {signal_kept} of 5 signal features and drops {noise_dropped} of 95 noise")
    base = log_loss(y_te, np.full(len(y_te), y.mean()))
    print(f"ex4 base-rate forecast test log loss={base:.3f}")
    assert round(base, 3) == 0.684
    assert abs(out["none"][0] - 2.90) < 0.1 and abs(out["none"][1] - 0.674) < 0.01
    assert abs(out["l2_cv"][0] - 0.607) < 0.005 and abs(out["l2_cv"][1] - 0.732) < 0.005
    assert abs(out["l1_cv"][0] - 0.514) < 0.005 and abs(out["l1_cv"][1] - 0.839) < 0.005
    assert out["none"][2] == 100 and out["l2_cv"][2] == 100 and out["l1_cv"][2] == 21
    assert signal_kept == 5 and noise_dropped == 79


def example_5_softmax() -> None:
    """Multinomial logistic regression on the wine data; softmax is shift-invariant."""
    X, y = load_wine(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)
    acc = accuracy_score(y_te, proba.argmax(1))
    ll = log_loss(y_te, proba)
    clf = m[-1]
    Z = m[0].transform(X_te) @ clf.coef_.T + clf.intercept_
    ref = Z - Z[:, [0]]  # reference-class parameterization: class 0 scores fixed at 0
    same = np.allclose(softmax(Z, axis=1), softmax(ref, axis=1)) and np.allclose(
        softmax(Z, axis=1), proba
    )
    print(f"ex5 wine: {clf.coef_.shape[0]} classes x {clf.coef_.shape[1]} features")
    print(f"ex5 test accuracy={acc:.3f} log loss={ll:.3f}; softmax shift-invariant: {same}")
    assert clf.coef_.shape == (3, 13)
    assert acc == 1.0 and abs(ll - 0.042) < 0.001 and same
    assert np.allclose(proba.sum(1), 1)


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    z = np.linspace(-6, 6, 400)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(z, expit(z), color="C0")
    ax[0].axhline(0.5, ls="--", color="grey", lw=0.8)
    ax[0].set(xlabel="log-odds z = b0 + w.x", ylabel="p = sigmoid(z)", title="Sigmoid")
    p = np.linspace(0.001, 0.999, 400)
    ax[1].plot(p, -np.log(p), label="y = 1: -log p")
    ax[1].plot(p, -np.log(1 - p), label="y = 0: -log(1 - p)")
    ax[1].set(xlabel="predicted p", ylabel="loss", title="Cross-entropy per example", ylim=(0, 5))
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_reading_coefficients()
    example_2_mle_from_scratch()
    example_3_separation()
    example_4_regularization()
    example_5_softmax()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "sigmoid-and-cross-entropy.png")
