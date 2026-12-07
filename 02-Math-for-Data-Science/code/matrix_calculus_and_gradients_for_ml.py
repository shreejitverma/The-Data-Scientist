"""Numbers quoted in 01-Matrix-Calculus-and-Gradients-for-ML.md.

Run from this folder: python matrix_calculus_and_gradients_for_ml.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def numerical_grad(f, w: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central differences, one coordinate at a time: 2 * w.size function calls."""
    g = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        e = np.zeros_like(w)
        e[i] = h
        g[i] = (f(w + e) - f(w - e)) / (2 * h)
    return g


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-300))


def data(seed: int = 0, n: int = 200, d: int = 5, k: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y_reg = X @ rng.normal(size=d) + rng.normal(size=n)
    y_bin = (rng.random(n) < sigmoid(X @ rng.normal(size=d))).astype(float)
    y_cls = rng.integers(0, k, n)
    return X, y_reg, y_bin, y_cls, rng


def example_1_loss_gradients() -> None:
    X, y_reg, y_bin, y_cls, rng = data()
    n, d = X.shape
    k = 3
    w = rng.normal(size=d)
    W = rng.normal(size=(d, k))
    Y = np.eye(k)[y_cls]

    def mse(w):
        return np.mean((X @ w - y_reg) ** 2)

    def logloss(w):
        p = sigmoid(X @ w)
        return -np.mean(y_bin * np.log(p) + (1 - y_bin) * np.log(1 - p))

    def softmax_ce(W):
        return -np.mean(np.sum(Y * np.log(softmax(X @ W)), axis=1))

    g_mse = 2 / n * X.T @ (X @ w - y_reg)
    g_log = X.T @ (sigmoid(X @ w) - y_bin) / n
    g_ce = X.T @ (softmax(X @ W) - Y) / n

    errs = {
        "mse": rel_err(g_mse, numerical_grad(mse, w)),
        "logistic": rel_err(g_log, numerical_grad(logloss, w)),
        "softmax_ce": rel_err(g_ce, numerical_grad(softmax_ce, W)),
    }
    print(f"ex1 relative error analytic vs central difference: {errs}")
    # Exact digits at this level are rounding noise and differ across platforms; assert the bound.
    assert all(e < 1e-9 for e in errs.values())

    # The same gradients from torch reverse-mode autodiff.
    Xt, wt, Wt = torch.tensor(X), torch.tensor(w, requires_grad=True), torch.tensor(W)
    Wt.requires_grad_(True)
    torch.mean((Xt @ wt - torch.tensor(y_reg)) ** 2).backward()
    torch.nn.functional.cross_entropy(Xt @ Wt, torch.tensor(y_cls)).backward()
    wt2 = torch.tensor(w, requires_grad=True)
    torch.nn.functional.binary_cross_entropy_with_logits(Xt @ wt2, torch.tensor(y_bin)).backward()
    t_errs = [
        rel_err(g_mse, wt.grad.numpy()),
        rel_err(g_log, wt2.grad.numpy()),
        rel_err(g_ce, Wt.grad.numpy()),
    ]
    print(f"ex1 relative error analytic vs torch autograd: {[f'{e:.1e}' for e in t_errs]}")
    assert max(t_errs) < 1e-15


def example_2_hessian_and_jacobian() -> None:
    X, _, y_bin, _, rng = data()
    n, d = X.shape
    w = rng.normal(size=d) * 0.5
    p = sigmoid(X @ w)
    H = X.T @ (X * (p * (1 - p))[:, None]) / n

    def grad(w):
        return X.T @ (sigmoid(X @ w) - y_bin) / n

    H_num = np.column_stack([numerical_grad(lambda v, j=j: grad(v)[j], w) for j in range(d)])
    eig = np.linalg.eigvalsh(H)
    print(f"ex2 logistic Hessian rel err vs numerical={rel_err(H, H_num):.1e}")
    print(f"ex2 Hessian eigenvalues min={eig.min():.4f} max={eig.max():.4f} (PSD: convex loss)")
    assert rel_err(H, H_num) < 1e-9 and eig.min() > 0
    assert (round(eig.min(), 2), round(eig.max(), 2)) == (0.17, 0.3)

    z = np.array([2.0, 1.0, 0.1])
    s = softmax(z[None, :])[0]
    J = np.diag(s) - np.outer(s, s)
    J_num = np.column_stack(
        [numerical_grad(lambda v, i=i: softmax(v[None, :])[0][i], z) for i in range(3)]
    ).T
    print(f"ex2 softmax([2,1,0.1])={np.round(s, 4).tolist()}", end=" ")
    print(f"Jacobian row sums={J.sum(1).round(12)}")
    assert np.round(s, 4).tolist() == [0.659, 0.2424, 0.0986]
    assert rel_err(J, J_num) < 1e-8 and np.allclose(J.sum(axis=1), 0)


def example_3_chain_rule_matrix_form() -> None:
    """One hidden tanh layer, squared error, one sample: backprop by hand versus torch."""
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=4), rng.normal(size=2)
    W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(2, 3))
    a = W1 @ x
    h = np.tanh(a)
    yhat = W2 @ h
    d2 = 2 * (yhat - y)  # dL/dyhat
    gW2 = np.outer(d2, h)  # (2,1) x (1,3)
    d1 = (W2.T @ d2) * (1 - h**2)  # dL/da
    gW1 = np.outer(d1, x)

    tW1, tW2 = torch.tensor(W1, requires_grad=True), torch.tensor(W2, requires_grad=True)
    loss = torch.sum((tW2 @ torch.tanh(tW1 @ torch.tensor(x)) - torch.tensor(y)) ** 2)
    loss.backward()
    e1, e2 = rel_err(gW1, tW1.grad.numpy()), rel_err(gW2, tW2.grad.numpy())
    print(f"ex3 manual backprop vs torch: W1 rel err={e1:.1e} W2 rel err={e2:.1e}")
    assert gW1.shape == W1.shape and gW2.shape == W2.shape
    assert max(e1, e2) < 1e-14


def example_4_step_size() -> None:
    """Finite-difference error against h for f = exp at x = 1 (true derivative e)."""
    hs = 10.0 ** -np.arange(1, 13)
    fwd = np.abs((np.exp(1 + hs) - np.exp(1)) / hs - math.e)
    ctr = np.abs((np.exp(1 + hs) - np.exp(1 - hs)) / (2 * hs) - math.e)
    best_f, best_c = hs[np.argmin(fwd)], hs[np.argmin(ctr)]
    print(f"ex4 forward best h={best_f:.0e} err={fwd.min():.1e}")
    print(f"ex4 central best h={best_c:.0e} err={ctr.min():.1e}")
    print(f"ex4 central err at h=1e-12: {ctr[-1]:.1e}")
    # The central error is nearly flat from h = 1e-7 to 1e-5 (1e-5 and 1e-7 tie on
    # macOS arm64), so libm rounding picks the winner: assert the plateau.
    assert best_f == 1e-8 and 1e-7 <= best_c <= 1e-5
    # The error floors depend on the platform's libm; assert their orders of magnitude.
    assert 1e-9 < fwd.min() < 1e-7 and ctr.min() < 1e-9
    assert ctr[-1] > 1e-5  # too small a step: rounding error dominates


class Dual:
    """Forward-mode AD: carry (value, derivative along one input direction)."""

    def __init__(self, v: float, d: float = 0.0):
        self.v, self.d = v, d

    def __add__(self, o):
        return Dual(self.v + o.v, self.d + o.d)

    def __sub__(self, o):
        return Dual(self.v - o.v, self.d - o.d)

    def __mul__(self, o):
        return Dual(self.v * o.v, self.d * o.v + self.v * o.d)


def dlog(x: Dual) -> Dual:
    return Dual(math.log(x.v), x.d / x.v)


def dsin(x: Dual) -> Dual:
    return Dual(math.sin(x.v), math.cos(x.v) * x.d)


def f_dual(x1: Dual, x2: Dual) -> Dual:
    return dlog(x1) + x1 * x2 - dsin(x2)


def reverse_mode(x1: float, x2: float) -> tuple[float, list[float]]:
    """Reverse-mode AD by hand: forward sweep stores intermediates, backward sweep adjoints."""
    v1, v2 = math.log(x1), x1 * x2
    v3 = math.sin(x2)
    v4 = v1 + v2
    f = v4 - v3
    fb = 1.0
    v4b, v3b = fb, -fb
    v1b, v2b = v4b, v4b
    x1b = v1b / x1 + v2b * x2
    x2b = v2b * x1 + v3b * math.cos(x2)
    return f, [x1b, x2b]


def example_5_forward_vs_reverse() -> None:
    x1, x2 = 2.0, 5.0
    g_fwd = [f_dual(Dual(x1, 1.0), Dual(x2, 0.0)).d, f_dual(Dual(x1, 0.0), Dual(x2, 1.0)).d]
    f_val, g_rev = reverse_mode(x1, x2)
    t = torch.tensor([x1, x2], requires_grad=True)
    out = torch.log(t[0]) + t[0] * t[1] - torch.sin(t[1])
    out.backward()
    print(f"ex5 f(2,5)={f_val:.4f} forward-mode grad={np.round(g_fwd, 4).tolist()} (2 passes)")
    print(f"ex5 reverse-mode grad={np.round(g_rev, 4).tolist()} (1 forward + 1 backward sweep)")
    assert round(f_val, 3) == 11.652
    assert np.allclose(g_fwd, g_rev) and np.allclose(g_rev, t.grad.numpy())
    assert [round(g, 4) for g in g_rev] == [5.5, 1.7163]


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    hs = 10.0 ** -np.linspace(1, 13, 61)
    fwd = np.abs((np.exp(1 + hs) - np.exp(1)) / hs - math.e)
    ctr = np.abs((np.exp(1 + hs) - np.exp(1 - hs)) / (2 * hs) - math.e)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog(hs, fwd, label="forward difference")
    ax.loglog(hs, ctr, label="central difference")
    ax.set(xlabel="step h", ylabel="absolute error in f'(1), f = exp")
    ax.set_title("As h shrinks, truncation error falls and rounding error grows")
    ax.invert_xaxis()
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_loss_gradients()
    example_2_hessian_and_jacobian()
    example_3_chain_rule_matrix_form()
    example_4_step_size()
    example_5_forward_vs_reverse()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "finite-difference-step-size.png")
