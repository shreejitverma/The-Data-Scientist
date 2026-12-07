"""Numbers quoted in 01-Neural-Network-Fundamentals-and-Backpropagation.md.

Run from this folder: python neural_network_fundamentals_and_backpropagation.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def example_1_xor() -> None:
    """A perceptron cannot represent XOR; two ReLU hidden units can."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_and = np.array([0, 0, 0, 1])
    y_xor = np.array([0, 1, 1, 0])

    def perceptron(y: np.ndarray, epochs: int = 100) -> tuple[float, int]:
        w, b, last_update = np.zeros(2), 0.0, -1
        for epoch in range(epochs):
            for xi, yi in zip(X, y, strict=True):
                pred = int(xi @ w + b > 0)
                if pred != yi:
                    w, b, last_update = w + (yi - pred) * xi, b + (yi - pred), epoch
        acc = float(np.mean((X @ w + b > 0).astype(int) == y))
        return acc, last_update

    acc_and, last_and = perceptron(y_and)
    acc_xor, last_xor = perceptron(y_xor)

    # Best any linear rule can do on XOR: search a dense grid of lines.
    grid = np.linspace(-2, 2, 41)
    best_linear = max(
        float(np.mean((X @ np.array([a, c]) + b > 0).astype(int) == y_xor))
        for a in grid
        for c in grid
        for b in grid
    )

    # Hand-built MLP: h1 = relu(x1 + x2), h2 = relu(x1 + x2 - 1), out = h1 - 2 h2.
    W1, b1 = np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0])
    w2 = np.array([1.0, -2.0])
    H = relu(X @ W1 + b1)
    out = H @ w2
    print(f"ex1 perceptron AND acc={acc_and:.2f} (last update epoch {last_and})")
    print(f"ex1 perceptron XOR acc={acc_xor:.2f} (still updating at epoch {last_xor})")
    print(f"ex1 best linear rule on XOR acc={best_linear:.2f}; MLP outputs={out.tolist()}")
    assert acc_and == 1.0 and last_and == 4
    assert acc_xor == 0.5 and last_xor == 99, "perceptron never converges on XOR"
    assert best_linear == 0.75
    assert out.tolist() == [0.0, 1.0, 1.0, 0.0]


def example_2_activation_derivatives() -> None:
    """Maximum slope of each activation bounds how much gradient survives per layer."""
    z = np.linspace(-10, 10, 200_001)
    sig = 1 / (1 + np.exp(-z))
    d_sig = sig * (1 - sig)
    d_tanh = 1 - np.tanh(z) ** 2
    max_sig, max_tanh = d_sig.max(), d_tanh.max()
    ten_layers = max_sig**10
    print(f"ex2 max sigmoid'={max_sig:.4f} max tanh'={max_tanh:.4f}")
    print(f"ex2 best case gradient factor through 10 sigmoid layers={ten_layers:.2e}")
    assert np.isclose(max_sig, 0.25) and np.isclose(max_tanh, 1.0)
    assert f"{ten_layers:.2e}" == "9.54e-07"

    zt = torch.tensor(z, requires_grad=True)
    gelu = torch.nn.functional.gelu(zt)
    (d_gelu,) = torch.autograd.grad(gelu.sum(), zt)
    gelu_min, gelu_max_slope = gelu.min().item(), d_gelu.max().item()
    exp_overflow_64 = np.log(np.finfo(np.float64).max)
    exp_overflow_32 = np.log(np.finfo(np.float32).max)
    print(f"ex2 GELU min={gelu_min:.3f} max slope={gelu_max_slope:.3f}")
    print(f"ex2 exp overflows above z={exp_overflow_64:.1f} (float64), {exp_overflow_32:.1f} (f32)")
    assert round(gelu_min, 3) == -0.170 and round(gelu_max_slope, 3) == 1.129
    assert round(exp_overflow_64, 1) == 709.8 and round(exp_overflow_32, 1) == 88.7


def example_3_relu_net_is_piecewise_linear() -> None:
    """A width-k one-hidden-layer ReLU net can equal the k-knot linear interpolant of sin."""
    xs = np.linspace(-np.pi, np.pi, 20_001)
    rows = []
    for k in (4, 16, 64):
        knots = np.linspace(-np.pi, np.pi, k + 1)
        vals = np.sin(knots)
        slopes = np.diff(vals) / np.diff(knots)
        # f(x) = vals[0] + slopes[0] (x - knots[0])
        #        + sum_j (slopes[j] - slopes[j-1]) relu(x - knot_j)
        hidden_w = np.ones(k)  # each hidden unit: relu(x - knot_j)
        hidden_b = -knots[:-1]
        out_w = np.r_[slopes[0], np.diff(slopes)]
        net = relu(np.outer(xs, hidden_w) + hidden_b) @ out_w + vals[0]
        interp = np.interp(xs, knots, vals)
        assert np.allclose(net, interp, atol=1e-12)
        err = np.max(np.abs(net - np.sin(xs)))
        h = 2 * np.pi / k
        rows.append((k, err, h**2 / 8))
        print(f"ex3 width={k:3d} max |net - sin|={err:.4f} bound h^2/8={h**2 / 8:.4f}")
    errs = [r[1] for r in rows]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    print(f"ex3 error ratio width 4->16={ratios[0]:.1f}, 16->64={ratios[1]:.1f}")
    assert errs[0] > errs[1] > errs[2]
    assert all(r[1] <= r[2] + 1e-12 for r in rows)
    assert round(errs[0], 4) == 0.2105 and round(errs[1], 4) == 0.0188
    assert round(errs[2], 4) == 0.0012
    assert [round(r[2], 4) for r in rows] == [0.3084, 0.0193, 0.0012]
    assert round(ratios[0]) == 11 and round(ratios[1]) == 16


def init_params(sizes: list[int], seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [
        (rng.normal(0, np.sqrt(2 / fan_in), size=(fan_in, fan_out)), np.zeros(fan_out))
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def forward(params, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """ReLU hidden layers, linear output logits. Returns logits and cached activations."""
    acts = [X]
    a = X
    for i, (W, b) in enumerate(params):
        z = a @ W + b
        a = z if i == len(params) - 1 else relu(z)
        acts.append(a)
    return a, acts


def softmax_xent(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy and its gradient with respect to the logits."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y]))
    grad = p.copy()
    grad[np.arange(n), y] -= 1
    return float(loss), grad / n


def backward(params, acts: list[np.ndarray], d_logits: np.ndarray):
    """Reverse-mode pass: dL/dW_l = a_{l-1}^T delta_l, delta_{l-1} = (delta_l W_l^T) * relu'."""
    grads = []
    delta = d_logits
    for i in range(len(params) - 1, -1, -1):
        W, _ = params[i]
        a_prev = acts[i]
        grads.append((a_prev.T @ delta, delta.sum(axis=0)))
        if i > 0:
            delta = (delta @ W.T) * (a_prev > 0)
    return grads[::-1]


def example_4_gradient_check() -> None:
    """Hand-written backprop matches torch autograd and finite differences."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(16, 4))
    y = rng.integers(0, 3, size=16)
    params = init_params([4, 5, 3], seed=1)
    logits, acts = forward(params, X)
    loss, d_logits = softmax_xent(logits, y)
    grads = backward(params, acts, d_logits)

    # torch autograd on the same float64 parameters
    t_params = [
        (torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True))
        for W, b in params
    ]
    a = torch.tensor(X)
    for i, (W, b) in enumerate(t_params):
        a = a @ W + b
        if i < len(t_params) - 1:
            a = torch.relu(a)
    t_loss = torch.nn.functional.cross_entropy(a, torch.tensor(y))
    t_loss.backward()
    max_diff_torch = max(
        max(np.abs(gW - tW.grad.numpy()).max(), np.abs(gb - tb.grad.numpy()).max())
        for (gW, gb), (tW, tb) in zip(grads, t_params, strict=True)
    )

    # central finite differences on every weight
    eps = 1e-6
    num, ana = [], []
    for li, (W, _) in enumerate(params):
        for idx in np.ndindex(W.shape):
            old = W[idx]
            W[idx] = old + eps
            lp, _ = softmax_xent(forward(params, X)[0], y)
            W[idx] = old - eps
            lm, _ = softmax_xent(forward(params, X)[0], y)
            W[idx] = old
            num.append((lp - lm) / (2 * eps))
            ana.append(grads[li][0][idx])
    num, ana = np.array(num), np.array(ana)
    rel_err = np.linalg.norm(num - ana) / np.linalg.norm(num + ana)
    print(f"ex4 loss numpy={loss:.6f} torch={t_loss.item():.6f}")
    print(f"ex4 max |numpy grad - torch grad|={max_diff_torch:.1e}")
    print(f"ex4 finite-difference relative error={rel_err:.1e} over {len(num)} weights")
    assert abs(loss - t_loss.item()) < 1e-12 and abs(loss - 1.803355) < 1e-6
    assert max_diff_torch < 1e-13
    assert 1e-11 < rel_err < 1e-9 and len(num) == 35


def moons():
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
    return train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)


def train_numpy_mlp(X_tr, y_tr, sizes, lr=0.5, epochs=2000, seed=0):
    params = init_params(sizes, seed=seed)
    history = []
    for epoch in range(epochs):
        logits, acts = forward(params, X_tr)
        loss, d_logits = softmax_xent(logits, y_tr)
        grads = backward(params, acts, d_logits)
        params = [
            (W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads, strict=True)
        ]
        if epoch % 100 == 0 or epoch == epochs - 1:
            history.append((epoch, loss))
    return params, history


def example_5_moons() -> None:
    """A 2-32-32-2 numpy MLP trained by full-batch gradient descent beats logistic regression."""
    X_tr, X_te, y_tr, y_te = moons()
    logreg = LogisticRegression().fit(X_tr, y_tr)
    acc_lr = logreg.score(X_te, y_te)
    params, history = train_numpy_mlp(X_tr, y_tr, [2, 32, 32, 2])
    acc_mlp = float(np.mean(forward(params, X_te)[0].argmax(1) == y_te))
    n_params = sum(W.size + b.size for W, b in params)
    print(f"ex5 params={n_params} loss start={history[0][1]:.3f} end={history[-1][1]:.3f}")
    print(f"ex5 test accuracy logistic={acc_lr:.3f} mlp={acc_mlp:.3f}")
    assert n_params == 2 * 32 + 32 + 32 * 32 + 32 + 32 * 2 + 2 == 1218
    assert abs(acc_lr - 0.88) < 0.01 and abs(acc_mlp - 0.94) < 0.02
    assert abs(history[0][1] - 2.063) < 1e-3 and abs(history[-1][1] - 0.13) < 0.01


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = moons()
    params, _ = train_numpy_mlp(X_tr, y_tr, [2, 32, 32, 2])
    logreg = LogisticRegression().fit(X_tr, y_tr)
    xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for a, (name, pred) in zip(
        ax,
        [
            ("Logistic regression", logreg.predict(grid)),
            ("MLP 2-32-32-2 (numpy)", forward(params, grid)[0].argmax(1)),
        ],
        strict=True,
    ):
        a.contourf(xx, yy, pred.reshape(xx.shape), alpha=0.25, cmap="coolwarm")
        a.scatter(X_te[:, 0], X_te[:, 1], c=y_te, s=8, cmap="coolwarm", edgecolor="none")
        a.set(title=name, xlabel="$x_1$")
    ax[0].set_ylabel("$x_2$")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_xor()
    example_2_activation_derivatives()
    example_3_relu_net_is_piecewise_linear()
    example_4_gradient_check()
    example_5_moons()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "mlp-vs-logistic-moons.png")
