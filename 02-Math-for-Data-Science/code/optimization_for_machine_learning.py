"""Numbers quoted in 04-Optimization-for-Machine-Learning.md.

Every optimizer is implemented in numpy from its update rule, checked step by step against
torch.optim, and compared on the same logistic-regression problem.

Run from this folder: python optimization_for_machine_learning.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

torch.set_default_dtype(torch.float64)

# ---------------------------------------------------------------- optimizers (numpy)


class SGD:
    def __init__(self, lr, momentum=0.0, nesterov=False, weight_decay=0.0):
        self.lr, self.mu, self.nesterov, self.wd = lr, momentum, nesterov, weight_decay
        self.b = None

    def step(self, w, g):
        g = g + self.wd * w
        if self.mu:
            self.b = g.copy() if self.b is None else self.mu * self.b + g
            g = g + self.mu * self.b if self.nesterov else self.b
        return w - self.lr * g


class AdaGrad:
    def __init__(self, lr, eps=1e-10):
        self.lr, self.eps, self.s = lr, eps, None

    def step(self, w, g):
        self.s = g**2 if self.s is None else self.s + g**2
        return w - self.lr * g / (np.sqrt(self.s) + self.eps)


class RMSProp:
    def __init__(self, lr, alpha=0.99, eps=1e-8):
        self.lr, self.alpha, self.eps, self.v = lr, alpha, eps, None

    def step(self, w, g):
        v_prev = np.zeros_like(g) if self.v is None else self.v
        self.v = self.alpha * v_prev + (1 - self.alpha) * g**2
        return w - self.lr * g / (np.sqrt(self.v) + self.eps)


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, decoupled=False):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.wd, self.decoupled = weight_decay, decoupled
        self.m = self.v = None
        self.t = 0

    def step(self, w, g, bias_correction=True):
        if self.decoupled:
            w = w * (1 - self.lr * self.wd)  # AdamW: decay the weights directly
        else:
            g = g + self.wd * w  # Adam with L2: decay enters the adaptive gradient
        self.t += 1
        self.m = (1 - self.b1) * g if self.m is None else self.b1 * self.m + (1 - self.b1) * g
        self.v = (1 - self.b2) * g**2 if self.v is None else self.b2 * self.v + (1 - self.b2) * g**2
        m_hat, v_hat = self.m, self.v
        if bias_correction:
            m_hat, v_hat = self.m / (1 - self.b1**self.t), self.v / (1 - self.b2**self.t)
        return w - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------- problem


def logistic_problem(seed: int = 0, n: int = 5000, d: int = 10):
    """Features on very different scales make the problem ill-conditioned."""
    rng = np.random.default_rng(seed)
    scales = np.logspace(-1, 1, d)
    X = rng.normal(size=(n, d)) * scales
    w_true = rng.normal(size=d) / scales
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
    return X, y


def loss_and_grad(w, X, y):
    z = X @ w
    p = 1 / (1 + np.exp(-z))
    loss = np.mean(np.logaddexp(0, z) - y * z)
    return loss, X.T @ (p - y) / len(y)


def optimum(X, y):
    res = minimize(
        lambda w: loss_and_grad(w, X, y),
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "maxiter": 10_000},
    )
    return res


# ---------------------------------------------------------------- examples


def example_1_learning_rate_threshold() -> None:
    """Gradient descent on f = 0.5 * (x1^2 + 50 x2^2): stable iff lr < 2 / L = 0.04."""
    L = 50.0
    out = {}
    for lr in [0.005, 0.02, 0.039, 0.041]:
        x = np.array([1.0, 1.0])
        for _ in range(200):
            x = x - lr * np.array([1.0, L]) * x
        out[lr] = float(np.linalg.norm(x))
    print("ex1 |x| after 200 GD steps by learning rate:", {k: f"{v:.3g}" for k, v in out.items()})
    assert out[0.041] > 1e3 and out[0.039] < 1.0  # the 2/L threshold
    assert [f"{out[k]:.3g}" for k in out] == ["0.367", "0.0176", "0.000352", "1.73e+04"]
    assert out[0.02] < out[0.005] and out[0.02] < 1e-1


def example_2_minibatch_variance() -> None:
    X, y = logistic_problem()
    w = np.zeros(X.shape[1])
    _, g_full = loss_and_grad(w, X, y)
    rng = np.random.default_rng(1)
    var = {}
    for b in [1, 10, 100]:
        gs = np.array(
            [
                loss_and_grad(w, X[i], y[i])[1]
                for i in (rng.choice(len(y), b, replace=False) for _ in range(2000))
            ]
        )
        var[b] = float(np.sum((gs - g_full) ** 2, axis=1).mean())
    print("ex2 mean squared error of minibatch gradient:", {k: f"{v:.4g}" for k, v in var.items()})
    print(f"ex2 ratios B=1/B=10={var[1] / var[10]:.2f} B=10/B=100={var[10] / var[100]:.2f}")
    assert 8 < var[1] / var[10] < 12 and 8 < var[10] / var[100] < 12
    assert [f"{var[b]:.4g}" for b in var] == ["40.72", "3.898", "0.3901"]


def run(opt, X, y, steps=300, batch=64, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        idx = rng.choice(len(y), batch, replace=False)
        _, g = loss_and_grad(w, X[idx], y[idx])
        w = opt.step(w, g)
        if not np.all(np.isfinite(w)):
            return float("inf")
    return float(loss_and_grad(w, X, y)[0])


def example_3_optimizers_compared() -> dict[str, float]:
    X, y = logistic_problem()
    best = optimum(X, y).fun
    grid = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    makers = {
        "SGD": lambda lr: SGD(lr),
        "Momentum 0.9": lambda lr: SGD(lr, momentum=0.9),
        "Nesterov 0.9": lambda lr: SGD(lr, momentum=0.9, nesterov=True),
        "AdaGrad": lambda lr: AdaGrad(lr),
        "RMSProp": lambda lr: RMSProp(lr),
        "Adam": lambda lr: Adam(lr),
    }
    gaps, best_lr = {}, {}
    for name, make in makers.items():
        res = {lr: np.mean([run(make(lr), X, y, seed=s) for s in range(3)]) - best for lr in grid}
        best_lr[name] = min(res, key=res.get)
        gaps[name] = res[best_lr[name]]
        print(f"ex3 {name:13s} best lr={best_lr[name]:<6}", end=" ")
        print(f"excess loss after 300 steps={gaps[name]:.4f}")
    print(f"ex3 optimal loss={best:.4f}")
    assert round(best, 4) == 0.4278
    assert gaps["SGD"] > 3 * gaps["Adam"]
    assert gaps["Adam"] < 0.01 and gaps["RMSProp"] < 0.01
    assert {k: round(v, 4) for k, v in gaps.items()} == {
        "SGD": 0.0833,
        "Momentum 0.9": 0.0609,
        "Nesterov 0.9": 0.0406,
        "AdaGrad": 0.0034,
        "RMSProp": 0.0083,
        "Adam": 0.0097,
    }
    assert best_lr == {
        "SGD": 0.1,
        "Momentum 0.9": 0.01,
        "Nesterov 0.9": 0.03,
        "AdaGrad": 0.3,
        "RMSProp": 0.03,
        "Adam": 0.03,
    }
    return gaps


def example_4_match_torch() -> None:
    """Five steps on a random quadratic: numpy rules equal torch.optim to rounding error."""
    rng = np.random.default_rng(2)
    A = rng.normal(size=(6, 6))
    A = A @ A.T + np.eye(6)
    w0 = rng.normal(size=6)
    cases = {
        "SGD momentum": (
            lambda: SGD(0.01, momentum=0.9),
            lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
        ),
        "Nesterov": (
            lambda: SGD(0.01, momentum=0.9, nesterov=True),
            lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True),
        ),
        "AdaGrad": (lambda: AdaGrad(0.1), lambda p: torch.optim.Adagrad(p, lr=0.1)),
        "RMSProp": (lambda: RMSProp(0.01), lambda p: torch.optim.RMSprop(p, lr=0.01)),
        "Adam": (lambda: Adam(0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
        "Adam + L2": (
            lambda: Adam(0.01, weight_decay=0.1),
            lambda p: torch.optim.Adam(p, lr=0.01, weight_decay=0.1),
        ),
        "AdamW": (
            lambda: Adam(0.01, weight_decay=0.1, decoupled=True),
            lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1),
        ),
    }
    for name, (np_make, torch_make) in cases.items():
        opt, w = np_make(), w0.copy()
        wt = torch.tensor(w0, requires_grad=True)
        topt = torch_make([wt])
        for _ in range(5):
            w = opt.step(w, A @ w)
            topt.zero_grad()
            (0.5 * wt @ torch.tensor(A) @ wt).backward()
            topt.step()
        err = float(np.max(np.abs(w - wt.detach().numpy())))
        assert err < 1e-12, (name, err)
    print(f"ex4 all {len(cases)} numpy update rules match torch.optim over 5 steps")


def example_5_bias_correction() -> None:
    """Adam's first step, with and without bias correction, for a tiny and a huge gradient."""
    for scale in [1e-2, 1e4]:
        g = np.array([scale])
        corrected = -Adam(0.001).step(np.zeros(1), g)[0]
        raw = -Adam(0.001).step(np.zeros(1), g, bias_correction=False)[0]
        print(f"ex5 gradient {scale:g}: first step corrected={corrected:.6f} uncorrected={raw:.6f}")
        assert round(corrected, 6) == 0.001  # step is lr whatever the gradient scale
        assert round(raw / 0.001, 3) == round(0.1 / np.sqrt(0.001), 3) == 3.162


def example_6_adamw_vs_l2() -> None:
    """Pure-noise gradients of scale 1 and 100 on two weights; only weight decay pulls them in."""
    scale = np.array([1.0, 100.0])
    finals = {}
    for name, decoupled in [("Adam + L2", False), ("AdamW", True)]:
        opt, w = Adam(1e-3, weight_decay=0.1, decoupled=decoupled), np.ones(2)
        r = np.random.default_rng(3)
        for _ in range(5000):
            w = opt.step(w, scale * r.normal(size=2))
        finals[name] = w
        print(f"ex6 {name:10s} weights after 5000 steps={np.round(w, 3).tolist()}")
    expected_adamw = (1 - 1e-3 * 0.1) ** 5000
    print(f"ex6 AdamW pure decay factor (1 - lr*wd)^5000={expected_adamw:.3f}")
    # With L2 inside Adam, the noisy coordinate is not regularized at all; AdamW shrinks both.
    assert np.round(finals["Adam + L2"], 3).tolist() == [0.584, 1.038]
    assert np.round(finals["AdamW"], 3).tolist() == [0.581, 0.643]
    assert round(expected_adamw, 3) == 0.607


def example_7_lbfgs_vs_gd() -> None:
    """Full-batch gradient descent with step 1/L against L-BFGS on the same problem."""
    X, y = logistic_problem()
    res = optimum(X, y)
    lip = 0.25 * np.linalg.eigvalsh(X.T @ X / len(y)).max()
    w, gd_iters = np.zeros(X.shape[1]), 20_000
    for _ in range(gd_iters):
        w -= loss_and_grad(w, X, y)[1] / lip
    gd_loss, gd_grad = loss_and_grad(w, X, y)
    print(f"ex7 L-BFGS iterations={res.nit} loss={res.fun:.6f}")
    print(f"ex7 GD after {gd_iters} iterations: excess loss={gd_loss - res.fun:.2e}", end=" ")
    print(f"gradient norm={np.linalg.norm(gd_grad):.1e}")
    assert res.nit == 106 and res.success and round(res.fun, 6) == 0.42777
    # Still not converged after about 200 times as many iterations.
    assert f"{gd_loss - res.fun:.1e}" == "8.0e-04" and f"{np.linalg.norm(gd_grad):.1e}" == "1.6e-03"


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X, y = logistic_problem()
    best = optimum(X, y).fun
    lrs = {"SGD": 0.1, "Momentum 0.9": 0.01, "AdaGrad": 0.3, "RMSProp": 0.03, "Adam": 0.03}
    makers = {
        "SGD": lambda lr: SGD(lr),
        "Momentum 0.9": lambda lr: SGD(lr, momentum=0.9),
        "AdaGrad": lambda lr: AdaGrad(lr),
        "RMSProp": lambda lr: RMSProp(lr),
        "Adam": lambda lr: Adam(lr),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for name, make in makers.items():
        rng, w, opt, curve = np.random.default_rng(0), np.zeros(X.shape[1]), make(lrs[name]), []
        for _ in range(300):
            idx = rng.choice(len(y), 64, replace=False)
            w = opt.step(w, loss_and_grad(w, X[idx], y[idx])[1])
            curve.append(loss_and_grad(w, X, y)[0] - best)
        ax.semilogy(curve, label=f"{name} (lr={lrs[name]:g})")
    ax.set(xlabel="step (batch 64)", ylabel="excess training loss")
    ax.set_title("Ill-conditioned logistic regression: adaptive methods win")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_learning_rate_threshold()
    example_2_minibatch_variance()
    example_3_optimizers_compared()
    example_4_match_torch()
    example_5_bias_correction()
    example_6_adamw_vs_l2()
    example_7_lbfgs_vs_gd()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "optimizers-ill-conditioned.png")
