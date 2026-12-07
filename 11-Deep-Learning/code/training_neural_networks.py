"""Numbers quoted in 02-Training-Neural-Networks.md.

Run from this folder: python training_neural_networks.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)


def example_1_initialization() -> None:
    """Activation scale after 20 layers of width 256 under different weight scales."""
    depth, width = 20, 256
    x0 = torch.randn(1000, width, generator=torch.Generator().manual_seed(0))
    schemes = {
        "N(0, 1)": lambda fan_in, fan_out: 1.0,
        "N(0, 0.01^2)": lambda fan_in, fan_out: 0.01,
        "Xavier": lambda fan_in, fan_out: math.sqrt(2 / (fan_in + fan_out)),
        "He": lambda fan_in, fan_out: math.sqrt(2 / fan_in),
    }
    results = {}
    for act_name, act in [("relu", torch.relu), ("tanh", torch.tanh)]:
        for name, std_fn in schemes.items():
            g = torch.Generator().manual_seed(1)
            a = x0
            for _ in range(depth):
                W = torch.randn(width, width, generator=g) * std_fn(width, width)
                a = act(a @ W)
            results[(act_name, name)] = a.std().item()
            print(f"ex1 {act_name:4s} init={name:12s} activation std after 20 layers={a.std():.2g}")
    assert results[("relu", "N(0, 1)")] > 1e15, "explodes by about sqrt(width/2) per layer"
    assert results[("relu", "N(0, 0.01^2)")] < 1e-15
    assert 0.5 < results[("relu", "He")] < 2.0
    assert results[("relu", "Xavier")] < 0.01, "Xavier halves the variance per ReLU layer"
    assert 0.1 < results[("tanh", "Xavier")] < 1.0
    assert results[("tanh", "N(0, 1)")] > 0.95, "tanh saturates at +-1"
    assert results[("tanh", "N(0, 0.01^2)")] < 1e-15
    ref = {
        ("relu", "N(0, 1)"): 8.1e20,
        ("relu", "N(0, 0.01^2)"): 8.1e-20,
        ("relu", "Xavier"): 0.00067,
        ("relu", "He"): 0.69,
        ("tanh", "N(0, 1)"): 0.97,
        ("tanh", "N(0, 0.01^2)"): 1.2e-16,
        ("tanh", "Xavier"): 0.16,
        ("tanh", "He"): 0.55,
    }
    assert all(abs(results[k] / v - 1) < 0.05 for k, v in ref.items()), results
    gains = nn.init.calculate_gain("relu"), nn.init.calculate_gain("tanh")
    print(f"ex1 torch recommended gains: relu={gains[0]:.4f} tanh={gains[1]:.4f}")
    assert math.isclose(gains[0], math.sqrt(2)) and math.isclose(gains[1], 5 / 3)
    torch.manual_seed(0)
    w = nn.Linear(1000, 1000).weight
    ratio = (2 / 1000) / w.var().item()
    print(
        f"ex1 nn.Linear default: max |w|={w.abs().max():.4f} (1/sqrt(1000)={1000**-0.5:.4f}), "
        f"He variance / default variance={ratio:.2f}"
    )
    assert abs(w.abs().max().item() - 1000**-0.5) < 1e-4 and round(ratio) == 6


def example_2_loss_gradients() -> None:
    """Why cross-entropy, not MSE, for a sigmoid output; why Huber for outliers."""
    z = torch.tensor(-6.0, requires_grad=True)  # confidently wrong: y = 1, p = 0.0025
    y = torch.tensor(1.0)
    p = torch.sigmoid(z)
    (g_mse,) = torch.autograd.grad(0.5 * (p - y) ** 2, z)
    z2 = torch.tensor(-6.0, requires_grad=True)
    (g_ce,) = torch.autograd.grad(nn.functional.binary_cross_entropy_with_logits(z2, y), z2)
    print(f"ex2 p={p.item():.4f} dMSE/dz={g_mse.item():.5f} dCE/dz={g_ce.item():.4f}")
    print(f"ex2 cross-entropy gradient is {g_ce.item() / g_mse.item():.0f}x larger")
    assert round(p.item(), 4) == 0.0025
    assert round(g_mse.item(), 5) == -0.00246 and round(g_ce.item(), 4) == -0.9975
    assert round(g_ce.item() / g_mse.item()) == 405

    r = torch.tensor(10.0, requires_grad=True)  # residual of an outlier
    (g_sq,) = torch.autograd.grad(r**2, r)
    r2 = torch.tensor(10.0, requires_grad=True)
    (g_hub,) = torch.autograd.grad(nn.functional.huber_loss(r2, torch.tensor(0.0), delta=1.0), r2)
    print(f"ex2 residual 10: squared-loss gradient={g_sq.item():.0f} huber gradient={g_hub:.0f}")
    assert g_sq.item() == 20.0 and g_hub.item() == 1.0


def warmup_cosine(step: int, warmup: int = 500, total: int = 10_000) -> float:
    """Multiplier on the peak learning rate: linear warmup then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def example_3_schedules() -> None:
    """Warmup + cosine via LambdaLR, and PyTorch's OneCycleLR end points."""
    peak = 1e-3
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=peak)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine)
    lrs = []
    for _ in range(10_000):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    picks = {s: lrs[s] for s in (0, 249, 499, 5250, 9999)}
    print("ex3 warmup+cosine lr at steps " + ", ".join(f"{s}: {v:.2e}" for s, v in picks.items()))
    assert math.isclose(picks[0], 2e-6) and math.isclose(picks[499], 1e-3)
    assert math.isclose(picks[249], 5e-4)
    assert math.isclose(picks[5250], 5e-4, rel_tol=1e-3), "halfway through the cosine"
    assert picks[9999] < 1e-9 and f"{picks[9999]:.0e}" == "3e-11"

    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1, momentum=0.9)
    one = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=1000)
    oc = []
    for _ in range(1000):
        oc.append(opt.param_groups[0]["lr"])
        opt.step()
        one.step()
    peak_step = int(np.argmax(oc))
    print(
        f"ex3 one-cycle start={oc[0]:.4f} peak={max(oc):.3f} at step {peak_step} end={oc[-1]:.1e}"
    )
    assert math.isclose(oc[0], 0.1 / 25) and math.isclose(max(oc), 0.1)
    assert peak_step == 299 and oc[-1] < 1e-6 and f"{oc[-1]:.0e}" == "4e-07"


def digits(seed: int = 0):
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sc = StandardScaler().fit(X_tr)
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return (
        to_t(sc.transform(X_tr)),
        to_t(sc.transform(X_te)),
        torch.tensor(y_tr),
        torch.tensor(y_te),
    )


def mlp(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def example_4_gradient_noise() -> None:
    """Mini-batch gradient error shrinks like 1/sqrt(batch size)."""
    X_tr, _, y_tr, _ = digits()
    model = mlp(0)
    loss_fn = nn.CrossEntropyLoss()

    def grad_vec(idx: torch.Tensor) -> torch.Tensor:
        model.zero_grad()
        loss_fn(model(X_tr[idx]), y_tr[idx]).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    full = grad_vec(torch.arange(len(X_tr)))
    g = torch.Generator().manual_seed(0)
    errs = {}
    for b in (16, 64, 256):
        diffs = [
            (grad_vec(torch.randperm(len(X_tr), generator=g)[:b]) - full).norm().item()
            for _ in range(200)
        ]
        errs[b] = float(np.mean(diffs))
    ratios = (errs[16] / errs[64], errs[64] / errs[256])
    print(
        "ex4 mean |minibatch grad - full grad| "
        + ", ".join(f"B={b}: {e:.3f}" for b, e in errs.items())
    )
    print(f"ex4 ratio per 4x batch: {ratios[0]:.2f}, {ratios[1]:.2f} (theory about 2)")
    assert 1.7 < ratios[0] < 2.3 and 1.7 < ratios[1] < 2.6
    assert all(abs(errs[b] / e - 1) < 0.01 for b, e in [(16, 1.272), (64, 0.630), (256, 0.295)])
    assert abs(ratios[0] - 2.02) < 0.02 and abs(ratios[1] - 2.14) < 0.02


def train(batch: int, lr: float, epochs: int = 20, seed: int = 0) -> tuple[float, int]:
    X_tr, X_te, y_tr, y_te = digits()
    model = mlp(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    steps = 0
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr), generator=g)
        for i in range(0, len(X_tr), batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss_fn(model(X_tr[idx]), y_tr[idx]).backward()
            opt.step()
            steps += 1
    with torch.no_grad():
        acc = (model(X_te).argmax(1) == y_te).float().mean().item()
    return acc, steps


def example_5_batch_size() -> None:
    """Same epochs, bigger batches: fewer updates. Scaling lr with batch size recovers most."""
    rows = {}
    for batch, lr in [(16, 0.01), (512, 0.01), (512, 0.32)]:
        acc, steps = train(batch, lr)
        rows[(batch, lr)] = (acc, steps)
        print(f"ex5 batch={batch:4d} lr={lr:.2f} steps={steps:4d} test acc={acc:.3f}")
    a16, s16 = rows[(16, 0.01)]
    a512, s512 = rows[(512, 0.01)]
    a512s, _ = rows[(512, 0.32)]
    print(f"ex5 batch 512 takes {s16 / s512:.0f} times fewer steps than batch 16")
    assert s16 == 20 * math.ceil(1257 / 16) and s512 == 20 * math.ceil(1257 / 512)
    assert round(s16 / s512) == 26
    assert a512 < a16 - 0.05, "too few updates at the small learning rate"
    assert a512s > a512 + 0.05, "linear scaling of the learning rate recovers most of the gap"
    assert abs(a16 - 0.95) < 0.02 and abs(a512 - 0.51) < 0.03 and abs(a512s - 0.95) < 0.02
    assert a512s > a16 - 0.02, "the scaled learning rate recovers the full accuracy"


def example_6_clipping() -> None:
    """Clip by norm keeps direction; clip by value does not."""
    p = nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([30.0, 40.0])
    total = nn.utils.clip_grad_norm_([p], max_norm=1.0)
    by_norm = p.grad.clone()
    p.grad = torch.tensor([30.0, 40.0])
    nn.utils.clip_grad_value_([p], clip_value=1.0)
    by_value = p.grad.clone()
    print(f"ex6 norm before={total.item():.0f} clip-by-norm={by_norm.tolist()}")
    print(f"ex6 clip-by-value={by_value.tolist()}")
    assert total.item() == 50.0
    assert torch.allclose(by_norm, torch.tensor([0.6, 0.8]), atol=1e-6)
    assert by_value.tolist() == [1.0, 1.0]


def example_7_precision() -> None:
    """Float16 range problems and loss scaling; bfloat16 trades precision for range."""
    f16, bf16 = torch.finfo(torch.float16), torch.finfo(torch.bfloat16)
    tiny = torch.tensor(1e-8, dtype=torch.float16)
    subnormal = torch.tensor(2**-24, dtype=torch.float16)
    scaled = (torch.tensor(1e-8) * 2**16).to(torch.float16)
    recovered = scaled.float() / 2**16
    one_plus = (
        (torch.tensor(1.0, dtype=torch.float16) + 1e-3).item(),
        (torch.tensor(1.0, dtype=torch.bfloat16) + 1e-3).item(),
    )
    print(
        f"ex7 float16 max={f16.max:.0f} eps={f16.eps:.2e} smallest subnormal={subnormal.item():.2e}"
    )
    print(f"ex7 bfloat16 max={bf16.max:.1e} eps={bf16.eps:.2e}")
    print(
        f"ex7 gradient 1e-8 in float16={tiny.item()}; scaled by 2^16 then unscaled={recovered:.3e}"
    )
    print(f"ex7 1 + 0.001 in float16={one_plus[0]:.7f}, in bfloat16={one_plus[1]}")
    f32 = torch.finfo(torch.float32)
    rel = abs(recovered.item() - 1e-8) / 1e-8
    print(f"ex7 float32 max={f32.max:.1e} eps={f32.eps:.1e}; loss-scaling relative error={rel:.2%}")
    assert f16.max == 65504 and f16.eps == 2**-10 and bf16.eps == 2**-7
    assert f"{f32.max:.1e}" == "3.4e+38" and f"{f32.eps:.1e}" == "1.2e-07"
    assert f"{rel:.2%}" == "0.03%"
    assert f"{bf16.max:.1e}" == "3.4e+38"
    assert subnormal.item() == 2**-24 and (subnormal / 2).item() == 0.0
    assert f"{subnormal.item():.2e}" == "5.96e-08"
    assert f"{recovered.item():.3e}" == "9.997e-09"
    assert tiny.item() == 0.0
    assert abs(recovered.item() - 1e-8) / 1e-8 < 0.01
    assert one_plus == (1.0009765625, 1.0)


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    steps = np.arange(10_000)
    wc = [1e-3 * warmup_cosine(int(s)) for s in steps]
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1, momentum=0.9)
    one = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=1000)
    oc = []
    for _ in range(1000):
        oc.append(opt.param_groups[0]["lr"])
        opt.step()
        one.step()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(steps, wc)
    ax[0].set(title="Linear warmup + cosine decay", xlabel="step", ylabel="learning rate")
    ax[1].plot(np.arange(1000), oc)
    ax[1].set(title="One-cycle (OneCycleLR)", xlabel="step")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_initialization()
    example_2_loss_gradients()
    example_3_schedules()
    example_4_gradient_noise()
    example_5_batch_size()
    example_6_clipping()
    example_7_precision()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "learning-rate-schedules.png")
