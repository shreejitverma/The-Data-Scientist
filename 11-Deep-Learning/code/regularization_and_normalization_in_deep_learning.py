"""Numbers quoted in 03-Regularization-and-Normalization-in-Deep-Learning.md.

Run from this folder: python regularization_and_normalization_in_deep_learning.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)


def example_1_adam_l2_vs_adamw() -> None:
    """Under Adam, an L2 term is divided by sqrt(v): weights with big gradients barely decay."""
    lr, lam, steps = 1e-3, 0.1, 2000
    noise_scale = torch.tensor([0.001, 10.0])  # pure-noise data gradients, small and large
    out = {}
    for name in ("Adam + L2", "AdamW"):
        w = nn.Parameter(torch.ones(2))
        opt = (
            torch.optim.Adam([w], lr=lr, weight_decay=lam)  # L2: adds lam * w to the gradient
            if name == "Adam + L2"
            else torch.optim.AdamW([w], lr=lr, weight_decay=lam)  # decoupled: w -= lr * lam * w
        )
        g = torch.Generator().manual_seed(0)
        for _ in range(steps):
            opt.zero_grad()
            w.grad = torch.randn(2, generator=g) * noise_scale
            opt.step()
        out[name] = w.detach().clone()
        print(f"ex1 {name:9s} after {steps} steps: quiet weight={w[0]:.3f} noisy weight={w[1]:.3f}")
    expected = (1 - lr * lam) ** steps
    print(f"ex1 decoupled decay factor (1 - lr*lam)^steps={expected:.3f}")
    assert abs(out["Adam + L2"][0]) < 0.05, "quiet weight: L2 gradient dominates, shrinks fast"
    assert out["Adam + L2"][1] > 0.95, "noisy weight: decay divided by sqrt(v) ~ 10"
    assert abs(out["AdamW"][0] - expected) < 0.06
    assert round(expected, 3) == 0.819
    assert abs(out["AdamW"][1] - expected) < 0.06
    assert np.allclose(out["Adam + L2"], [0.020, 0.969], atol=0.002)
    assert np.allclose(out["AdamW"], [0.778, 0.811], atol=0.002)


def example_2_dropout() -> None:
    """Inverted dropout keeps the expected activation; eval mode is the identity."""
    torch.manual_seed(0)
    drop = nn.Dropout(p=0.5)
    x = torch.ones(1_000_000)
    y = drop(x)
    kept = (y > 0).float().mean().item()
    values = sorted(set(y.unique().tolist()))
    drop.eval()
    y_eval = drop(x)
    print(f"ex2 train: kept fraction={kept:.4f} values={values} mean={y.mean():.4f}")
    print(f"ex2 eval: identical to input={torch.equal(y_eval, x)}")
    assert values == [0.0, 2.0] and abs(y.mean().item() - 1) < 0.005 and abs(kept - 0.5) < 0.002
    assert torch.equal(y_eval, x)


def small_digits(n_train: int = 300, label_noise: float = 0.0, seed: int = 0):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, train_size=n_train, random_state=seed, stratify=y
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest
    )
    rng = np.random.default_rng(seed)
    flip = rng.random(len(y_tr)) < label_noise
    y_tr = np.where(flip, rng.integers(0, 10, len(y_tr)), y_tr)
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    i = lambda a: torch.tensor(a, dtype=torch.long)  # noqa: E731
    return f(X_tr), f(X_val), f(X_te), i(y_tr), i(y_val), i(y_te)


def big_mlp(dropout: float = 0.0) -> nn.Module:
    return nn.Sequential(
        nn.Linear(64, 512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, 10),
    )


def fit(dropout: float, wd: float, epochs: int = 300, seed: int = 0) -> dict:
    X_tr, X_val, X_te, y_tr, y_val, y_te = small_digits(label_noise=0.2)
    torch.manual_seed(seed)
    model = big_mlp(dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    best = (math.inf, 0, 0.0)
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss_fn(model(X_tr), y_tr).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
            if val_loss < best[0]:
                test_acc = (model(X_te).argmax(1) == y_te).float().mean().item()
                best = (val_loss, epoch, test_acc)
    with torch.no_grad():
        final_test = (model(X_te).argmax(1) == y_te).float().mean().item()
        train_acc = (model(X_tr).argmax(1) == y_tr).float().mean().item()
    return {"final": final_test, "train": train_acc, "best_epoch": best[1], "early": best[2]}


def example_3_regularizers() -> None:
    """300 training digits, 20 percent of labels randomized; an over-sized MLP."""
    _, X_val, X_te, _, _, _ = small_digits(label_noise=0.2)
    n_params = sum(p.numel() for p in big_mlp().parameters())
    print(f"ex3 parameters={n_params} validation={len(X_val)} test={len(X_te)}")
    assert n_params == 301_066 and (len(X_val), len(X_te)) == (748, 749)
    rows = {
        "none": fit(0.0, 0.0),
        "dropout 0.5": fit(0.5, 0.0),
        "weight decay 1.0": fit(0.0, 1.0),
    }
    for name, r in rows.items():
        print(
            f"ex3 {name:17s} train acc={r['train']:.3f} final test={r['final']:.3f} "
            f"early-stop test={r['early']:.3f} (best epoch {r['best_epoch']})"
        )
    none = rows["none"]
    assert all(r["train"] > 0.995 for r in rows.values()), "memorizes the noisy labels"
    assert none["early"] > none["final"] + 0.03, "early stopping beats training to the end"
    assert rows["dropout 0.5"]["final"] > none["final"]
    assert rows["weight decay 1.0"]["final"] > none["final"]
    assert abs(none["early"] - none["final"] - 0.13) < 0.03
    want = {
        "none": (0.78, 0.91, 26),
        "dropout 0.5": (0.85, 0.92, 90),
        "weight decay 1.0": (0.79, 0.91, 26),
    }
    for name, (final, early, epoch) in want.items():
        r = rows[name]
        assert abs(r["final"] - final) < 0.02 and abs(r["early"] - early) < 0.02, (name, r)
        assert abs(r["best_epoch"] - epoch) <= 0.1 * epoch + 3, (name, r)


def example_4_batchnorm_vs_layernorm() -> None:
    """BN normalizes each feature across the batch; LN normalizes each sample across features."""
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0], [0.0, 1.0, 5.0], [2.0, 2.0, 2.5]])
    bn, ln = nn.BatchNorm1d(3, affine=False), nn.LayerNorm(3, elementwise_affine=False)
    yb, yl = bn(x), ln(x)
    print(f"ex4 BN column means={yb.mean(0).abs().max():.1e} row means={yb.mean(1).tolist()}")
    print(f"ex4 LN row means={yl.mean(1).abs().max():.1e}")
    assert yb.mean(0).abs().max() < 1e-6 and yl.mean(1).abs().max() < 1e-6
    assert yb.mean(1).abs().max() > 0.1, "BN does not center each sample"
    row_means = torch.tensor([-0.550, 1.592, -0.640, -0.402])
    assert torch.allclose(yb.mean(1), row_means, atol=1e-3)

    # BN output for a sample depends on its batch-mates; LN does not.
    other_batch = torch.cat(
        [x[:1], 10 * torch.randn(3, 3, generator=torch.Generator().manual_seed(0))]
    )
    bn_shift = (bn(other_batch)[0] - yb[0]).abs().max().item()
    ln_shift = (ln(other_batch)[0] - yl[0]).abs().max().item()
    print(f"ex4 change in sample 0 when batch-mates change: BN={bn_shift:.3f} LN={ln_shift:.1e}")
    assert abs(bn_shift - 2.178) < 1e-3 and ln_shift < 1e-6

    try:
        bn(x[:1])
        single_ok = True
    except ValueError as err:
        single_ok = False
        print(f"ex4 BatchNorm1d on a batch of 1 in train mode raises: {str(err)[:60]}")
    assert not single_ok
    image = torch.randn(1, 3, 4, 4, generator=torch.Generator().manual_seed(1))
    y_img = nn.BatchNorm2d(3, affine=False)(image)
    per_image = (image - image.mean((0, 2, 3), keepdim=True)) / torch.sqrt(
        image.var((0, 2, 3), unbiased=False, keepdim=True) + 1e-5
    )
    print(f"ex4 BatchNorm2d on one image in train mode runs; output shape={tuple(y_img.shape)}")
    assert torch.allclose(y_img, per_image, atol=1e-5)

    bn.eval()
    run_mean = bn.running_mean.tolist()
    print(f"ex4 BN running mean after 2 training batches={[round(v, 3) for v in run_mean]}")
    assert torch.allclose(bn(x[:1]), (x[:1] - bn.running_mean) / torch.sqrt(bn.running_var + 1e-5))


def example_5_label_smoothing() -> None:
    """With smoothing eps the loss is minimized at a finite gap log((1 - eps + eps/K) / (eps/K))."""
    K, eps = 10, 0.1
    on, off = 1 - eps + eps / K, eps / K
    gap = math.log(on / off)
    entropy = -(on * math.log(on) + (K - 1) * off * math.log(off))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=eps)
    target = torch.tensor([0])

    def loss_at(g: float) -> float:
        logits = torch.zeros(1, K)
        logits[0, 0] = g
        return loss_fn(logits, target).item()

    grid = np.linspace(0, 15, 1501)
    best_gap = grid[int(np.argmin([loss_at(g) for g in grid]))]
    print(f"ex5 smoothed target: true class={on:.2f} others={off:.2f}")
    print(f"ex5 optimal logit gap={gap:.3f} (grid search {best_gap:.2f}), min loss={entropy:.3f}")
    print(f"ex5 loss at gap 15 (overconfident)={loss_at(15):.3f}")
    assert round(on, 2) == 0.91 and round(off, 2) == 0.01
    assert round(gap, 3) == 4.511 and abs(best_gap - gap) < 0.01
    assert abs(loss_at(gap) - entropy) < 1e-6 and round(entropy, 3) == 0.500
    assert abs(loss_at(15) - 1.350) < 1e-4


def shift(X: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Randomly translate each 8x8 image by up to one pixel (zero padding)."""
    imgs = X.view(-1, 1, 8, 8)
    padded = nn.functional.pad(imgs, (1, 1, 1, 1))
    dx = torch.randint(0, 3, (len(X),), generator=g)
    dy = torch.randint(0, 3, (len(X),), generator=g)
    out = torch.stack([padded[i, :, dy[i] : dy[i] + 8, dx[i] : dx[i] + 8] for i in range(len(X))])
    return out.view(-1, 64)


def example_6_augmentation() -> None:
    """Random one-pixel shifts on 300 training digits, tested on shifted test digits."""
    X_tr, _, X_te, y_tr, _, y_te = small_digits(label_noise=0.0)
    X_te_shift = shift(X_te, torch.Generator().manual_seed(123))
    res = {}
    for augment in (False, True):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(0)
        for _ in range(400):
            xb = shift(X_tr, g) if augment else X_tr
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), y_tr).backward()
            opt.step()
        with torch.no_grad():
            res[augment] = (
                (model(X_te).argmax(1) == y_te).float().mean().item(),
                (model(X_te_shift).argmax(1) == y_te).float().mean().item(),
            )
        print(
            f"ex6 augment={augment!s:5s} test acc={res[augment][0]:.3f} "
            f"shifted test acc={res[augment][1]:.3f}"
        )
    assert res[True][1] > res[False][1] + 0.1, "augmentation buys robustness to shifts"
    assert abs(res[False][0] - 0.94) < 0.02 and abs(res[False][1] - 0.41) < 0.02
    assert abs(res[True][0] - 0.91) < 0.02 and abs(res[True][1] - 0.87) < 0.02


if __name__ == "__main__":
    example_1_adam_l2_vs_adamw()
    example_2_dropout()
    example_3_regularizers()
    example_4_batchnorm_vs_layernorm()
    example_5_label_smoothing()
    example_6_augmentation()
