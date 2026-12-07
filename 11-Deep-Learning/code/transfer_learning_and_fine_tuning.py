"""Numbers quoted in 08-Transfer-Learning-and-Fine-Tuning.md.

The digits are split in half by image. Source task: the 10-class digit label on one half.
Target task: a new label, the digit modulo 3, on the other half, with only 10 labeled images
per target class. Run from this folder: python transfer_learning_and_fine_tuning.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.set_num_threads(1)

N_SRC, N_TGT = 10, 3


def split_data(seed: int = 0, per_class: int = 10):
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X / 16.0, dtype=torch.float32)
    y = torch.tensor(y)
    rng = np.random.default_rng(seed)
    perm = torch.tensor(rng.permutation(len(X)))
    src, tgt = perm[: len(X) // 2], perm[len(X) // 2 :]
    y_tgt = y[tgt] % 3
    train_idx = []
    for c in range(N_TGT):
        members = (y_tgt == c).nonzero().flatten().numpy()
        train_idx += rng.permutation(members)[:per_class].tolist()
    is_train = torch.zeros(len(tgt), dtype=torch.bool)
    is_train[train_idx] = True
    return (
        (X[src], y[src]),
        (X[tgt][is_train], y_tgt[is_train]),
        (X[tgt][~is_train], y_tgt[~is_train]),
    )


class Net(nn.Module):
    def __init__(self, n_out: int = N_SRC) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.head = nn.Linear(256, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def train(model: nn.Module, X, y, param_groups, steps: int, seed: int = 0) -> nn.Module:
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (min(64, len(X)),), generator=g)
        opt.zero_grad()
        nn.functional.cross_entropy(model(X[idx]), y[idx]).backward()
        opt.step()
    return model


def accuracy(model: nn.Module, X, y) -> float:
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _pretrain(Xs, ys) -> Net:
    torch.manual_seed(0)
    model = Net()
    return train(model, Xs, ys, [{"params": model.parameters(), "lr": 1e-3}], steps=1500)


def fresh_head(model: Net) -> Net:
    torch.manual_seed(1)
    model.head = nn.Linear(256, N_TGT)
    return model


def example_1_strategies() -> dict[str, float]:
    (Xs, ys), (Xt, yt), (Xe, ye) = split_data()
    source = _pretrain(Xs, ys)
    print(f"ex1 source task: {len(Xs)} images, train accuracy={accuracy(source, Xs, ys):.3f}")
    print(f"ex1 target: {len(Xt)} labeled training images, {len(Xe)} test images")
    assert (len(Xs), len(Xt), len(Xe)) == (898, 30, 869)
    state = {k: v.clone() for k, v in source.state_dict().items()}

    def from_source() -> Net:
        m = Net()
        m.load_state_dict(state)
        return fresh_head(m)

    res = {}
    torch.manual_seed(1)
    m = Net(N_TGT)
    train(m, Xt, yt, [{"params": m.parameters(), "lr": 1e-3}], steps=300)
    res["from scratch"] = (accuracy(m, Xe, ye), trainable(m))

    m = from_source()
    for p in m.backbone.parameters():
        p.requires_grad_(False)
    train(m, Xt, yt, [{"params": m.head.parameters(), "lr": 1e-3}], steps=300)
    res["feature extraction (frozen backbone)"] = (accuracy(m, Xe, ye), trainable(m))

    m = from_source()
    train(m, Xt, yt, [{"params": m.parameters(), "lr": 1e-3}], steps=300)
    res["full fine-tuning, one lr"] = (accuracy(m, Xe, ye), trainable(m))

    m = from_source()
    groups = [
        {"params": m.backbone[0].parameters(), "lr": 1e-5},
        {"params": m.backbone[2].parameters(), "lr": 1e-4},
        {"params": m.head.parameters(), "lr": 1e-3},
    ]
    train(m, Xt, yt, groups, steps=300)
    res["discriminative lrs (1e-5, 1e-4, 1e-3)"] = (accuracy(m, Xe, ye), trainable(m))

    for name, (acc, n) in res.items():
        print(f"ex1 {name:40s} trainable={n:6,d} target test acc={acc:.3f}")
    scratch = res["from scratch"][0]
    assert all(0.04 < v[0] - scratch < 0.07 for k, v in res.items() if k != "from scratch")
    assert res["feature extraction (frozen backbone)"][1] == 256 * 3 + 3 == 771
    assert res["from scratch"][1] == 83_203 and 771 / 83_203 < 0.01
    full, disc = res["full fine-tuning, one lr"][0], res["discriminative lrs (1e-5, 1e-4, 1e-3)"][0]
    assert abs(disc - full) < 0.015
    # Trained accuracies move by a few test images across platforms (0.890 vs 0.888).
    ref = [0.830, 0.884, 0.881, 0.890]
    assert all(abs(v[0] - r) < 0.02 for v, r in zip(res.values(), ref, strict=True))
    return {k: v[0] for k, v in res.items()}


class LoRALinear(nn.Module):
    """y = x W^T + b + (alpha / r) x A^T B^T, with W and b frozen."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # zero: starts as identity
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def merged(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
            out.bias.copy_(self.base.bias)
        return out


def example_2_lora(strategies: dict[str, float]) -> float:
    (Xs, ys), (Xt, yt), (Xe, ye) = split_data()
    source = _pretrain(Xs, ys)
    m = fresh_head(source)
    m.backbone[0] = LoRALinear(m.backbone[0], r=4)
    m.backbone[2] = LoRALinear(m.backbone[2], r=4)
    with torch.no_grad():
        start_same = torch.allclose(
            m.backbone(Xe),
            nn.Sequential(m.backbone[0].base, nn.ReLU(), m.backbone[2].base, nn.ReLU())(Xe),
        )
    n_train, n_total = trainable(m), sum(p.numel() for p in m.parameters())
    params = [p for p in m.parameters() if p.requires_grad]
    torch.manual_seed(2)
    train(m, Xt, yt, [{"params": params, "lr": 3e-3}], steps=300)
    acc = accuracy(m, Xe, ye)

    lora = m.backbone[2]
    delta = lora.scale * lora.B @ lora.A
    rank = torch.linalg.matrix_rank(delta).item()
    merged = lora.merged()
    x = torch.randn(10, 256)
    with torch.no_grad():
        merge_err = (merged(x) - lora(x)).abs().max().item()
    full_weights = 256 * 256
    full_layer = full_weights + 256
    print(f"ex2 LoRA r=4: output unchanged at start={start_same}")
    print(f"ex2 trainable={n_train:,} of {n_total:,} parameters ({n_train / n_total:.1%})")
    print(f"ex2 256x256 layer: full update {full_weights:,} weights ({full_layer:,} with biases) "
          f"vs LoRA {4 * (256 + 256):,}")  # fmt: skip
    print(f"ex2 rank of learned update={rank}; merged-weight max error={merge_err:.1e}")
    print(f"ex2 target test acc with LoRA={acc:.3f}")
    assert start_same and rank == 4 and merge_err < 1e-5
    assert n_total == 86_531 and abs(acc - 0.846) < 0.02
    assert acc < strategies["feature extraction (frozen backbone)"] - 0.02
    big_full, big_lora = 4096 * 4096, 8 * (4096 + 4096)
    print(
        f"ex2 4096x4096 layer at r=8: full={big_full:,} LoRA={big_lora:,} "
        f"ratio={big_full // big_lora}"
    )
    assert big_lora == 65_536 and big_full // big_lora == 256
    assert n_train == 4 * (64 + 256) + 4 * (256 + 256) + 771 == 4099
    assert f"{n_train / n_total:.1%}" == "4.7%" and (full_weights, full_layer) == (65_536, 65_792)
    assert 4 * (256 + 256) == 2048
    return acc


def example_4_negative_transfer() -> None:
    """Source digits 0-4, target digits 5-9 (10 labels each): the 0-4 features do not transfer."""
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X / 16.0, dtype=torch.float32)
    y = torch.tensor(y)
    rng = np.random.default_rng(0)
    src = (y < 5).nonzero().flatten()
    tr, te = [], []
    for c in range(5, 10):
        idx = rng.permutation((y == c).nonzero().flatten().numpy())
        tr += idx[:10].tolist()
        te += idx[10:].tolist()
    tr, te = torch.tensor(tr), torch.tensor(te)
    torch.manual_seed(0)
    source = Net(5)
    train(source, X[src], y[src], [{"params": source.parameters(), "lr": 1e-3}], steps=1500)
    torch.manual_seed(1)
    scratch = Net(5)
    train(scratch, X[tr], y[tr] - 5, [{"params": scratch.parameters(), "lr": 1e-3}], steps=300)
    torch.manual_seed(1)
    source.head = nn.Linear(256, 5)
    for p in source.backbone.parameters():
        p.requires_grad_(False)
    train(source, X[tr], y[tr] - 5, [{"params": source.head.parameters(), "lr": 1e-3}], steps=300)
    a_scratch, a_frozen = accuracy(scratch, X[te], y[te] - 5), accuracy(source, X[te], y[te] - 5)
    print(
        f"ex4 source 0-4, target 5-9: from scratch={a_scratch:.3f} "
        f"frozen 0-4 features={a_frozen:.3f}"
    )
    assert a_frozen < a_scratch - 0.2
    assert abs(a_scratch - 0.93) < 0.02 and abs(a_frozen - 0.67) < 0.03


def example_3_domain_shift() -> None:
    """A digits model meets inverted images (1 - x): accuracy collapses; 50 labels repair it."""
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X / 16.0, dtype=torch.float32)
    y = torch.tensor(y)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    tr, te = perm[:1200], perm[1200:]
    torch.manual_seed(0)
    model = Net(10)
    train(model, X[tr], y[tr], [{"params": model.parameters(), "lr": 1e-3}], steps=1500)
    inv = 1 - X
    acc_src = accuracy(model, X[te], y[te])
    acc_shift = accuracy(model, inv[te], y[te])
    few = tr[:50]
    train(model, inv[few], y[few], [{"params": model.parameters(), "lr": 1e-3}], steps=300)
    acc_ft = accuracy(model, inv[te], y[te])
    acc_src_after = accuracy(model, X[te], y[te])
    print(f"ex3 test acc on source domain={acc_src:.3f}; on inverted images={acc_shift:.3f}")
    print(
        f"ex3 after fine-tuning on 50 inverted images: inverted={acc_ft:.3f} "
        f"original={acc_src_after:.3f}"
    )
    assert acc_shift < 0.01 and acc_ft > acc_shift + 0.3
    assert acc_src_after < acc_src - 0.3, "forgetting: the source domain gets worse"
    assert (len(tr), len(te)) == (1200, 597) and abs(acc_src - 0.97) < 0.02
    assert abs(acc_ft - 0.68) < 0.03 and abs(acc_src_after - 0.28) < 0.03


if __name__ == "__main__":
    strategies = example_1_strategies()
    example_2_lora(strategies)
    example_3_domain_shift()
    example_4_negative_transfer()
