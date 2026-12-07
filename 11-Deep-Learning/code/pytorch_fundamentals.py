"""Numbers quoted in 04-PyTorch-Fundamentals.md.

Run from this folder: python pytorch_fundamentals.py
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

torch.set_num_threads(1)


def pick_device(allow_accelerator: bool = False) -> torch.device:
    """The usual pattern; the examples pass allow_accelerator=False to stay CPU-only and exact."""
    if not allow_accelerator:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def example_1_tensors() -> None:
    """dtype defaults, memory sharing with numpy, views versus copies."""
    a_np = np.arange(6.0)
    t_shared = torch.from_numpy(a_np)  # shares memory, keeps float64
    t_copy = torch.tensor(a_np)  # copies
    a_np[0] = 100.0
    print(f"ex1 from_numpy sees the change: {t_shared[0].item()}, torch.tensor copy: {t_copy[0]}")
    print(f"ex1 dtypes: from numpy={t_shared.dtype}, torch default={torch.zeros(1).dtype}")
    assert t_shared[0].item() == 100.0 and t_copy[0].item() == 0.0
    assert t_shared.dtype == torch.float64 and torch.zeros(1).dtype == torch.float32

    m = torch.arange(6).reshape(2, 3)
    v = m.view(3, 2)
    v[0, 0] = -1
    t = m.t()
    try:
        t.view(6)
        view_ok = True
    except RuntimeError:
        view_ok = False
    print(
        f"ex1 view shares storage: m[0,0]={m[0, 0].item()}; "
        f"transpose contiguous={t.is_contiguous()}"
    )
    assert m[0, 0].item() == -1 and not t.is_contiguous() and not view_ok
    assert t.reshape(6).tolist() == [-1, 3, 1, 4, 2, 5], "reshape copies when it must"

    col, row = torch.ones(3, 1), torch.arange(4.0)
    print(f"ex1 broadcasting (3,1) + (4,) -> {tuple((col + row).shape)}")
    assert (col + row).shape == (3, 4)


def example_2_autograd() -> None:
    """Gradients accumulate; no_grad and detach stop tracking."""
    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + 3 * x
    y.backward()
    first = x.grad.item()
    y = x**2 + 3 * x
    y.backward()
    accumulated = x.grad.item()
    x.grad = None
    with torch.no_grad():
        z = x**2
    d = (x**2).detach()
    print(f"ex2 dy/dx at 2 = {first}; after a second backward without zeroing = {accumulated}")
    print(f"ex2 no_grad result requires_grad={z.requires_grad}, detach={d.requires_grad}")
    assert first == 7.0 and accumulated == 14.0
    assert not z.requires_grad and not d.requires_grad

    w = torch.tensor([1.0, -2.0], requires_grad=True)
    h = w * 3  # non-leaf
    loss = (h**2).sum()
    loss.backward()
    print(f"ex2 leaf grad={w.grad.tolist()}; w.is_leaf={w.is_leaf} h.is_leaf={h.is_leaf}")
    assert w.grad.tolist() == [18.0, -36.0] and w.is_leaf and not h.is_leaf


class BrokenMLP(nn.Module):
    """Layers kept in a plain Python list are invisible to .parameters()."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = [nn.Linear(64, 32), nn.Linear(32, 10)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[1](torch.relu(self.layers[0](x)))


class MLP(nn.Module):
    def __init__(self, d_in: int = 64, hidden: int = 128, n_out: int = 10, p: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def example_3_modules() -> None:
    broken = sum(p.numel() for p in BrokenMLP().parameters())
    fixed = sum(p.numel() for p in MLP().parameters())
    keys = list(MLP().state_dict().keys())
    print(f"ex3 BrokenMLP registered parameters={broken}; MLP parameters={fixed}")
    print(f"ex3 state_dict keys={keys}")
    assert broken == 0
    assert fixed == 64 * 128 + 128 + 128 * 10 + 10 == 9610
    assert keys == ["net.0.weight", "net.0.bias", "net.3.weight", "net.3.bias"]


class DigitsDataset(Dataset):
    """A map-style Dataset: __len__ and __getitem__ are all DataLoader needs."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X / 16.0, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


def datasets(seed: int = 0) -> tuple[DigitsDataset, DigitsDataset, DigitsDataset]:
    X, y = load_digits(return_X_y=True)
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest
    )
    return DigitsDataset(X_tr, y_tr), DigitsDataset(X_val, y_val), DigitsDataset(X_te, y_te)


def example_4_dataloader() -> None:
    train_ds, _, _ = datasets()
    loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    loader_drop = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True)
    sizes = [len(xb) for xb, _ in loader]
    first_a = next(
        iter(DataLoader(train_ds, 8, shuffle=True, generator=torch.Generator().manual_seed(0)))
    )[1]
    first_b = next(
        iter(DataLoader(train_ds, 8, shuffle=True, generator=torch.Generator().manual_seed(0)))
    )[1]
    print(
        f"ex4 n={len(train_ds)} batches={len(loader)} last batch={sizes[-1]} "
        f"drop_last={len(loader_drop)}"
    )
    print(f"ex4 seeded generator gives the same first batch: {torch.equal(first_a, first_b)}")
    assert len(train_ds) == 1257 and len(loader) == math.ceil(1257 / 64) == 20
    assert sizes[-1] == 1257 - 19 * 64 == 41 and len(loader_drop) == 19
    assert torch.equal(first_a, first_b)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total_loss += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


def train_model(seed: int, epochs: int = 30) -> tuple[nn.Module, list[float], float, float]:
    """The canonical loop: train mode, zero_grad, forward, loss, backward, step; then eval."""
    torch.manual_seed(seed)
    device = pick_device()
    train_ds, val_ds, test_ds = datasets()
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=256)
    test_loader = DataLoader(test_ds, batch_size=256)
    model = MLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    val_losses = []
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        val_losses.append(evaluate(model, val_loader, device)[0])
    _, val_acc = evaluate(model, val_loader, device)
    _, test_acc = evaluate(model, test_loader, device)
    return model, val_losses, val_acc, test_acc


def example_5_training_loop() -> None:
    model, val_losses, val_acc, test_acc = train_model(seed=0)
    device = next(model.parameters()).device
    print(
        f"ex5 device={device.type} val loss epoch 1={val_losses[0]:.3f} "
        f"epoch 30={val_losses[-1]:.3f}"
    )
    print(f"ex5 val acc={val_acc:.3f} test acc={test_acc:.3f}")
    assert val_losses[-1] < val_losses[0] / 5
    assert device.type == "cpu"
    assert abs(val_losses[0] - 1.50) < 0.02 and abs(val_losses[-1] - 0.08) < 0.01
    assert abs(test_acc - 0.98) < 0.01 and abs(val_acc - 0.97) < 0.01


def example_6_eval_mode() -> None:
    torch.manual_seed(0)
    model = MLP(p=0.5)
    x = torch.rand(4, 64)
    model.train()
    differ_train = not torch.equal(model(x), model(x))
    model.eval()
    with torch.no_grad():
        same_eval = torch.equal(model(x), model(x))
    print(f"ex6 train mode: two passes differ={differ_train}; eval mode: identical={same_eval}")
    assert differ_train and same_eval


def example_7_save_load() -> None:
    model, _, _, _ = train_model(seed=0, epochs=3)
    model.cpu().eval()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    size_kb = buf.tell() / 1024
    buf.seek(0)
    fresh = MLP()
    missing = fresh.load_state_dict(torch.load(buf, weights_only=True))
    fresh.eval()
    x = torch.rand(5, 64)
    with torch.no_grad():
        same = torch.equal(model(x), fresh(x))
    weights_kb = 9610 * 4 / 1024
    print(f"ex7 state_dict size={size_kb:.1f} KB, float32 weights alone={weights_kb:.1f} KB")
    print(f"ex7 reloaded outputs identical={same}, {missing}")
    assert same and not missing.missing_keys and not missing.unexpected_keys
    assert round(weights_kb, 1) == 37.5 and weights_kb < size_kb < weights_kb + 4


def example_8_reproducibility() -> None:
    _, a, _, _ = train_model(seed=1, epochs=3)
    _, b, _, _ = train_model(seed=1, epochs=3)
    _, c, _, _ = train_model(seed=2, epochs=3)
    print(f"ex8 seed 1 twice: {a[-1]:.6f} {b[-1]:.6f}; seed 2: {c[-1]:.6f}")
    assert a == b and a != c
    assert abs(a[-1] - 0.486) < 0.01 and abs(c[-1] - 0.497) < 0.01


if __name__ == "__main__":
    example_1_tensors()
    example_2_autograd()
    example_3_modules()
    example_4_dataloader()
    example_5_training_loop()
    example_6_eval_mode()
    example_7_save_load()
    example_8_reproducibility()
