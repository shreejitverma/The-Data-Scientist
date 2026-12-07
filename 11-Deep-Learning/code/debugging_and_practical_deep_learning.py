"""Numbers quoted in 12-Debugging-and-Practical-Deep-Learning.md.

Each example plants one classic bug or runs one sanity check on the digits data.
Run from this folder: python debugging_and_practical_deep_learning.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.datasets import load_digits, make_regression
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)


def digits():
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X / 16.0, y, test_size=0.3, random_state=0, stratify=y
    )
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return f(X_tr), f(X_te), torch.tensor(y_tr), torch.tensor(y_te)


def mlp(seed: int = 0, p: float = 0.0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(p), nn.Linear(128, 10))


def acc(model: nn.Module, X, y) -> float:
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def example_1_initial_loss() -> None:
    """At initialization, K-class cross-entropy should be close to log K."""
    X_tr, _, y_tr, _ = digits()
    model = mlp()
    with torch.no_grad():
        loss_default = nn.functional.cross_entropy(model(X_tr), y_tr).item()
        model[3].weight.mul_(30)
        loss_big = nn.functional.cross_entropy(model(X_tr), y_tr).item()
    print(
        f"ex1 log(10)={math.log(10):.3f}; initial loss default init={loss_default:.3f}; "
        f"last layer x30={loss_big:.3f}"
    )
    assert abs(loss_default - math.log(10)) < 0.1 and loss_big > 5
    assert abs(loss_default - 2.311) < 0.002 and abs(loss_big - 5.185) < 0.005


def train_steps(model, X, y, steps, lr=1e-3, loss_fn=None, opt_cls=torch.optim.Adam, seed=0):
    loss_fn = loss_fn or nn.functional.cross_entropy
    opt = opt_cls(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(X), (min(64, len(X)),), generator=g)
        opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def example_2_overfit_one_batch() -> None:
    X_tr, _, y_tr, _ = digits()
    Xb, yb = X_tr[:32], y_tr[:32]
    model = mlp()
    losses = train_steps(model, Xb, yb, steps=300, lr=3e-3)
    print(
        f"ex2 one batch of 32: loss step 0={losses[0]:.3f} step 300={losses[-1]:.5f} "
        f"train acc={acc(model, Xb, yb):.3f}"
    )
    assert losses[-1] < 1e-2 and acc(model, Xb, yb) == 1.0
    assert abs(losses[0] - 2.272) < 0.002 and abs(losses[-1] - 0.004) < 0.001


def example_3_double_softmax() -> None:
    """Softmax before CrossEntropyLoss: probabilities used as logits put a floor under the loss."""
    K = 10
    floor = math.log(1 + (K - 1) / math.e)
    X_tr, X_te, y_tr, y_te = digits()
    res = {}
    for name, wrap in [
        ("logits (correct)", lambda m: m),
        ("softmax then CE (bug)", lambda m: nn.Sequential(m, nn.Softmax(1))),
    ]:
        model = wrap(mlp())
        losses = train_steps(model, X_tr, y_tr, steps=1000)
        res[name] = (np.mean(losses[-50:]), acc(model, X_te, y_te))
        print(f"ex3 {name:22s} final train loss={res[name][0]:.3f} test acc={res[name][1]:.3f}")
    print(f"ex3 theoretical floor for the bug with K=10: log(1 + 9/e)={floor:.4f}")
    assert round(floor, 4) == 1.4612
    assert res["softmax then CE (bug)"][0] > floor and res["logits (correct)"][0] < 0.1
    ok_loss, ok_acc = res["logits (correct)"]
    bug_loss, bug_acc = res["softmax then CE (bug)"]
    assert ok_acc - bug_acc < 0.03, "the bug costs little accuracy"
    assert abs(ok_loss - 0.06) < 0.01 and abs(ok_acc - 0.98) < 0.01
    assert abs(bug_loss - 1.49) < 0.01 and abs(bug_acc - 0.97) < 0.01


def example_4_broadcasting() -> None:
    """Predictions of shape (N, 1) against targets of shape (N,) broadcast to an (N, N) loss."""
    X, y = make_regression(n_samples=1000, n_features=10, noise=10.0, random_state=0)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32)  # shape (N,)
    res = {}
    for name, loss_fn in [
        ("pred.squeeze(-1) vs y", lambda p, t: ((p.squeeze(-1) - t) ** 2).mean()),
        ("pred (N,1) vs y (N,)", lambda p, t: ((p - t) ** 2).mean()),
    ]:
        torch.manual_seed(0)
        model = nn.Linear(10, 1)
        train_steps(model, X, y, steps=1500, lr=1e-2, loss_fn=loss_fn)
        with torch.no_grad():
            pred = model(X).squeeze(-1)
            r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res[name] = r2.item()
        print(f"ex4 {name:22s} R^2={r2:.3f}")
    with torch.no_grad():
        shape = tuple((torch.zeros(64, 1) - torch.zeros(64)).shape)
    print(f"ex4 the buggy subtraction has shape {shape}")
    assert shape == (64, 64)
    assert res["pred.squeeze(-1) vs y"] > 0.95 and abs(res["pred (N,1) vs y (N,)"]) < 0.05
    assert abs(res["pred.squeeze(-1) vs y"] - 0.995) < 0.003
    assert abs(res["pred (N,1) vs y (N,)"] - 0.01) < 0.01


def example_5_forgot_eval() -> None:
    X_tr, X_te, y_tr, y_te = digits()
    model = mlp(p=0.5)
    train_steps(model, X_tr, y_tr, steps=1500)
    model.train()
    noisy = [acc(model, X_te, y_te) for _ in range(5)]
    model.eval()
    clean = acc(model, X_te, y_te)
    print(
        f"ex5 test acc in train mode over 5 calls={[round(a, 3) for a in noisy]}; "
        f"in eval mode={clean:.3f}"
    )
    assert max(noisy) < clean and len(set(noisy)) > 1
    # Trained accuracies can shift across platforms, so check the range the note quotes.
    assert 0.94 < min(noisy) and max(noisy) < 0.98 and abs(clean - 0.98) < 0.01


def example_6_learning_rate() -> None:
    X_tr, _, y_tr, _ = digits()
    res = {}
    for lr in (1e-5, 1e-3, 1e-1, 1.0):
        losses = train_steps(mlp(), X_tr, y_tr, steps=300, lr=lr)
        res[lr] = np.mean(losses[-20:])
        print(f"ex6 Adam lr={lr:g}: mean loss over last 20 of 300 steps={res[lr]:.3f}")
    assert res[1e-3] < 0.3 < res[1e-5] and res[1.0] > res[1e-3] * 3
    assert res[1e-1] < res[1e-3], "on this easy problem the larger good rate trains fastest"
    assert abs(res[1e-5] - 2.28) < 0.01 and abs(res[1e-3] - 0.21) < 0.02
    # The lr=0.1 and lr=1 runs are the most sensitive to float rounding: over seeds 0 to 29 on
    # macOS arm64 they span 0.007 to 0.129 and 2.04 to 2.39, so assert those ranges.
    assert res[1e-1] < 0.15 and 2.0 < res[1.0] < 2.6


def example_7_random_labels() -> None:
    """A model can memorize random labels; only held-out data reveals there is no signal."""
    X_tr, X_te, y_tr, y_te = digits()
    g = torch.Generator().manual_seed(0)
    y_rand = y_tr[torch.randperm(len(y_tr), generator=g)]
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 10))
    train_steps(model, X_tr, y_rand, steps=3000, lr=3e-3)
    tr, te = acc(model, X_tr, y_rand), acc(model, X_te, y_te)
    print(f"ex7 shuffled labels: train acc={tr:.3f} test acc={te:.3f} (chance 0.100)")
    assert tr > 0.99 and te < 0.15
    assert abs(te - 0.12) < 0.02


def example_8_seed_variance() -> None:
    X_tr, X_te, y_tr, y_te = digits()
    accs = []
    for seed in range(5):
        model = mlp(seed=seed)
        train_steps(model, X_tr, y_tr, steps=400, lr=1e-3, seed=seed)
        accs.append(acc(model, X_te, y_te))
    a = np.array(accs)
    print(
        f"ex8 test acc over 5 seeds={np.round(a, 3).tolist()} mean={a.mean():.3f} "
        f"std={a.std(ddof=1):.3f} range={a.max() - a.min():.3f}"
    )
    assert a.max() - a.min() > 0.005
    # Trained accuracies can shift across platforms, so check the summary the note quotes.
    assert 0.94 < a.min() and a.max() < 0.98 and abs(a.mean() - 0.96) < 0.01
    assert abs(a.std(ddof=1) - 0.005) < 0.003 and abs(a.max() - a.min() - 0.015) < 0.006


if __name__ == "__main__":
    example_1_initial_loss()
    example_2_overfit_one_batch()
    example_3_double_softmax()
    example_4_broadcasting()
    example_5_forgot_eval()
    example_6_learning_rate()
    example_7_random_labels()
    example_8_seed_variance()
