"""Numbers quoted in 03-Image-Classification-with-CNNs.md.

Run from this folder: python image_classification_with_cnns.py

Data: scikit-learn's 8x8 handwritten digits (1,797 images), small enough to train CNNs on a CPU
in seconds. The same protocol (splits, baselines, augmentation, transfer, error analysis) is what
you run on real image datasets with pretrained backbones.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)  # single-threaded kernels: reproducible numbers per platform

# Trained-model metrics differ across platforms (macOS arm64 vs Linux x86_64 move them by up to
# about 0.015, and the augmented CNN's test errors from 7 to 2), so values are checked within a
# tolerance and the lessons are asserted as orderings and gaps.


def near(got: float, ref: float, tol: float) -> bool:
    return abs(got - ref) < tol


def data():
    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)  # 0..16 -> 0..1
    y = d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=0
    )
    return X_tr, X_va, X_te, y_tr, y_va, y_te


class CNN(nn.Module):
    def __init__(self, n_out: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # global average pooling -> 64 features
            nn.Flatten(),
        )
        self.head = nn.Linear(64, n_out)

    def forward(self, x):
        return self.head(self.features(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def shift(x: torch.Tensor, dr: int, dc: int) -> torch.Tensor:
    """Translate a batch of N x 1 x 8 x 8 images, filling with zeros (the digits' background)."""
    out = torch.zeros_like(x)
    r_src = slice(max(0, -dr), 8 - max(0, dr))
    r_dst = slice(max(0, dr), 8 - max(0, -dr))
    c_src = slice(max(0, -dc), 8 - max(0, dc))
    c_dst = slice(max(0, dc), 8 - max(0, -dc))
    out[..., r_dst, c_dst] = x[..., r_src, c_src]
    return out


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random translation by up to 1 pixel in each direction, per image (vectorized)."""
    padded = nn.functional.pad(x, (1, 1, 1, 1))
    moves = torch.randint(-1, 2, (len(x), 2), generator=g)
    out = torch.empty_like(x)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            sel = (moves[:, 0] == dr) & (moves[:, 1] == dc)
            out[sel] = padded[sel, :, 1 - dr : 9 - dr, 1 - dc : 9 - dc]
    return out


def build(cls, seed: int = 0, **kwargs) -> nn.Module:
    """Construct a model with its weight initialization fixed by the seed."""
    torch.manual_seed(seed)
    return cls(**kwargs)


def fit(model, X, y, epochs=30, lr=3e-3, aug=False, seed=0, params=None, bs=32):
    g = torch.Generator().manual_seed(seed)
    X, y = torch.tensor(X).unsqueeze(1), torch.tensor(y)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for k in range(0, len(X), bs):
            idx = perm[k : k + bs]
            xb = augment(X[idx], g) if aug else X[idx]
            loss = nn.functional.cross_entropy(model(xb), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def predict(model, X, dr=0, dc=0) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = shift(torch.tensor(X).unsqueeze(1), dr, dc)
        return model(x).argmax(1).numpy()


def shifted_acc(model, X, y) -> float:
    """Mean accuracy over the 8 one-pixel translations of the test set."""
    moves = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    return float(np.mean([(predict(model, X, a, b) == y).mean() for a, b in moves]))


def example_1_models() -> CNN:
    X_tr, X_va, X_te, y_tr, y_va, y_te = data()
    print(f"ex1 train={len(X_tr)} val={len(X_va)} test={len(X_te)}")
    lr = LogisticRegression(max_iter=5000, C=1.0).fit(X_tr.reshape(len(X_tr), -1), y_tr)
    acc_lr = lr.score(X_te.reshape(len(X_te), -1), y_te)

    def lr_shift(a, b):
        xs = shift(torch.tensor(X_te).unsqueeze(1), a, b).reshape(len(X_te), -1).numpy()
        return lr.score(xs, y_te)

    moves = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    acc_lr_s = float(np.mean([lr_shift(a, b) for a, b in moves]))
    results = {"logistic regression": (acc_lr, acc_lr_s)}
    models = {
        "MLP": fit(build(MLP), X_tr, y_tr),
        "CNN": fit(build(CNN), X_tr, y_tr),
        "CNN + shift augmentation": fit(build(CNN), X_tr, y_tr, aug=True),
    }
    for name, m in models.items():
        results[name] = ((predict(m, X_te) == y_te).mean(), shifted_acc(m, X_te, y_te))
    for name, (a, s) in results.items():
        print(f"ex1 {name:26s} test acc={a:.3f} acc on 1-pixel-shifted test={s:.3f}")
    n_params = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    print(f"ex1 parameters: MLP={n_params['MLP']:,} CNN={n_params['CNN']:,}")
    n_lr = lr.coef_.size + lr.intercept_.size
    print(f"ex1 logistic regression parameters={n_lr}")
    assert (len(X_tr), len(X_va), len(X_te)) == (1077, 360, 360) and n_lr == 650
    assert n_params == {"MLP": 9610, "CNN": 23946, "CNN + shift augmentation": 23946}
    ref = {  # (clean, shifted) as quoted in the note, with tolerance
        "logistic regression": (0.96, 0.30, 0.01),
        "MLP": (0.98, 0.33, 0.02),
        "CNN": (0.98, 0.63, 0.03),
        "CNN + shift augmentation": (0.98, 0.97, 0.04),
    }
    for k, (clean, shifted, tol) in ref.items():
        assert near(results[k][0], clean, tol) and near(results[k][1], shifted, tol), (k, results)
    clean = [a for a, _ in results.values()]
    sh = {k: b for k, (_, b) in results.items()}
    assert max(clean) - min(clean) < 0.05  # clean accuracy does not separate the models
    assert max(sh["logistic regression"], sh["MLP"]) < 0.4  # pixel models collapse
    assert sh["CNN"] - sh["MLP"] > 0.2 and sh["CNN + shift augmentation"] - sh["CNN"] > 0.25
    return models["CNN + shift augmentation"], X_te, y_te


def example_2_small_data() -> None:
    """Augmentation with scarce labels: clean accuracy versus robustness to shifts."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = data()
    small = np.concatenate([np.where(y_tr == c)[0][:10] for c in range(10)])  # 10 per class
    Xs, ys = X_tr[small], y_tr[small]
    res = {}
    for aug in (False, True):
        clean, shifted = [], []
        for s in range(3):
            m = fit(build(CNN, s), Xs, ys, epochs=100, aug=aug, seed=s)
            clean.append((predict(m, X_te) == y_te).mean())
            shifted.append(shifted_acc(m, X_te, y_te))
        res[aug] = (float(np.mean(clean)), float(np.std(clean)), float(np.mean(shifted)))
        print(
            f"ex2 100 images, aug={aug}: clean acc={res[aug][0]:.3f} (sd {res[aug][1]:.3f}) "
            f"shifted acc={res[aug][2]:.3f}"
        )
    assert near(res[False][0], 0.91, 0.03) and near(res[False][2], 0.57, 0.03), res
    assert near(res[True][0], 0.86, 0.03) and near(res[True][2], 0.82, 0.03), res
    assert all(0.015 < v[1] < 0.06 for v in res.values())  # seed-to-seed sd about 0.03 to 0.04
    assert res[False][0] - res[True][0] > 0.015  # augmentation costs clean accuracy here
    assert res[True][2] - res[False][2] > 0.15  # and buys a lot of shift robustness


def example_3_transfer() -> None:
    """Pretrain on digits 0-4 (many labels); learn digits 5-9 from 5 labels per class.

    The learning rate of each strategy is chosen on the validation split, never on the test split.
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = data()
    src = y_tr < 5
    base = fit(build(CNN, n_out=5), X_tr[src], y_tr[src], epochs=30, aug=True)
    tgt = np.concatenate([np.where(y_tr == c)[0][:5] for c in range(5, 10)])
    Xt, yt = X_tr[tgt], y_tr[tgt] - 5
    va, te = y_va >= 5, y_te >= 5
    res = {}
    for name in ("from scratch", "frozen features + new head", "fine-tune all layers"):
        best = None
        for lr in (3e-3, 1e-2):
            va_acc, te_acc = [], []
            for s in range(3):
                m = build(CNN, s, n_out=5)
                if name != "from scratch":
                    m.features.load_state_dict(base.features.state_dict())
                params = m.head.parameters() if name.startswith("frozen") else m.parameters()
                fit(m, Xt, yt, epochs=40, lr=lr, seed=s, params=list(params), bs=5)
                va_acc.append((predict(m, X_va[va]) == y_va[va] - 5).mean())
                te_acc.append((predict(m, X_te[te]) == y_te[te] - 5).mean())
            cand = (float(np.mean(va_acc)), lr, float(np.mean(te_acc)), float(np.std(te_acc)))
            best = max(best, cand) if best else cand
        res[name] = best
        print(
            f"ex3 {name:28s} lr={best[1]:.0e} val acc={best[0]:.3f} "
            f"test acc={best[2]:.3f} (sd {best[3]:.3f})"
        )
    ref = {  # (validation, test) as quoted in the note
        "from scratch": (0.86, 0.84),
        "frozen features + new head": (0.59, 0.54),
        "fine-tune all layers": (0.84, 0.82),
    }
    for k, (va_ref, te_ref) in ref.items():
        assert near(res[k][0], va_ref, 0.03) and near(res[k][2], te_ref, 0.03), (k, res)
    scratch, frozen, tuned = (res[k] for k in ref)
    # Frozen narrow-source features are clearly worse; fine-tuning only matches scratch.
    assert min(scratch[0], tuned[0]) - frozen[0] > 0.15
    assert min(scratch[2], tuned[2]) - frozen[2] > 0.2
    assert abs(tuned[0] - scratch[0]) < 0.05 and abs(tuned[2] - scratch[2]) < 0.05


def example_4_errors(model, X_te, y_te) -> None:
    pred = predict(model, X_te)
    cm = confusion_matrix(y_te, pred)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(
        ((off[i, j], i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True
    )
    recall = cm.diagonal() / cm.sum(1)
    print(f"ex4 test errors={off.sum()} of {len(y_te)}")
    print(f"ex4 most confused (count, true, predicted)={pairs[:3]}")
    print(f"ex4 lowest per-class recall: digit {recall.argmin()} = {recall.min():.3f}")
    # Which few images fail is platform-sensitive (7 errors on macOS arm64, 2 on Linux x86_64),
    # so assert the shape of the result: a handful of errors, no dominant confusion.
    assert 0 < off.sum() < 10 and pairs[0][0] <= 3 and recall.min() > 0.9


if __name__ == "__main__":
    best, X_te, y_te = example_1_models()
    example_2_small_data()
    example_3_transfer()
    example_4_errors(best, X_te, y_te)
