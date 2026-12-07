"""Numbers quoted in 05-Image-Segmentation.md.

Run from this folder: python image_segmentation.py

Metrics are computed by hand on small masks; the models are tiny encoder-decoders trained in
PyTorch on synthetic 32x32 scenes (bright shapes under uneven lighting and noise) whose true
masks are known.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from torch import nn

torch.set_num_threads(1)  # single-threaded kernels keep the quoted numbers reproducible


def iou(p: np.ndarray, t: np.ndarray) -> float:
    union = (p | t).sum()
    return float((p & t).sum() / union) if union else 1.0


def dice(p: np.ndarray, t: np.ndarray) -> float:
    s = p.sum() + t.sum()
    return float(2 * (p & t).sum() / s) if s else 1.0


def example_1_metrics() -> None:
    t = np.zeros((10, 10), dtype=bool)
    t[2:6, 2:6] = True  # 16 pixels
    p = np.zeros_like(t)
    p[3:7, 3:7] = True  # shifted by one pixel diagonally
    i, d = iou(p, t), dice(p, t)
    print(
        f"ex1 overlap={int((p & t).sum())} IoU={i:.3f} Dice={d:.3f} "
        f"2IoU/(1+IoU)={2 * i / (1 + i):.3f}"
    )
    assert (p & t).sum() == 9 and round(i, 3) == 0.391 and round(d, 3) == 0.562
    assert np.isclose(d, 2 * i / (1 + i))

    # Small object: 2 percent foreground; predicting all background.
    t2 = np.zeros((100, 100), dtype=bool)
    t2[40:54, 40:54] = True  # 196 pixels, about 2 percent
    empty = np.zeros_like(t2)
    acc = (empty == t2).mean()
    print(f"ex1 all-background prediction: pixel accuracy={acc:.4f} IoU={iou(empty, t2):.1f}")
    assert t2.sum() == 196 and round(acc, 4) == 0.9804 and iou(empty, t2) == 0.0


def example_2_panoptic() -> None:
    """Panoptic quality on a toy: 3 ground-truth instances, 3 predicted."""
    matched_ious = [0.9, 0.6]  # two predictions match ground truth with IoU > 0.5
    tp, fp, fn = 2, 1, 1
    sq = np.mean(matched_ious)
    rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    pq = sum(matched_ious) / (tp + 0.5 * fp + 0.5 * fn)
    print(f"ex2 SQ={sq:.3f} RQ={rq:.3f} PQ={pq:.3f} SQ*RQ={sq * rq:.3f}")
    assert (round(sq, 3), round(rq, 3)) == (0.75, 0.667)
    assert round(pq, 3) == 0.5 and np.isclose(pq, sq * rq)


def scenes(n: int, seed: int, size: int = 32):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, size, size), dtype=np.float32)
    Y = np.zeros((n, 1, size, size), dtype=np.float32)
    rr, cc = np.mgrid[:size, :size]
    for i in range(n):
        m = np.zeros((size, size), dtype=bool)
        for _ in range(rng.integers(1, 4)):
            r, c, rad = rng.integers(5, size - 5), rng.integers(5, size - 5), rng.integers(2, 6)
            if rng.random() < 0.5:
                m |= (rr - r) ** 2 + (cc - c) ** 2 <= rad**2
            else:
                m[r - rad : r + rad, c - rad : c + rad] = True
        angle = rng.uniform(0, 2 * np.pi)
        ramp = 0.5 * (np.cos(angle) * (cc / size - 0.5) + np.sin(angle) * (rr / size - 0.5))
        img = 0.3 + 0.35 * m + ramp + rng.normal(0, 0.12, (size, size))
        X[i, 0], Y[i, 0] = img, m
    return torch.tensor(X), torch.tensor(Y)


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.ReLU(),
    )


class EncDec(nn.Module):
    """A two-level encoder-decoder; with skip=True it is a (tiny) U-Net."""

    def __init__(self, skip: bool):
        super().__init__()
        self.skip = skip
        self.e1, self.e2 = block(1, 8), block(8, 16)
        self.mid = block(16, 32)
        self.up2, self.up1 = nn.ConvTranspose2d(32, 16, 2, 2), nn.ConvTranspose2d(16, 8, 2, 2)
        self.d2 = block(32 if skip else 16, 16)
        self.d1 = block(16 if skip else 8, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)  # 32x32
        e2 = self.e2(nn.functional.max_pool2d(e1, 2))  # 16x16
        m = self.mid(nn.functional.max_pool2d(e2, 2))  # 8x8
        u2 = self.up2(m)
        d2 = self.d2(torch.cat([u2, e2], 1) if self.skip else u2)
        u1 = self.up1(d2)
        d1 = self.d1(torch.cat([u1, e1], 1) if self.skip else u1)
        return self.out(d1)


def soft_dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def train(model, X, Y, loss_name: str, epochs: int = 10, seed: int = 0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for k in range(0, len(X), 32):
            idx = perm[k : k + 32]
            logits = model(X[idx])
            bce = nn.functional.binary_cross_entropy_with_logits(logits, Y[idx])
            loss = bce if loss_name == "bce" else bce + soft_dice_loss(logits, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def otsu_threshold(x: np.ndarray) -> float:
    hist, edges = np.histogram(x, bins=256)
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = np.nan_to_num((mu[-1] * w - mu) ** 2 / (w * (1 - w)))
    return float(centers[np.argmax(sb)])


def scores(pred: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    """Mean per-image IoU and Dice, and the share of images with the right object count."""
    ious = [iou(p, t) for p, t in zip(pred, Y, strict=True)]
    dices = [dice(p, t) for p, t in zip(pred, Y, strict=True)]
    counts = [ndi.label(p)[1] == ndi.label(t)[1] for p, t in zip(pred, Y, strict=True)]
    return float(np.mean(ious)), float(np.mean(dices)), float(np.mean(counts))


def example_3_models() -> None:
    Xtr, Ytr = scenes(400, seed=1)
    Xte, Yte = scenes(300, seed=2)
    truth = Yte[:, 0].numpy().astype(bool)
    print(f"ex3 foreground share in test masks={truth.mean():.3f}")
    res = {}
    x = Xte[:, 0].numpy()
    res["global Otsu per image"] = scores(np.array([im > otsu_threshold(im) for im in x]), truth)
    for name, skip, loss, seed in [
        ("encoder-decoder, no skips, BCE", False, "bce", 0),
        ("U-Net, BCE, seed 0", True, "bce", 0),
        ("U-Net, BCE, seed 1", True, "bce", 1),
        ("U-Net, BCE + Dice, seed 0", True, "dice", 0),
        ("U-Net, BCE + Dice, seed 1", True, "dice", 1),
    ]:
        torch.manual_seed(seed)
        m = train(EncDec(skip), Xtr, Ytr, loss, seed=seed).eval()
        with torch.no_grad():
            pred = (m(Xte) > 0)[:, 0].numpy()
        res[name] = scores(pred, truth)
    for name, (i, d, c) in res.items():
        print(f"ex3 {name:32s} IoU={i:.3f} Dice={d:.3f} correct object count={c:.3f}")
    assert round(float(truth.mean()), 3) == 0.092
    # Otsu is plain NumPy on seeded data: exact. The networks are trained, and a different CPU's
    # floating-point kernels act like a reseed: the no-skip model's IoU moved from 0.655 (macOS
    # arm64) to 0.611 (a Linux x86_64 runner) and U-Net BCE + Dice seed 0 from 0.820/0.899/0.933
    # to 0.789/0.879/0.867 (another Linux runner). Trained U-Nets over seeds 2 to 9 span IoU 0.73
    # to 0.86 and count 0.84 to 0.95, so they get that tolerance (IoU, Dice, count, tolerance) and
    # the lessons are asserted as gaps.
    assert tuple(round(x, 3) for x in res["global Otsu per image"]) == (0.196, 0.314, 0.0)
    ref = {
        "encoder-decoder, no skips, BCE": (0.6, 0.75, 0.7, 0.15),
        "U-Net, BCE, seed 1": (0.8, 0.9, 0.9, 0.08),
        "U-Net, BCE + Dice, seed 0": (0.8, 0.9, 0.9, 0.08),
        "U-Net, BCE + Dice, seed 1": (0.8, 0.9, 0.9, 0.08),
    }
    for k, (*vals, tol) in ref.items():
        assert all(abs(g - v) < tol for g, v in zip(res[k], vals, strict=True)), (k, res[k])
    unets = [res[k][0] for k in ref if k.startswith("U-Net")]
    assert 0.12 < np.mean(unets) - res["encoder-decoder, no skips, BCE"][0] < 0.27  # skips help
    assert max(res["U-Net, BCE, seed 0"]) < 0.01  # one BCE seed is stuck on all background
    assert max(res[k][2] for k in ref if "Dice" in k) < 0.97  # counting still fails sometimes


if __name__ == "__main__":
    example_1_metrics()
    example_2_panoptic()
    example_3_models()
