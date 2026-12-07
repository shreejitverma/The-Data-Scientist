"""Numbers quoted in 02-Classical-Image-Processing.md.

Run from this folder: python classical_image_processing.py [--figures]

Test images are synthetic so the ground truth (object masks, boundaries, corners) is known.
OpenCV is not installed, so filters are written with NumPy and scipy.ndimage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

H, W = 200, 300
RECTS = [(30, 40, 80, 110), (120, 60, 170, 140), (40, 180, 100, 260)]  # (r0, c0, r1, c1)
DISKS = [(150, 230, 25)]  # (row, col, radius)


def scene(noise: float = 25.0, gradient: float = 0.0, seed: int = 0):
    """Bright objects (150) on a dark background (60), Gaussian noise, optional lighting ramp."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((H, W), dtype=bool)
    for r0, c0, r1, c1 in RECTS:
        mask[r0:r1, c0:c1] = True
    rr, cc = np.mgrid[:H, :W]
    for r, c, rad in DISKS:
        mask |= (rr - r) ** 2 + (cc - c) ** 2 <= rad**2
    img = np.where(mask, 150.0, 60.0)
    img = img + gradient * (cc / (W - 1) - 0.5)  # left darker, right brighter
    img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255), mask


def correlate_naive(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Cross-correlation with edge replication, the operation CNN 'convolution' layers compute."""
    kh, kw = k.shape
    p = np.pad(img, ((kh // 2,), (kw // 2,)), mode="edge")
    out = np.zeros_like(img, dtype=float)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * p[i : i + img.shape[0], j : j + img.shape[1]]
    return out


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)


def example_1_convolution() -> None:
    img, _ = scene()
    mine = correlate_naive(img, SOBEL_X)
    ref = ndi.correlate(img, SOBEL_X, mode="nearest")
    conv = ndi.convolve(img, SOBEL_X, mode="nearest")
    print(f"ex1 own correlation vs scipy: max |diff|={np.abs(mine - ref).max():.1e}")
    print(
        f"ex1 convolution = -correlation for this antisymmetric kernel: {np.allclose(conv, -ref)}"
    )
    assert np.allclose(mine, ref) and np.allclose(conv, -ref)


def example_2_smoothing() -> None:
    rng = np.random.default_rng(1)
    flat = rng.normal(0, 20, (400, 400))  # pure noise, std 20
    box = ndi.uniform_filter(flat, 3)
    gauss = ndi.gaussian_filter(flat, 1.0)
    print(
        f"ex2 noise std={flat.std():.2f} box3x3={box.std():.2f} gaussian(sigma=1)={gauss.std():.2f}"
    )
    print(f"ex2 box reduction factor={box.std() / flat.std():.3f} (theory 1/3)")
    # Salt-and-pepper: 5 percent of pixels set to 0 or 255 on a gray image.
    clean = np.full((400, 400), 128.0)
    sp = clean.copy()
    hit = rng.random(sp.shape) < 0.05
    sp[hit] = rng.choice([0.0, 255.0], hit.sum())
    bad_rates = {}
    for name, out in [
        ("box 3x3", ndi.uniform_filter(sp, 3)),
        ("gaussian s=1", ndi.gaussian_filter(sp, 1.0)),
        ("median 3x3", ndi.median_filter(sp, 3)),
    ]:
        bad = (np.abs(out - clean) > 10).mean()
        print(f"ex2 salt-and-pepper after {name:12s}: pixels off by >10 levels={bad:.3f}")
        bad_rates[name] = round(float(bad), 3)
    assert (round(flat.std(), 2), round(box.std(), 2), round(gauss.std(), 2)) == (19.98, 6.64, 5.62)
    assert round(box.std() / flat.std(), 3) == 0.332 and round(gauss.std() / flat.std(), 3) == 0.281
    theory = 1 / (2 * np.sqrt(np.pi) * 1.0)  # continuous Gaussian, sigma = 1
    print(f"ex2 gaussian reduction factor={gauss.std() / flat.std():.3f} (theory {theory:.3f})")
    assert abs(gauss.std() / flat.std() - theory) < 0.005 and round(theory, 3) == 0.282
    assert bad_rates == {"box 3x3": 0.340, "gaussian s=1": 0.208, "median 3x3": 0.0}


def otsu(img: np.ndarray) -> tuple[int, float]:
    """Threshold maximizing between-class variance over a 256-bin histogram."""
    hist = np.bincount(np.clip(img, 0, 255).astype(np.uint8).ravel(), minlength=256)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b = np.nan_to_num(sigma_b)
    t = int(np.argmax(sigma_b))
    return t, float(sigma_b[t])


def between_class_brute(img: np.ndarray, t: int) -> float:
    x = np.clip(img, 0, 255).astype(np.uint8).ravel()
    lo, hi = x[x <= t], x[x > t]
    w0, w1 = len(lo) / len(x), len(hi) / len(x)
    if not len(lo) or not len(hi):
        return 0.0
    return w0 * w1 * (lo.mean() - hi.mean()) ** 2


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return (a & b).sum() / (a | b).sum()


def example_3_thresholds() -> dict:
    img, truth = scene(noise=25.0)
    t, _ = otsu(img)
    brute = max(range(256), key=lambda k: between_class_brute(img, k))
    seg = img > t
    print(f"ex3 Otsu threshold={t} brute-force={brute} fg IoU={iou(seg, truth):.3f}")
    smooth_t, _ = otsu(ndi.gaussian_filter(img, 2))
    seg_s = ndi.gaussian_filter(img, 2) > smooth_t
    print(f"ex3 blur(sigma=2) then Otsu: threshold={smooth_t} IoU={iou(seg_s, truth):.3f}")

    lit, truth2 = scene(noise=25.0, gradient=160.0, seed=2)
    blurred = ndi.gaussian_filter(lit, 2)
    tg, _ = otsu(blurred)
    seg_g = blurred > tg
    # Local threshold: compare each pixel with the mean of a 61x61 neighborhood.
    local = blurred > ndi.uniform_filter(blurred, 61)
    # Background estimate by a large grey opening (removes objects smaller than the window).
    background = ndi.grey_opening(blurred, size=(71, 71))
    flat = blurred - background
    tf, _ = otsu(flat)
    seg_f = flat > tf
    print(f"ex3 uneven lighting, global Otsu: threshold={tg} IoU={iou(seg_g, truth2):.3f}")
    print(f"ex3 uneven lighting, local mean threshold: IoU={iou(local, truth2):.3f}")
    print(f"ex3 uneven lighting, background subtraction then Otsu: IoU={iou(seg_f, truth2):.3f}")
    assert t == brute == 101 and round(iou(seg, truth), 3) == 0.839
    assert smooth_t == 102 and round(iou(seg_s, truth), 3) == 0.994
    assert tg == 85 and round(iou(seg_g, truth2), 3) == 0.465
    assert round(iou(local, truth2), 3) == 0.682 and round(iou(seg_f, truth2), 3) == 0.993
    assert not ndi.binary_erosion(truth2, structure=np.ones((71, 71), dtype=bool)).any()
    return {"img": img, "seg": seg, "lit": lit, "seg_g": seg_g, "seg_f": seg_f}


def example_4_morphology() -> None:
    img, truth = scene(noise=30.0, seed=3)
    seg = img > otsu(img)[0]
    n_true, n_raw = ndi.label(truth)[1], ndi.label(seg)[1]
    print(f"ex4 true objects={n_true} components after Otsu={n_raw} IoU={iou(seg, truth):.3f}")
    res = {}
    for k in (3, 7):
        se = np.ones((k, k), dtype=bool)
        opened = ndi.binary_opening(seg, structure=se)
        closed = ndi.binary_closing(opened, structure=se)
        res[k] = (ndi.label(opened)[1], round(iou(opened, truth), 3), round(iou(closed, truth), 3))
        print(f"ex4 {k}x{k}: components after opening={res[k][0]} IoU opened={res[k][1]:.3f}")
        print(f"ex4 {k}x{k}: IoU opened then closed={res[k][2]:.3f}")
    assert (n_true, n_raw, round(iou(seg, truth), 3)) == (4, 3720, 0.720)
    assert res == {3: (4, 0.941, 0.987), 7: (16, 0.65, 0.76)}


def boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask)


def canny(img: np.ndarray, sigma: float, low: float, high: float) -> np.ndarray:
    """Gaussian blur, Sobel gradients, non-maximum suppression, hysteresis."""
    g = ndi.gaussian_filter(img, sigma)
    gx, gy = ndi.sobel(g, axis=1), ndi.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    q = np.round(ang / 45).astype(int) % 4  # 0: horizontal gradient, 1: 45, 2: vertical, 3: 135
    offsets = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    nms = np.zeros_like(mag)
    p = np.pad(mag, 1)
    for k, (dr, dc) in offsets.items():
        a = p[1 + dr : 1 + dr + H, 1 + dc : 1 + dc + W]
        b = p[1 - dr : 1 - dr + H, 1 - dc : 1 - dc + W]
        keep = (q == k) & (mag >= a) & (mag >= b)
        nms[keep] = mag[keep]
    strong, weak = nms >= high, nms >= low
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    keep_ids = np.unique(lab[strong])
    return np.isin(lab, keep_ids[keep_ids > 0])


def edge_scores(pred: np.ndarray, truth_edges: np.ndarray, tol: int = 2) -> tuple[float, float]:
    near_truth = ndi.binary_dilation(truth_edges, iterations=tol)
    near_pred = ndi.binary_dilation(pred, iterations=tol)
    precision = (pred & near_truth).sum() / max(pred.sum(), 1)
    recall = (truth_edges & near_pred).sum() / truth_edges.sum()
    return float(precision), float(recall)


def example_5_edges() -> np.ndarray:
    img, truth = scene(noise=25.0, seed=4)
    edges_true = boundary(truth)
    mag = np.hypot(ndi.sobel(img, axis=1), ndi.sobel(img, axis=0))
    sobel_edges = mag > np.percentile(mag, 100 * (1 - 2 * edges_true.mean()))
    c = canny(img, sigma=2.0, low=40.0, high=100.0)
    res = {}
    for name, e in [("Sobel magnitude threshold", sobel_edges), ("Canny (sigma=2)", c)]:
        pr, rc = edge_scores(e, edges_true)
        res[name] = (pr, rc, int(e.sum()))
        print(f"ex5 {name:26s} edge px={e.sum():5d} precision={pr:.3f} recall={rc:.3f}")
    print(f"ex5 true boundary pixels={edges_true.sum()}")
    assert edges_true.sum() == 908
    assert res["Sobel magnitude threshold"][2] == 1816 and res["Canny (sigma=2)"][2] == 957
    assert round(res["Sobel magnitude threshold"][0], 3) == 0.862
    assert res["Sobel magnitude threshold"][1] == 1.0
    assert res["Canny (sigma=2)"][:2] == (1.0, 1.0)
    return c


def harris(img: np.ndarray, sigma: float = 2.0, k: float = 0.05) -> np.ndarray:
    gx, gy = ndi.sobel(img, axis=1), ndi.sobel(img, axis=0)
    sxx = ndi.gaussian_filter(gx * gx, sigma)
    syy = ndi.gaussian_filter(gy * gy, sigma)
    sxy = ndi.gaussian_filter(gx * gy, sigma)
    return sxx * syy - sxy**2 - k * (sxx + syy) ** 2


def example_6_corners() -> None:
    img, _ = scene(noise=10.0, seed=5)
    R = harris(ndi.gaussian_filter(img, 1.0))
    peaks = (R == ndi.maximum_filter(R, size=11)) & (R > 0.1 * R.max())
    pts = np.argwhere(peaks)
    true = np.array(
        [
            (r, c)
            for r0, c0, r1, c1 in RECTS
            for r, c in [(r0, c0), (r0, c1 - 1), (r1 - 1, c0), (r1 - 1, c1 - 1)]
        ]
    )
    d = np.sqrt(((pts[:, None, :] - true[None, :, :]) ** 2).sum(-1))
    found = (d.min(0) <= 3).sum()
    false = (d.min(1) > 3).sum()
    print(f"ex6 Harris peaks={len(pts)} true corners={len(true)} found={found} spurious={false}")
    assert (len(pts), found, false) == (12, 12, 0)


def figure(res: dict, edges: np.ndarray, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(12, 2.5))
    panels = [
        (res["lit"], "Uneven lighting + noise"),
        (res["seg_g"], "Global Otsu"),
        (res["seg_f"], "Background subtraction + Otsu"),
        (edges, "Canny edges (other image)"),
    ]
    for a, (im, title) in zip(ax, panels, strict=True):
        a.imshow(im, cmap="gray")
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])  # keep the frame so white regions do not merge with the page
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    import io

    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, dpi=110, format="png")
    Image.open(buf).convert("RGB").quantize(colors=64).save(out, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    example_1_convolution()
    example_2_smoothing()
    res = example_3_thresholds()
    example_4_morphology()
    edges = example_5_edges()
    example_6_corners()
    if "--figures" in sys.argv:
        figure(
            res,
            edges,
            Path(__file__).resolve().parents[1] / "assets" / "thresholding-and-edges.png",
        )
