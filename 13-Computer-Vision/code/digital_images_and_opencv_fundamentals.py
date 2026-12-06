"""Numbers quoted in 01-Digital-Images-and-OpenCV-Fundamentals.md.

Run from this folder: python digital_images_and_opencv_fundamentals.py

OpenCV is not installed in this environment, so every operation is written in NumPy; the note
shows the matching cv2 calls as snippets. The test image is scikit-learn's bundled china.jpg.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import rgb_to_hsv
from sklearn.datasets import load_sample_image


def example_1_array() -> np.ndarray:
    img = load_sample_image("china.jpg")
    h, w, c = img.shape
    means = img.reshape(-1, 3).mean(0)
    print(f"ex1 shape={img.shape} dtype={img.dtype} bytes={img.nbytes:,}")
    print(f"ex1 channel means R={means[0]:.1f} G={means[1]:.1f} B={means[2]:.1f}")
    print(f"ex1 pixel (row 0, col 0)={img[0, 0].tolist()}")
    assert means.round(1).tolist() == [144.7, 145.5, 140.9]
    assert (h, w, c) == (427, 640, 3) and img.dtype == np.uint8 and img.nbytes == 819_840
    assert img[0, 0].tolist() == [174, 201, 231]
    chw = np.transpose(img, (2, 0, 1))  # PyTorch layout
    assert chw.shape == (3, 427, 640) and np.shares_memory(chw, img)  # a view, not a copy
    return img


def example_2_dtype_traps() -> None:
    a, b = np.array([200], dtype=np.uint8), np.array([100], dtype=np.uint8)
    wrapped = (a + b)[0]
    saturated = np.clip(a.astype(np.int16) + b, 0, 255).astype(np.uint8)[0]
    diff = (b - a)[0]  # 100 - 200 wraps too
    print(f"ex2 uint8 200+100 wraps to {wrapped}; saturating add gives {saturated}")
    print(f"ex2 uint8 100-200 wraps to {diff}")
    assert wrapped == 44 and saturated == 255 and diff == 156


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, the weights cv2.cvtColor uses for RGB2GRAY."""
    return rgb[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def example_3_gray_and_bgr(img: np.ndarray) -> None:
    luma = to_gray(img)
    avg = img.astype(np.float64).mean(2)
    bgr_as_rgb = to_gray(img[..., ::-1])  # what happens if BGR data is treated as RGB
    print(f"ex3 luma vs plain average: mean |diff|={np.abs(luma - avg).mean():.2f} gray levels")
    print(f"ex3 BGR treated as RGB: mean |diff|={np.abs(luma - bgr_as_rgb).mean():.2f}")
    print(f"ex3 BGR treated as RGB: max |diff|={np.abs(luma - bgr_as_rgb).max():.2f}")
    assert round(np.abs(luma - avg).mean(), 2) == 3.34
    assert round(np.abs(luma - bgr_as_rgb).mean(), 2) == 5.00
    # The max is (0.299 - 0.114) * 210 = 38.85, a tie at one decimal, so compare at two.
    assert abs(np.abs(luma - bgr_as_rgb).max() - 38.85) < 1e-9


def rgb2hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] to HSV in [0, 1], written out to show the definition."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    delta = mx - mn
    v = mx
    s = np.where(mx > 0, delta / np.where(mx > 0, mx, 1), 0)
    safe = np.where(delta > 0, delta, 1)
    h = np.select(
        [delta == 0, mx == r, mx == g],
        [0.0, ((g - b) / safe) % 6, (b - r) / safe + 2],
        (r - g) / safe + 4,
    )
    return np.stack([h / 6, s, v], -1)


def example_4_hsv(img: np.ndarray) -> np.ndarray:
    x = img / 255.0
    hsv = rgb2hsv(x)
    ref = rgb_to_hsv(x)
    blue = (hsv[..., 0] > 0.5) & (hsv[..., 0] < 0.7) & (hsv[..., 1] > 0.15) & (hsv[..., 2] > 0.3)
    print(f"ex4 max |own HSV - matplotlib HSV|={np.abs(hsv - ref).max():.1e}")
    print(f"ex4 share of pixels in the blue hue band={blue.mean():.3f}")
    print(f"ex4 pixel (0, 0) HSV={np.round(hsv[0, 0], 3).tolist()}")
    v = hsv[..., 2][blue]
    v5, v95 = np.percentile(v, [5, 95])
    print(f"ex4 brightness V of selected pixels, 5th to 95th percentile: {v5:.2f} to {v95:.2f}")
    h, w = blue.shape
    upper_left = blue[: h // 2, : w // 2].sum() / blue.sum()
    bottom = blue[h // 2 :].sum() / blue.sum()
    print(f"ex4 share of selected pixels: upper-left quadrant={upper_left:.3f} "
          f"bottom half={bottom:.3f}")  # fmt: skip
    assert (round(upper_left, 3), round(bottom, 3)) == (0.855, 0.074)
    assert np.abs(hsv - ref).max() < 1e-15
    assert round(blue.mean(), 3) == 0.128 and (round(v5, 2), round(v95, 2)) == (0.53, 1.00)
    assert np.round(hsv[0, 0], 3).tolist() == [0.588, 0.247, 0.906]
    return blue


def resize_nearest(img: np.ndarray, f: int) -> np.ndarray:
    return img[::f, ::f]


def resize_area(img: np.ndarray, f: int) -> np.ndarray:
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    x = img[:h, :w].astype(np.float64)
    return x.reshape(h // f, f, w // f, f, *img.shape[2:]).mean((1, 3))


def example_5_aliasing() -> None:
    """Downsampling a fine stripe pattern: nearest neighbor aliases, area averaging does not."""
    stripes = np.tile(np.array([0, 255], dtype=np.uint8), (64, 32))  # 1-pixel vertical stripes
    near, area = resize_nearest(stripes, 2), resize_area(stripes, 2)
    print(f"ex5 stripes mean={stripes.mean():.1f}")
    print(f"ex5 nearest x0.5: unique values={np.unique(near).tolist()} mean={near.mean():.1f}")
    print(f"ex5 area x0.5: unique values={np.unique(area).tolist()} mean={area.mean():.1f}")
    assert stripes.mean() == 127.5
    assert np.unique(near).tolist() == [0] and np.unique(area).tolist() == [127.5]


def example_6_rotation() -> None:
    """A 30 degree rotation about the image center as a 2x3 affine matrix."""
    h, w, theta = 427, 640, np.deg2rad(30)
    c, s = np.cos(theta), np.sin(theta)
    cx, cy = w / 2, h / 2
    M = np.array([[c, s, (1 - c) * cx - s * cy], [-s, c, s * cx + (1 - c) * cy]])
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=float)
    moved = corners @ M.T
    new_w = moved[:, 0].max() - moved[:, 0].min()
    new_h = moved[:, 1].max() - moved[:, 1].min()
    center = M @ np.array([cx, cy, 1])
    print(f"ex6 M=\n{np.round(M, 3)}")
    print(f"ex6 bounding box of rotated image: {new_w:.1f} x {new_h:.1f} (was {w} x {h})")
    assert np.allclose(center, [cx, cy])
    assert np.round(M, 3).tolist() == [[0.866, 0.5, -63.878], [-0.5, 0.866, 188.604]]
    assert round(new_w, 1) == round(w * c + h * s, 1) == 767.8
    assert round(new_h, 1) == round(w * s + h * c, 1) == 689.8


def equalize(gray: np.ndarray) -> np.ndarray:
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]
    lut = np.round((cdf - cdf_min) / (cdf[-1] - cdf_min) * 255).clip(0, 255).astype(np.uint8)
    return lut[gray]


def example_7_histogram(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = np.round(to_gray(img)).astype(np.uint8)
    # A low-contrast version: squeeze intensities into [80, 160].
    low = (80 + gray.astype(np.float64) * 80 / 255).round().astype(np.uint8)
    eq = equalize(low)
    stats = {}
    for name, g in [("original", gray), ("low contrast", low), ("equalized", eq)]:
        p1, p99 = np.percentile(g, [1, 99])
        print(f"ex7 {name:12s} std={g.std():5.1f} 1st-99th percentile range={p99 - p1:5.1f}")
        stats[name] = (round(g.std(), 1), round(p99 - p1, 1))
    assert stats == {
        "original": (82.7, 247.0),
        "low contrast": (26.0, 78.0),
        "equalized": (74.8, 253.0),
    }
    return low, eq


def figure(img, blue, low, eq, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(9, 4.6), gridspec_kw={"height_ratios": [3, 2]})
    ax[0, 0].imshow(img[::2, ::2])
    ax[0, 0].set_title("RGB image (china.jpg)")
    ax[0, 1].imshow(blue, cmap="gray")
    ax[0, 1].set_title(f"Blue-hue mask, {blue.mean():.1%} of pixels")
    ax[0, 2].imshow(eq, cmap="gray", vmin=0, vmax=255)
    ax[0, 2].set_title("Equalized copy")
    for a in ax[0]:
        a.axis("off")
    ax[1, 0].imshow(low, cmap="gray", vmin=0, vmax=255)
    ax[1, 0].set_title("Low-contrast copy (80-160)")
    ax[1, 0].axis("off")
    ax[1, 1].hist(low.ravel(), bins=256, range=(0, 256), color="tab:blue")
    ax[1, 1].set(title="Histogram before", xlim=(0, 255), yticks=[])
    ax[1, 2].hist(eq.ravel(), bins=256, range=(0, 256), color="tab:orange")
    ax[1, 2].set(title="Histogram after", xlim=(0, 255), yticks=[])
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    save_small_png(fig, out)


def save_small_png(fig, out: Path, colors: int = 96) -> None:
    """Render at dpi 110, then store with an adaptive palette to keep the file small."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, dpi=110, format="png")
    Image.open(buf).convert("RGB").quantize(colors=colors).save(out, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    img = example_1_array()
    example_2_dtype_traps()
    example_3_gray_and_bgr(img)
    blue = example_4_hsv(img)
    example_5_aliasing()
    example_6_rotation()
    low, eq = example_7_histogram(img)
    if "--figures" in sys.argv:
        out = Path(__file__).resolve().parents[1] / "assets" / "hsv-mask-and-equalization.png"
        figure(img, blue, low, eq, out)
