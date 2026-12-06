"""Numbers quoted in 04-Object-Detection.md.

Run from this folder: python object_detection.py

IoU, non-maximum suppression, anchor matching and average precision are implemented in NumPy.
Detector outputs are simulated (ground-truth boxes with localization noise, misses and false
alarms) so the metrics can be checked against a known truth.
"""

from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of boxes in (x1, y1, x2, y2) format."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]


def cxcywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.c_[
        b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    ]


def example_1_iou() -> None:
    a, b = np.array([[0, 0, 10, 10]]), np.array([[5, 5, 15, 15]])
    v = iou_matrix(a, b)[0, 0]
    print(f"ex1 IoU of two 10x10 boxes offset by (5, 5)={v:.3f} (25 / 175)")
    for size in (40, 10, 4):
        box = np.array([[0, 0, size, size]], dtype=float)
        moved = box + np.array([1, 0, 1, 0])
        print(f"ex1 {size}x{size} box shifted 1 px right: IoU={iou_matrix(box, moved)[0, 0]:.3f}")
    same = np.array([[10, 20, 30, 40]])
    assert np.allclose(xywh_to_xyxy(np.array([[10, 20, 20, 20]])), same)
    assert np.allclose(cxcywh_to_xyxy(np.array([[20, 30, 20, 20]])), same)
    assert round(v, 3) == 0.143 and round(v * 175) == 25
    shifts = {
        s: iou_matrix(np.array([[0, 0, s, s]]), np.array([[1, 0, s + 1, s]]))[0, 0]
        for s in (40, 10, 4)
    }
    assert {k: round(x, 3) for k, x in shifts.items()} == {40: 0.951, 10: 0.818, 4: 0.6}


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    """Greedy non-maximum suppression: keep the best box, drop boxes overlapping it above thr."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        overlap = iou_matrix(boxes[i : i + 1], boxes[rest])[0]
        order = rest[overlap <= thr]
    return keep


def example_2_nms() -> None:
    rng = np.random.default_rng(0)
    # Two people standing close together (their boxes overlap with IoU 0.57) and one far away.
    gt = np.array([[100, 100, 160, 260], [115, 105, 175, 265], [400, 120, 460, 280]], dtype=float)
    gt_iou = iou_matrix(gt[:1], gt[1:2])[0, 0]
    boxes, scores, owner = [], [], []
    for k, g in enumerate(gt):
        for j in range(6):  # each object fires several overlapping raw detections
            boxes.append(g + rng.normal(0, 3, 4))
            scores.append(0.9 - 0.05 * j - 0.1 * (k == 1))
            owner.append(k)
    boxes, scores, owner = np.array(boxes), np.array(scores), np.array(owner)
    print(
        f"ex2 raw detections={len(boxes)} true objects={len(gt)} IoU of the close pair={gt_iou:.3f}"
    )
    res = {}
    for thr in (0.3, 0.5, 0.7, 0.9):
        keep = nms(boxes, scores, thr)
        found = len(set(owner[keep]))
        res[thr] = (len(keep), found)
        print(f"ex2 NMS IoU threshold={thr}: boxes kept={len(keep)} distinct objects kept={found}")
    assert round(gt_iou, 3) == 0.571 and (len(boxes), len(gt)) == (18, 3)
    assert res == {0.3: (2, 2), 0.5: (2, 2), 0.7: (3, 3), 0.9: (11, 3)}


def anchors(img: int = 256, stride: int = 16, scales=(32, 64, 128), ratios=(0.5, 1.0, 2.0)):
    centers = np.arange(stride / 2, img, stride)
    cx, cy = np.meshgrid(centers, centers)
    out = []
    for s in scales:
        for r in ratios:
            w, h = s * np.sqrt(r), s / np.sqrt(r)
            out.append(
                np.c_[
                    cx.ravel() - w / 2, cy.ravel() - h / 2, cx.ravel() + w / 2, cy.ravel() + h / 2
                ]
            )
    return np.concatenate(out)


def example_3_anchors() -> None:
    A = anchors()
    print(f"ex3 anchors on a 256x256 image, stride 16, 3 scales x 3 ratios = {len(A)}")
    res = {}
    for name, box in [
        ("64x64 object", [96, 96, 160, 160]),
        ("40x120 object", [100, 60, 140, 180]),
        ("12x12 object", [100, 100, 112, 112]),
    ]:
        ious = iou_matrix(np.array([box], dtype=float), A)[0]
        res[name] = (int((ious >= 0.5).sum()), float(ious.max()))
        print(
            f"ex3 {name}: anchors with IoU>=0.5={res[name][0]} best anchor IoU={res[name][1]:.3f}"
        )
    assert len(A) == 2304
    assert {k: (n, round(v, 3)) for k, (n, v) in res.items()} == {
        "64x64 object": (12, 0.620),
        "40x120 object": (3, 0.686),
        "12x12 object": (0, 0.141),
    }


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int, points: int | None = None):
    """AP as the area under the interpolated precision-recall curve.

    points=None: all-point interpolation (VOC 2010 onward); points=101: COCO-style sampling.
    """
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    # Make precision monotonically non-increasing from the right (the "envelope").
    env = np.maximum.accumulate(precision[::-1])[::-1]
    if points is None:
        r = np.r_[0.0, recall]
        p = np.r_[env[0], env]
        return float(np.sum((r[1:] - r[:-1]) * p[1:])), recall, precision
    grid = np.linspace(0, 1, points)
    vals = [env[recall >= t].max() if (recall >= t).any() else 0.0 for t in grid]
    return float(np.mean(vals)), recall, precision


def example_4_ap_by_hand() -> None:
    # Five detections sorted by score; 4 ground-truth objects; pattern TP, TP, FP, TP, FP.
    tp = np.array([1, 1, 0, 1, 0])
    scores = np.array([0.95, 0.9, 0.8, 0.7, 0.6])
    ap, rec, prec = average_precision(tp, scores, n_gt=4)
    print(f"ex4 recall={rec.tolist()} precision={np.round(prec, 3).tolist()}")
    print(f"ex4 AP (all-point)={ap:.4f}")
    assert np.allclose(rec, [0.25, 0.5, 0.5, 0.75, 0.75])
    assert np.round(prec, 3).tolist() == [1.0, 1.0, 0.667, 0.75, 0.6]
    assert round(ap, 4) == 0.6875  # 0.25 * 1 + 0.25 * 1 + 0.25 * 0.75


def simulate(n_img: int = 300, seed: int = 0):
    """Ground truth boxes and simulated detections with scores tied to localization quality."""
    rng = np.random.default_rng(seed)
    gts, dets = [], []
    for img in range(n_img):
        k = rng.integers(1, 5)
        wh = rng.uniform(20, 120, (k, 2))
        xy = rng.uniform(0, 500, (k, 2))
        g = np.c_[xy, xy + wh]
        gts.append(g)
        for box, (w, h) in zip(g, wh, strict=True):
            if rng.random() < 0.1:
                continue  # missed object
            sloppy = rng.random() < 0.35
            noise = rng.normal(0, 0.12 if sloppy else 0.04, 4) * np.r_[w, h, w, h]
            score = rng.uniform(0.3, 0.8) if sloppy else rng.uniform(0.5, 1.0)
            dets.append((img, box + noise, score))
            if rng.random() < 0.15:  # duplicate that survived NMS
                dets.append((img, box + rng.normal(0, 0.15, 4) * np.r_[w, h, w, h], score * 0.6))
        for _ in range(rng.poisson(0.7)):  # false alarms on background
            xy = rng.uniform(0, 500, 2)
            wh = rng.uniform(20, 100, 2)
            dets.append((img, np.r_[xy, xy + wh], rng.uniform(0.05, 0.7)))
    return gts, dets


def match(gts, dets, thr: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy matching in score order: a detection is a TP if it matches an unmatched GT box."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][2])
    used = [np.zeros(len(g), dtype=bool) for g in gts]
    tp = np.zeros(len(dets))
    for i in order:
        img, box, _ = dets[i]
        ious = iou_matrix(box[None, :], gts[img])[0]
        ious[used[img]] = -1
        j = int(np.argmax(ious))
        if ious[j] >= thr:
            used[img][j] = True
            tp[i] = 1
    scores = np.array([d[2] for d in dets])
    return tp, scores, sum(len(g) for g in gts)


def example_5_map() -> None:
    gts, dets = simulate()
    n_gt = sum(len(g) for g in gts)
    print(f"ex5 images=300 ground-truth boxes={n_gt} detections={len(dets)}")
    res = {}
    for thr in (0.5, 0.75):
        tp, scores, _ = match(gts, dets, thr)
        ap_all, rec, _ = average_precision(tp, scores, n_gt)
        ap_101, _, _ = average_precision(tp, scores, n_gt, points=101)
        res[thr] = (ap_all, ap_101, rec[-1])
        print(f"ex5 IoU>={thr}: AP={ap_all:.3f} AP101={ap_101:.3f} max recall={rec[-1]:.3f}")
    coco = np.mean(
        [
            average_precision(*match(gts, dets, t)[:2], n_gt, points=101)[0]
            for t in np.arange(0.5, 0.96, 0.05)
        ]
    )
    print(f"ex5 COCO-style AP averaged over IoU 0.50:0.95={coco:.3f}")
    assert n_gt == 764 and len(dets) == 998
    assert {k: tuple(round(x, 3) for x in v) for k, v in res.items()} == {
        0.5: (0.845, 0.840, 0.897),
        0.75: (0.633, 0.635, 0.700),
    }
    assert round(coco, 3) == 0.555


if __name__ == "__main__":
    example_1_iou()
    example_2_nms()
    example_3_anchors()
    example_4_ap_by_hand()
    example_5_map()
