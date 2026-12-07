---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [image-classification-with-cnns, classification-metrics]
est_hours: 4
sources: [Girshick et al - Rich feature hierarchies - CVPR 2014, Ren He Girshick and Sun - Faster R-CNN - NeurIPS 2015, Redmon et al - You Only Look Once - CVPR 2016, Lin et al - Focal Loss for Dense Object Detection - ICCV 2017, Lin et al - Microsoft COCO - ECCV 2014, Carion et al - End-to-End Object Detection with Transformers - ECCV 2020, Everingham et al - The PASCAL Visual Object Classes Challenge - IJCV 2010, https://cocodataset.org/#detection-eval]
---

# Object Detection

Object detection answers "what is where": for each object, a class label, a bounding box and a confidence score.
Its evaluation is subtler than classification because a prediction can be right about the class and wrong about the place, so IoU, matching and average precision are the core skills a data scientist needs even when the detector itself comes off the shelf.

## TL;DR

- A detection is a box, a class and a score; boxes come as `(x1, y1, x2, y2)`, `(x, y, w, h)` or `(cx, cy, w, h)`, and mixing formats is a classic bug.
- IoU (intersection over union) measures box overlap; a detection counts as correct when it matches an unmatched ground-truth box above an IoU threshold.
- Detectors emit many overlapping boxes per object; non-maximum suppression (NMS) keeps the best and its threshold trades duplicates against merging nearby objects.
- Two-stage detectors (Faster R-CNN) propose regions then classify them; one-stage detectors (YOLO, RetinaNet) predict densely in one pass; DETR predicts a set of boxes directly and needs no NMS.
- Average precision (AP) is the area under the precision-recall curve for one class; mAP averages over classes, and COCO also averages over IoU thresholds 0.50 to 0.95.
- Small objects are hard: a 1-pixel error costs a small box far more IoU, and anchors may not fit them at all.

## Learning objectives

- Convert between box formats and compute IoU.
- Implement non-maximum suppression and predict the effect of its threshold.
- Explain anchors, two-stage and one-stage detectors, and set-based detection (DETR).
- Match detections to ground truth and compute AP, mAP and COCO AP by hand and in code.
- Plan a detection project: labeling, splits, metrics and error analysis.

## Core concepts

### Boxes and IoU

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1].
$$

IoU is scale-invariant in the sense that it compares areas, but a fixed pixel error matters much more for small boxes, which is why COCO reports AP separately for small (under $32^2$ pixels), medium and large objects.
Training losses built on IoU (GIoU, DIoU, CIoU) add penalties so non-overlapping boxes still get a useful gradient.

### Non-maximum suppression

A dense detector scores thousands of candidate boxes, and every real object triggers several.
Greedy NMS, per class:

1. Sort boxes by score.
2. Keep the top box; remove every remaining box whose IoU with it exceeds the threshold (typically 0.5 to 0.7).
3. Repeat with the remaining boxes.

A low threshold removes duplicates but also merges distinct objects that overlap (crowds, parked cars); a high threshold keeps both and lets duplicates through.
Soft-NMS lowers scores instead of deleting boxes, and DETR-style models avoid NMS altogether.

### Detector families

```mermaid
flowchart LR
    subgraph TS[Two-stage: R-CNN family]
    A1[Backbone features] --> A2[Region proposal network: about 1,000 candidate boxes]
    A2 --> A3[RoI pooling or align: crop features per proposal]
    A3 --> A4[Classify and refine each box]
    end
    subgraph OS[One-stage: YOLO, SSD, RetinaNet]
    B1[Backbone plus feature pyramid] --> B2[Dense head: class scores and box offsets at every location]
    end
    subgraph SET[Set prediction: DETR]
    C1[Backbone plus transformer encoder] --> C2[N object queries in the decoder]
    C2 --> C3[N boxes, matched one-to-one to ground truth by the Hungarian algorithm]
    end
    A4 --> N[NMS]
    B2 --> N
    N --> O[Detections]
    C3 --> O
```

| Family | Examples | Strength | Weakness |
| :--- | :--- | :--- | :--- |
| Two-stage | R-CNN (2014), Fast and Faster R-CNN (2015), Mask R-CNN (2017) | Accurate, good on small objects | Slower, more moving parts |
| One-stage, anchor-based | SSD, YOLOv2 to v5, RetinaNet with focal loss | Fast, real time | Anchor design, class imbalance between object and background |
| One-stage, anchor-free | FCOS, CenterNet, recent YOLO versions | No anchor tuning | Still needs NMS |
| Set prediction | DETR (2020) and successors (Deformable DETR, RT-DETR) | No NMS or anchors; end to end | Slower to train; earlier versions weak on small objects |

**Anchors** are reference boxes of several scales and aspect ratios placed at every feature-map location; the head predicts class scores and offsets relative to each anchor.
During training an anchor is a positive if its IoU with a ground-truth box exceeds a threshold (often 0.5 or 0.7), and the best anchor for each object is usually forced positive so no object is left without a target.
One-stage detectors face extreme imbalance (thousands of background anchors per object); RetinaNet's **focal loss** $-(1-p_t)^\gamma \log p_t$ down-weights easy negatives so training focuses on hard examples.

> [!tip] Intuition
> Every detector is a classifier applied to many candidate regions plus a regressor that nudges each region into place.
> The families differ in how candidates are generated (proposals, a dense grid, or learned queries) and in how duplicates are removed.

### Matching and average precision

For one class, sort all detections over the whole test set by score.
Walk down the list: a detection is a true positive if the best-overlapping ground-truth box among those not yet matched (same image, same class) has IoU at or above the threshold, and that box is then marked as matched; otherwise it is a false positive.
This is the COCO-style rule the example code uses; the PASCAL VOC devkit instead takes the best-overlapping box among all of them and counts the detection as a false positive if that box is already matched.
Unmatched ground-truth boxes are false negatives.
This yields precision and recall after each detection, and

$$
\mathrm{AP} = \int_0^1 p_{\text{interp}}(r)\,dr, \qquad p_{\text{interp}}(r) = \max_{\tilde r \ge r} p(\tilde r),
$$

the area under the precision-recall curve after making precision non-increasing.

| Convention | IoU threshold | Recall sampling | Reported as |
| :--- | :--- | :--- | :--- |
| PASCAL VOC 2007 | 0.5 | 11 points | mAP@0.5 |
| PASCAL VOC 2010 onward | 0.5 | All points | mAP@0.5 |
| COCO | 0.50, 0.55, ..., 0.95, averaged | 101 points | AP (and AP50, AP75, APS, APM, APL) |

mAP is the mean of per-class AP.
COCO's AP rewards precise localization because it averages over strict IoU thresholds.

> [!warning] Common mistake
> Comparing mAP numbers computed with different conventions or tools.
> VOC-style mAP@0.5 and COCO AP on the same model can differ by 20 points or more; always state the IoU thresholds, the interpolation and the evaluation code (pycocotools, torchmetrics).

The operating point is a separate decision: AP summarizes all thresholds, but production uses one score threshold per class, chosen from costs or capacity exactly as in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

### Doing detection as a data scientist

- **Start pretrained.** Fine-tune a COCO-pretrained detector (torchvision, Ultralytics YOLO, Detectron2, MMDetection) rather than training from scratch.
- **Labeling** is the main cost: write box guidelines (tight or loose, occluded objects, truncated objects, crowds), measure annotator IoU on a shared sample, and audit labels before blaming the model.
- **Splits** by scene, camera, site or time, since frames from the same video are near-duplicates ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- **Error analysis** by type: localization error, confusion with a similar class, duplicate, background false positive, missed object; and by object size and occlusion.
- **Augmentation** must transform boxes with images (flips, scale, crop, mosaic).

Not executed here: torchvision's detection models and weights are not installed in this repo's environment, so this snippet only shows the API.

```python
import torch, torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features, num_classes=3
)  # 2 classes + background
# targets: list of {"boxes": FloatTensor[N, 4] in x1y1x2y2 pixels, "labels": Int64Tensor[N]}
loss_dict = model(images, targets)  # training mode returns losses
keep = torchvision.ops.nms(boxes, scores, iou_threshold=0.5)
```

## Worked examples

All numbers below are computed in [code/object_detection.py](code/object_detection.py).

### Example 1: IoU and object size

Two $10\times10$ boxes offset by 5 pixels in both directions intersect in 25 square pixels and cover 175, so IoU is 0.143.
Shifting a box by a single pixel:

| Box size | IoU with the shifted box |
| :--- | ---: |
| $40 \times 40$ | 0.951 |
| $10 \times 10$ | 0.818 |
| $4 \times 4$ | 0.600 |

A one-pixel error is negligible for a large object and already fails a strict threshold such as 0.75 for a tiny one.

### Example 2: the NMS threshold

Three people: two standing close together (their true boxes overlap with IoU 0.571) and one far away.
The detector fires 6 slightly jittered boxes on each, 18 in total.

| NMS IoU threshold | Boxes kept | Distinct people kept |
| ---: | ---: | ---: |
| 0.3 | 2 | 2 |
| 0.5 | 2 | 2 |
| 0.7 | 3 | 3 |
| 0.9 | 11 | 3 |

At 0.5 the second person of the close pair is suppressed as a "duplicate"; at 0.9 the duplicates survive.
The right threshold depends on how much real objects overlap in your data, so measure the IoU distribution between ground-truth boxes before choosing it.

### Example 3: anchors and small objects

A $256 \times 256$ image with stride 16 and anchors of 3 scales (32, 64, 128) and 3 aspect ratios has $16 \times 16 \times 9 = 2{,}304$ anchors.

| Object | Anchors with IoU at least 0.5 | Best anchor IoU |
| :--- | ---: | ---: |
| $64 \times 64$ | 12 | 0.620 |
| $40 \times 120$ | 3 | 0.686 |
| $12 \times 12$ | 0 | 0.141 |

The $12 \times 12$ object matches no anchor at the usual threshold: without the "best anchor is always positive" rule it would never be trained on, and even with it the regression has to stretch a $32 \times 32$ prior a long way.
This is why small-object datasets need smaller anchors, a finer feature level, or an anchor-free head.

### Example 4: AP by hand

Five detections sorted by score are TP, TP, FP, TP, FP, and there are 4 ground-truth objects.

- Recall after each: 0.25, 0.50, 0.50, 0.75, 0.75.
- Precision after each: 1.000, 1.000, 0.667, 0.750, 0.600.
- The interpolated curve is 1.0 up to recall 0.5 and 0.75 up to recall 0.75, then 0 because one object is never found.
- $\mathrm{AP} = 0.25 \times 1 + 0.25 \times 1 + 0.25 \times 0.75 = 0.6875$.

### Example 5: AP at different IoU thresholds

A simulated detector on 300 images with 764 ground-truth boxes produces 998 detections: 10 percent of objects are missed, 35 percent are localized sloppily with lower scores, some duplicates survive NMS, and there are background false alarms.

| Metric | All-point AP | 101-point AP | Maximum recall |
| :--- | ---: | ---: | ---: |
| IoU at least 0.50 | 0.845 | 0.840 | 0.897 |
| IoU at least 0.75 | 0.633 | 0.635 | 0.700 |

The COCO-style AP averaged over IoU 0.50 to 0.95 is 0.555.
The same detections score 0.845 or 0.555 depending on the convention, and the drop from AP50 to AP75 points straight at localization quality as the thing to improve.

## Pitfalls

- **Mixed box formats.**
  Convert once at load time to one format, assert `x2 > x1` and `y2 > y1`, and draw a few boxes on images before training.
- **Reporting mAP without the convention.**
  State IoU thresholds, interpolation and evaluation tool; use pycocotools or torchmetrics rather than a homemade script for published numbers.
- **One NMS threshold for every dataset.**
  Crowded scenes need higher thresholds or NMS-free models; check recall on overlapping ground-truth pairs.
- **Random frame-level splits of video data.**
  Split by video, camera or site.
- **Ignoring small objects.**
  Report AP by object size; adjust input resolution, anchors or tiling if small objects matter.
- **Augmenting images without their boxes.**
  Use a library that transforms boxes with images and clips them to the frame.
- **Choosing the deployment threshold by AP.**
  AP averages over thresholds; pick the operating point from costs on validation data.

## Flashcards

#flashcards/ds/cv

Define IoU.
?
Area of the intersection of two boxes divided by the area of their union, between 0 and 1.

When is a detection a true positive?
?
When it matches a not-yet-matched ground-truth box of the same class in the same image with IoU at or above the threshold, processing detections in score order.

What does NMS do and what does its threshold trade off?
?
It keeps the highest-scoring box and removes overlapping boxes above an IoU threshold; low thresholds merge nearby real objects, high thresholds let duplicates through.

Two-stage versus one-stage detectors?
?
Two-stage detectors propose regions and then classify and refine each (Faster R-CNN); one-stage detectors predict classes and boxes densely in one pass (YOLO, RetinaNet), trading some accuracy for speed.

What problem does focal loss solve?
?
The extreme imbalance between easy background anchors and objects in one-stage detectors; it down-weights well-classified examples by $(1-p_t)^\gamma$.

How does DETR avoid NMS?
?
It predicts a fixed set of boxes from learned queries and trains with one-to-one Hungarian matching to ground truth, so duplicates are penalized during training.

How is AP computed for one class?
?
Sort detections by score, mark TP or FP by matching, compute precision and recall cumulatively, make precision non-increasing, and take the area under the curve.

What is COCO AP?
?
The mean of 101-point AP over IoU thresholds 0.50 to 0.95 in steps of 0.05, averaged over classes.

Why are small objects hard for detectors?
?
A pixel of error costs a small box much more IoU, and small boxes may match no anchor and occupy few feature-map cells.

## Connections

- Before this: [Image Classification with CNNs](03-Image-Classification-with-CNNs.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Next: [Image Segmentation](05-Image-Segmentation.md) (Mask R-CNN adds a mask head to Faster R-CNN) and [Vision Transformers and Multimodal Models](06-Vision-Transformers-and-Multimodal-Models.md) for transformer backbones and open-vocabulary detection.
- Related: [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md) for backbones and receptive fields, [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md) for the foreground-background imbalance, [Search Ranking](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md) for another average-precision metric.
- Labs: [face detection with Haar cascades](../90-Archive/13-Computer-Vision/opencv/Faces), the classical sliding-window detector that CNN detectors replaced.

## Further reading

- Szeliski, *Computer Vision: Algorithms and Applications* (2nd edition, 2022, free online), chapter 6 (recognition), section on object detection.
- Girshick, Donahue, Darrell and Malik, "Rich feature hierarchies for accurate object detection and semantic segmentation" (R-CNN), CVPR 2014.
- Ren, He, Girshick and Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", NeurIPS 2015.
- Redmon, Divvala, Girshick and Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016.
- Lin, Goyal, Girshick, He and Dollar, "Focal Loss for Dense Object Detection" (RetinaNet), ICCV 2017.
- Carion et al., "End-to-End Object Detection with Transformers" (DETR), ECCV 2020.
- Everingham et al., "The PASCAL Visual Object Classes (VOC) Challenge", *IJCV* 88, 2010; Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014.
- [COCO detection evaluation](https://cocodataset.org/#detection-eval).
