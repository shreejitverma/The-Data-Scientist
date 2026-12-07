---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [image-classification-with-cnns, object-detection, classical-image-processing]
est_hours: 4
sources: [Long Shelhamer and Darrell - Fully Convolutional Networks for Semantic Segmentation - CVPR 2015, Ronneberger Fischer and Brox - U-Net - MICCAI 2015, He Gkioxari Dollar and Girshick - Mask R-CNN - ICCV 2017, Kirillov et al - Panoptic Segmentation - CVPR 2019, Milletari Navab and Ahmadi - V-Net - 3DV 2016, Kirillov et al - Segment Anything - ICCV 2023, Chen et al - DeepLab - IEEE TPAMI 2018]
---

# Image Segmentation

Segmentation labels every pixel: which class it belongs to, and for countable things, which object.
It is the task behind medical image measurement, satellite land-cover maps, defect inspection and background removal, and its metrics punish exactly the mistakes that matter there: missed small structures and sloppy boundaries.

## TL;DR

- Semantic segmentation assigns a class to each pixel; instance segmentation also separates objects of the same class; panoptic segmentation does both for "things" and "stuff".
- Encoder-decoder networks downsample for context and upsample for resolution; U-Net's skip connections carry fine detail from encoder to decoder.
- Mask R-CNN adds a mask head to a two-stage detector, giving one mask per detected instance.
- Judge masks with IoU (Jaccard) or Dice, which are monotonically related ($\mathrm{Dice} = 2\mathrm{IoU}/(1+\mathrm{IoU})$); pixel accuracy is misleading when the foreground is small.
- With small foregrounds, add a Dice term to cross-entropy (or weight the classes): plain BCE can get stuck predicting background.
- Promptable foundation models (Segment Anything) segment objects from a click or box without task-specific training; use them to speed up labeling and as strong baselines.

## Learning objectives

- Distinguish semantic, instance and panoptic segmentation and pick the right one for a task.
- Explain FCN, U-Net and Mask R-CNN architectures at the level of data flow.
- Compute IoU, Dice, mean IoU and panoptic quality, and explain when each misleads.
- Choose losses for imbalanced segmentation and diagnose a model stuck on the majority class.
- Use promptable segmentation models in a labeling and evaluation workflow.

## Core concepts

### Three tasks

| Task | Output | Example | Typical metric |
| :--- | :--- | :--- | :--- |
| Semantic | One class per pixel | Road, sky, building | Mean IoU over classes |
| Instance | A mask per object, with class and score | Each car, each cell | Mask AP (as in detection) |
| Panoptic | Class per pixel plus instance id for countable classes | Each car and the road | Panoptic quality (PQ) |

"Things" are countable objects (cars, people, cells); "stuff" is amorphous (sky, grass, road).
If you need counts or per-object measurements (cell sizes, number of defects), you need instances, not just a semantic mask: touching objects merge in a semantic mask.

### Architectures

```mermaid
flowchart LR
    subgraph UNET[U-Net]
    I[Image] --> E1[Encoder level 1] --> E2[Encoder level 2] --> B[Bottleneck: coarse, wide context]
    B --> D2[Decoder level 2] --> D1[Decoder level 1] --> O[Per-pixel logits]
    E2 -. skip: concatenate features .-> D2
    E1 -. skip: concatenate features .-> D1
    end
```

- **FCN** (Long et al., 2015) replaced a classifier's dense layers with convolutions and upsampled the coarse output.
- **U-Net** (Ronneberger et al., 2015) mirrors the encoder with a decoder and concatenates encoder features into the decoder at each scale, so boundaries stay sharp; it remains the default for medical and scientific images and the denoiser inside diffusion models ([Diffusion Models](../11-Deep-Learning/11-Diffusion-Models.md)).
- **DeepLab** uses dilated (atrous) convolutions and spatial pyramid pooling to keep resolution while widening the receptive field.
- **Mask R-CNN** (He et al., 2017) adds a small FCN mask head to Faster R-CNN ([Object Detection](04-Object-Detection.md)) and uses RoIAlign to keep masks aligned with pixels.
- **Transformer-based** models (SegFormer, Mask2Former) treat segmentation as predicting a set of masks with classes, unifying semantic, instance and panoptic segmentation.

Upsampling uses bilinear interpolation followed by convolution, or transposed convolutions (which can create checkerboard artifacts).

### Metrics

For a predicted mask $P$ and true mask $T$:

$$
\mathrm{IoU} = \frac{|P \cap T|}{|P \cup T|}, \qquad \mathrm{Dice} = \frac{2|P \cap T|}{|P| + |T|} = \frac{2\,\mathrm{IoU}}{1 + \mathrm{IoU}} .
$$

Dice is the F1 score of pixel classification; it is always at least as large as IoU, and both rank models identically on a single mask, but averages over images can differ.
Mean IoU averages per-class IoU across classes, so rare classes count as much as common ones.

Panoptic quality (Kirillov et al., 2019) matches predicted and true segments with IoU above 0.5 (which makes matching unique) and combines segmentation and recognition quality:

$$
\mathrm{PQ} = \frac{\sum_{(p,g)\in TP} \mathrm{IoU}(p,g)}{|TP| + \tfrac12|FP| + \tfrac12|FN|} = \underbrace{\frac{\sum_{TP}\mathrm{IoU}}{|TP|}}_{\text{SQ}} \times \underbrace{\frac{|TP|}{|TP| + \tfrac12|FP| + \tfrac12|FN|}}_{\text{RQ}} .
$$

For thin structures (vessels, roads, cracks) region metrics underweight boundary errors; boundary F-score or Hausdorff distance are the usual complements in medical imaging.

### Losses and class imbalance

Per-pixel cross-entropy treats every pixel as an independent example, so when the foreground is a few percent of pixels the easy solution "everything is background" already has low loss.
Remedies:

- **Class-weighted cross-entropy** or **focal loss**.
- **Soft Dice loss** (Milletari et al., 2016), $1 - \frac{2\sum p_i y_i + \epsilon}{\sum p_i + \sum y_i + \epsilon}$, computed on probabilities, which measures overlap directly and is insensitive to the number of background pixels.
- **Cross-entropy plus Dice**, the common default: cross-entropy gives smooth per-pixel gradients, Dice keeps the foreground from being ignored.
- **Patch sampling** that oversamples crops containing foreground.

> [!warning] Common mistake
> Reporting pixel accuracy.
> A model that predicts background everywhere scores 98 percent pixel accuracy when the object covers 2 percent of the image, and IoU 0.

### Promptable and foundation models

Segment Anything (SAM, Kirillov et al., 2023) was trained on over a billion masks and returns masks for points, boxes or a coarse mask as prompts, without task-specific training.
Practical uses:

- **Labeling**: an annotator clicks once per object and corrects; labeling speed rises by a large factor.
- **Baselines**: combine a detector (boxes) with SAM (masks) for instance segmentation with no mask labels.
- **Limits**: SAM gives class-agnostic masks (no labels), and quality drops on domains far from natural photos (microscopy, remote sensing, medical), where fine-tuned or domain variants exist.

Not executed here: torchvision's segmentation models and the segment-anything package are not installed in this repo's environment, so this snippet only shows the API.

```python
import torch
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).eval()
with torch.no_grad():
    logits = model(batch)["out"]  # N x 21 x H x W
masks = logits.argmax(1)

from segment_anything import sam_model_registry, SamPredictor

sam = sam_model_registry["vit_b"](checkpoint="sam_vit_b.pth")
predictor = SamPredictor(sam)
predictor.set_image(rgb_image)  # H x W x 3 uint8, RGB
masks, scores, _ = predictor.predict(box=np.array([x1, y1, x2, y2]))
```

### Doing segmentation as a data scientist

- **Labels are expensive**: polygon or brush annotation per object; use model-assisted labeling and audit agreement on a shared sample (inter-annotator IoU sets the ceiling).
- **Tiling**: large images (satellite, slides) are cut into overlapping tiles; predict, then stitch with the overlap averaged.
- **Splits** by patient, site, scene or geography, never by tile ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- **Masks are resized with nearest-neighbor** interpolation and augmented with the same geometric transform as the image ([Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md)).
- **Evaluate the decision**, not only IoU: an area estimate, a count, a defect flag.

## Worked examples

All numbers below are computed in [code/image_segmentation.py](code/image_segmentation.py).

### Example 1: IoU, Dice and pixel accuracy

A $4 \times 4$ true square (16 pixels) and a prediction shifted one pixel diagonally overlap in 9 pixels: IoU $= 9/23 = 0.391$ and Dice $= 18/32 = 0.562$, exactly $2(0.391)/1.391$.
In a $100 \times 100$ image whose only object covers 196 pixels (about 2 percent), predicting background everywhere gives pixel accuracy 0.9804 and IoU 0.

### Example 2: panoptic quality by hand

Three true instances and three predictions: two predictions match true instances with IoU 0.9 and 0.6, one prediction matches nothing (FP) and one true instance is missed (FN).

- SQ $= (0.9 + 0.6)/2 = 0.750$.
- RQ $= 2/(2 + 0.5 + 0.5) = 0.667$.
- PQ $= 1.5/3 = 0.500 = \mathrm{SQ}\times\mathrm{RQ}$.

### Example 3: thresholding versus encoder-decoders versus U-Net

Synthetic $32 \times 32$ scenes hold one to three bright disks or squares under a lighting ramp in a random direction plus noise; foreground is 9.2 percent of test pixels.
Each network trains for 10 epochs on 400 scenes and is tested on 300; "count" is the share of test images whose number of connected components matches the truth.

| Method | IoU | Dice | Correct count |
| :--- | ---: | ---: | ---: |
| Global Otsu threshold per image | 0.196 | 0.314 | 0.000 |
| Encoder-decoder without skips, BCE | about 0.6 | about 0.75 | about 0.7 |
| U-Net, BCE, seed 0 | 0.00 | 0.00 | 0.00 |
| U-Net, BCE, seed 1 | about 0.8 | about 0.9 | about 0.9 |
| U-Net, BCE plus Dice, seed 0 | about 0.8 | about 0.9 | about 0.9 |
| U-Net, BCE plus Dice, seed 1 | about 0.8 | about 0.9 | about 0.9 |

Otsu is exact; the trained networks' scores move between platforms (macOS arm64 and Linux x86_64 use different floating-point kernels), by up to about 7 points for the U-Nets and several points for the encoder-decoder without skips, about as much as changing the seed, so they are approximate: the example asserts the trained U-Net scores within 0.08 and the encoder-decoder's within 0.15.

- The lighting ramp defeats a global threshold, as in [Classical Image Processing](02-Classical-Image-Processing.md).
- Skip connections are worth roughly 12 to 27 IoU points over the same encoder-decoder without them: the decoder gets back the fine spatial detail lost in pooling.
- With plain BCE, one of two seeds never left the all-background solution within the training budget; with the Dice term both seeds trained, and both reached about the level of the successful BCE run.
  One stuck seed in two is the kind of failure a single-seed experiment hides, and the reason to check that a segmentation model predicts any foreground at all before reading its metrics.
- Even the best masks get the component count right in only about 90 percent of images.
  The truth count is also taken from connected components of the semantic mask, so objects that touch merge on both sides and do not cause these misses.
  The misses are prediction errors: a thin bridge that joins two shapes, a small shape that is missed, a shape split in two, or a stray speck.
  Counting real objects still needs instance segmentation, because connected components of any semantic mask merge touching objects.

## Pitfalls

- **Pixel accuracy as the metric.**
  Report IoU or Dice per class and mean IoU; for counts, an instance metric.
- **Plain cross-entropy with a tiny foreground.**
  Add a Dice term, weight classes or oversample foreground crops, and check that predictions are not all background.
- **Single-seed conclusions.**
  Segmentation training can fail silently on one seed; run at least two before comparing methods.
- **Resizing masks with bilinear interpolation.**
  Use nearest-neighbor for label masks.
- **Tile-level random splits.**
  Neighboring tiles of the same image leak; split by image, patient or region.
- **Ignoring annotation quality.**
  Measure inter-annotator IoU; a model cannot be judged more precisely than its labels.
- **Semantic masks for counting.**
  Touching objects merge; use instance segmentation or a watershed split.

## Flashcards

#flashcards/ds/cv

Semantic versus instance versus panoptic segmentation?
?
Semantic labels each pixel with a class; instance separates individual objects; panoptic gives every pixel a class and an instance id for countable classes.

What do U-Net's skip connections do?
?
They concatenate high-resolution encoder features into the decoder at each scale, restoring spatial detail lost by downsampling so boundaries stay sharp.

Relate Dice and IoU.
?
$\mathrm{Dice} = 2\mathrm{IoU}/(1 + \mathrm{IoU})$; Dice is the pixel-level F1 score and is always at least IoU.

Why is pixel accuracy misleading for segmentation?
?
When the object is a small share of pixels, predicting all background scores near-perfect accuracy with zero IoU.

Write the soft Dice loss.
?
$1 - \frac{2\sum_i p_i y_i + \epsilon}{\sum_i p_i + \sum_i y_i + \epsilon}$ on predicted probabilities $p_i$ and labels $y_i$.

Why combine cross-entropy with Dice loss?
?
Cross-entropy gives smooth per-pixel gradients; Dice measures overlap directly and is insensitive to the many background pixels, so the foreground is not ignored.

Define panoptic quality.
?
Sum of IoUs of matched segments divided by $|TP| + \frac12|FP| + \frac12|FN|$, which equals segmentation quality times recognition quality.

How does Mask R-CNN produce instance masks?
?
It adds a small fully convolutional mask head to Faster R-CNN that predicts a mask inside each detected box, using RoIAlign for pixel-accurate features.

What does Segment Anything take as input and return?
?
An image plus prompts (points, boxes or a rough mask), returning class-agnostic masks; it needs no task-specific training.

## Connections

- Before this: [Image Classification with CNNs](03-Image-Classification-with-CNNs.md), [Object Detection](04-Object-Detection.md) and [Classical Image Processing](02-Classical-Image-Processing.md).
- Related: [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md) for receptive fields and dilation, [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for F1, of which Dice is the pixel version, [Geospatial Data Science](../15-Applied-Domains/06-Geospatial-Data-Science.md) for spatial splits of tiles.
- Next: [Vision Transformers and Multimodal Models](06-Vision-Transformers-and-Multimodal-Models.md) for the ViT encoders behind SAM.
- Labs: [OpenCV masking and bitwise operations](../90-Archive/13-Computer-Vision/opencv/Advanced) and [contours and thresholds](../90-Archive/13-Computer-Vision/opencv/Basics).

## Further reading

- Szeliski, *Computer Vision: Algorithms and Applications* (2nd edition, 2022, free online), chapter 6 on semantic and instance segmentation.
- Long, Shelhamer and Darrell, "Fully Convolutional Networks for Semantic Segmentation", CVPR 2015.
- Ronneberger, Fischer and Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
- Chen, Papandreou, Kokkinos, Murphy and Yuille, "DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs", *IEEE TPAMI* 40(4), 2018.
- He, Gkioxari, Dollar and Girshick, "Mask R-CNN", ICCV 2017.
- Milletari, Navab and Ahmadi, "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation", 3DV 2016: the Dice loss.
- Kirillov, He, Girshick, Rother and Dollar, "Panoptic Segmentation", CVPR 2019.
- Kirillov et al., "Segment Anything", ICCV 2023.
