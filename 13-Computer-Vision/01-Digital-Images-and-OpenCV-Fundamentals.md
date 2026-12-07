---
type: concept
level: foundation
track: [ml]
status: solid
prereqs: [numpy-arrays-broadcasting-and-vectorization]
est_hours: 2
sources: [Szeliski - Computer Vision - Algorithms and Applications 2nd ed 2022 ch 2 and 3, Gonzalez and Woods - Digital Image Processing 4th ed 2018, ITU-R Recommendation BT.601, https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html, https://pillow.readthedocs.io/en/stable/]
---

# Digital Images and OpenCV Fundamentals

To a computer an image is an array of numbers, and almost every bug in a vision pipeline is a bug about that array: wrong channel order, wrong dtype, wrong layout or wrong value range.
This note covers the representation, color spaces, geometric transforms and histograms that every later vision note assumes.

## TL;DR

- A color image is an `H x W x 3` array, usually `uint8` in `[0, 255]`; PyTorch wants `3 x H x W` floats, so conversion is a transpose plus a rescale.
- OpenCV loads images in BGR order; Pillow, Matplotlib and almost every pretrained model expect RGB.
- `uint8` arithmetic wraps around (200 + 100 = 44); convert to a wider or float type before arithmetic.
- HSV separates color (hue) from brightness (value), so color thresholds are far simpler in HSV than in RGB.
- Resizing down without averaging aliases fine detail; use area interpolation (`INTER_AREA`) to shrink and bilinear or bicubic to enlarge.
- Histogram equalization stretches contrast by mapping intensities through their cumulative distribution.

## Learning objectives

- Load an image and reason about its shape, dtype, layout, range and memory.
- Avoid the dtype, channel-order and layout bugs that break vision pipelines.
- Convert between RGB, grayscale and HSV and pick the right space for a task.
- Apply geometric transforms with affine matrices and choose an interpolation method.
- Compute and equalize an intensity histogram.

## Core concepts

### An image is an array

A digital image samples light on a grid.
Each grid cell is a pixel; each pixel stores one value per channel.

| Image type | Shape (NumPy, OpenCV, Pillow) | Typical dtype and range |
| :--- | :--- | :--- |
| Grayscale | `H x W` | `uint8`, 0 to 255 |
| Color | `H x W x 3` | `uint8`, 0 to 255 |
| With transparency | `H x W x 4` (RGBA) | `uint8` |
| Medical, scientific, HDR | `H x W` or more | `uint16` or `float32` |
| Model input (PyTorch) | `N x 3 x H x W` | `float32`, scaled and normalized |

Rows come first: `img[y, x]` is the pixel at row `y`, column `x`, with the origin at the top left.
OpenCV functions that take a size or a point use `(x, y)` or `(width, height)`, the opposite order; mixing them is a classic off-by-transpose bug.

Before a pretrained model, images are converted to float, scaled to `[0, 1]`, and normalized per channel with the statistics the model was trained with (for ImageNet models, mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`).

```mermaid
flowchart LR
    A[File: JPEG or PNG] --> B[Decode: H x W x 3 uint8]
    B --> C{Loaded with OpenCV?}
    C -- yes --> D[BGR to RGB]
    C -- no --> E[RGB]
    D --> E
    E --> F[Resize or crop]
    F --> G[To float, divide by 255]
    G --> H[Normalize with the model's mean and std]
    H --> I[Transpose to 3 x H x W, add batch axis]
```

### Data-type traps

`uint8` arithmetic is modular: values wrap around instead of saturating.
OpenCV's `cv2.add` saturates; NumPy's `+` wraps.
Convert to `int16`, `int32` or `float32` before arithmetic and clip before converting back.
Also check the range a library expects: some functions take floats in `[0, 1]`, others `uint8` in `[0, 255]`, and a float image in `[0, 255]` displays as all white in Matplotlib.

### Color spaces

| Space | Channels | Use it for |
| :--- | :--- | :--- |
| RGB | Red, green, blue | Display and model input |
| BGR | Same, reversed | OpenCV's in-memory order |
| Grayscale | Luma | Edges, thresholds, classical features |
| HSV | Hue, saturation, value | Color segmentation robust to brightness |
| Lab | Lightness, two color-opponent axes | Perceptual color differences, color transfer |
| YCrCb | Luma plus two chroma channels | Compression, skin detection |

Grayscale conversion is a weighted sum, not an average: BT.601 luma is

$$
Y = 0.299R + 0.587G + 0.114B,
$$

weighting green most because human vision is most sensitive to it.

HSV puts the color angle in one channel: with $M = \max(R,G,B)$, $m = \min(R,G,B)$ and $\Delta = M - m$, value is $V = M$, saturation is $S = \Delta / M$, and hue is the angle of the dominant channel, measured in sixths of a turn.
A blue sky has nearly the same hue in sun and shade, while its RGB values change a lot, so one hue interval selects it.
OpenCV stores 8-bit hue as 0 to 179 (degrees halved) rather than 0 to 359; check the convention before copying thresholds.

### Geometric transforms

An affine transform maps pixel coordinates with a $2\times3$ matrix $M$:

$$
\begin{pmatrix} x' \\ y' \end{pmatrix} = M \begin{pmatrix} x \\ y \\ 1 \end{pmatrix}.
$$

Translation, rotation, scaling and shear are all affine; a perspective (homography) transform needs a $3 \times 3$ matrix.
Implementations compute each output pixel by mapping it back into the input and interpolating:

| Interpolation | How | When |
| :--- | :--- | :--- |
| Nearest | Copy the closest pixel | Label masks (never invent new class ids) |
| Bilinear | Weighted mean of 4 neighbors | General enlarging, augmentation |
| Bicubic | 16 neighbors, sharper | Quality enlarging |
| Area | Mean over the covered input block | Shrinking: it low-pass filters, so it does not alias |

> [!warning] Common mistake
> Resizing a segmentation mask with bilinear interpolation creates fractional or nonexistent class ids at object borders.
> Resize masks with nearest-neighbor interpolation, and images with an appropriate smooth method.

Rotating an image of width $w$ and height $h$ by angle $\theta$ without cropping needs a canvas of $w|\cos\theta| + h|\sin\theta|$ by $w|\sin\theta| + h|\cos\theta|$ pixels.

### Histograms and equalization

The intensity histogram counts pixels per gray level.
Histogram equalization maps each level through the normalized cumulative histogram,

$$
T(k) = \mathrm{round}\left(255 \cdot \frac{\mathrm{CDF}(k) - \mathrm{CDF}_{\min}}{N - \mathrm{CDF}_{\min}}\right),
$$

so the output levels are spread across the full range.
Equalization is global and can amplify noise in flat regions; CLAHE (contrast-limited adaptive histogram equalization) equalizes tiles with a clip limit and is the usual choice for medical and low-light images.

### OpenCV equivalents

Not executed here: OpenCV is not installed in this repo's environment, so the runnable example uses NumPy, and this snippet only shows the API.

```python
import cv2

img = cv2.imread("photo.jpg")  # BGR, uint8, H x W x 3
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # BT.601 weights
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  # H in 0..179 for uint8
small = cv2.resize(img, (320, 214), interpolation=cv2.INTER_AREA)  # size is (width, height)
M = cv2.getRotationMatrix2D(center=(320, 213.5), angle=30, scale=1.0)
rotated = cv2.warpAffine(img, M, dsize=(640, 427))
eq = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
```

For data pipelines, Pillow (`PIL.Image`) decodes most formats in RGB, and `ImageOps.exif_transpose` applies the camera's orientation tag, which otherwise leaves phone photos sideways.

## Worked examples

All numbers below are computed in [code/digital_images_and_opencv_fundamentals.py](code/digital_images_and_opencv_fundamentals.py), using scikit-learn's bundled `china.jpg`.

### Example 1: what is in the array

The image has shape `(427, 640, 3)` and dtype `uint8`, so it occupies $427 \times 640 \times 3 = 819{,}840$ bytes.
The channel means are R 144.7, G 145.5, B 140.9, and the top-left pixel is `[174, 201, 231]`, a pale sky blue.
`np.transpose(img, (2, 0, 1))` gives the `3 x 427 x 640` layout PyTorch wants as a view that shares memory with the original; no pixels are copied until you make it contiguous.

### Example 2: wrap-around arithmetic

In `uint8`, 200 + 100 is 44 and 100 - 200 is 156.
Adding in `int16` and clipping gives the intended 255.

### Example 3: luma and the BGR trap

BT.601 luma differs from the plain channel average by 3.34 gray levels on average.
Treating BGR data as RGB (that is, swapping the red and blue weights) changes the grayscale value by 5.00 levels on average and by up to 38.85 levels on strongly colored pixels.
For a color image fed to an RGB model the error is worse: every red object becomes blue.

### Example 4: segmenting the sky in HSV

The handwritten HSV conversion matches Matplotlib's `rgb_to_hsv` to within $10^{-15}$, floating-point rounding.
The top-left sky pixel has hue 0.588 (about 212 degrees), saturation 0.247 and value 0.906.
The rule "hue between 0.5 and 0.7, saturation above 0.15, value above 0.3" selects 12.8 percent of the pixels.
They are mostly the bluer sky in the upper left, which holds 85.5 percent of the selected pixels, plus scattered patches of the pavilion; the paler sky on the right and the lake are mostly missed, and the bottom half of the image holds only 7.4 percent of the selection.
The selected pixels' brightness spans 0.53 to 1.00 (5th to 95th percentile): one hue interval covers both lit and shaded regions, but a fixed saturation threshold drops pale blues, so check a color mask on the image before trusting it.

![The HSV blue-hue mask selects most of the upper-left sky; histogram equalization restores contrast to a squeezed copy](assets/hsv-mask-and-equalization.png)

### Example 5: aliasing when shrinking

An image of alternating black and white one-pixel stripes has mean 127.5.
Halving its width by taking every second pixel (nearest neighbor) returns a completely black image; area averaging returns a uniform gray of 127.5, the correct average.
The same effect turns fine textures (fabric, brick, text) into moire patterns when images are shrunk carelessly before training.

### Example 6: rotation as a matrix

Rotating about the center by 30 degrees gives

$$
M = \begin{pmatrix} 0.866 & 0.5 & -63.878 \\ -0.5 & 0.866 & 188.604 \end{pmatrix},
$$

which maps the center $(320, 213.5)$ to itself.
The rotated image's bounding box is $767.8 \times 689.8$ pixels, matching $w\cos\theta + h\sin\theta$ and $w\sin\theta + h\cos\theta$; on the original $640 \times 427$ canvas the corners are cut off.

### Example 7: equalizing a low-contrast image

| Image | Standard deviation | 1st to 99th percentile range |
| :--- | ---: | ---: |
| Original grayscale | 82.7 | 247.0 |
| Squeezed into levels 80 to 160 | 26.0 | 78.0 |
| Squeezed, then equalized | 74.8 | 253.0 |

Equalization recovers most of the contrast, but the output histogram has gaps: it can only move the at most 81 input levels around, not create new ones.

## Pitfalls

- **BGR fed to an RGB model.**
  Convert with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` right after `imread`, and assert the order in tests with a known red image.
- **`uint8` overflow in arithmetic.**
  Convert to float or a wider integer type first, and clip before converting back.
- **Wrong normalization for a pretrained model.**
  Use the exact mean, standard deviation and value range the model was trained with; check the model card.
- **Bilinear resizing of label masks.**
  Use nearest-neighbor for masks and keep image and mask transforms in sync.
- **Shrinking without anti-aliasing.**
  Use area interpolation or blur before subsampling.
- **Ignoring EXIF orientation.**
  Apply the orientation tag when decoding, or sideways photos get the wrong labels and boxes.
- **Swapping `(x, y)` and `(row, col)`.**
  NumPy indexes `[row, col]`; OpenCV sizes and points are `(x, y)` or `(width, height)`.

## Flashcards

#flashcards/ds/cv

What shape and dtype does a decoded color image usually have, and what does PyTorch want?
?
`H x W x 3` `uint8` in `[0, 255]`; PyTorch wants float `3 x H x W` (batched `N x 3 x H x W`), scaled and normalized.

In which channel order does `cv2.imread` return color images?
?
BGR; convert to RGB before display with Matplotlib or input to most pretrained models.

What is 200 + 100 in NumPy `uint8` arithmetic?
?
44, because `uint8` wraps modulo 256; OpenCV's `cv2.add` saturates at 255 instead.

Give the BT.601 grayscale weights.
?
$Y = 0.299R + 0.587G + 0.114B$.

Why threshold color in HSV rather than RGB?
?
Hue isolates the color angle from brightness, so one hue interval selects an object in light and shadow, while RGB values all change with brightness.

Which interpolation should you use to shrink an image, and which for a label mask?
?
Area interpolation to shrink (it averages and avoids aliasing); nearest neighbor for label masks so no invalid class ids appear.

How does histogram equalization work?
?
It maps each gray level through the normalized cumulative histogram so output levels spread over the full range.

What canvas size holds a $w \times h$ image rotated by $\theta$ without cropping?
?
$w|\cos\theta| + h|\sin\theta|$ wide by $w|\sin\theta| + h|\cos\theta|$ high.

## Connections

- Before this: [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md).
- Next: [Classical Image Processing](02-Classical-Image-Processing.md) for filters, edges and thresholds; [Image Classification with CNNs](03-Image-Classification-with-CNNs.md) for the model input pipeline.
- Related: [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) for images as unstructured data, [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md) for storage formats.
- In The-Distinguished-Engineer: [Multimodality](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_07_Multimodality.md) for how resolution and preprocessing affect images sent to vision-language models.
- Labs: [OpenCV basics](../90-Archive/13-Computer-Vision/opencv/Basics) (reading, drawing, transformations, thresholds) and [OpenCV advanced](../90-Archive/13-Computer-Vision/opencv/Advanced) (color spaces, histograms, masking, resizing).

## Further reading

- Szeliski, *Computer Vision: Algorithms and Applications* (2nd edition, 2022, free online), chapter 2 (image formation) and chapter 3 (image processing).
- Gonzalez and Woods, *Digital Image Processing* (4th edition, 2018): the standard reference for intensity transforms and histograms.
- ITU-R Recommendation BT.601: the luma weights used by OpenCV and most libraries.
- [OpenCV-Python tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html).
- [Pillow documentation](https://pillow.readthedocs.io/en/stable/).
