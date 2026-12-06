---
type: concept
level: core
track: [ml]
status: solid
prereqs: [digital-images-and-opencv-fundamentals]
est_hours: 3
sources: [Szeliski - Computer Vision - Algorithms and Applications 2nd ed 2022 ch 3 and 7, Gonzalez and Woods - Digital Image Processing 4th ed 2018, Otsu - A Threshold Selection Method from Gray-Level Histograms - IEEE SMC 1979, Canny - A Computational Approach to Edge Detection - IEEE TPAMI 1986, Harris and Stephens - A Combined Corner and Edge Detector - Alvey Vision Conference 1988, Lowe - Distinctive Image Features from Scale-Invariant Keypoints - IJCV 2004, Rublee et al - ORB - ICCV 2011]
---

# Classical Image Processing

Before deep learning, vision was built from filters, thresholds, morphology and keypoints, and these tools are still the fastest answer for controlled imaging: documents, microscopy, industrial inspection, and preprocessing before a model.
They are also the vocabulary of CNNs: a convolution layer is a bank of learned filters.

## TL;DR

- Filtering slides a small kernel over the image; blurs average neighbors, derivative kernels (Sobel) respond to edges.
- Gaussian blur reduces noise smoothly; the median filter removes salt-and-pepper noise without blurring edges.
- Canny turns gradients into thin, connected edges with smoothing, non-maximum suppression and hysteresis.
- Otsu picks the global threshold that maximizes between-class variance; uneven lighting needs background correction or a local threshold.
- Morphological opening removes small specks, closing fills small holes; the structuring element size is a scale assumption.
- Keypoints (Harris, SIFT, ORB) are repeatable points with descriptors for matching across images: stitching, registration, tracking.

## Learning objectives

- Implement 2D filtering and explain correlation versus convolution.
- Choose a smoothing filter for a noise type and predict its noise reduction.
- Compute image gradients and explain each step of Canny.
- Compute Otsu's threshold and handle uneven illumination.
- Clean binary masks with morphology and count objects with connected components.
- Explain what keypoint detectors and descriptors do and when to use them instead of a CNN.

## Core concepts

### Filtering

Linear filtering replaces each pixel with a weighted sum of its neighborhood:

$$
g(i,j) = \sum_{u,v} k(u,v)\, f(i+u, j+v).
$$

That is cross-correlation; true convolution flips the kernel, $f(i-u, j-v)$.
For symmetric kernels (blurs) they agree; for the antisymmetric Sobel kernel, convolution is the negative of correlation.
Deep learning "convolution" layers compute cross-correlation, which does not matter because the kernel is learned.
Borders need a rule: zero padding, replicate, reflect or wrap; the choice changes the output near the edges.

| Filter | Kernel | Effect |
| :--- | :--- | :--- |
| Box (mean) | All $1/k^2$ | Blurs; reduces i.i.d. noise standard deviation by $1/k$ |
| Gaussian | $\propto e^{-(u^2+v^2)/2\sigma^2}$ | Smooth blur without ringing; separable, so cheap |
| Median | Nonlinear: neighborhood median | Removes impulse noise, preserves edges |
| Bilateral | Gaussian in space and in intensity | Smooths flat regions, keeps edges |
| Sobel | Derivative of a smoothed signal | Horizontal or vertical gradient |
| Laplacian | Second derivative | Blobs and zero crossings at edges |
| Unsharp mask | $f + \alpha(f - \text{blur}(f))$ | Sharpening |

For i.i.d. noise of standard deviation $\sigma_n$, a filter with weights $k$ leaves $\sigma_n \lVert k\rVert_2$; a $3\times3$ box gives $\sigma_n/3$, and a Gaussian of width $\sigma$ gives about $\sigma_n/(2\sqrt{\pi}\,\sigma)$.

### Edges and Canny

Edges are large intensity changes.
The Sobel kernels estimate $G_x = \partial f/\partial x$ and $G_y$, and the gradient magnitude $\sqrt{G_x^2 + G_y^2}$ peaks at edges.
Thresholding the magnitude gives thick, broken, noisy edges.
Canny (1986) fixes that in four steps:

```mermaid
flowchart LR
    A[Image] --> B[Gaussian blur, scale sigma]
    B --> C[Sobel gradients: magnitude and direction]
    C --> D[Non-maximum suppression: keep ridge pixels along the gradient direction]
    D --> E[Hysteresis: strong edges, plus weak edges connected to them]
    E --> F[Thin, connected edge map]
```

The blur scale $\sigma$ sets which edges count (larger ignores texture), and the two hysteresis thresholds trade broken edges against noise.

### Thresholding and Otsu

A threshold $t$ splits pixels into background and foreground.
Otsu (1979) chooses $t$ to maximize the between-class variance of the two groups,

$$
\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2,
$$

where $\omega$ are the class proportions and $\mu$ the class means; it is computed for all 256 levels from the cumulative histogram in one pass.
It works when the histogram is bimodal.
It fails when illumination varies across the image, because the same object is darker on one side than the background on the other.
Fixes: subtract an estimate of the background (a large blur or a morphological opening, the "rolling ball" idea), or threshold each pixel against its local neighborhood (adaptive thresholding).

### Morphology and connected components

Binary morphology probes a mask with a structuring element (SE):

- **Erosion** keeps pixels whose whole SE neighborhood is foreground: shrinks objects, deletes specks.
- **Dilation** adds pixels touched by the SE: grows objects, fills gaps.
- **Opening** (erode then dilate) removes components smaller than the SE and keeps the rest's shape.
- **Closing** (dilate then erode) fills holes and gaps smaller than the SE.

Connected-component labeling then counts and measures objects (area, bounding box, centroid), the classic "count the cells" pipeline.
The SE size encodes a belief about the smallest real object and the largest noise blob; too large and real objects break.

### Keypoints and descriptors

A keypoint is a location that can be found again in another view of the scene.
Corners are good keypoints because the image changes in every direction around them.
The Harris detector builds the structure tensor from smoothed gradient products,

$$
M = \begin{pmatrix} \sum G_x^2 & \sum G_x G_y \\ \sum G_x G_y & \sum G_y^2 \end{pmatrix}, \qquad R = \det M - k\,(\mathrm{tr}\, M)^2,
$$

which is large and positive only when both eigenvalues are large (a corner), negative on edges, and small on flat regions.

| Method | Detector | Descriptor | Invariance | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Harris | Structure tensor | None | Rotation | Corners only |
| SIFT (Lowe 2004) | Difference of Gaussians across scales | 128-d gradient histograms | Scale, rotation, some illumination | Patent expired 2020; in OpenCV main |
| ORB (Rublee et al. 2011) | FAST corners | 256-bit binary (rotated BRIEF) | Rotation, limited scale | Fast, Hamming distance |

Matching descriptors between images plus RANSAC to fit a homography gives panorama stitching, document alignment and visual odometry.
For recognition, learned CNN features replaced keypoint pipelines; for geometric matching of the same scene, keypoints (and learned successors) remain standard.

### When classical beats deep learning

```mermaid
flowchart TD
    A[Vision task] --> B{Controlled imaging: fixed camera, lighting, background?}
    B -- yes --> C{Objects defined by intensity, color or shape?}
    C -- yes --> D[Classical pipeline: blur, threshold, morphology, components]
    C -- no --> E[CNN or pretrained model]
    B -- no --> E
    E --> F[Classical preprocessing still useful: cropping, alignment, normalization]
```

A classical pipeline needs no labels, runs in milliseconds and is easy to audit; it breaks when imaging conditions change.

Not executed here: OpenCV is not installed in this repo's environment, so this snippet only shows the API.

```python
import cv2

blur = cv2.GaussianBlur(gray, ksize=(0, 0), sigmaX=2)
den = cv2.medianBlur(gray, 3)
edges = cv2.Canny(blur, threshold1=40, threshold2=100)
t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
local = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 61, 0)
opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
n, labels, stats, centroids = cv2.connectedComponentsWithStats(opened)
orb = cv2.ORB_create(nfeatures=1000)
kp, desc = orb.detectAndCompute(gray, None)
```

## Worked examples

All numbers below are computed in [code/classical_image_processing.py](code/classical_image_processing.py).
The test scenes are synthetic: three rectangles and a disk at intensity 150 on a background of 60, with Gaussian noise, so the true masks, boundaries and corners are known.

### Example 1: correlation and convolution

A handwritten sliding-window correlation with the Sobel x kernel matches `scipy.ndimage.correlate` exactly, and `scipy.ndimage.convolve` with the same kernel returns exactly its negative, because the Sobel kernel is antisymmetric.

### Example 2: which blur for which noise

On pure Gaussian noise with standard deviation 19.98:

- A $3\times3$ box filter leaves 6.64, a factor 0.332 against the theoretical $1/3$.
- A Gaussian with $\sigma = 1$ leaves 5.62, a factor 0.281 against the continuous-theory $1/(2\sqrt{\pi}) = 0.282$.

On a flat gray image with 5 percent salt-and-pepper pixels, the share of pixels left more than 10 gray levels off is 0.340 after the box filter, 0.208 after the Gaussian and 0.000 after a $3\times3$ median: linear filters smear impulses into their neighbors, the median discards them.

### Example 3: Otsu, and where it fails

On the scene with noise 25, Otsu's threshold is 101, identical to a brute-force search over all thresholds, and the foreground IoU with the true mask is 0.839.
Blurring with $\sigma = 2$ first moves the threshold to 102 and raises the IoU to 0.994: the noise, not the threshold, was the problem.

With a lighting ramp from -80 to +80 across the image (after the same blur):

| Method | IoU with true mask |
| :--- | ---: |
| Global Otsu (threshold 85) | 0.465 |
| Local mean threshold, $61\times61$ window | 0.682 |
| Background subtraction ($71\times71$ grey opening), then Otsu | 0.993 |

The local threshold struggles because a $61\times61$ window centered in an object sees mostly object pixels and splits it; a $71\times71$ square cannot fit inside any of the objects, so the grey opening erases them and keeps the lighting ramp as the background estimate, and subtracting that estimate restores a bimodal histogram.

![Global Otsu fails under uneven lighting; background subtraction fixes it; Canny gives thin edges](assets/thresholding-and-edges.png)

### Example 4: cleaning a mask with morphology

With noise 30 and no blur, Otsu's mask has 3,720 connected components for 4 true objects, and IoU 0.720.

| Structuring element | Components after opening | IoU after opening | IoU after opening then closing |
| :--- | ---: | ---: | ---: |
| $3\times3$ | 4 | 0.941 | 0.987 |
| $7\times7$ | 16 | 0.650 | 0.760 |

The small element removes every speck and leaves exactly the 4 objects; the large one is bigger than the noise holes inside objects can tolerate, so it fragments them.

### Example 5: Sobel threshold versus Canny

The true object boundaries have 908 pixels.
Counting an edge pixel as correct within 2 pixels of a true boundary:

| Method | Edge pixels | Precision | Recall |
| :--- | ---: | ---: | ---: |
| Sobel magnitude, top pixels (twice the boundary count) | 1,816 | 0.862 | 1.000 |
| Canny, $\sigma = 2$, hysteresis 40 and 100 | 957 | 1.000 | 1.000 |

Both find every boundary, but the thresholded magnitude is two pixels thick and includes noise responses, while Canny's edges are thin and clean.

### Example 6: Harris corners

On a lightly noisy scene, Harris responses with non-maximum suppression in $11\times11$ windows give 12 peaks: all 12 rectangle corners within 3 pixels, no spurious corners, and none on the disk, whose boundary is an edge everywhere.

## Pitfalls

- **Thresholding before denoising.**
  Blur first (Example 3); noise, not the threshold, often causes ragged masks.
- **Global thresholds under uneven lighting.**
  Estimate and subtract the background, or use adaptive thresholds with a window larger than the objects.
- **Structuring elements chosen by habit.**
  Size them from the smallest real object and the largest noise blob, and check the object count.
- **Tuning Canny thresholds on one image.**
  Normalize contrast first or set thresholds relative to the gradient distribution, and validate on several images.
- **Ignoring border handling.**
  Results within a kernel radius of the border depend on the padding mode; crop or choose reflect padding consistently.
- **Using classical pipelines outside controlled conditions.**
  When lighting, background or viewpoint vary, collect labels and train a model.

## Flashcards

#flashcards/ds/cv

Correlation versus convolution?
?
Convolution flips the kernel before sliding it; for symmetric kernels they are equal, and CNN layers actually compute correlation.

How much does a $k\times k$ box filter reduce i.i.d. noise?
?
By a factor $k$ in standard deviation, since the output is a mean of $k^2$ independent values.

Which filter removes salt-and-pepper noise best, and why?
?
The median filter: impulses are outliers in each neighborhood, so the median ignores them, while linear filters smear them.

What are Canny's four steps?
?
Gaussian smoothing, gradient magnitude and direction, non-maximum suppression to thin edges, hysteresis thresholding to keep weak edges connected to strong ones.

What does Otsu's method maximize?
?
The between-class variance $\omega_0\omega_1(\mu_0 - \mu_1)^2$ over all thresholds.

Why does a global threshold fail under uneven lighting, and what fixes it?
?
The same intensity is object on one side and background on the other; subtract an estimated background or use a local threshold.

Opening versus closing?
?
Opening (erode then dilate) removes specks smaller than the structuring element; closing (dilate then erode) fills holes and gaps smaller than it.

What does the Harris response measure?
?
Whether both eigenvalues of the local gradient structure tensor are large, which happens at corners; edges have one large eigenvalue.

What do SIFT and ORB provide beyond a corner detector?
?
Repeatable keypoints at multiple scales plus descriptors (128-d gradient histograms for SIFT, 256-bit binary for ORB) for matching points across images.

## Connections

- Before this: [Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md).
- Next: [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md) learn the filters; [Image Classification with CNNs](03-Image-Classification-with-CNNs.md); [Image Segmentation](05-Image-Segmentation.md) for learned masks and the same IoU metric.
- Related: [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md) for the median as a robust statistic.
- Labs: [OpenCV basics](../90-Archive/13-Computer-Vision/opencv/Basics) (thresholds, contours, transformations), [OpenCV advanced](../90-Archive/13-Computer-Vision/opencv/Advanced) (blurring, gradients, histograms, masking) and [face detection](../90-Archive/13-Computer-Vision/opencv/Faces) with Haar cascades.

## Further reading

- Szeliski, *Computer Vision: Algorithms and Applications* (2nd edition, 2022, free online), chapter 3 (image processing) and chapter 7 (feature detection and matching).
- Gonzalez and Woods, *Digital Image Processing* (4th edition, 2018): filtering, morphology and segmentation in depth.
- Otsu, "A Threshold Selection Method from Gray-Level Histograms", *IEEE Transactions on Systems, Man, and Cybernetics* 9(1), 1979.
- Canny, "A Computational Approach to Edge Detection", *IEEE TPAMI* 8(6), 1986.
- Harris and Stephens, "A Combined Corner and Edge Detector", Alvey Vision Conference, 1988.
- Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *IJCV* 60(2), 2004.
- Rublee, Rabaud, Konolige and Bradski, "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
- [OpenCV-Python tutorials: image processing](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html).
