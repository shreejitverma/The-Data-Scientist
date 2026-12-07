---
type: concept
level: core
track: [ml]
status: solid
prereqs: [convolutional-neural-networks, pytorch-fundamentals, digital-images-and-opencv-fundamentals]
est_hours: 4
sources: [Krizhevsky Sutskever and Hinton - ImageNet Classification with Deep Convolutional Neural Networks - NeurIPS 2012, He et al - Deep Residual Learning for Image Recognition - CVPR 2016, Yosinski et al - How transferable are features in deep neural networks - NeurIPS 2014, Kornblith Shlens and Le - Do Better ImageNet Models Transfer Better - CVPR 2019, Shorten and Khoshgoftaar - A survey on Image Data Augmentation for Deep Learning - Journal of Big Data 2019, Northcutt Athalye and Mueller - Pervasive Label Errors in Test Sets - NeurIPS 2021 Datasets and Benchmarks, https://pytorch.org/vision/stable/models.html]
---

# Image Classification with CNNs

Image classification assigns one label to a whole image: defect or not, product category, diagnosis, species.
The modeling recipe is settled (start from a pretrained backbone and fine-tune), so the work that decides success is the data science around it: splits, baselines, augmentation, transfer choices and error analysis.

## TL;DR

- Split by the unit that will be new in production (patient, product, camera, session), not by image; near-duplicates across splits inflate accuracy.
- Always run a cheap baseline (logistic regression on pixels or on pretrained embeddings) to know what the CNN adds.
- Convolutions share weights across positions, so CNNs tolerate small translations far better than dense models; augmentation teaches the invariances you need at deployment.
- Transfer learning: freeze a pretrained backbone and train a head when labels are few and domains are close; fine-tune everything with a smaller learning rate when you have more labels or a domain gap.
- Evaluate with per-class metrics and a confusion matrix, then look at the most confident errors; many are label errors.
- Choose hyperparameters, including the fine-tuning learning rate, on validation data only.

## Learning objectives

- Design train, validation and test splits for image data and spot leakage.
- Build baselines and a small CNN in PyTorch and compare them fairly.
- Choose augmentations that encode real invariances and measure their effect.
- Apply transfer learning (feature extraction versus fine-tuning) and pick the strategy and learning rate on validation data.
- Perform error analysis with a confusion matrix, per-class recall and confident mistakes.

## Core concepts

### The workflow

```mermaid
flowchart TD
    A[Collect images and labels] --> B[Audit: duplicates, label noise, class balance, resolution]
    B --> C[Split by group: train, validation, test]
    C --> D[Baselines: majority class, linear model on pixels or embeddings]
    D --> E[Pretrained backbone: linear probe, then fine-tune]
    E --> F[Augmentation and regularization tuned on validation]
    F --> G[Test once: per-class metrics, confusion matrix, calibration]
    G --> H[Error analysis: confident mistakes, slices, label errors]
    H --> B
```

### Why convolutions

A convolutional layer applies the same small filter at every position, so a stroke detector learned in one corner works everywhere, with far fewer parameters than a dense layer.
Pooling and global average pooling then make the output depend less on exact positions.
The mechanics (output sizes, receptive fields, residual connections) are in [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md); the training loop is in [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md).

| Backbone family | Era | Why it matters |
| :--- | :--- | :--- |
| AlexNet, VGG | 2012 to 2014 | Showed deep CNNs win on ImageNet; VGG's 3x3 stacks |
| ResNet | 2015 | Residual connections made 50 to 152 layers trainable; still the default baseline |
| EfficientNet, MobileNet | 2017 to 2019 | Accuracy per FLOP for mobile and edge |
| ConvNeXt | 2022 | A CNN modernized with transformer-era design, competitive with ViTs |
| Vision transformers | 2020 onward | Strongest with large-scale pretraining ([Vision Transformers](06-Vision-Transformers-and-Multimodal-Models.md)) |

### Data splits and leakage

Image datasets are full of near-duplicates: burst photos, video frames, multiple scans of one patient, the same product shot from three angles.
A random split puts siblings on both sides and measures memorization.
Split with `GroupKFold` or `GroupShuffleSplit` on the true unit ([Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)), and deduplicate with perceptual hashes or embedding similarity before splitting.
Also watch for shortcut features: hospital markers on X-rays, watermarks, backgrounds that correlate with the label.

### Augmentation

Augmentation creates label-preserving variants of training images, encoding invariances the model should have.

| Augmentation | Invariance it teaches | Unsafe when |
| :--- | :--- | :--- |
| Random crop and translation | Position | The label depends on position, or crops cut off the object |
| Horizontal flip | Mirror symmetry | Text, digits, left-right anatomy |
| Rotation | Orientation | Orientation carries meaning (6 versus 9, up versus down) |
| Color jitter, brightness | Lighting and camera | Color is the label (ripeness, rust) |
| Blur, noise, JPEG compression | Image quality | Fine texture is the signal |
| Mixup, CutMix | Smoother decision boundaries | Very few classes with distinct shapes |
| RandAugment, AutoAugment | A policy over many of the above | Tune its strength on validation |

The test is always: would a human labeler give the augmented image the same label, and will production images vary in this way?

### Transfer learning

Features learned on a large, diverse dataset (ImageNet's 1.28 million images in 1,000 classes) are general in the early layers (edges, textures) and more task-specific in later ones (Yosinski et al., 2014).

| Strategy | What trains | When |
| :--- | :--- | :--- |
| Linear probe or frozen features | Only a new head | Very few labels, target close to the source domain |
| Fine-tune top layers | Head plus last blocks | Moderate labels |
| Fine-tune everything | All layers, smaller learning rate for the backbone | Enough labels or a real domain gap |
| From scratch | Everything, random init | Huge labeled set in a very different domain |

Frozen features are only as good as the source: features from a narrow source task do not separate new classes.
Fine-tuning recovers from that because it adapts the features, which is why it is the default when you have more than a handful of labels per class.
Details, learning-rate schedules and parameter-efficient variants are in [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md).

Not executed here: torchvision and its pretrained weights are not installed in this repo's environment, so this snippet only shows the API.

```python
import torch, torchvision
from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.IMAGENET1K_V2
model = resnet50(weights=weights)
preprocess = weights.transforms()  # the exact resize, crop and normalization
for p in model.parameters():
    p.requires_grad = False  # feature extraction
model.fc = torch.nn.Linear(model.fc.in_features, n_classes)  # new head, trainable
# Fine-tuning instead: unfreeze, and give the backbone a 10x smaller learning rate than the head
opt = torch.optim.AdamW(
    [
        {"params": [p for n, p in model.named_parameters() if not n.startswith("fc")], "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ],
    weight_decay=0.05,
)
```

### Evaluation and error analysis

- **Metrics**: accuracy for balanced classes; per-class precision and recall, macro F1 and top-k accuracy otherwise ([Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).
- **Confusion matrix**: which classes are confused tells you whether to collect data, merge classes or fix labels.
- **Confident mistakes**: sort errors by the model's confidence; the most confident ones are often label errors (Northcutt et al. found label errors in the test sets of common benchmarks).
- **Slices**: accuracy by camera, site, lighting, resolution or demographic group.
- **Robustness**: evaluate on perturbed copies (shifts, blur, compression) that mimic production variation.
- **Calibration**: CNNs are often overconfident; calibrate before using probabilities ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).

> [!tip] Intuition
> The confusion matrix is a to-do list.
> Each large off-diagonal cell is either a labeling problem, a data-collection problem or a genuinely hard distinction, and each needs a different fix.

## Worked examples

All numbers below are computed in [code/image_classification_with_cnns.py](code/image_classification_with_cnns.py), on scikit-learn's 1,797 handwritten digits ($8 \times 8$ pixels), small enough to train CNNs on a CPU in seconds.
The split is stratified: 1,077 training, 360 validation and 360 test images.

### Example 1: baselines, a CNN, and robustness to a one-pixel shift

Each model is also evaluated on the 8 copies of the test set shifted by one pixel in each direction, a mild version of the framing variation real cameras produce.

| Model | Parameters | Test accuracy | Accuracy on shifted test images |
| :--- | ---: | ---: | ---: |
| Logistic regression on pixels | 650 | 0.96 | 0.30 |
| MLP (one hidden layer of 128) | 9,610 | 0.98 | 0.33 |
| CNN (3 conv layers, global average pooling) | 23,946 | 0.98 | 0.63 |
| Same CNN trained with random one-pixel shifts | 23,946 | 0.98 | 0.97 |

The trained networks' accuracies move by about a point between platforms (macOS arm64 and Linux x86_64 use different floating-point kernels), so the table values are approximate: the example asserts them within 0.01 to 0.04.
On the clean test set all four are within a few points of each other, so test accuracy alone would not separate them.
A one-pixel shift collapses the pixel-based models to around a third correct, while the CNN keeps about 63 percent and the augmented CNN about 97 percent: weight sharing gives partial translation tolerance, augmentation completes it.

### Example 2: augmentation with very few labels

With only 10 training images per class (100 in total), mean over 3 seeds, each value about right to within 0.03:

| Training | Clean test accuracy | Shifted test accuracy |
| :--- | ---: | ---: |
| No augmentation | 0.91 | 0.57 |
| Random one-pixel shifts | 0.86 | 0.82 |

The seed-to-seed standard deviation of clean accuracy is a few hundredths in both rows; the example asserts it lies between 0.015 and 0.06.

On $8 \times 8$ digits that fill the frame, a one-pixel shift often pushes part of a stroke out of the image, so the augmented training set is harder than the clean test set and clean accuracy drops.
Robustness to shifts rises sharply.
Augmentation is a statement about the deployment distribution: worth it when production images vary that way, a cost when they do not.

### Example 3: transfer from a related task

A CNN is pretrained on digits 0 to 4 with all their training images; the target task is digits 5 to 9 with only 5 labeled images per class.
For each strategy the learning rate (0.003 or 0.01) is chosen by validation accuracy, then reported on the test set, mean over 3 seeds, each value about right to within 0.03:

| Strategy | Validation accuracy | Test accuracy |
| :--- | ---: | ---: |
| From scratch | 0.86 | 0.84 |
| Frozen pretrained features, new head | 0.59 | 0.54 |
| Fine-tune all layers | 0.84 | 0.82 |

Frozen features from a narrow source (five digit classes) separate the new classes poorly: about 0.54.
Fine-tuning all layers adapts them and reaches about 0.82, but training from scratch matches it within five points on both validation and test, so here the pretraining buys essentially nothing.
That is the honest lesson: ImageNet transfer works because its source is large and diverse, and a narrow source can give zero or negative transfer.
Always compare against training from scratch and a linear probe, with the learning rate chosen on validation for each.

### Example 4: error analysis

The augmented CNN from Example 1 makes fewer than 10 errors on 360 test images.
No confusion occurs more than 3 times and every digit keeps a recall above 0.9.
Which few images fail depends on floating-point details, so the exact error count differs between macOS arm64 and Linux x86_64 runs of the same seeded code.
With so few errors the next step is to look at each misclassified image: some are ambiguous even to a human, which is the ceiling a better model cannot pass.

## Pitfalls

- **Random image-level splits with near-duplicates.**
  Split by patient, product, session or camera, and deduplicate first.
- **Skipping the baseline.**
  A linear model on pretrained embeddings is often close to full fine-tuning; know the gap before spending GPU time.
- **Augmentations that change the label.**
  Flipping text, rotating digits, recoloring when color matters; check a grid of augmented samples by eye.
- **Wrong preprocessing for a pretrained model.**
  Use the weights' own transforms (resize, crop, normalization, RGB order).
- **Choosing the fine-tuning learning rate or epoch on the test set.**
  Select on validation, report test once (Example 3 does this).
- **Trusting overall accuracy.**
  Read per-class recall, the confusion matrix and the most confident errors; fix labels before tuning models.
- **Evaluating only on clean images.**
  Test on perturbations that mimic production (shift, blur, compression, lighting).

## Flashcards

#flashcards/ds/cv

Why must image datasets be split by group rather than by image?
?
Near-duplicates (frames, bursts, multiple scans of one patient, multiple shots of one product) on both sides of a random split measure memorization, not generalization.

Why do CNNs tolerate small translations better than an MLP on pixels?
?
Convolutions share weights across positions and pooling aggregates over them, so a shifted pattern produces shifted, similar features; an MLP has a separate weight for every pixel.

What does data augmentation encode?
?
Invariances the model should have at deployment; each transform must preserve the label and reflect variation that production images really show.

Feature extraction versus fine-tuning?
?
Feature extraction freezes the pretrained backbone and trains a new head; fine-tuning also updates backbone weights, usually with a smaller learning rate, adapting features to the new task.

When do frozen pretrained features work poorly?
?
When the source task was narrow or the domain differs, so the features do not separate the new classes; fine-tuning adapts them.

How should the fine-tuning learning rate be chosen?
?
On a validation split, separately for each strategy, never on the test set.

What do the most confident errors of a classifier often reveal?
?
Label errors in the data, plus systematic confusions worth fixing with data or class definitions.

What is a linear probe and why run it first?
?
Logistic regression on frozen embeddings from a pretrained backbone; it is cheap and shows how much of the task pretrained features already solve.

## Connections

- Before this: [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md), [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) and [Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md).
- Next: [Object Detection](04-Object-Detection.md), [Image Segmentation](05-Image-Segmentation.md) and [Vision Transformers and Multimodal Models](06-Vision-Transformers-and-Multimodal-Models.md).
- Related: [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md), [Regularization and Normalization](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md), [Debugging and Practical Deep Learning](../11-Deep-Learning/12-Debugging-and-Practical-Deep-Learning.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- Labs: [CIFAR-10 CNN](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/16_cnn_cifar10_small_image_classification), [data augmentation](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/17_data_augmentation), [transfer learning](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning), [digits recognition](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/1_digits_recognition) and the [OpenCV Simpsons classifier capstone](../90-Archive/13-Computer-Vision/opencv/Capstone).

## Further reading

- Krizhevsky, Sutskever and Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", NeurIPS 2012.
- He, Zhang, Ren and Sun, "Deep Residual Learning for Image Recognition", CVPR 2016.
- Yosinski, Clune, Bengio and Lipson, "How transferable are features in deep neural networks?", NeurIPS 2014.
- Kornblith, Shlens and Le, "Do Better ImageNet Models Transfer Better?", CVPR 2019.
- Shorten and Khoshgoftaar, "A survey on Image Data Augmentation for Deep Learning", *Journal of Big Data* 6, 2019.
- Northcutt, Athalye and Mueller, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", NeurIPS 2021 Datasets and Benchmarks.
- Karpathy, "A Recipe for Training Neural Networks" (2019 blog post): the practical checklist.
- [torchvision models and pretrained weights](https://pytorch.org/vision/stable/models.html).
