---
type: concept
level: core
track: [ml]
status: solid
prereqs: [pytorch-fundamentals, regularization-and-normalization-in-deep-learning]
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 9, LeCun Bottou Bengio and Haffner - Gradient-based learning applied to document recognition - Proc IEEE 1998, Krizhevsky Sutskever and Hinton - ImageNet classification with deep convolutional neural networks - NeurIPS 2012, Simonyan and Zisserman - Very deep convolutional networks for large-scale image recognition - ICLR 2015, He Zhang Ren and Sun - Deep residual learning for image recognition - CVPR 2016, Dumoulin and Visin - A guide to convolution arithmetic for deep learning - 2016, Luo et al. - Understanding the effective receptive field in deep CNNs - NeurIPS 2016, https://cs231n.github.io/convolutional-networks/]
---

# Convolutional Neural Networks

A convolutional layer is a dense layer with two constraints: each output looks only at a small neighborhood, and every neighborhood uses the same weights.
Those constraints encode what we know about images, audio and other grid data, and they cut the parameter count by five orders of magnitude.

## TL;DR

- A convolution slides one small filter over the input; local connectivity plus weight sharing make it translation-equivariant (shift the input and the output shifts the same way) and tiny: a 3x3 layer from 3 to 64 channels has 1,792 parameters, the equivalent dense layer 201 million.
- Output size along each spatial axis is $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$; padding preserves size, stride and pooling shrink it, dilation widens the filter's reach without adding weights.
- The receptive field grows by $(k-1)$ times the product of earlier strides per layer: three stacked 3x3 convolutions see 7x7 pixels, and pooling makes later layers grow it faster.
- Classic line: LeNet-5 (61,706 parameters), AlexNet, VGG-16 (138 million, 89 percent of them in the fully connected head), ResNet-18 (11.7 million); residual connections are what made very deep networks trainable.
- A residual block computes $x + F(x)$, so its Jacobian is $I + \partial F/\partial x$ and gradients reach early layers undiminished; at depth 50 a plain stack's first-layer gradient was $10^{-17}$ of its last layer's, and it never trained.

## Learning objectives

- Explain convolution as a constrained dense layer and quantify the parameter savings.
- Compute output shapes for any combination of kernel, padding, stride and dilation.
- Compute the receptive field of a stack of layers, and verify it by backpropagation.
- Describe pooling and when to use global average pooling.
- Explain why residual connections work and recognize LeNet, VGG and ResNet designs.
- Decide when a CNN is the right tool outside images.

## Core concepts

### Convolution as a constrained dense layer

A 2-D convolutional layer maps an input of shape $(C_{in}, H, W)$ to $(C_{out}, H', W')$.
Each output channel $o$ at position $(i, j)$ is

$$
y_{o,i,j} = b_o + \sum_{c=1}^{C_{in}} \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} w_{o,c,u,v}\; x_{c,\, s i + d u - p,\; s j + d v - p} .
$$

(Strictly this is cross-correlation; deep learning libraries call it convolution because the filter is learned, so flipping it makes no difference.)
The layer has $C_{out}(C_{in}k^2 + 1)$ parameters regardless of the image size.

Two structural assumptions do all the work:

- **Local connectivity**: nearby pixels are related, so each output looks at a $k \times k$ patch.
- **Weight sharing**: a pattern (an edge, a texture) means the same thing anywhere in the image, so every patch uses the same filter.

Weight sharing gives **translation equivariance**: $\mathrm{conv}(\mathrm{shift}(x)) = \mathrm{shift}(\mathrm{conv}(x))$.
Pooling and global averaging then add approximate **translation invariance**: the class does not change when the object moves.

> [!tip] Intuition
> A filter is a template; the convolution's output map says how strongly the template matches at each position.
> Early filters match edges and color blobs, middle layers match textures and parts, and late layers match whole objects, because each layer's templates are built from the previous layer's matches.

### Output size: padding, stride, dilation

For input size $n$, kernel $k$, padding $p$, stride $s$ and dilation $d$:

$$
n_{out} = \left\lfloor \frac{n + 2p - d(k - 1) - 1}{s} \right\rfloor + 1 .
$$

| Setting | Effect | Example ($n = 32$) |
| :--- | :--- | :--- |
| $k = 3, p = 1, s = 1$ ("same") | Keeps size | 32 |
| $k = 3, p = 0, s = 2$ | Halves, minus the border | 15 |
| $k = 5, p = 2, s = 2$ | Halves exactly | 16 |
| $k = 3, d = 2, p = 2$ | Same size, filter spans 5 pixels | 32 |

A **1x1 convolution** mixes channels at each pixel without looking at neighbors; it is a per-pixel dense layer used to change channel counts cheaply.
A **depthwise separable** convolution (MobileNet) splits a $k \times k$ convolution into a per-channel spatial filter followed by a 1x1 mix, cutting cost by roughly a factor of $k^2$.

### Pooling

Pooling summarizes each window of a feature map with no learned weights:

- **Max pooling** (usually 2x2, stride 2) keeps the strongest response, halving height and width.
- **Average pooling** keeps the mean.
- **Global average pooling** averages each channel over the whole map, turning $(C, H, W)$ into a $C$-vector; modern CNNs end with it instead of large fully connected layers, which removes most parameters and lets the network accept any input size.

Strided convolutions can replace pooling and are common in newer designs.

### Receptive field

The receptive field of a unit is the input region that can influence it.
With layer $l$ having kernel $k_l$, dilation $d_l$ and stride $s_l$, and $J_{l-1} = \prod_{m<l} s_m$ the cumulative stride ("jump") before it:

$$
r_l = r_{l-1} + d_l (k_l - 1)\, J_{l-1}, \qquad r_0 = 1 .
$$

Each layer adds its kernel's reach, magnified by every stride below it.
Three 3x3 convolutions see 7x7, the same as one 7x7 convolution, but with $3 \cdot 9 = 27$ instead of 49 weights per channel pair and three nonlinearities instead of one: the core argument of VGG.

> [!warning] Theoretical versus effective receptive field
> The formula gives the region that can matter.
> In trained networks the influence is concentrated near the center and falls off roughly like a Gaussian (Luo et al. 2016), so the effective receptive field is much smaller.
> If objects are large relative to it, add depth, stride or dilation.

### Classic architectures

```mermaid
flowchart LR
    L["LeNet-5 (1998): conv-pool x2, 3 dense; digits"] --> A["AlexNet (2012): ReLU, dropout, GPUs; ImageNet"]
    A --> V["VGG (2014): only 3x3 convs, 16-19 layers"]
    V --> G["GoogLeNet (2014): Inception multi-branch, 1x1 bottlenecks"]
    V --> R["ResNet (2015): residual blocks, batch norm, 18-152 layers"]
    R --> E["EfficientNet, ConvNeXt: scaled and modernized ResNets"]
```

| Model | Year | Parameters | Key idea |
| :--- | :--- | :--- | :--- |
| LeNet-5 | 1998 | 61,706 | Convolution, subsampling, end-to-end gradient training |
| AlexNet | 2012 | 61,100,840 | ReLU, dropout, data augmentation, GPU training; won ImageNet 2012 by a wide margin |
| VGG-16 | 2014 | 138,357,544 | Uniform stacks of 3x3 convolutions; 89 percent of parameters in the dense head |
| ResNet-18 | 2015 | 11,689,512 | Residual connections, batch norm, global average pooling |

All four counts are computed in the example by building each network; the AlexNet figure is for the single-tower variant that torchvision ships, close to the 60 million reported by Krizhevsky et al. (2012) for the original two-GPU model.

### Why residual connections work

He et al. (2016) observed that adding layers to a plain deep network made even the *training* error worse: a degradation problem, not overfitting.
A residual block learns a correction to the identity instead of a whole new mapping:

$$
y = x + F(x), \qquad \frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x} .
$$

- **Gradient flow.** The backward pass through $L$ blocks is a product of $(I + \partial F_l/\partial x)$ factors, whose expansion always contains the identity term, so the loss gradient reaches early layers directly rather than through $L$ multiplications that can vanish.
- **Easy identity.** If a block is not useful, driving $F$ to zero recovers the shallower network exactly, so depth cannot hurt the attainable training loss.
- **Implicit ensemble.** A residual network behaves like a collection of paths of different lengths, dominated by relatively short ones (Veit et al. 2016).

The same $x + F(x)$ pattern is the residual stream of every transformer ([Attention and Transformers](07-Attention-and-Transformers.md)).

```mermaid
flowchart LR
    X[x] --> C1[conv 3x3, BN, ReLU] --> C2[conv 3x3, BN] --> P(("+")) --> O[ReLU] --> Y[y]
    X -- "identity, or 1x1 conv when shape changes" --> P
```

### Beyond images

- **1-D convolutions** over time handle audio, sensor data and some forecasting problems; dilated causal 1-D convolutions (WaveNet, temporal convolutional networks) reach long histories cheaply, as discussed in [Deep Learning and Foundation Models for Forecasting](../14-Time-Series-and-Forecasting/07-Deep-Learning-and-Foundation-Models-for-Forecasting.md).
- **Text**: 1-D convolutions over word embeddings were strong text classifiers before transformers.
- **Tabular data** has no spatial structure, so convolution's assumptions do not hold; use trees or MLPs.
- For vision applications (augmentation, transfer learning, detection, segmentation) continue with [Image Classification with CNNs](../13-Computer-Vision/03-Image-Classification-with-CNNs.md).

## Worked examples

All numbers below are computed in [code/convolutional_neural_networks.py](code/convolutional_neural_networks.py).

### Example 1: output sizes

The formula matches `nn.Conv2d` on six configurations: the four in the table above, a LeNet-style 5x5 valid convolution on a 28x28 image (24), and the ResNet stem, a 7x7 stride-2 convolution with padding 3 on a 224x224 image (112).

### Example 2: weight sharing

- A 3x3 convolution from 3 to 64 channels on a 32x32 image has $64(3 \cdot 9) + 64 = 1{,}792$ parameters.
- A dense layer producing the same $64 \times 32 \times 32$ output from the same $3 \times 32 \times 32$ input needs $3072 \cdot 65536 + 65536 = 201{,}392{,}128$.
- With circular padding, convolving a shifted image equals shifting the convolved image up to float32 rounding (maximum difference below $10^{-6}$).

### Example 3: receptive fields, by formula and by backpropagation

The code sets every filter weight to 1, backpropagates from the center output unit, and measures the width of the input region with nonzero gradient.

| Stack | Formula | Measured |
| :--- | :--- | :--- |
| Three 3x3 convolutions | 7 | 7 |
| 3x3 conv, 2x2 pool, 3x3 conv | 8 | 8 |
| 3x3 convs with dilation 1, 2, 4 | 15 | 15 |
| Two VGG blocks (conv, conv, pool) | 16 | 16 |

The pooled stack shows the multiplier at work: the second 3x3 convolution adds $2 \times 2 = 4$ pixels, not 2.
Dilation 1, 2, 4 grows the field exponentially with linearly many weights.

### Example 4: a CNN versus an MLP of the same size

On the 8x8 scikit-learn digits (1,257 training, 540 test images), trained with Adam for 60 epochs:

| Model | Parameters | Test accuracy | Accuracy on test images shifted one pixel |
| :--- | :--- | :--- | :--- |
| MLP 64-90-10 | 6,760 | about 0.98 | about 0.46 |
| CNN (two conv-pool stages, linear head) | 6,090 | about 0.99 | about 0.69 |

With fewer parameters the CNN is about as good on centered digits (the example asserts within 3 points) and far more robust to translation, though not invariant: on an 8x8 image a one-pixel shift moves content across pooling windows, and the final dense layer still sees positions.
Compare with [the augmentation example](03-Regularization-and-Normalization-in-Deep-Learning.md), where an MLP learns the same robustness only from shifted training data.

### Example 5: depth 50 with and without residual connections

Fifty blocks of a width-64 linear layer plus ReLU, with PyTorch's default initialization, on the digits data:

| Network | Gradient norm, first block | Gradient norm, last block | Test accuracy after 15 epochs |
| :--- | :--- | :--- | :--- |
| Plain: $x \to \mathrm{ReLU}(Wx)$ | $4.8 \times 10^{-20}$ | $2.6 \times 10^{-3}$ | about 0.10 (chance) |
| Residual: $x \to x + \mathrm{ReLU}(Wx)$ | $8.8 \times 10^{3}$ | $6.0 \times 10^{4}$ | about 0.95 |

In the plain stack the signal shrinks at every layer, so the first block's gradient is $10^{-17}$ times the last block's and the network never leaves chance accuracy.
In the residual stack the first block gets 15 percent of the last block's gradient and the network trains.
The residual gradients are large in absolute terms because, without normalization, each block adds to the activations and they grow with depth; real ResNets put batch norm inside each block (and often initialize the last norm's scale to zero) to keep that growth in check.

### Example 6: parameter counts of the classics

Built on PyTorch's `meta` device, which tracks shapes without allocating memory:

- LeNet-5, with the first convolution padded so a 28x28 MNIST image behaves like the original 32x32 input: 61,706.
- AlexNet (single-tower variant): 61,100,840.
- VGG-16 with its 4096-4096-1000 head: 138,357,544, of which 89.4 percent sit in the three fully connected layers.
- ResNet-18: 11,689,512, 11.8 times fewer than VGG-16 while being about as accurate on ImageNet, mostly because global average pooling replaces the dense head.

## Pitfalls

- **Getting the output shape wrong before the first dense layer.**
  Compute it with the formula or run a dummy tensor through the convolutional part; better, end with global average pooling so the shape does not depend on the input size.
- **Forgetting the channel dimension.**
  `nn.Conv2d` expects $(N, C, H, W)$; a grayscale batch of shape $(N, H, W)$ needs `unsqueeze(1)`, and image libraries often return channels last $(H, W, C)$.
- **Assuming CNNs are translation invariant.**
  They are equivariant, and only approximately invariant after pooling; aliasing from strides means small shifts can still change predictions, so keep shift and crop augmentations.
- **Huge dense heads.**
  A flatten into a large fully connected layer dominates the parameter count (89 percent in VGG-16) and overfits; use global average pooling.
- **Deep plain stacks.**
  Without residual connections and normalization, networks beyond 20 or so layers become hard or impossible to train.
- **Receptive field smaller than the objects.**
  If the last layer cannot see a whole object, accuracy plateaus; check the receptive field against typical object size.
- **Using CNNs on data without spatial or temporal structure.**
  Shuffling the columns of a tabular dataset changes nothing about the problem, but it changes everything for a convolution.

## Flashcards

#flashcards/ds/dl

What two constraints turn a dense layer into a convolutional layer?
?
Local connectivity (each output sees a small patch) and weight sharing (every patch uses the same filter).

Write the convolution output-size formula.
?
$n_{out} = \lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ for input $n$, kernel $k$, padding $p$, stride $s$, dilation $d$.

How many parameters does a 3x3 convolution from 3 to 64 channels have?
?
$64 \cdot (3 \cdot 3 \cdot 3) + 64 = 1{,}792$, independent of the image size.

What is the difference between translation equivariance and invariance?
?
Equivariance: shifting the input shifts the output map the same way (convolution).
Invariance: shifting the input leaves the output unchanged (approximately achieved by pooling and global averaging).

How does the receptive field grow through a stack of layers?
?
Each layer adds $d(k-1)$ times the product of all earlier strides; three 3x3 stride-1 convolutions give 7x7.

Why did VGG use stacks of 3x3 convolutions instead of larger kernels?
?
Two or three 3x3 layers reach a 5x5 or 7x7 receptive field with fewer weights and more nonlinearities than one large kernel.

What does global average pooling do, and why is it used?
?
It averages each channel over all positions, giving one number per channel.
It replaces large dense heads, cutting parameters and allowing any input size.

Why do residual connections make deep networks trainable?
?
The block computes $x + F(x)$, so its Jacobian is $I + \partial F/\partial x$ and gradients reach early layers through the identity path; a block can also learn the identity by setting $F$ to zero.

What is a 1x1 convolution for?
?
Mixing information across channels at each pixel, typically to change the number of channels cheaply.

## Connections

- Before this: [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) and [Regularization and Normalization](03-Regularization-and-Normalization-in-Deep-Learning.md) for batch norm.
- Next: [Image Classification with CNNs](../13-Computer-Vision/03-Image-Classification-with-CNNs.md), [Transfer Learning and Fine-Tuning](08-Transfer-Learning-and-Fine-Tuning.md), and the detection and segmentation notes in [Computer Vision](../13-Computer-Vision/README.md).
- The convolution filters of classical image processing (blur, Sobel) are hand-designed versions of what CNNs learn: [Classical Image Processing](../13-Computer-Vision/02-Classical-Image-Processing.md).
- Residual connections reappear in [Attention and Transformers](07-Attention-and-Transformers.md) and in the U-Net denoisers of [Diffusion Models](11-Diffusion-Models.md).
- In The-Distinguished-Engineer: [Google TPU Architecture Evolution](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_13_Seminal_Papers_and_Case_Studies/Chapter_15_Google_TPU_Architecture_Evolution.md) for the hardware that convolution and matrix-multiply workloads shaped.
- Labs: [CNN on CIFAR-10](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/16_cnn_cifar10_small_image_classification), the Keras [ConvNet hands-on notebooks](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial), [VGG and ResNet definitions](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial/deep_learning_models) and the TensorFlow [convolutions exercise](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/tensor-flow-exercises).

## Further reading

- [Stanford CS231n notes: convolutional networks](https://cs231n.github.io/convolutional-networks/): the clearest walk-through of shapes, parameters and architectures.
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 9.
- Dumoulin and Visin, "A guide to convolution arithmetic for deep learning" (2016): every padding, stride and transposed-convolution case with diagrams.
- LeCun, Bottou, Bengio and Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE* (1998).
- Krizhevsky, Sutskever and Hinton, "ImageNet classification with deep convolutional neural networks", NeurIPS (2012).
- Simonyan and Zisserman, "Very deep convolutional networks for large-scale image recognition", ICLR (2015).
- He, Zhang, Ren and Sun, "Deep residual learning for image recognition", CVPR (2016); Veit, Wilber and Belongie, "Residual networks behave like ensembles of relatively shallow networks", NeurIPS (2016).
- Luo, Li, Urtasun and Zemel, "Understanding the effective receptive field in deep convolutional neural networks", NeurIPS (2016).
