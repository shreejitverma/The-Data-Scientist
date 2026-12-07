---
type: concept
level: core
track: [ml]
status: solid
prereqs: [training-neural-networks, bias-variance-overfitting-and-regularization]
est_hours: 3
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 7, Loshchilov and Hutter - Decoupled weight decay regularization - ICLR 2019, Srivastava et al. - Dropout - JMLR 2014, Ioffe and Szegedy - Batch normalization - ICML 2015, Ba Kiros and Hinton - Layer normalization - 2016, Wu and He - Group normalization - ECCV 2018, Szegedy et al. - Rethinking the Inception architecture - CVPR 2016, Muller Kornblith and Hinton - When does label smoothing help - NeurIPS 2019, Zhang et al. - mixup - ICLR 2018, Santurkar et al. - How does batch normalization help optimization - NeurIPS 2018]
---

# Regularization and Normalization in Deep Learning

Neural networks have enough capacity to memorize their training set, labels and noise included.
Regularization is everything that makes them learn the pattern instead; normalization is a family of layers that makes them easier to train and, as a side effect, regularizes too.

## TL;DR

- Weight decay is not the same as an L2 penalty under Adam: Adam divides the penalty's gradient by $\sqrt{v}$, so weights with large gradients barely decay; AdamW decouples the decay and shrinks every weight by the same factor $(1 - \eta\lambda)$ per step.
- Dropout zeroes each unit with probability $p$ during training and scales survivors by $1/(1-p)$, so the expected activation is unchanged and evaluation needs no correction; it trains an implicit ensemble of subnetworks.
- Early stopping is the cheapest regularizer and often the strongest: on 300 digits with 20 percent noisy labels it lifted test accuracy from about 0.78 to about 0.91.
- Batch norm normalizes each feature across the batch and behaves differently in train and eval mode; layer norm normalizes each sample across its features and never looks at other samples, which is why transformers use it.
- Label smoothing replaces the one-hot target with $(1-\epsilon)$ on the true class plus $\epsilon/K$ everywhere, so the optimal logits stay finite and the model stays less overconfident.

## Learning objectives

- Explain why L2 regularization and weight decay coincide for SGD but differ for Adam, and use AdamW correctly.
- Implement and reason about inverted dropout in train and eval modes.
- Use early stopping with a validation set and checkpointing.
- Choose data augmentations that preserve the label.
- State exactly which axes batch norm, layer norm and group norm normalize over, and the consequences for batch size and inference.
- Compute the optimum of a label-smoothed cross-entropy loss.

## Core concepts

### The regularization toolbox

| Technique | What it does | Where it is standard | Main knob |
| :--- | :--- | :--- | :--- |
| Weight decay | Shrinks weights toward 0 every step | Almost everywhere, via AdamW | $\lambda$, often 0.01 to 0.1 |
| Dropout | Randomly zeroes activations during training | MLP heads, transformers (about 0.1), RNN outputs | Drop rate $p$ |
| Early stopping | Stops when validation loss stops improving | Every training run | Patience |
| Data augmentation | Trains on label-preserving transformations | Vision, audio, some text | Transform strength |
| Label smoothing | Softens one-hot targets | Image classification, translation | $\epsilon$, often 0.1 |
| Normalization layers | Re-centers and re-scales activations | BN in CNNs, LN in transformers | Placement |
| Ensembling | Averages several independently trained models | Competitions, risk-sensitive production | Number of seeds |

The classical view from [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md) still applies: each tool trades a little bias for less variance.
What is different in deep learning is that the models are so overparameterized that the training loss alone says almost nothing; only a validation curve does.

### Weight decay versus L2 regularization

Add $\tfrac{\lambda}{2}\lVert w\rVert^2$ to the loss and plain SGD gives

$$
w \leftarrow w - \eta(\nabla L + \lambda w) = (1 - \eta\lambda)\,w - \eta \nabla L ,
$$

which is the same as multiplying the weights by $(1 - \eta\lambda)$ each step: L2 regularization and weight decay coincide.

Adam breaks the equivalence.
It divides each coordinate's gradient by the square root of its running second moment $\hat v$, and the penalty term $\lambda w$ is part of that gradient:

$$
w \leftarrow w - \eta \frac{\hat m(\nabla L + \lambda w)}{\sqrt{\hat v} + \epsilon} .
$$

A weight whose data gradients are large has a large $\hat v$, so its decay is divided by a large number and it is barely regularized.
A weight with tiny data gradients has the penalty dominate its normalized step, so it is driven to zero at about $\eta$ per step.
Loshchilov and Hutter (2019) proposed **AdamW**, which applies the decay outside the adaptive step:

$$
w \leftarrow (1 - \eta\lambda)\,w - \eta \frac{\hat m(\nabla L)}{\sqrt{\hat v} + \epsilon} .
$$

> [!warning] Common mistake
> `torch.optim.Adam(params, weight_decay=...)` is L2 regularization, not decoupled weight decay.
> Use `torch.optim.AdamW`, and usually exclude biases and normalization parameters from decay by passing two parameter groups.
> The update rules themselves are derived in [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).

### Dropout

During training, dropout multiplies each activation by an independent mask $m_i \sim \mathrm{Bernoulli}(1-p)$ and divides by $1 - p$:

$$
\tilde a_i = \frac{m_i\, a_i}{1 - p}, \qquad \mathbb{E}[\tilde a_i] = a_i .
$$

This "inverted" scaling keeps the expected activation the same, so at evaluation dropout is simply switched off.
Every mini-batch trains a different random subnetwork, and the full network at test time approximates the average of exponentially many of them (Srivastava et al. 2014).
It also stops units from co-adapting: no unit can rely on a specific partner being present.

Practical notes:

- Typical rates: 0.5 in large fully connected heads, 0.1 in transformers, rarely in convolutional layers (where spatial correlation makes single-unit dropout weak).
- `model.train()` and `model.eval()` switch the behavior; forgetting `eval()` makes predictions random and lowers measured accuracy.
- Keeping dropout on at test time and averaging many forward passes (Monte Carlo dropout) gives a cheap, rough uncertainty estimate.

### Early stopping

Track the validation loss every epoch, keep the checkpoint with the best value, and stop after it has not improved for a set number of epochs (the patience).
With a small learning rate and small initial weights, the number of steps limits how far the weights can travel from the origin, which makes early stopping behave like an L2 penalty whose strength falls as training goes on (Goodfellow et al., section 7.8).

```mermaid
flowchart TD
    A[Train one epoch] --> B[Evaluate on validation set]
    B --> C{Validation loss improved?}
    C -- yes --> D[Save checkpoint, reset patience counter]
    C -- no --> E[Increment patience counter]
    D --> F{Max epochs reached?}
    E --> G{Counter over patience?}
    G -- no --> F
    G -- yes --> H[Restore best checkpoint and stop]
    F -- no --> A
    F -- yes --> H
```

The validation set used for early stopping is part of model selection; report final performance on a separate test set, as in [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).

### Data augmentation

Augmentation trains on transformed copies of each example that should not change its label: crops, flips, small rotations and color jitter for images; noise and time-stretch for audio; back-translation and token masking for text.
It encodes prior knowledge ("a cat shifted two pixels is still a cat") that the model would otherwise need many more examples to learn.

- Only use transformations that preserve the label: a horizontal flip is fine for cats and wrong for digits like 2 and 5 or for text in images.
- Augment the training set only; validation and test data must look like production data.
- Mixup (Zhang et al. 2018) trains on convex combinations of pairs of examples and their labels, a strong regularizer for image classification.
- Image-specific pipelines and test-time augmentation are covered in [Image Classification with CNNs](../13-Computer-Vision/03-Image-Classification-with-CNNs.md).

### Normalization layers

A normalization layer standardizes activations over some set of axes, then applies a learned scale $\gamma$ and shift $\beta$ so the network can undo the standardization if it helps:

$$
\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta .
$$

The layers differ only in which entries share a $\mu$ and $\sigma$.
For a convolutional activation of shape $(N, C, H, W)$:

| Layer | Statistics computed over | Depends on other samples? | Train vs eval differ? | Typical home |
| :--- | :--- | :--- | :--- | :--- |
| Batch norm | $N, H, W$ for each channel | Yes | Yes: running averages at eval | CNNs with batches of 16 or more |
| Layer norm | $C, H, W$ (all features) for each sample | No | No | Transformers, RNNs |
| Group norm | Groups of channels, plus $H, W$, per sample | No | No | Detection and segmentation with tiny batches |
| Instance norm | $H, W$ for each sample and channel | No | No | Style transfer |

**Batch norm** (Ioffe and Szegedy 2015) made very deep CNNs train quickly at high learning rates.
In training mode it uses the current batch's statistics and updates running averages; in eval mode it uses those running averages.
Consequences: it needs reasonably large batches, a sample's output depends on its batch-mates, and a train-mode batch of one breaks it.
PyTorch raises an error when a channel has a single value, as for one sample into `BatchNorm1d`; one image into `BatchNorm2d` runs, but each channel is normalized over that image's own pixels.
The original "internal covariate shift" explanation is disputed; Santurkar et al. (2018) argue that batch norm mainly smooths the loss landscape.

**Layer norm** (Ba, Kiros and Hinton 2016) normalizes each sample on its own, so it behaves identically in training and inference, at any batch size and any sequence length.
That is why it, and its cheaper cousin RMSNorm, sits in every transformer block; placement (pre-norm versus post-norm) is discussed in [The-Distinguished-Engineer: The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md).

> [!tip] Intuition
> Batch norm asks "how does this feature compare with the same feature in the other examples?"
> Layer norm asks "how does this feature compare with the other features of the same example?"

### Label smoothing

Hard one-hot targets can only be matched by pushing the true-class logit to infinity, which rewards overconfidence.
Label smoothing (Szegedy et al. 2016) trains against the softened target

$$
q_k = (1 - \epsilon)\,\mathbb{1}[k = y] + \frac{\epsilon}{K} .
$$

The cross-entropy against $q$ is minimized when the softmax equals $q$, which happens at a finite logit gap of $\log\left(q_y / q_{k \ne y}\right)$, and the minimum loss equals the entropy of $q$, not zero.
It usually improves accuracy and calibration slightly, but Müller, Kornblith and Hinton (2019) showed it erases information about which wrong classes are similar, which hurts knowledge distillation.
In PyTorch: `nn.CrossEntropyLoss(label_smoothing=0.1)`.

## Worked examples

All numbers below are computed in [code/regularization_and_normalization_in_deep_learning.py](code/regularization_and_normalization_in_deep_learning.py).

### Example 1: Adam plus L2 versus AdamW

Two weights start at 1.
Their data gradients are pure noise with standard deviation 0.001 (the quiet weight) and 10 (the noisy weight), so the only systematic force is regularization with $\lambda = 0.1$, $\eta = 10^{-3}$, for 2,000 steps.

| Optimizer | Quiet weight | Noisy weight |
| :--- | :--- | :--- |
| `Adam(weight_decay=0.1)` (L2) | about 0.020 | about 0.969 |
| `AdamW(weight_decay=0.1)` | about 0.778 | about 0.811 |

The decoupled decay factor is $(1 - \eta\lambda)^{2000} = 0.819$, and AdamW shrinks both weights close to it; the small differences come from the noise random-walking each weight.
Adam with L2 crushes the quiet weight to zero and barely touches the noisy one: the regularization strength depends on gradient history, which is not what anyone intends.

### Example 2: dropout's expectation

`nn.Dropout(p=0.5)` applied to a million ones keeps about half of them (within 0.2 points of 50 percent), sets them to exactly 2, and leaves the mean within 0.005 of 1.
In eval mode the output is identical to the input.

### Example 3: regularizers on noisy labels

A 64-512-512-10 MLP (about 300,000 parameters) trained with full-batch AdamW for 300 epochs on 300 digits, 20 percent of whose labels were replaced at random.
Validation and test sets each hold about 750 clean digits.
Accuracies come from training, so they are quoted to two decimals and the best epochs approximately.

| Setting | Train accuracy (noisy labels) | Test accuracy, final epoch | Test accuracy at best validation epoch |
| :--- | :--- | :--- | :--- |
| No regularization | 1.00 | about 0.78 | about 0.91 (about epoch 26) |
| Dropout 0.5 | 1.00 | about 0.85 | about 0.92 (about epoch 90) |
| Weight decay 1.0 | 1.00 | about 0.79 | about 0.91 (about epoch 26) |

- Every model eventually memorizes the corrupted labels, which costs about 13 points of test accuracy without regularization.
- Dropout slows the memorization (the best epoch moves from about 26 to about 90) and keeps more of the accuracy at the end.
- Early stopping on clean validation data recovers almost everything in all three cases, which is why it belongs in every training loop.

### Example 4: what batch norm and layer norm normalize

On a $4 \times 3$ batch:

- After batch norm the column (feature) means are 0 to within $10^{-6}$, but the row means are not (for example $-0.55$ and $1.59$).
- After layer norm the row means are 0 to within $10^{-6}$.
- Replacing the other three samples in the batch changes sample 0's batch-norm output by up to about 2.18 and its layer-norm output by less than $10^{-6}$ (0 up to float rounding).
- `BatchNorm1d` in training mode on a batch of one raises `Expected more than 1 value per channel when training`; in eval mode it uses the running statistics instead.

### Example 5: the label-smoothing optimum

With $K = 10$ and $\epsilon = 0.1$ the target puts 0.91 on the true class and 0.01 on each other class.
The optimal logit gap is $\log(0.91/0.01) = 4.511$, which a grid search over `CrossEntropyLoss(label_smoothing=0.1)` confirms, and the minimum loss is the target entropy 0.500.
An overconfident gap of 15 is penalized: its loss is 1.350.

### Example 6: augmentation buys robustness

An MLP trained on 300 digits, evaluated on the clean test set and on the same test set randomly translated by up to one pixel:

| Training data | Clean test accuracy | Shifted test accuracy |
| :--- | :--- | :--- |
| Original images | about 0.94 | about 0.41 |
| Random one-pixel shifts | about 0.91 | about 0.87 |

An MLP has no built-in notion that neighboring pixels are related, so a one-pixel shift destroys it.
Augmentation teaches the invariance from data, at a small cost on unshifted images; a convolutional network builds much of it in, as [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md) shows.

## Pitfalls

- **Using `Adam(weight_decay=...)` and calling it weight decay.**
  Switch to `AdamW`, and retune $\lambda$, because the two values are not comparable.
- **Decaying biases and normalization gains.**
  Shrinking $\gamma$ in a norm layer toward 0 fights the normalization; put these parameters in a group with `weight_decay=0`.
- **Forgetting `model.eval()`.**
  Dropout stays on and batch norm uses batch statistics, so validation numbers are noisy and pessimistic; with a batch of one, `BatchNorm1d` raises an error and `BatchNorm2d` normalizes each image by its own statistics.
- **Early stopping on the test set.**
  The test score is then optimistically biased; stop on a validation split and touch the test set once.
- **Augmentations that change the label or leak into evaluation.**
  Rotating a "6" by 180 degrees makes a "9"; augmenting the validation set makes it unlike production.
- **Batch norm with tiny or non-independent batches.**
  Batches of 2 to 4, or batches of highly correlated samples (one user, one video), give noisy and biased statistics; use group or layer norm.
- **Fine-tuning a batch-norm model without thinking about running statistics.**
  On a new domain with small batches, freezing batch-norm layers in eval mode is often safer than updating them; see [Transfer Learning and Fine-Tuning](08-Transfer-Learning-and-Fine-Tuning.md).
- **Stacking every regularizer at full strength.**
  Dropout, heavy decay, strong augmentation and smoothing together can underfit; add one at a time and watch the validation curve.

## Flashcards

#flashcards/ds/dl

Why is L2 regularization different from weight decay under Adam?
?
Adam divides the whole gradient, penalty included, by $\sqrt{\hat v}$, so weights with large gradient history are barely regularized.
AdamW applies $w \leftarrow (1-\eta\lambda)w$ separately, so every weight decays at the same rate.

What does inverted dropout do at training and at evaluation time?
?
Training: zero each unit with probability $p$ and divide survivors by $1-p$, keeping the expectation unchanged.
Evaluation: nothing; the layer is the identity.

Why does early stopping act like L2 regularization?
?
With small initial weights and a modest learning rate, the number of steps limits how far the weights move from the origin, like a penalty on their norm that weakens as training continues.

Over which axes does batch norm compute its statistics for an $(N, C, H, W)$ tensor, and layer norm?
?
Batch norm: over $N$, $H$, $W$ separately for each channel.
Layer norm: over $C$, $H$, $W$ separately for each sample.

Why do transformers use layer norm rather than batch norm?
?
Layer norm uses only the sample's own features, so it is independent of batch size, batch composition and sequence length, and identical at training and inference.

What does batch norm do differently in eval mode?
?
It normalizes with running averages of the mean and variance collected during training instead of the current batch's statistics.

With label smoothing $\epsilon$ over $K$ classes, what is the target for the true class and the others?
?
True class: $1 - \epsilon + \epsilon/K$; every other class: $\epsilon/K$.
For $\epsilon = 0.1$, $K = 10$ that is 0.91 and 0.01.

What is the minimum achievable label-smoothed cross-entropy?
?
The entropy of the smoothed target, reached at a finite logit gap of $\log(q_y/q_{k\ne y})$; it is not zero.

When should you not use a horizontal flip as augmentation?
?
When the flip changes the label or meaning: digits, text, left-right medical anatomy, or any asymmetric class.

What is Monte Carlo dropout?
?
Keeping dropout active at prediction time and averaging many stochastic forward passes; the spread of the predictions is a cheap uncertainty estimate.

## Connections

- Before this: [Training Neural Networks](02-Training-Neural-Networks.md) and [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- Next: [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) for `train()` and `eval()` in code, [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md) for batch norm inside residual blocks, and [Attention and Transformers](07-Attention-and-Transformers.md) for layer norm in practice.
- Label smoothing and calibration: [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).
- In The-Quant-Prep: [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) on why regularization matters even more when the signal-to-noise ratio is tiny.
- In The-Distinguished-Engineer: [The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) for pre-norm, post-norm and RMSNorm.
- Labs: [dropout regularization](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/13_dropout_layer), [data augmentation](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/17_data_augmentation) and the TensorFlow [regularization exercise](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/tensor-flow-exercises).

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 7: regularization, including early stopping as L2 (section 7.8) and dropout (section 7.12).
- Loshchilov and Hutter, "Decoupled weight decay regularization", ICLR (2019): AdamW.
- Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, "Dropout: a simple way to prevent neural networks from overfitting", *JMLR* 15 (2014).
- Ioffe and Szegedy, "Batch normalization", ICML (2015); Ba, Kiros and Hinton, "Layer normalization" (2016); Wu and He, "Group normalization", ECCV (2018).
- Santurkar, Tsipras, Ilyas and Madry, "How does batch normalization help optimization?", NeurIPS (2018).
- Szegedy et al., "Rethinking the Inception architecture for computer vision", CVPR (2016): label smoothing; Müller, Kornblith and Hinton, "When does label smoothing help?", NeurIPS (2019).
- Zhang, Cisse, Dauphin and Lopez-Paz, "mixup: beyond empirical risk minimization", ICLR (2018).
