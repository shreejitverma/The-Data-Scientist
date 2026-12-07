---
type: concept
level: core
track: [ml]
status: solid
prereqs: [convolutional-neural-networks, attention-and-transformers]
est_hours: 4
sources: [Yosinski Clune Bengio and Lipson - How transferable are features in deep neural networks - NeurIPS 2014, Howard and Ruder - Universal language model fine-tuning for text classification - ACL 2018, Houlsby et al. - Parameter-efficient transfer learning for NLP - ICML 2019, Hu et al. - LoRA - Low-rank adaptation of large language models - ICLR 2022, Dettmers et al. - QLoRA - NeurIPS 2023, Kornblith Shlens and Le - Do better ImageNet models transfer better - CVPR 2019, Quionero-Candela et al. - Dataset Shift in Machine Learning (MIT Press 2009), Kirkpatrick et al. - Overcoming catastrophic forgetting in neural networks - PNAS 2017, https://huggingface.co/docs/peft/index]
---

# Transfer Learning and Fine-Tuning

Almost no applied deep learning starts from random weights any more.
You take a network trained on a large source dataset, keep what it learned about the input domain, and adapt it to your task with a few hundred or thousand labeled examples.
Choosing how much of it to retrain, at what learning rate, and how to do it cheaply is most of the craft.

## TL;DR

- Early layers of a trained network learn general features (edges, word pieces), later layers learn task-specific ones; transfer reuses the general part and replaces or adapts the rest.
- Feature extraction freezes the backbone and trains a new head: cheap, robust with very little data, limited when the target differs from the source.
- Full fine-tuning updates everything at a small learning rate; discriminative learning rates (smaller for earlier layers) protect general features while adapting specific ones.
- LoRA freezes a weight matrix $W$ and learns a low-rank update $\Delta W = \frac{\alpha}{r} BA$ with $B$ initialized to zero, training $r(d+k)$ instead of $dk$ parameters (2,048 versus 65,536 for a 256 by 256 layer at $r = 4$) and merging back into $W$ for zero inference cost.
- Domain shift can wreck a pretrained model (a digits classifier scored under 0.01 on inverted images) and fine-tuning on the new domain can make it forget the old one (about 0.97 fell to about 0.28): evaluate on both.

## Learning objectives

- Explain why features transfer and how transferability changes with depth and with source-target similarity.
- Implement feature extraction, full fine-tuning and discriminative learning rates in PyTorch.
- Derive LoRA's parameter count, explain its initialization and merge, and implement it.
- Choose a transfer strategy from the amount of labeled data and the source-target gap.
- Recognize covariate shift, label shift and concept drift, and detect catastrophic forgetting.

## Core concepts

### Why transfer works

Yosinski et al. (2014) showed that the first layers of image networks learn Gabor-like edge and color detectors regardless of the dataset, while the last layers specialize to the training classes.
Language models show the same gradient: lower layers encode morphology and syntax, upper layers encode task and topic.
A model pretrained on millions of examples has already paid for the general features; your few thousand labels only need to pay for the specific ones.

Transfer helps most when:

- The input domain matches (natural images to natural images, English text to English text).
- The target has little labeled data.
- The source model is large and trained on diverse data (Kornblith et al. 2019: better ImageNet models generally transfer better).

It can hurt (negative transfer) when the source domain is unrelated, for example ImageNet features for spectrograms or medical images with very different statistics, though even then pretrained initialization is often no worse than random.

### The strategies

| Strategy | What trains | When it fits | Cost and risk |
| :--- | :--- | :--- | :--- |
| Feature extraction | New head only; backbone frozen | Very little data, target similar to source | Cheapest; capped by how good frozen features are for the target |
| Fine-tune top layers | Head plus last blocks | Moderate data, moderate shift | Middle ground |
| Full fine-tuning | Everything, small learning rate | Plenty of data or large shift | Best accuracy when data allows; risk of overfitting and forgetting; one full copy of the model per task |
| Discriminative learning rates | Everything, learning rate growing with depth | Most fine-tuning | Protects general features; one more hyperparameter |
| Parameter-efficient (LoRA, adapters) | Small added modules; base frozen | Large models, many tasks, limited memory | Near full fine-tuning quality on many tasks; tiny per-task storage |

```mermaid
flowchart TD
    A[New task with a pretrained model available] --> B{How many labeled examples?}
    B -- "tens to hundreds" --> C{Target similar to source?}
    C -- yes --> D[Feature extraction, or linear probe plus few-shot]
    C -- no --> E[Fine-tune top blocks with strong regularization, consider more labels]
    B -- "thousands or more" --> F{Model too big to fine-tune fully?}
    F -- yes --> G[LoRA or adapters]
    F -- no --> H[Full fine-tuning with discriminative learning rates and warmup]
    D --> I[Evaluate on target, and on source if it still matters]
    E --> I
    G --> I
    H --> I
```

### Freezing layers in PyTorch

```python
model.head = nn.Linear(model.head.in_features, n_classes)  # new head for the new labels
for p in model.backbone.parameters():
    p.requires_grad_(False)  # frozen: no gradients, no updates
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
```

Freezing parameters does not freeze batch norm statistics: in train mode, frozen batch-norm layers still update their running means.
For small target datasets, put the frozen backbone in eval mode (`model.backbone.eval()` after every `model.train()` call) so its statistics stay those of the source data.

### Discriminative learning rates and gradual unfreezing

ULMFiT (Howard and Ruder 2018) introduced two habits that carry over to any architecture:

- **Discriminative learning rates**: give each layer group its own learning rate, smallest at the bottom, for example dividing the rate by a constant factor for each step down the network.
  In PyTorch this is just a list of parameter groups passed to the optimizer, each with its own `lr`.
- **Gradual unfreezing**: train the head first, then unfreeze one block at a time from the top, so random gradients from the new head do not wreck the pretrained features in the first steps.

Warmup ([Training Neural Networks](02-Training-Neural-Networks.md)) serves the same purpose: the new head starts random, so its early gradients are noise.

### Parameter-efficient fine-tuning and LoRA

Full fine-tuning of a model with billions of parameters needs optimizer state for all of them and a full copy of the weights per task.
Parameter-efficient fine-tuning (PEFT) trains a small number of new parameters and freezes the rest.
Adapters (Houlsby et al. 2019) insert small bottleneck MLPs inside each block; LoRA (Hu et al. 2022) is now the default.

**LoRA.**
For a frozen weight $W \in \mathbb{R}^{d \times k}$, learn

$$
W' = W + \Delta W, \qquad \Delta W = \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k).
$$

- **Parameters.** $r(d + k)$ trainable instead of $dk$: for $d = k = 4096$ and $r = 8$, that is 65,536 instead of 16,777,216, a factor of 256.
- **Initialization.** $A$ is random and $B$ is zero, so $\Delta W = 0$ and the adapted model starts exactly equal to the pretrained one; training cannot begin by damaging it.
- **Scaling.** $\alpha / r$ keeps the update's scale roughly independent of the chosen rank, so changing $r$ needs less retuning of the learning rate.
- **Rank.** $\mathrm{rank}(\Delta W) \le r$; the hypothesis behind LoRA is that the change needed to adapt a pretrained model has low intrinsic rank.
- **Merging.** After training, $W' = W + \frac{\alpha}{r}BA$ is a plain matrix of the original shape, so inference costs nothing extra; or keep $A$ and $B$ separate and swap adapters per task over one shared base model.
- **QLoRA** (Dettmers et al. 2023) stores the frozen base in 4-bit precision and trains LoRA adapters on top, putting fine-tuning of large models on a single GPU.

```python
# Not executed here (Hugging Face peft is not installed in this vault's environment).
from peft import LoraConfig, get_peft_model

config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05)
model = get_peft_model(base_model, config)
model.print_trainable_parameters()
```

> [!info] Covered in depth elsewhere
> LoRA serving economics (multi-adapter serving, per-tenant fine-tuning, when fine-tuning beats long prompts) are in [The-Distinguished-Engineer: Continual Learning and Personalization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_14_Frontier_and_Capstones/Chapter_05_Continual_Learning_and_Personalization.md), and supervised fine-tuning and RLHF for LLMs in [Post-Training](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md).

### Domain shift

Transfer assumes the target looks enough like the source; production assumes tomorrow looks like today.
Both fail in the same few ways (Quiñonero-Candela et al. 2009):

| Shift | What changes | Example | Typical response |
| :--- | :--- | :--- | :--- |
| Covariate shift | $p(x)$, with $p(y \mid x)$ fixed | New camera, new hospital scanner, new app version | Fine-tune on target inputs, augmentation, importance weighting |
| Label shift | $p(y)$, with $p(x \mid y)$ fixed | Fraud rate doubles; disease prevalence differs by region | Re-estimate priors and recalibrate |
| Concept drift | $p(y \mid x)$ | What counts as spam evolves | Relabel and retrain |

Fine-tuning on the new domain introduces the opposite risk, **catastrophic forgetting**: the model overwrites what it knew about the source.
If the source still matters, mix source data into fine-tuning (rehearsal), use a smaller learning rate, freeze more, or use LoRA and keep the base intact.
Detecting shift in production is covered in [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).

## Worked examples

All numbers below are computed in [code/transfer_learning_and_fine_tuning.py](code/transfer_learning_and_fine_tuning.py).
The setup mimics ImageNet-to-your-task transfer at toy scale: the 1,797 digit images are split in half; the source model (a 64-256-256 MLP backbone with a 10-way head) learns the usual digit labels on 898 images; the target task is a new label, the digit modulo 3, on the other 899 images, with only 10 labeled images per target class (30 in all) and 869 for testing.

### Example 1: four ways to use 30 labels

| Strategy | Trainable parameters | Target test accuracy |
| :--- | :--- | :--- |
| From scratch | 83,203 | about 0.83 |
| Feature extraction (frozen backbone, new 3-way head) | 771 | about 0.88 |
| Full fine-tuning, one learning rate ($10^{-3}$) | 83,203 | about 0.88 |
| Discriminative learning rates ($10^{-5}$, $10^{-4}$, $10^{-3}$ from bottom to head) | 83,203 | about 0.89 |

- Every transfer strategy beats training from scratch by about 5 to 6 points, because the source features already separate digit shapes and "digit modulo 3" is a regrouping of them.
- Training only 771 parameters (under 1 percent of the network) is as good as updating all of them: with 30 labels, the frozen features are the valuable part.
- Discriminative learning rates and a single rate land within about a point of each other; with this little data, such differences are within seed noise (and even move between CPU platforms), so in practice compare them over several seeds as in [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md).

> [!warning] Transfer is not automatic
> Example 4 in the code uses digits 0 to 4 as the source and digits 5 to 9 as the target, with 10 labels per target class.
> Training from scratch scores about 0.93; a new head on the frozen 0-to-4 features scores only about 0.67.
> Five digit classes taught features too specific to transfer; this is negative transfer in miniature, and the reason to always keep a from-scratch or simple baseline in the comparison.

### Example 2: LoRA

LoRA with $r = 4$, $\alpha = 8$ on both hidden layers of the same pretrained backbone, plus a new head:

- With $B = 0$ at initialization, the adapted backbone's outputs equal the pretrained backbone's exactly.
- Trainable parameters are 4,099 of 86,531 (4.7 percent): $4(64 + 256) + 4(256 + 256) = 3{,}328$ for the adapters plus 771 for the head.
- For the 256 by 256 layer, a full update has 65,536 weights (65,792 parameters with the biases) and the LoRA update 2,048.
- After training, the learned $\Delta W$ has rank exactly 4, and the merged matrix $W + \frac{\alpha}{r}BA$ reproduces the adapter's outputs to within $10^{-5}$.
- Target test accuracy is about 0.85: close to from scratch (about 0.83) and below feature extraction (about 0.88) here, because on a 256-unit MLP the low-rank updates add capacity the 30 labels cannot support.
  LoRA's real advantage appears at large-model scale, where full fine-tuning is impractical.

### Example 3: domain shift and forgetting

A 10-class digits model trained on 1,200 images scores about 0.97 on the 597 held-out images.
Inverting the pixel intensities ($x \to 1 - x$, a stand-in for a new sensor) drops it below 0.01, far worse than the 0.1 of guessing, because every feature now fires in the wrong direction.
Fine-tuning on just 50 labeled inverted images lifts the inverted-domain accuracy to about 0.68, and drops the original-domain accuracy to about 0.28: catastrophic forgetting.
If both domains matter, fine-tune on a mix of both.

## Pitfalls

- **Learning rate too high for fine-tuning.**
  The default learning rate for training from scratch destroys pretrained features in a few steps; start 10 to 100 times lower, with warmup.
- **Mismatched preprocessing.**
  A pretrained model expects the input normalization, resolution and tokenizer it was trained with; use the exact same transforms.
- **Frozen batch norm still updating.**
  `requires_grad_(False)` does not stop running-statistics updates; put frozen BN layers in eval mode.
- **Evaluating only on the target.**
  If the source capability still matters, measure it too; forgetting is silent otherwise.
- **No from-scratch or simple baseline.**
  Negative transfer happens; the warning under Example 1 shows how easily.
- **Leakage between pretraining data and your test set.**
  Public pretrained models may have seen your benchmark; prefer private, recent or freshly collected test data.
- **Licenses and data provenance.**
  Pretrained weights carry license terms and the biases of their training data; check both before shipping, see [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).

## Flashcards

#flashcards/ds/dl

What is the difference between feature extraction and fine-tuning?
?
Feature extraction freezes the pretrained backbone and trains only a new head; fine-tuning also updates some or all pretrained weights, at a small learning rate.

When is feature extraction the right choice?
?
When labeled data is scarce and the target domain resembles the source; it is cheap and hard to overfit.

What are discriminative learning rates?
?
Different learning rates per layer group, smallest for early (general) layers and largest for the head, so adaptation does not wreck general features.

Write the LoRA update and its parameter count.
?
$W' = W + \frac{\alpha}{r}BA$ with $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$; it trains $r(d+k)$ parameters instead of $dk$.

Why is LoRA's $B$ initialized to zero?
?
So $\Delta W = 0$ at the start and the adapted model equals the pretrained model; training cannot begin by damaging it.

Why does LoRA add no inference latency?
?
After training, $\frac{\alpha}{r}BA$ is added into $W$, giving one matrix of the original shape.

What does `requires_grad_(False)` not freeze?
?
Batch-norm running statistics, which still update in train mode; put frozen BN layers in eval mode.

Distinguish covariate shift, label shift and concept drift.
?
Covariate shift: $p(x)$ changes with $p(y\mid x)$ fixed.
Label shift: $p(y)$ changes with $p(x\mid y)$ fixed.
Concept drift: $p(y\mid x)$ itself changes.

What is catastrophic forgetting, and how do you limit it?
?
Fine-tuning on a new task or domain degrades performance on the old one; limit it with rehearsal (mixing old data), lower learning rates, more freezing, or LoRA with the base kept intact.

What is negative transfer?
?
Pretraining that makes target performance worse than training from scratch, usually because the source features are too specific or the domains differ.

## Connections

- Before this: [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md) and [Attention and Transformers](07-Attention-and-Transformers.md), the backbones you will transfer.
- Next: applications in [Image Classification with CNNs](../13-Computer-Vision/03-Image-Classification-with-CNNs.md), [Transformer Models for NLP](../12-Natural-Language-Processing/06-Transformer-Models-for-NLP.md) and [LLMs for Data Scientists](../12-Natural-Language-Processing/08-LLMs-for-Data-Scientists.md).
- Shift in production: [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- In The-Distinguished-Engineer: [Continual Learning and Personalization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_14_Frontier_and_Capstones/Chapter_05_Continual_Learning_and_Personalization.md) for LoRA at scale and [Post-Training](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md) for LLM fine-tuning; [Model Quantization and Compression](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_11_LLM_Serving_and_Inference_Systems_on_Cloud/Chapter_06_Model_Quantization_and_Compression.md) for the 4-bit storage behind QLoRA.
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) for domain-adapted language models.
- Labs: [transfer learning with a pretrained CNN](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning) and the Keras [famous models notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial).

## Further reading

- Yosinski, Clune, Bengio and Lipson, "How transferable are features in deep neural networks?", NeurIPS (2014).
- Howard and Ruder, "Universal language model fine-tuning for text classification" (ULMFiT), ACL (2018): discriminative learning rates and gradual unfreezing.
- Hu et al., "LoRA: low-rank adaptation of large language models", ICLR (2022); Dettmers et al., "QLoRA: efficient finetuning of quantized LLMs", NeurIPS (2023).
- Houlsby et al., "Parameter-efficient transfer learning for NLP", ICML (2019): adapters.
- Kornblith, Shlens and Le, "Do better ImageNet models transfer better?", CVPR (2019).
- Quiñonero-Candela, Sugiyama, Schwaighofer and Lawrence (eds.), *Dataset Shift in Machine Learning* (MIT Press 2009).
- Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", *PNAS* (2017).
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index).
