---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [attention-and-transformers, image-classification-with-cnns, sentence-embeddings-and-semantic-search]
est_hours: 4
sources: [Dosovitskiy et al - An Image is Worth 16x16 Words - ICLR 2021, Radford et al - Learning Transferable Visual Models From Natural Language Supervision - ICML 2021, van den Oord Li and Vinyals - Representation Learning with Contrastive Predictive Coding - arXiv 2018, Chen et al - A Simple Framework for Contrastive Learning of Visual Representations - ICML 2020, He et al - Masked Autoencoders Are Scalable Vision Learners - CVPR 2022, Oquab et al - DINOv2 - TMLR 2024, Liu et al - Visual Instruction Tuning - NeurIPS 2023, Zhai et al - Sigmoid Loss for Language Image Pre-Training - ICCV 2023]
---

# Vision Transformers and Multimodal Models

A vision transformer cuts an image into patches and treats them as tokens, which lets images share the architecture, the pretraining recipes and the tooling of language models.
Contrastive image-text models such as CLIP put images and text in one embedding space, which gives zero-shot classification, text-to-image search and the image encoders inside today's vision-language models.

## TL;DR

- ViT: split the image into $P \times P$ patches, project each to a vector, add position embeddings and a `[CLS]` token, and run a standard transformer encoder.
- ViTs have weaker built-in assumptions than CNNs (no locality or translation equivariance), so they need more data or strong pretraining, and then scale better.
- Token count grows with the square of resolution, and attention cost with the square of the token count.
- CLIP trains an image encoder and a text encoder so matching image-caption pairs have high cosine similarity, using the symmetric InfoNCE loss over a batch.
- Zero-shot classification embeds a text prompt per class ("a photo of a {class}") and picks the most similar; prompt ensembling and linear probes are cheap improvements.
- Vision-language models (LLaVA-style) connect a pretrained image encoder to an LLM through a projection layer; treat them as instruments to evaluate, not oracles.

## Learning objectives

- Compute patch counts, token counts and parameter counts for a ViT configuration.
- Explain how inductive bias and data scale decide between CNNs and ViTs.
- Write the InfoNCE loss, compute it by hand, and explain the role of temperature and batch size.
- Use a CLIP-style model for zero-shot classification, retrieval and linear probing, and evaluate it properly.
- Describe how vision-language models are built and what can go wrong when using them on data.

## Core concepts

### Vision Transformer

ViT (Dosovitskiy et al., 2021) turns an $H \times W \times C$ image into a sequence:

1. Cut it into $N = HW/P^2$ non-overlapping patches of $P \times P$ pixels.
2. Flatten each patch to a $P^2 C$ vector and project it linearly to dimension $D$ (equivalently, a convolution with kernel and stride $P$).
3. Prepend a learnable `[CLS]` token and add learned position embeddings.
4. Run $L$ standard transformer encoder layers ([Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md)).
5. Classify from the final `[CLS]` state (or the mean of patch tokens).

```mermaid
flowchart LR
    A[Image 224 x 224 x 3] --> B[196 patches of 16 x 16 x 3]
    B --> C[Linear projection to 768-d]
    C --> D[Add position embeddings, prepend CLS]
    D --> E[12 transformer encoder layers]
    E --> F[CLS state]
    F --> G[Classification head or embedding]
```

| | CNN | ViT |
| :--- | :--- | :--- |
| Built-in assumptions | Locality, translation equivariance, hierarchy | Almost none beyond patching |
| Data efficiency | Good from scratch on small data | Needs large-scale or self-supervised pretraining |
| Receptive field | Grows with depth | Global from the first layer |
| Cost in resolution | Linear in pixels | Quadratic in tokens, so quartic in image side |
| Typical use today | Edge devices, small data, dense tasks | Pretrained backbones, multimodal models |

Hybrids and variants close the gap: Swin uses windowed attention for linear cost, ConvNeXt modernizes CNNs with transformer-era design choices, and DeiT showed ViTs can be trained on ImageNet-1k alone with heavy augmentation and distillation.

### Self-supervised pretraining for vision

Labels are the bottleneck, so modern backbones are pretrained without them:

- **Contrastive** (SimCLR, MoCo): two augmentations of the same image should embed close together and away from other images.
- **Masked image modeling** (MAE): hide about 75 percent of patches and reconstruct them.
- **Self-distillation** (DINO, DINOv2): a student matches a momentum teacher's outputs across views; the features work well with a linear probe or k-NN out of the box.

For a data scientist the practical consequence: start from a strong pretrained backbone, extract embeddings, and try a linear probe or k-NN before fine-tuning ([Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md)).

### CLIP and contrastive image-text learning

CLIP (Radford et al., 2021) trains an image encoder $f$ and a text encoder $g$ on 400 million image-caption pairs from the web.
For a batch of $N$ pairs, form the similarity matrix $S_{ij} = \cos(f(x_i), g(t_j))$ and treat each row and each column as an $N$-way classification whose correct answer is the diagonal:

$$
\mathcal{L} = \frac{1}{2N}\sum_{i=1}^{N}\left[ -\log \frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ij}/\tau}} - \log \frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ji}/\tau}} \right].
$$

This is InfoNCE (van den Oord et al., 2018), the same loss that trains text embedding models ([Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md)).

- The temperature $\tau$ sharpens the softmax; CLIP learns it.
- Every other item in the batch is a negative, so larger batches give harder, more numerous negatives; CLIP used 32,768.
- With uninformative embeddings the loss equals $\log N$, the natural reference point when reading training curves.
- SigLIP (Zhai et al., 2023) replaces the softmax with a pairwise sigmoid loss, which removes the need for a global normalization over the batch.

### Zero-shot classification and retrieval

```mermaid
flowchart TD
    A[Class names] --> B[Prompts: a photo of a class]
    B --> C[Text encoder, normalize]
    D[Image] --> E[Image encoder, normalize]
    C --> F[Cosine similarity to every class prompt]
    E --> F
    F --> G[Predicted class: highest similarity]
```

- **Prompt engineering and ensembling**: average the text embeddings of several templates per class ("a photo of a", "a close-up photo of a", "a blurry photo of a").
- **Linear probe**: train logistic regression on frozen image embeddings with a few labels per class; often a large jump over zero-shot on domain-specific classes.
- **Retrieval**: embed a catalog of images once and search it with text queries or example images, with the same ANN and evaluation tooling as text search.
- **Limits**: CLIP is weak at counting, spatial relations, fine-grained domains far from web photos (medical, satellite, industrial), and reading small text, and it inherits web biases; evaluate on your own labeled sample.

Not executed here: open_clip and its weights are not installed in this repo's environment, so this snippet only shows the API.

```python
import open_clip, torch

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    img = model.encode_image(preprocess(pil_image).unsqueeze(0))
    txt = model.encode_text(tokenizer([f"a photo of a {c}" for c in classes]))
    img, txt = img / img.norm(dim=-1, keepdim=True), txt / txt.norm(dim=-1, keepdim=True)
    probs = (100.0 * img @ txt.T).softmax(dim=-1)
```

### Vision-language models

A vision-language model (VLM) feeds image tokens from a pretrained encoder (often a CLIP or SigLIP ViT) through a projection into an LLM's embedding space, then trains on image-instruction data (LLaVA, Liu et al., 2023).
For data work they read charts, documents, receipts and screenshots, caption images for search, and label images zero-shot.
The statistics of using them are the same as for text LLMs: gold labels, agreement, error correction and drift ([LLMs for Data Scientists](../12-Natural-Language-Processing/08-LLMs-for-Data-Scientists.md)).

> [!info] Covered in depth elsewhere
> How images become tokens in production VLMs, image token costs, resolution limits and document understanding are covered in [TDE Volume 02 Chapter 07 Multimodality](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_07_Multimodality.md).

## Worked examples

All numbers below are computed in [code/vision_transformers_and_multimodal_models.py](code/vision_transformers_and_multimodal_models.py).

### Example 1: ViT-B/16 by the numbers

At $224 \times 224$ with $16 \times 16$ patches there are $14^2 = 196$ patches, 197 tokens with `[CLS]`, and each patch flattens to $16 \cdot 16 \cdot 3 = 768$ values, the same as the model width.
With 12 layers of width 768 and MLP size 3,072, plus patch projection, position embeddings, `[CLS]`, final LayerNorm and a 1,000-class head, ViT-B/16 has 86,567,656 parameters.
At $384 \times 384$ the token count becomes 577 and the number of attention pairs grows 8.6 times, which is why high-resolution fine-tuning is expensive and why position embeddings must be interpolated to the new grid.

### Example 2: patches are a reshape

A $224 \times 224$ crop of `china.jpg` becomes a $196 \times 768$ token matrix by a reshape and transpose, with no information lost: the inverse reshape reproduces the crop exactly, and token 15 is the patch in grid row 1, column 1.

### Example 3: InfoNCE by hand

For three image-caption pairs with cosine similarities

$$
S = \begin{pmatrix} 0.8 & 0.1 & 0.2 \\ 0.3 & 0.7 & 0.1 \\ 0.0 & 0.2 & 0.9 \end{pmatrix},
$$

| Temperature | Image to text | Text to image | Symmetric loss |
| ---: | ---: | ---: | ---: |
| 1.0 | 0.7187 | 0.7181 | 0.7184 |
| 0.1 | 0.0083 | 0.0058 | 0.0071 |

At $\tau = 1$ the softmax over cosines in $[-1, 1]$ is too flat to express confidence; at $\tau = 0.1$ image 0 puts probability 0.9966 on its own caption.
With uninformative embeddings the loss is $\log N$: 2.079 for $N = 8$, 5.545 for 256 and 10.397 for CLIP's 32,768.

### Example 4: a tiny CLIP on handwritten digits

A small CNN image encoder and a bag-of-words text encoder are trained with the symmetric contrastive loss on 1,257 digit images paired with captions from four templates ("a handwritten seven", "the number seven written by hand", ...); same-digit pairs in a batch count as positives.
The captions carry exactly the label, so this is supervised learning in disguise; real CLIP learns from noisy web captions, but the zero-shot mechanics are identical.
On 540 test images, with no classifier head ever trained:

| Classifier built from | Test accuracy |
| :--- | ---: |
| Prompt from a training template | 0.99 |
| Prompt from a template never seen in training ("a small picture of a ...") | 0.98 |
| Ensemble of all 5 templates | 0.99 |
| Linear probe on frozen image embeddings, 5 labels per class | 0.99 |

An unfamiliar prompt costs accuracy, and averaging templates recovers it, which is why prompt ensembling is standard practice.
The accuracies are approximate: they move by about a point between platforms (macOS arm64 and Linux x86_64 train slightly different models), so the example asserts them within 0.02 to 0.025, but the cost of the unseen prompt (more than 0.4 points) and its recovery by the ensemble hold on both.
The learned temperature settles at about 0.08 from its starting value of 0.1.

## Pitfalls

- **Training a ViT from scratch on a small dataset.**
  Start from a pretrained backbone; from scratch on small and medium datasets, a CNN is usually the better choice.
- **Ignoring the preprocessing a pretrained model expects.**
  Use its resize, crop and normalization exactly; the wrong mean and standard deviation silently degrade accuracy.
- **Trusting zero-shot accuracy reported on web-photo benchmarks.**
  Measure on a labeled sample from your domain, and try a linear probe before concluding the model fails.
- **One prompt per class.**
  Ensemble several templates and include domain words ("a satellite photo of", "an X-ray showing").
- **Comparing similarity scores across models.**
  Cosine scales differ between models and depend on the learned temperature; calibrate thresholds per model.
- **Assuming a VLM's reading of a chart or document is correct.**
  Validate extracted values against a gold set, as with any extraction pipeline.
- **Forgetting the quadratic token cost.**
  Doubling resolution quadruples tokens and multiplies attention cost by sixteen; crop or tile instead.

## Flashcards

#flashcards/ds/cv

How many tokens does ViT-B/16 see for a $224 \times 224$ image?
?
197: $14 \times 14 = 196$ patches of $16 \times 16$ pixels plus one `[CLS]` token.

Why do ViTs need more data than CNNs when trained from scratch?
?
They lack the built-in locality and translation-equivariance assumptions of convolutions, so they must learn them from data; with large-scale pretraining this flexibility pays off.

How does token count scale with image resolution in a ViT?
?
With the square of the side length; attention cost scales with the square of the token count.

Write CLIP's training loss in words.
?
For a batch of $N$ image-text pairs, compute all cosine similarities divided by a temperature, and apply cross-entropy so each image picks its own caption among $N$ and each caption picks its own image; average the two directions.

What is the value of InfoNCE for uninformative embeddings?
?
$\log N$, where $N$ is the batch size: every pair is equally likely.

Why do contrastive methods benefit from large batches?
?
Every other item in the batch is a negative, so larger batches supply more and harder negatives.

How does zero-shot classification with CLIP work?
?
Embed one text prompt per class, embed the image, and predict the class whose prompt embedding has the highest cosine similarity with the image.

What is a linear probe?
?
Logistic regression trained on frozen embeddings from a pretrained encoder; a cheap test of how much task information the embeddings contain.

How is a vision-language model typically built?
?
A pretrained image encoder produces patch embeddings, a projection maps them into an LLM's embedding space, and the combined model is trained on image-instruction data.

## Connections

- Before this: [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), [Image Classification with CNNs](03-Image-Classification-with-CNNs.md) and [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md).
- Related: [Transformer Models for NLP](../12-Natural-Language-Processing/06-Transformer-Models-for-NLP.md) for the same encoder on text, [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md), [Diffusion Models](../11-Deep-Learning/11-Diffusion-Models.md) which use CLIP-style text encoders for guidance, [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) for two-tower retrieval with the same loss.
- In The-Distinguished-Engineer: [Multimodality](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_07_Multimodality.md) and [The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md).
- Labs: [transfer learning notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning) for pretrained image backbones.

## Further reading

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021.
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
- van den Oord, Li and Vinyals, "Representation Learning with Contrastive Predictive Coding", arXiv:1807.03748, 2018.
- Chen, Kornblith, Norouzi and Hinton, "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR), ICML 2020.
- He et al., "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022.
- Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", *TMLR*, 2024.
- Zhai, Mustafa, Kolesnikov and Beyer, "Sigmoid Loss for Language Image Pre-Training" (SigLIP), ICCV 2023.
- Liu, Li, Wu and Lee, "Visual Instruction Tuning" (LLaVA), NeurIPS 2023.
- [OpenCLIP repository](https://github.com/mlfoundations/open_clip).
