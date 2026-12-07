---
type: concept
level: core
track: [ml]
status: solid
prereqs: [recurrent-networks-lstm-and-gru, regularization-and-normalization-in-deep-learning]
est_hours: 5
sources: [Vaswani et al. - Attention is all you need - NeurIPS 2017, Bahdanau Cho and Bengio - Neural machine translation by jointly learning to align and translate - ICLR 2015, Devlin et al. - BERT - NAACL 2019, Radford et al. - Language models are unsupervised multitask learners - OpenAI 2019, Raffel et al. - Exploring the limits of transfer learning with a unified text-to-text transformer - JMLR 2020, Xiong et al. - On layer normalization in the transformer architecture - ICML 2020, Phuong and Hutter - Formal algorithms for transformers - 2022, Jurafsky and Martin - Speech and Language Processing 3rd ed draft ch 9, https://jalammar.github.io/illustrated-transformer/]
---

# Attention and Transformers

Attention lets every position in a sequence look up information from every other position, weighted by relevance, in one parallel step.
A transformer is a stack of attention and feed-forward blocks with residual connections and layer norm; it is the default architecture for text, increasingly for images, audio and tabular sequences, and the core of every large language model.

## TL;DR

- Attention is a soft dictionary lookup: $\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$ scores each query against every key, turns the scores into weights, and returns the weighted average of the values.
- The $\sqrt{d_k}$ keeps the score variance at 1; without it, at $d_k = 512$ the softmax puts 0.95 of its weight on one key out of 16 and gradients through it vanish.
- Multi-head attention runs $h$ smaller attentions in parallel on split subspaces, at the same parameter count ($4d^2 + 4d$) as one big head, so different heads can track different relations.
- Self-attention is permutation-equivariant, so order must be injected with positional encodings; without them a transformer cannot learn even to reverse a sequence.
- Encoder-only (BERT) for understanding and embeddings, decoder-only (GPT) with a causal mask for generation, encoder-decoder (T5, original transformer) for sequence-to-sequence tasks.

## Learning objectives

- Explain attention as a differentiable key-value lookup and compute it by hand for a tiny example.
- Justify the $1/\sqrt{d_k}$ scaling with a variance argument and its effect on the softmax.
- Implement multi-head self-attention and verify it against `nn.MultiheadAttention`.
- Explain why positional information is needed and how sinusoidal and learned encodings provide it.
- Assemble a pre-norm transformer block and train a tiny transformer on a sequence task.
- Choose between encoder, decoder and encoder-decoder architectures for a data-science problem.

## Core concepts

### Attention as a soft lookup

A Python dictionary returns the value whose key exactly matches the query.
Attention relaxes that to a weighted average over all values, with weights from query-key similarity:

$$
\mathrm{Attention}(q, K, V) = \sum_i \alpha_i v_i, \qquad \alpha = \mathrm{softmax}\left(\frac{q \cdot k_1}{\sqrt{d_k}}, \dots, \frac{q \cdot k_n}{\sqrt{d_k}}\right).
$$

Because every step is differentiable, the network can learn what to ask for (queries), what to advertise (keys) and what to hand over (values).
In **self-attention**, queries, keys and values are three learned linear projections of the same sequence $X$: $Q = XW_Q$, $K = XW_K$, $V = XW_V$.
In **cross-attention**, queries come from one sequence (the decoder) and keys and values from another (the encoder), which is exactly the Bahdanau fix for the seq2seq bottleneck described in [Recurrent Networks](06-Recurrent-Networks-LSTM-and-GRU.md).

> [!tip] Intuition
> Each token writes a "what I am looking for" note (query) and a "what I contain" label (key).
> Every token reads all labels, decides how much each one matters to it, and collects a blend of the contents (values).

### Why divide by $\sqrt{d_k}$

If the components of $q$ and $k$ are independent with mean 0 and variance 1, then $q \cdot k$ is a sum of $d_k$ such products and has variance $d_k$.
Large scores push the softmax toward a one-hot vector, where its gradient is nearly zero, so learning stalls.
Dividing by $\sqrt{d_k}$ restores unit variance at any width.

> [!info] Covered in depth elsewhere
> The full derivation, causal masking for language models, RoPE and ALiBi positional schemes, pre-norm versus post-norm, RMSNorm, SwiGLU, grouped-query attention and mixture-of-experts are in [The-Distinguished-Engineer: The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md).
> This note covers the core mechanism at data-science scale, measures the effects, and trains a small model end to end.

### Multi-head attention

One softmax gives one distribution over positions, so one head can implement one lookup pattern at a time.
Multi-head attention splits the model width $d$ into $h$ heads of size $d_k = d/h$, runs attention in each, concatenates the results and mixes them with an output projection:

$$
\mathrm{head}_j = \mathrm{Attention}(XW_Q^{(j)}, XW_K^{(j)}, XW_V^{(j)}), \qquad \mathrm{MHA}(X) = [\mathrm{head}_1; \dots; \mathrm{head}_h]\, W_O .
$$

The four $d \times d$ projections cost $4d^2 + 4d$ parameters whatever $h$ is: more heads buy more distinct attention patterns at the price of a smaller dimension per head.

### Cost

Self-attention compares every pair of positions, so a layer costs $O(n^2 d)$ time and $O(n^2)$ memory for the score matrix, versus $O(n d^2)$ for an RNN.
For the sequence lengths of most data-science problems (a few hundred tokens, a few hundred time steps) this is cheap and fully parallel.
For long documents or long histories it dominates, which is what efficient-attention kernels and sparse or sliding-window attention address (see the TDE chapter above).

### Positional information

Self-attention treats its input as a set: permuting the input rows permutes the output rows identically, because nothing in $QK^\top$ depends on position.
Word order and time order matter, so position is added explicitly:

- **Sinusoidal encodings** (Vaswani et al. 2017): add $PE_{(m, 2i)} = \sin(m/10000^{2i/d})$ and $PE_{(m, 2i+1)} = \cos(m/10000^{2i/d})$ to the embedding of position $m$.
  The dot product $PE_m \cdot PE_{m+k}$ depends only on the offset $k$, which makes relative position easy to read.
- **Learned absolute embeddings**: one trainable vector per position (BERT, GPT-2); simple, but undefined beyond the training length.
- **Relative and rotary schemes** (RoPE, ALiBi): put position into the attention scores; standard in modern LLMs and covered in the TDE chapter.

For tabular sequences such as event logs, adding a time-since-previous-event feature or a learned embedding of calendar features often works better than pure index positions.

### The transformer block

A modern block uses the **pre-norm** arrangement, which trains stably without careful warmup tuning (Xiong et al. 2020):

$$
x \leftarrow x + \mathrm{MHA}(\mathrm{LN}(x)), \qquad x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x)),
$$

where the feed-forward network is applied to each position independently, typically $d \to 4d \to d$ with a GELU.
The residual connections are the same identity paths that made ResNets trainable ([Convolutional Neural Networks](05-Convolutional-Neural-Networks.md)); layer norm is used because it does not depend on the batch ([Regularization and Normalization](03-Regularization-and-Normalization-in-Deep-Learning.md)).

```mermaid
flowchart TD
    I[token ids] --> E[token embedding + positional encoding]
    E --> B1
    subgraph B1[Transformer block, repeated N times]
    direction TB
    L1[LayerNorm] --> A[multi-head self-attention]
    A --> R1(("+"))
    R1 --> L2[LayerNorm] --> F[feed-forward d to 4d to d] --> R2(("+"))
    R1 --> R2
    end
    B1 --> N[final LayerNorm] --> H[task head: per-token logits, pooled class logits, or next-token logits]
```

The attention sublayer is where tokens exchange information; the feed-forward sublayer is where each token processes what it gathered.
A full-width block has about $4d^2$ attention and $8d^2$ feed-forward weights, so roughly two thirds of the parameters sit in the feed-forward layers.

### Encoder, decoder, encoder-decoder

| Family | Attention pattern | Pretraining objective | Examples | Data-science uses |
| :--- | :--- | :--- | :--- | :--- |
| Encoder-only | Bidirectional: every token sees every token | Masked-token prediction | BERT, RoBERTa, DeBERTa | Text classification, NER, embeddings for search and clustering |
| Decoder-only | Causal: token $t$ sees tokens $\le t$ | Next-token prediction | GPT family, Llama, Claude | Generation, extraction and labeling with prompts, zero-shot classification |
| Encoder-decoder | Encoder bidirectional, decoder causal plus cross-attention | Span corruption, translation | Original transformer, T5, BART | Translation, summarization, structured rewriting |

The **causal mask** sets scores for future positions to $-\infty$ before the softmax, so each position's output depends only on the past; it is what lets a decoder be trained on every next-token prediction in a sequence at once, and it is mandatory whenever the task is forecasting.
How these models are used for NLP tasks is in [Transformer Models for NLP](../12-Natural-Language-Processing/06-Transformer-Models-for-NLP.md); vision transformers are in [Vision Transformers and Multimodal Models](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md).

## Worked examples

All numbers below are computed in [code/attention_and_transformers.py](code/attention_and_transformers.py).

### Example 1: a soft lookup by hand

Four keys point in the four compass directions, with values 10, 20, 30 and 40.
The query $(0.2, 0.9)$ points mostly at the second key.

- Raw scores $q \cdot k_i$ are $0.2, 0.9, -0.2, -0.9$; the softmax gives weights $(0.249, 0.501, 0.167, 0.083)$ and output 20.84.
- Multiplying the query by 10 sharpens the weights to $(0.001, 0.999, 0, 0)$ and the output to 19.99, essentially a hard lookup of the second value.

The scale of the scores controls how hard the lookup is, which is exactly what $\sqrt{d_k}$ manages.

### Example 2: saturation without $\sqrt{d_k}$

Random unit-variance queries against 16 random keys, 2,000 trials per width:

| $d_k$ | Std of $q \cdot k$ | Mean max weight, unscaled | Mean max weight, scaled |
| :--- | :--- | :--- | :--- |
| 16 | 4.0 | about 0.690 | about 0.246 |
| 64 | 8.0 | about 0.844 | about 0.245 |
| 512 | 22.7 | about 0.947 | about 0.248 |

The score standard deviation tracks $\sqrt{d_k}$, within 5 percent at every width.
Unscaled, wider models attend ever more sharply to a single random key; scaled, the attention is equally soft at every width, which is the property training needs.

### Example 3: multi-head attention from scratch

The `MultiHeadSelfAttention` class in the code with $d = 32$ and 4 heads, given the same weights as `nn.MultiheadAttention`, matches its output to within $10^{-6}$.
At $d = 64$ it has 16,640 parameters with 1, 4 or 8 heads, the $4d^2 + 4d$ of the formula.

### Example 4: position matters

- Permuting the six input rows of a self-attention layer permutes its output rows identically (difference below $10^{-6}$, rounding error): the layer cannot tell positions apart.
- After adding sinusoidal encodings, the same permutation changes the outputs by up to 0.14.
- $PE_m \cdot PE_{m+5}$ is the same (23.504) for $m = 0$, 20 and 70: the encoding makes the offset, not the absolute position, visible to a dot product.

### Example 5: the causal mask

With a causal mask on 8 positions, the gradient of output 3 with respect to inputs 4 to 7 is exactly 0, while its gradient with respect to inputs 0 to 3 is not (about 4.163 in total absolute value).

### Example 6: a tiny transformer reverses sequences

A 2-block pre-norm encoder ($d = 64$, 4 heads, 102,346 parameters) is trained for 800 AdamW steps on batches of 64 to output each length-15 digit sequence reversed, predicting every position in parallel:

| Model | Token accuracy | Whole-sequence accuracy |
| :--- | :--- | :--- |
| No positional embeddings | about 0.24 | 0 |
| Learned positional embeddings | 1.00 | about 0.99 |

Without positions the model sees a bag of tokens and cannot know which one belongs where; with learned positional embeddings it solves the task, getting about 99 percent of whole sequences exactly right.
Compare the GRU encoder-decoder in [Recurrent Networks](06-Recurrent-Networks-LSTM-and-GRU.md), which got under 5 percent of whole sequences right on the same length-15 task: attention gives every output position a direct path to every input position, so there is no bottleneck to squeeze through.

## Pitfalls

- **Leaking the future.**
  An unmasked encoder used for forecasting or next-event prediction sees the answer; use a causal mask and check it with a gradient test like Example 5.
- **Forgetting the padding mask.**
  Padded positions take part in the softmax unless masked (`key_padding_mask`), so batch composition changes the outputs.
- **Assuming the model knows order.**
  Without positional information, self-attention is a set function; check that positions are added, and that they cover the longest sequence you will see.
- **Mixing up mask conventions.**
  In `nn.MultiheadAttention` a boolean `True` means "do not attend"; in `F.scaled_dot_product_attention` a boolean `True` means "attend".
- **Quadratic memory on long inputs.**
  Doubling the sequence length quadruples the score matrix; truncate, chunk or use fused attention kernels (`F.scaled_dot_product_attention`) before buying hardware.
- **Training transformers from scratch on small data.**
  They have weak inductive biases and need a lot of data; on a few thousand examples, fine-tune a pretrained model ([Transfer Learning and Fine-Tuning](08-Transfer-Learning-and-Fine-Tuning.md)) or use a simpler model.
- **Reading attention weights as explanations.**
  High attention to a token does not mean it caused the prediction; use the attribution methods of [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) with care.

## Flashcards

#flashcards/ds/dl

Write scaled dot-product attention.
?
$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$: score each query against every key, softmax the scaled scores, and average the values with those weights.

Why divide attention scores by $\sqrt{d_k}$?
?
With unit-variance entries, $q \cdot k$ has variance $d_k$; large scores saturate the softmax and kill its gradient.
Dividing restores unit variance at any width.

What do queries, keys and values represent?
?
Query: what a position is looking for.
Key: what a position advertises about itself.
Value: what a position hands over when it is attended to.

Does multi-head attention have more parameters than single-head at the same width?
?
No: the projections are $4d^2 + 4d$ regardless of the number of heads; heads split the width into subspaces.

Why does a transformer need positional encodings?
?
Self-attention is permutation-equivariant, so without positional information it cannot tell token order.

What property of sinusoidal positional encodings makes relative position easy to use?
?
The dot product $PE_m \cdot PE_{m+k}$ depends only on the offset $k$, not on $m$.

What does a causal mask do, and when is it required?
?
It sets scores for future positions to $-\infty$ so each output depends only on earlier positions; it is required for generation and forecasting.

When do you choose an encoder-only, decoder-only or encoder-decoder transformer?
?
Encoder-only for classification, tagging and embeddings; decoder-only for generation and prompting; encoder-decoder for mapping one sequence to another, such as translation or summarization.

What is the time and memory cost of self-attention in sequence length $n$?
?
$O(n^2 d)$ time and $O(n^2)$ memory for the score matrix, because every position is compared with every other.

Write a pre-norm transformer block.
?
$x \leftarrow x + \mathrm{MHA}(\mathrm{LN}(x))$, then $x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x))$, with the FFN applied position-wise, typically $d \to 4d \to d$.

## Connections

- Before this: [Recurrent Networks, LSTM and GRU](06-Recurrent-Networks-LSTM-and-GRU.md) for the bottleneck attention removed, and [Regularization and Normalization](03-Regularization-and-Normalization-in-Deep-Learning.md) for layer norm.
- Next: [Transfer Learning and Fine-Tuning](08-Transfer-Learning-and-Fine-Tuning.md), [Transformer Models for NLP](../12-Natural-Language-Processing/06-Transformer-Models-for-NLP.md), [Vision Transformers and Multimodal Models](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md) and [Deep Learning and Foundation Models for Forecasting](../14-Time-Series-and-Forecasting/07-Deep-Learning-and-Foundation-Models-for-Forecasting.md).
- Diffusion models usually put attention layers inside their denoisers: [Diffusion Models](11-Diffusion-Models.md).
- In The-Distinguished-Engineer: [The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) for the LLM-scale architecture, [Tokenization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_03_Tokenization.md), and [Inference Mechanics](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_07_Inference_Mechanics.md) for KV caches and serving cost.
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for causal attention tests on market data.
- Labs: the Keras [sentence-generation LSTM notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial) is a good baseline to beat with a small transformer, and [supervised word embeddings](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/22_word_embedding) covers the embedding layer that feeds every transformer.

## Further reading

- Vaswani et al., "Attention is all you need", NeurIPS (2017).
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (2018): the best visual walk-through.
- Phuong and Hutter, "Formal algorithms for transformers" (2022): precise pseudocode for every variant.
- Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft, chapter 9 on transformers.
- Bahdanau, Cho and Bengio, "Neural machine translation by jointly learning to align and translate", ICLR (2015): attention before transformers.
- Devlin et al., "BERT: pre-training of deep bidirectional transformers for language understanding", NAACL (2019); Radford et al., "Language models are unsupervised multitask learners" (GPT-2, 2019); Raffel et al., "Exploring the limits of transfer learning with a unified text-to-text transformer" (T5), *JMLR* (2020).
- Xiong et al., "On layer normalization in the transformer architecture", ICML (2020): why pre-norm trains more easily.
