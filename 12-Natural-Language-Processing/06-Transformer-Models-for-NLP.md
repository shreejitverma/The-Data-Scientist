---
type: concept
level: core
track: [ml]
status: solid
prereqs: [attention-and-transformers, transfer-learning-and-fine-tuning, bag-of-words-tf-idf-and-text-classification]
est_hours: 4
sources: [Vaswani et al - Attention Is All You Need - NeurIPS 2017, Devlin et al - BERT - NAACL 2019, Radford et al - Language Models are Unsupervised Multitask Learners - OpenAI 2019, Liu et al - RoBERTa - arXiv 2019, Sanh et al - DistilBERT - arXiv 2019, Dodge et al - Fine-Tuning Pretrained Language Models - Weight Initializations Data Orders and Early Stopping - arXiv 2020, Tunstall von Werra and Wolf - Natural Language Processing with Transformers - O'Reilly 2022]
---

# Transformer Models for NLP

Pretrained transformers turned NLP from feature engineering into transfer learning: start from a model that has read billions of words, add a small head, and fine-tune on your labels.
This note is the data scientist's view: which architecture to pick for which task, how to fine-tune and evaluate it properly, and when the TF-IDF baseline is still the better answer.

## TL;DR

- Encoders (BERT family) read the whole input bidirectionally and are the default for classification, token labeling, sentence-pair tasks and embeddings.
- Decoders (GPT family) read left to right through a causal mask and are built for generation; encoder-decoders (T5, BART) map text to text.
- Fine-tuning an encoder: add a linear head on the pooled output, train all weights with a small learning rate (about $2\times10^{-5}$ to $5\times10^{-5}$) for a few epochs with warmup.
- Without positional information a transformer is a bag of words; with padding but no attention mask, outputs change with batch composition.
- Fine-tuning results vary across random seeds; report several seeds and compare against a TF-IDF plus linear baseline on the same split.
- Smaller distilled or domain-specific encoders often beat bigger general ones on cost-adjusted accuracy.

## Learning objectives

- Match a task (classification, NER, pair classification, extractive QA, generation) to an encoder, decoder or encoder-decoder model.
- Explain what the attention mask, the causal mask and positional embeddings each do, and the bug that follows from omitting each.
- Count a transformer's parameters from its configuration.
- Fine-tune a pretrained encoder for text classification with a sound evaluation protocol.
- Decide between a sparse baseline, a fine-tuned encoder and an LLM for a new text task.

## Core concepts

### Three families

```mermaid
flowchart TD
    A[Pretrained transformer] --> B[Encoder only: BERT, RoBERTa, DeBERTa]
    A --> C[Decoder only: GPT family, Llama, Claude]
    A --> D[Encoder-decoder: T5, BART]
    B --> B1[Classification, NER, sentence pairs, embeddings, extractive QA]
    C --> C1[Generation, instruction following, few-shot prompting]
    D --> D1[Summarization, translation, text-to-text tasks]
```

| | Encoder | Decoder | Encoder-decoder |
| :--- | :--- | :--- | :--- |
| Attention | Bidirectional | Causal (left to right) | Bidirectional encoder, causal decoder with cross-attention |
| Pretraining objective | Masked language modeling (predict hidden tokens) | Next-token prediction | Span corruption or denoising |
| Output used | One vector per token; pooled vector per text | Next-token distribution | Generated sequence |
| Typical size for DS work | 15M to 400M parameters | 1B and up | 60M to 3B |
| Strength | Cheap, accurate supervised models | Zero- and few-shot, generation | Conditional generation |

Mechanics of attention, multi-head attention and positional encodings are in [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md).

> [!info] Covered in depth elsewhere
> A from-scratch decoder implementation and efficiency variants live in [TDE Volume 01 Chapter 02 The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md); pretraining and scaling laws in [Chapter 04](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_04_Pretraining_and_Scaling_Laws.md); instruction tuning and RLHF in [Chapter 05](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md).

### Three masks and embeddings that you must get right

- **Positional embeddings.**
  Self-attention is permutation-equivariant: shuffle the input tokens and the outputs shuffle the same way.
  Pooled over positions, a transformer without position information sees a bag of words.
- **Attention (padding) mask.**
  Batches are padded to a common length; the mask stops real tokens from attending to padding.
  Without it, a sentence's representation depends on how much padding its batch happened to need.
- **Causal mask.**
  Decoders block attention to later positions so position $t$ is computed from tokens $\le t$ only; this is what makes next-token training and generation consistent.
  Encoders have no causal mask, which is why their token vectors use both left and right context.

### Inputs for classification and sentence pairs

An encoder takes `[CLS] tokens [SEP]` for one text and `[CLS] A [SEP] B [SEP]` for a pair, with segment (token type) ids 0 for A and 1 for B.
The text representation is the final hidden state of `[CLS]` or the mean of token states over non-padding positions; a linear layer maps it to class logits.

Pair tasks are where encoders shine: natural language inference, paraphrase and duplicate detection, question-answer matching, and reranking.
Because both texts are read jointly, every token of A can attend to every token of B; that is the cross-encoder of [Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md).
Extractive QA adds two heads that predict the start and end token of the answer span inside the passage.
Token classification (NER) puts a head on every token ([Sequence Labeling and NER](05-Sequence-Labeling-and-Named-Entity-Recognition.md)).

### Fine-tuning recipe

The recipe from Devlin et al. (2019), still a good default for encoders:

- Learning rate $2\times10^{-5}$ to $5\times10^{-5}$ with AdamW, linear warmup over the first 6 to 10 percent of steps, then linear decay.
- Batch size 16 or 32, 2 to 4 epochs, weight decay 0.01, early stopping on validation loss or metric.
- Maximum sequence length set from the token-length distribution of your texts (check the 95th percentile); truncate or chunk longer documents.
- All layers trainable; with very little data, freeze the lower layers or use parameter-efficient methods such as LoRA ([Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md)).

Not executed here: transformers and datasets are not installed in this repo's environment, so this snippet only shows the API.

```python
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

name = "distilroberta-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)
args = TrainingArguments(
    "out",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
    warmup_ratio=0.06,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    seed=0,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    data_collator=DataCollatorWithPadding(tok),
    compute_metrics=compute_metrics,
)
trainer.train()
```

> [!warning] Fine-tuning is noisy
> Different random seeds change the head initialization and the data order, and with small datasets the spread in test score across seeds can exceed the gap between two models (Dodge et al., 2020).
> Report the mean and spread over at least three to five seeds before claiming one model beats another.

### Choosing a model for a text task

```mermaid
flowchart TD
    A[New text task] --> B{Labeled examples?}
    B -- none or a few dozen --> C[LLM zero- or few-shot, evaluated on a labeled sample]
    B -- hundreds or more --> D[TF-IDF plus linear baseline first]
    D --> E{Gap to the target metric?}
    E -- none --> F[Ship the baseline]
    E -- yes --> G{Order, negation or pair reasoning matter?}
    G -- yes --> H[Fine-tune a small encoder: DistilRoBERTa, DeBERTa-v3-small, domain model]
    G -- no --> I[Better features, more labels, or embeddings plus linear model]
    H --> J{Still short?}
    J -- yes --> K[Larger encoder, or LLM labels to grow the training set]
```

Cost matters as much as accuracy: an encoder with 66M parameters (DistilBERT) classifies on a CPU in milliseconds, while an LLM call costs orders of magnitude more per document.
Domain-pretrained encoders (BioBERT, SciBERT, FinBERT, legal and code models) often beat larger general models on in-domain text.

### Evaluating a fine-tuned model

- Same split, same metric, same preprocessing for the baseline and the transformer.
- Multiple seeds; report mean and standard deviation.
- Calibration if probabilities are used: fine-tuned transformers are often overconfident ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
- Slices: performance by length, by source and on texts with negation or rare terms.
- Behavioral tests (CheckList style): invariance to name changes, directional expectations for negation ([Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md)).
- Latency and memory at the production batch size.

## Worked examples

All numbers below are computed in [code/transformer_models_for_nlp.py](code/transformer_models_for_nlp.py).

### Example 1: where BERT-base's 110 million parameters live

One encoder layer with hidden size 768 and feed-forward size 3,072 has $4(768^2 + 768)$ attention weights plus $2(768 \cdot 3072) + 3072 + 768$ feed-forward weights plus two LayerNorms: 7,087,872 parameters, exactly the count of PyTorch's `TransformerEncoderLayer` with the same shape.
BERT-base adds token, position and segment embeddings $(30{,}522 + 512 + 2)\times 768$ plus a LayerNorm, and a pooler:

| Part | Parameters |
| :--- | ---: |
| Embeddings | 23,837,184 |
| 12 encoder layers | 85,054,464 |
| Pooler | 590,592 |
| Total | 109,482,240 |

The embedding table alone is 21.8 percent of the model, which is why vocabulary size matters for small models.
The same arithmetic for GPT-2 small (vocabulary 50,257, 1,024 positions, tied output layer) gives 124,439,808.
DistilBERT keeps BERT-base's shape with 6 layers, no segment embeddings and no pooler: 66,362,880.

### Example 2: the masks, measured

A 2-layer encoder with random weights processes the 3-token input `[5, 6, 7]` alone and padded to length 6:

- With the padding mask, the 3 real-token outputs match the unpadded run to within $10^{-5}$ (floating-point noise).
- Without the mask, they differ by up to about 1.37: the real tokens attended to padding.

Changing the last three tokens of a 6-token input:

- With the causal mask, the outputs at the first three positions change by less than $10^{-5}$ (floating-point noise).
- Without it (bidirectional encoder), they change by up to about 0.45, because every position sees the future.

### Example 3: order matters, and positions provide it

Each input is 10 tokens from a vocabulary of 20; tokens 1 and 2 both appear exactly once, and the label is whether 1 comes before 2.
Every input has the same bag of words for both labels, by construction.
Trained on 4,000 examples and tested on 2,000 (positive rate 0.498):

| Model | Test accuracy |
| :--- | ---: |
| Bag-of-words logistic regression | about 0.48 |
| Transformer without positional embeddings | about 0.5 |
| Transformer with learned positional embeddings | above 0.995 |

Without positions the transformer is as blind as the bag of words: both score at chance, and the position-free transformer's exact score near 0.5 depends on the platform's floating-point kernels.

### Example 4: seed variance

The same transformer trained on only 600 examples with five seeds scores between about 0.97 and 0.99 on 2,000 test examples: mean about 0.98, standard deviation about 0.01, range about 2 points.
A single-seed comparison of two models that differ by one point would be meaningless here.

## Pitfalls

- **Comparing a fine-tuned transformer against no baseline, or a weak one.**
  Run TF-IDF plus logistic regression on the same split; on topic-like tasks it is often within a few points.
- **One seed per model.**
  Report mean and spread over several seeds, and use a paired comparison on the same test set.
- **Silent truncation.**
  Default `max_length` cuts long documents, often removing the part that holds the label; check the length distribution and chunk or summarize when needed.
- **Missing attention mask in custom code.**
  Outputs then depend on batch padding; always pass the mask produced by the tokenizer.
- **Too high a learning rate.**
  Rates above about $10^{-4}$ can destroy pretrained features (catastrophic forgetting); stay in the $10^{-5}$ range for full fine-tuning.
- **Tuning on the test set across many runs.**
  Choose epochs, learning rate and seed on validation data; report the test set once.
- **Ignoring inference cost.**
  Measure latency and cost per 1,000 documents; a distilled model may be the right trade.

## Flashcards

#flashcards/ds/nlp

Which transformer family do you fine-tune for text classification and why?
?
An encoder (BERT family): it reads the whole text bidirectionally, produces a pooled vector for a classification head, and is cheap to fine-tune and serve.

What do the padding mask and the causal mask each do?
?
The padding mask stops tokens attending to padding; the causal mask stops each position attending to later positions so a decoder only uses the past.

What happens to a transformer classifier without positional information?
?
Self-attention is permutation-equivariant, so after pooling it sees only the bag of tokens and cannot use word order.

How is a sentence pair fed to BERT?
?
`[CLS] A [SEP] B [SEP]` with segment ids 0 for A and 1 for B; the pooled `[CLS]` state feeds the classification head.

What is a standard fine-tuning recipe for an encoder?
?
AdamW, learning rate $2\times10^{-5}$ to $5\times10^{-5}$ with warmup and linear decay, batch 16 to 32, 2 to 4 epochs, early stopping on validation.

Why report several seeds when fine-tuning?
?
Head initialization and data order change results, and with small data the spread across seeds can exceed the difference between models.

About how many parameters does BERT-base have, and how many are embeddings?
?
About 110 million (109,482,240), of which about 22 percent are the embedding tables.

When is a fine-tuned encoder a better choice than an LLM?
?
When you have hundreds or more labels and need cheap, fast, stable predictions at volume; a small encoder is often as accurate and far cheaper per document.

## Connections

- Before this: [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md) and the baseline in [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md).
- Next: [Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md) (bi- and cross-encoders) and [LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md).
- Related: [Sequence Labeling and NER](05-Sequence-Labeling-and-Named-Entity-Recognition.md) for token classification, [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md) for warmup and schedules, [Vision Transformers](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md) for the same architecture on images.
- In The-Distinguished-Engineer: [The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) and [Inference Mechanics](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_07_Inference_Mechanics.md) for serving cost.
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for sequence models on financial data.
- Labs: [transfer learning notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning) and the GPT-2 and tokenizer sections of the [NLP cheat sheet](../90-Archive/12-NLP/NLP).

## Further reading

- Tunstall, von Werra and Wolf, *Natural Language Processing with Transformers* (O'Reilly, 2022): the practical guide to the Hugging Face stack.
- Devlin, Chang, Lee and Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019.
- Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach", arXiv:1907.11692, 2019.
- Sanh, Debut, Chaumond and Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", arXiv:1910.01108, 2019.
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2), OpenAI 2019.
- Dodge et al., "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping", arXiv:2002.06305, 2020.
- Ribeiro, Wu, Guestrin and Singh, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020.
- [Hugging Face transformers: text classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification).
