---
type: concept
level: core
track: [ml]
status: solid
prereqs: [text-preprocessing-and-tokenization, logistic-regression, classification-metrics]
est_hours: 3
sources: [Jurafsky and Martin - Speech and Language Processing 3rd ed draft - sequence labeling and information extraction chapters, Lafferty McCallum and Pereira - Conditional Random Fields - ICML 2001, Tjong Kim Sang and De Meulder - Introduction to the CoNLL-2003 Shared Task - CoNLL 2003, Lample et al - Neural Architectures for Named Entity Recognition - NAACL 2016, Devlin et al - BERT - NAACL 2019, https://huggingface.co/docs/transformers/tasks/token_classification]
---

# Sequence Labeling and Named Entity Recognition

Sequence labeling assigns one label to every token: part of speech, entity type, or "this token is part of an address".
Named entity recognition (NER) is the workhorse case: it turns free text into structured fields (people, organizations, products, amounts) that the rest of a data pipeline can join on.

## TL;DR

- Encode spans as per-token tags with BIO (Begin, Inside, Outside); decode tags back to spans for evaluation.
- Labels depend on neighbors, so good taggers model the sequence: HMMs model $P(x, y)$, CRFs model $P(y \mid x)$ with arbitrary features, and both decode with Viterbi.
- Independent per-token classifiers produce invalid sequences (I-ORG after O); constrained decoding fixes them for free.
- Evaluate at the entity level with exact span and type match; token accuracy is inflated by the many O tokens.
- Today the default is a fine-tuned transformer token classifier, with label alignment over subword tokens; LLMs are an option for extraction with few labels.

## Learning objectives

- Convert entity spans to BIO tags and back, and explain BIOES.
- Explain the HMM and the linear-chain CRF, and run Viterbi decoding.
- Build a feature-based token classifier and add transition constraints.
- Compute entity-level precision, recall and F1 and explain why token accuracy misleads.
- Set up transformer-based NER with correct subword label alignment.

## Core concepts

### Tagging schemes

A span "Bank of New York" of type ORG becomes `B-ORG I-ORG I-ORG I-ORG`.

| Scheme | Tags | Note |
| :--- | :--- | :--- |
| IO | I-X, O | Cannot separate two adjacent entities of the same type |
| BIO (IOB2) | B-X, I-X, O | The standard (CoNLL-2003 in its IOB2 form) |
| BIOES (BILOU) | adds E-X (end) and S-X (single) | More informative transitions; often a small gain |

With $T$ entity types BIO has $2T+1$ tags.
Nested entities ("Bank of [New York]") cannot be expressed in one flat tag sequence; they need span-based or layered models.

### Why sequence models

Whether "Jordan" is a person or a place depends on its neighbors, and whether a token is B- or I- depends on the previous tag.
Classifying each token independently ignores the second dependency.

**Hidden Markov model**: a generative model of tags $y$ and words $x$,

$$
P(x, y) = \prod_{t} P(y_t \mid y_{t-1})\, P(x_t \mid y_t),
$$

estimated by counting.
Its weakness is the emission $P(x_t \mid y_t)$: it can only use the word itself, so unseen words need ad hoc handling (word shapes, suffix classes).

**Linear-chain conditional random field** (Lafferty, McCallum and Pereira, 2001): a discriminative model of tags given the whole sentence,

$$
P(y \mid x) = \frac{1}{Z(x)} \exp\Big(\sum_t \mathbf{w}^\top \phi(y_{t-1}, y_t, x, t)\Big),
$$

where $\phi$ can look at any part of $x$ (capitalization, suffixes, neighboring words, gazetteer hits) and at the tag transition.
$Z(x)$ sums over all tag sequences and is computed with the forward algorithm; training maximizes the conditional log-likelihood.
A BiLSTM-CRF (Lample et al., 2016) replaces hand-built features with a neural encoder and keeps the CRF transition layer.

**Viterbi decoding** finds the highest-scoring tag sequence by dynamic programming in $O(nK^2)$ for $n$ tokens and $K$ tags:

$$
\delta_t(j) = \max_i \left[\delta_{t-1}(i) + \log A_{ij}\right] + \log B_j(x_t),
$$

keeping back-pointers to recover the path.
Setting $\log A_{ij} = -\infty$ for forbidden moves (I-X not after B-X or I-X) turns any per-token scorer into a decoder that only emits valid BIO sequences.

```mermaid
flowchart LR
    A[Tokens] --> B{Scorer}
    B -- counts --> C[HMM: transitions and emissions]
    B -- features --> D[Token classifier or CRF potentials]
    B -- neural --> E[BiLSTM or transformer encoder]
    C --> F[Viterbi with transition scores]
    D --> F
    E --> F
    F --> G[Valid BIO tags]
    G --> H[Spans with types]
```

### Entity-level evaluation

The CoNLL convention: a predicted entity counts as correct only if both its boundaries and its type match a gold entity exactly.
Precision, recall and F1 are computed over entities, micro-averaged across types, and reported per type as well.

| Measure | Counts | Problem |
| :--- | :--- | :--- |
| Token accuracy | Correct tags over all tokens | Most tokens are O; predicting O everywhere scores high |
| Token-level F1 on non-O tags | Partial credit per token | Rewards half-found entities |
| Entity-level exact F1 | Exact span and type | The standard; harsh on boundary errors |
| Partial or type-only match (MUC, SemEval 2013 schemes) | Overlap with right or wrong type | Useful for error analysis |

Implementations differ on a stray I- tag with no preceding B-: the CoNLL script starts a new entity there, strict modes discard it.
State which convention you used; `seqeval` implements both.

> [!warning] Common mistake
> Reporting token accuracy for NER.
> In Example 1 below, 85 percent token accuracy corresponds to one correct entity out of three.

### Transformer token classification

The current default is a pretrained encoder (BERT, RoBERTa, DeBERTa) with a linear layer over each token's output (see [Transformer Models for NLP](06-Transformer-Models-for-NLP.md)).
The catch is subword tokenization: "Lindqvist" may become three pieces, but the label belongs to the word.
The usual fix is to label the first subword of each word and set the others to -100 so the loss ignores them; at prediction time read the label of each word's first piece.

Not executed here: transformers is not installed in this repo's environment, so this snippet only shows the API.

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

tok = AutoTokenizer.from_pretrained("bert-base-cased")
enc = tok(words, is_split_into_words=True, truncation=True)
labels, prev = [], None
for wid in enc.word_ids():
    labels.append(-100 if wid is None or wid == prev else tag2id[tags[wid]])
    prev = wid
model = AutoModelForTokenClassification.from_pretrained("bert-base-cased", num_labels=len(tag2id))
```

spaCy ships pretrained pipelines with NER (`nlp(text).ents`) that are a fast baseline for common types; custom types need annotated data.
For extraction with only a handful of labeled examples, an LLM with a structured-output schema is often the quickest start; evaluate it with the same entity-level metrics ([LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md)).

### From entities to data

NER is rarely the end product.
Extracted strings must be normalized ("IBM", "I.B.M.", "International Business Machines") and linked to records, which is entity resolution ([Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md)).
Measure the end-to-end metric (correctly linked records), not only NER F1.

## Worked examples

All numbers below are computed in [code/sequence_labeling_and_named_entity_recognition.py](code/sequence_labeling_and_named_entity_recognition.py).

### Example 1: 85 percent token accuracy, 33 percent entity F1

Sentence: "Barack Obama visited the Bank of New York in New York City yesterday" (13 tokens, 3 entities: PER, ORG, LOC).
The prediction tags the last token of "Bank of New York" as I-LOC and cuts "New York City" after "York":

- 11 of 13 tags are right: token accuracy 0.846.
- Strict decoding yields PER "Barack Obama" (correct), ORG "Bank of New" (wrong boundary) and LOC "New York" (wrong boundary); the stray I-LOC is discarded.
- Entity precision, recall and F1 are all 1/3 = 0.333.

### Example 2: four taggers on simulated news sentences

Sentences come from eight templates ("{PER} joined {ORG} in {LOC} .") with multi-token names, organizations such as "Bank of Lagos" and ambiguous tokens ("Jordan", "Paris", "Florence" are both first names and places).
Training uses 400 sentences, 10 percent typed in lower case.
The test set has 1,000 sentences and 2,401 entities, with half of names drawn from lists never seen in training and 30 percent of sentences in lower case, like chat text.
The baseline and HMM rows are exact; the two logistic regression rows come from a solver, so each of their scores is about right, within 0.01.

| Tagger | Token accuracy | Entity P | Entity R | Entity F1 | Invalid I- tags |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Most frequent tag per word | 0.788 | 0.565 | 0.358 | 0.438 | 432 |
| HMM with Viterbi | 0.935 | 0.816 | 0.820 | 0.818 | 0 |
| Logistic regression on window features | 0.97 | 0.97 | 0.92 | 0.94 | about 20 |
| Same, with constrained Viterbi | 0.97 | 0.97 | 0.93 | 0.95 | 0 |

Reading the table:

- The word-lookup baseline has no answer for unseen names and no notion of boundaries: 432 invalid tags and entity F1 0.438.
- The HMM's transitions fix boundaries, but its emissions only see the word, so unseen and lower-cased names fall back to a shape class.
- Window features (previous and next word, shapes, suffixes) let the classifier recognize "joined X in" patterns even for unseen names: F1 about 0.94.
- The classifier still emits about 20 impossible I- tags; constrained Viterbi over its probabilities removes all of them while precision, recall and F1 stay within 0.01: the CRF idea in miniature.

## Pitfalls

- **Token accuracy as the headline metric.**
  Report entity-level exact-match P, R, F1 overall and per type.
- **Random splits that share names across train and test.**
  The model memorizes names; split by document or source and include unseen entities in the test set, as in Example 2.
- **Misaligned labels after subword tokenization.**
  Label the first subword and mask the rest with -100; check alignment on a few examples by printing word ids.
- **Training on cased text, serving lower-cased text.**
  Capitalization is a dominant feature; train on text that looks like production text, or augment by lower-casing.
- **Inconsistent annotation guidelines.**
  Whether "the" belongs in "the Bank of England" or titles belong to a name must be written down; measure inter-annotator agreement before blaming the model.
- **Ignoring nested or discontinuous entities.**
  If they matter, choose a span-based model or an extraction approach that can express them.
- **Stopping at strings.**
  Normalize and link entities to records, and evaluate end to end.

## Flashcards

#flashcards/ds/nlp

Encode "Bank of New York" (ORG) in BIO.
?
B-ORG I-ORG I-ORG I-ORG.

How many tags does BIO need for $T$ entity types?
?
$2T + 1$: B and I for each type, plus O.

HMM versus CRF in one line each?
?
HMM: generative, $P(x, y)$ from transition and emission counts, emissions see only the word.
CRF: discriminative, $P(y \mid x)$ with arbitrary features of the whole sentence plus transition weights.

What does Viterbi compute and at what cost?
?
The highest-scoring tag sequence under transition and emission scores, by dynamic programming in $O(nK^2)$.

How do you stop a per-token classifier from emitting I-ORG after O?
?
Decode with Viterbi over its log-probabilities using transition scores of $-\infty$ for forbidden BIO moves.

Why is token accuracy misleading for NER?
?
Most tokens are O, and a boundary error still gets most tokens right; entity-level exact-match F1 counts the whole entity as wrong.

When is a predicted entity correct under CoNLL evaluation?
?
When its start, end and type all exactly match a gold entity.

How are labels aligned to subword tokens for transformer NER?
?
Give each word's label to its first subword and set the remaining subwords' labels to -100 so the loss ignores them.

## Connections

- Before this: [Text Preprocessing and Tokenization](01-Text-Preprocessing-and-Tokenization.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Related: [Recurrent Networks, LSTM and GRU](../11-Deep-Learning/06-Recurrent-Networks-LSTM-and-GRU.md) for BiLSTM taggers, [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md) for what to do with extracted entities.
- Next: [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) for token classification with pretrained encoders, [LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md) for LLM-based extraction.
- In The-Distinguished-Engineer: [Structured Output](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_04_Structured_Output.md) for schema-constrained extraction with LLMs.
- Labs: the NER, POS tagging and BILUO sections of the [NLP cheat sheet](../90-Archive/12-NLP/NLP) (spaCy, NLTK and flair).

## Further reading

- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft, free online), the chapters on sequence labeling for parts of speech and named entities (HMMs, CRFs) and on information extraction.
- Lafferty, McCallum and Pereira, "Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data", ICML 2001.
- Sutton and McCallum, "An Introduction to Conditional Random Fields", *Foundations and Trends in Machine Learning*, 2012.
- Tjong Kim Sang and De Meulder, "Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition", CoNLL 2003.
- Lample, Ballesteros, Subramanian, Kawakami and Dyer, "Neural Architectures for Named Entity Recognition", NAACL 2016.
- [Hugging Face transformers: token classification guide](https://huggingface.co/docs/transformers/tasks/token_classification).
- [seqeval](https://github.com/chakki-works/seqeval): the standard Python implementation of CoNLL-style entity evaluation.
