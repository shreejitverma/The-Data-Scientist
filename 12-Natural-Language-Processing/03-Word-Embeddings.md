---
type: concept
level: core
track: [ml]
status: solid
prereqs: [bag-of-words-tf-idf-and-text-classification, matrix-factorization-svd-and-nmf, pytorch-fundamentals]
est_hours: 4
sources: [Mikolov et al - Distributed Representations of Words and Phrases and their Compositionality - NeurIPS 2013, Pennington Socher and Manning - GloVe - EMNLP 2014, Levy and Goldberg - Neural Word Embedding as Implicit Matrix Factorization - NeurIPS 2014, Levy Goldberg and Dagan - Improving Distributional Similarity with Lessons Learned from Word Embeddings - TACL 2015, Bojanowski et al - Enriching Word Vectors with Subword Information - TACL 2017, Bolukbasi et al - Man is to Computer Programmer as Woman is to Homemaker - NeurIPS 2016]
---

# Word Embeddings

A word embedding maps each word to a dense vector of a few hundred numbers such that words used in similar contexts get similar vectors.
They replaced one-hot features in neural NLP, and the same idea (learn vectors from co-occurrence) now powers embeddings of products, users, songs and graph nodes.

## TL;DR

- Distributional hypothesis: a word is characterized by the company it keeps, so co-occurrence statistics encode meaning.
- Count-based (PPMI matrix plus SVD) and prediction-based (word2vec skip-gram with negative sampling) methods learn nearly the same thing: SGNS implicitly factorizes a shifted PMI matrix.
- GloVe fits log co-occurrence counts with a weighted least-squares objective; fastText adds character n-grams so unseen words still get vectors.
- Analogies (king - man + woman = queen) work when a relation is a consistent offset in the space; they are a diagnostic, not a guarantee.
- Embeddings learn whatever associations are in the corpus, including social biases, and removing a single bias direction does not remove the bias.
- Static embeddings give one vector per word type; contextual models (BERT and its successors) give one per occurrence and have replaced them for most tasks.

## Learning objectives

- State the distributional hypothesis and build a PPMI co-occurrence matrix.
- Write the skip-gram negative-sampling objective and train it in PyTorch.
- Explain how GloVe and fastText differ from word2vec and when each is useful.
- Solve analogies with vector arithmetic and explain why they can fail.
- Measure a bias direction in an embedding space and explain the limits of projection-based debiasing.
- Decide when static embeddings are still the right tool.

## Core concepts

### From one-hot to dense vectors

In a bag-of-words model every word is its own axis: "film" and "movie" are orthogonal, so evidence about one says nothing about the other.
An embedding $E \in \mathbb{R}^{V\times d}$ with $d \approx 50$ to $300$ gives each word a dense row in which similar words point in similar directions, measured by cosine similarity (see [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md)).

> [!tip] Intuition
> "You shall know a word by the company it keeps" (Firth, 1957).
> If "pistol" and "gun" appear next to "shoot", "fired" and "loaded", any method that compresses context statistics will put them near each other.

### Count-based: PPMI and SVD

Count how often word $w$ appears within a window of $\pm k$ tokens of context word $c$, giving a $V \times V$ matrix $C$.
Raw counts are dominated by frequent words, so convert to pointwise mutual information:

$$
\mathrm{PMI}(w,c) = \log \frac{P(w,c)}{P(w)\,P(c)}, \qquad \mathrm{PPMI}(w,c) = \max(\mathrm{PMI}(w,c), 0).
$$

PMI is positive when the pair co-occurs more than chance; negative values are noisy for rare pairs and are clipped.
Raising context counts to the power 0.75 before normalizing (context-distribution smoothing) reduces PMI's bias toward rare contexts.
A truncated SVD $\mathrm{PPMI} \approx U_d \Sigma_d V_d^\top$ then gives embeddings $U_d \Sigma_d^{1/2}$; this is latent semantic analysis applied to word-context instead of word-document counts (see [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md)).

### Prediction-based: skip-gram with negative sampling

Word2vec (Mikolov et al., 2013) trains two embedding tables: $w$ for words as centers and $c$ for words as contexts.
For each observed pair (center, context) it maximizes

$$
\log \sigma(w^\top c) + \sum_{i=1}^{k} \mathbb{E}_{c_i \sim P_n}\left[\log \sigma(-w^\top c_i)\right],
$$

pushing true pairs together and $k$ random "negative" contexts apart.
The noise distribution is the unigram distribution raised to 0.75.
Frequent words are subsampled so "the" does not dominate the pairs.
CBOW is the mirror image: predict the center from the averaged context.

Levy and Goldberg (2014) showed that at the optimum $w^\top c = \mathrm{PMI}(w,c) - \log k$: SGNS is an implicit, weighted factorization of a shifted PMI matrix.
Levy, Goldberg and Dagan (2015) then showed that with matched hyperparameters (window, subsampling, smoothing) count-based and SGNS embeddings perform similarly; the hyperparameters matter more than the algorithm family.

```mermaid
flowchart LR
    A[Corpus] --> B[Sliding window: center and context pairs]
    B --> C[Count matrix]
    C --> D[PPMI with 0.75 smoothing]
    D --> E[Truncated SVD]
    B --> F[SGNS: logistic loss on true vs sampled pairs]
    C --> G[GloVe: weighted least squares on log counts]
    E --> H[Word vectors]
    F --> H
    G --> H
```

### GloVe and fastText

**GloVe** (Pennington et al., 2014) fits the global co-occurrence counts $X_{ij}$ directly:

$$
J = \sum_{i,j} f(X_{ij})\left(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\right)^2,
$$

with a weight $f$ that caps the influence of very frequent pairs and ignores zero counts.
It trains on the matrix rather than on a stream of windows, and pretrained GloVe vectors are still a common lightweight baseline.

**fastText** (Bojanowski et al., 2017) represents a word as the sum of vectors for its character n-grams (lengths 3 to 6, with boundary markers `<` and `>`) plus the word itself.
Morphologically related words share n-grams, rare words borrow strength from common ones, and an unseen word still gets a vector from its n-grams, which matters for typos, morphology-rich languages and domain jargon.

| Method | Trains on | OOV words | Typical use today |
| :--- | :--- | :--- | :--- |
| PPMI plus SVD | Co-occurrence matrix | No vector | Small corpora, transparent baseline |
| word2vec SGNS | Window pairs, streaming | No vector | Domain embeddings; items in sessions ("item2vec") |
| GloVe | Global co-occurrence matrix | No vector | Pretrained general-purpose vectors |
| fastText | Window pairs with subword n-grams | Vector from n-grams | Noisy text, many languages, fast text classifiers |

### Analogies

If the relation "male to female" is a roughly constant offset, then

$$
\arg\max_{x \notin \{a,b,c\}} \cos\!\left(x,\; b - a + c\right)
$$

with $a$ = man, $b$ = woman, $c$ = king returns queen (3CosAdd).
The input words must be excluded or the answer is usually $c$ itself, a detail that made published analogy accuracies look better than the geometry deserves.
Analogy benchmarks reward a narrow kind of regularity; downstream task performance is the evaluation that matters.

### Bias in embeddings

Embeddings reproduce the statistics of their corpus, including stereotypes.
Bolukbasi et al. (2016) found occupation words aligned with a he-she direction in news-trained word2vec and proposed projecting that direction out.
Gonen and Goldberg (2019) showed that after such "hard debiasing" the bias is still recoverable from neighborhoods and clusters: projection removes one linear readout, not the information.
For a data scientist the practical rules are: measure bias on the downstream task (error rates by group, see [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md)), not only in the embedding geometry, and treat embedding features of names, pronouns and demographic words as sensitive.

### Static versus contextual

A static embedding gives "bank" one vector for river banks and money banks.
Contextual encoders compute a vector per occurrence from the whole sentence, which resolves the ambiguity and is why they dominate modern NLP ([Transformer Models for NLP](06-Transformer-Models-for-NLP.md)).
Static embeddings remain useful when you need tiny, fast, interpretable features, when you embed non-text sequences (items, songs, graph walks), or as a teaching model of how contrastive training shapes a space.

> [!info] Covered in depth elsewhere
> Modern text embedding models (sentence-level, contrastively trained, Matryoshka dimensions, model selection) are covered in [TDE Volume 02 Chapter 05 Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md), and the path from n-grams to neural language models in [TDE Volume 01 Chapter 01](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_01_From_N_Grams_to_Neural_Language_Models.md).

## Worked examples

All numbers below are computed in [code/word_embeddings.py](code/word_embeddings.py).

### Example 1: analogies on a corpus with known structure

A simulated corpus has 40,000 sentences and 400,000 tokens over 47 word types.
Eight person words (man, woman, king, queen, boy, girl, prince, princess) appear with context words drawn from their gender (he, his versus she, her), status (crown, throne versus street, market) and age (school, toy versus work, office), plus filler.
Both methods use 16 dimensions and a window of 3.
The cosines come from SVD and training, so each is about right, within 0.02.

| | PPMI plus SVD | SGNS (PyTorch, 3 epochs) |
| :--- | ---: | ---: |
| Analogies solved (12 built from the three attributes) | 12 of 12 | 12 of 12 |
| king - man + woman | queen | queen |
| cos(king, queen) | 0.60 | 0.64 |
| cos(king, tax) | 0.04 | 0.45 |
| cos(king, toy) | 0.11 | 0.14 |
| Mean cosine over all word pairs | 0.24 | 0.33 |

Both recover the planted structure.
The last three rows are a warning about raw scores.
"king" and "toy" never share a sentence (toys belong to child words, kings to adult ones), and the two methods agree that they are far apart, at about 0.11 and 0.14.
"king" and "tax" are not similar either, but king sentences often draw "tax" from the adult context words, and the two methods disagree sharply on that pair: about 0.04 for PPMI-SVD against about 0.45 for SGNS.
SGNS cosines also run higher across the board: the mean over all word pairs is about 0.33 against about 0.24.
Cosine thresholds do not transfer between embedding methods; compare rankings, or calibrate thresholds per model.

### Example 2: a planted bias, measured and "removed"

In the same corpus, occupation words co-occur with female context words at planted rates: engineer 0.1, pilot 0.2, doctor 0.4, teacher 0.7, nurse 0.9.
Define the bias direction as the mean of she - he, her - his, herself - himself and hers - him in the SGNS space, and project each occupation onto it (each projection about right, within 0.01):

| Occupation | Planted P(female context) | Projection |
| :--- | ---: | ---: |
| engineer | 0.1 | -0.19 |
| pilot | 0.2 | -0.13 |
| doctor | 0.4 | -0.06 |
| teacher | 0.7 | +0.02 |
| nurse | 0.9 | +0.13 |

The projections follow the planted order exactly and correlate about 0.99 with the planted skew: the embedding learned the corpus statistic.
Subtracting each vector's component along the direction drives the projections below $10^{-6}$ (floating-point noise), but that only removes one linear readout; the other dimensions still encode the co-occurrence with "she" and "he".

### Example 3: fastText n-grams

With boundary markers, the 3-grams of "where" are `<wh`, `whe`, `her`, `ere`, `re>`.
The 3-gram `her` is a different unit from the word `<her>`, so "where" does not inherit the pronoun's vector.
Using n-grams of length 3 to 6, "princess" has 26 and "princesses" has 34, of which 22 are shared (Jaccard 0.58): an unseen plural gets a vector close to its singular.

### Example 4: count-based embeddings on real movie plots

PPMI plus SVD (100 dimensions, window 4, the 5,000 most frequent words) on the 428,000-token movie-plot corpus gives these nearest neighbors (top cosines to two decimals).
The SVD is computed in floating point, so near-tied neighbors can swap ranks between machines; the table shows only the nearest neighbor and the next two, which are separated from their runners-up by more than 0.005 in cosine.

| Query | Nearest neighbor | Next two, either order | Top cosine |
| :--- | :--- | :--- | ---: |
| police | department | detective, inspector | 0.61 |
| gun | pistol | machine, retrieves | 0.63 |
| money | pay | debt, some | 0.61 |
| wife | daughter | mother, husband | 0.72 |
| ship | aboard | pike, narada | 0.71 |
| monday | wilee | envelope, nima | 0.80 |

Frequent words get sensible neighbors from a corpus of under half a million tokens.
"ship" shows corpus specificity: one long Star Trek plot supplies many of its contexts, so its next neighbors after "aboard" are "pike" and "narada".
"monday" occurs only 24 times, and its neighbors are noise with the highest cosine of all: rare words get confident-looking but meaningless vectors, so filter by frequency before trusting a neighbor list.

## Pitfalls

- **Trusting vectors for rare words.**
  Set a minimum count, or use fastText-style subwords; report neighbor quality only for words with enough occurrences.
- **Comparing cosine values across models or methods.**
  Score distributions differ (Example 1); compare ranks or calibrate thresholds per model.
- **Using general-domain vectors on specialized text.**
  Medical, legal or code corpora have different neighbors; train or fine-tune on in-domain text, or switch to a contextual model.
- **Treating analogy accuracy as quality.**
  Evaluate on the downstream task; analogy sets test a narrow regularity and depend on excluding the inputs.
- **Averaging word vectors and expecting sentence meaning.**
  An average loses word order and negation; it is a reasonable baseline, not a sentence encoder ([Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md)).
- **Assuming debiasing worked because one projection is zero.**
  Test for bias on the downstream outcome and with neighbor and cluster probes.
- **Mixing vectors from different training runs.**
  Embedding spaces are only defined up to rotation; vectors from two runs are not comparable without alignment.

## Flashcards

#flashcards/ds/nlp

State the distributional hypothesis.
?
Words that occur in similar contexts have similar meanings, so co-occurrence statistics can be compressed into vectors that encode meaning.

Define PPMI.
?
$\max\left(\log \frac{P(w,c)}{P(w)P(c)}, 0\right)$: how much more often a word and context co-occur than chance, with negative values clipped to zero.

Write the SGNS objective for one pair.
?
$\log\sigma(w^\top c) + \sum_{i=1}^{k} \log\sigma(-w^\top c_i)$ with $k$ negatives drawn from the unigram distribution to the power 0.75.

What matrix does skip-gram with negative sampling implicitly factorize?
?
The PMI matrix shifted by $\log k$: at the optimum $w^\top c = \mathrm{PMI}(w,c) - \log k$ (Levy and Goldberg 2014).

What does fastText add over word2vec?
?
Character n-gram vectors (lengths 3 to 6 with boundary markers), so morphologically related words share parameters and unseen words still get a vector.

How do you solve "man is to woman as king is to ?" with embeddings?
?
Find the word whose vector has the highest cosine with $\text{woman} - \text{man} + \text{king}$, excluding the three input words.

Why does hard debiasing not remove bias?
?
It removes the component along one direction, but the biased associations remain encoded in other dimensions and in neighborhoods (Gonen and Goldberg 2019).

What is the main limitation of static word embeddings?
?
One vector per word type, so polysemous words ("bank") get a blend of senses; contextual models give one vector per occurrence.

Why is a fixed cosine threshold unsafe when you switch from PPMI-SVD to SGNS vectors?
?
The methods score the same pair differently: in Example 1, (king, tax), which co-occur but are not similar, get about 0.04 from PPMI-SVD and about 0.45 from SGNS, and SGNS cosines run higher on average; only rankings or per-model calibrated thresholds are meaningful.

## Connections

- Before this: [Bag of Words and TF-IDF](02-Bag-of-Words-TF-IDF-and-Text-Classification.md), [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md) and [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md).
- Next: [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) for contextual embeddings and [Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md) for embedding whole texts.
- Related: embeddings of items and users in [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md); bias measurement in [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).
- In The-Distinguished-Engineer: [Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md) for contrastive text embedding models used in production.
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) on how close "close" is in embedding space for financial text.
- Labs: [word embedding notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/22_word_embedding) and the word-vector section of the [NLP cheat sheet](../90-Archive/12-NLP/NLP).

## Further reading

- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft, free online), the chapter "Vector Semantics and Embeddings".
- Mikolov, Sutskever, Chen, Corrado and Dean, "Distributed Representations of Words and Phrases and their Compositionality", NeurIPS 2013.
- Pennington, Socher and Manning, "GloVe: Global Vectors for Word Representation", EMNLP 2014.
- Levy and Goldberg, "Neural Word Embedding as Implicit Matrix Factorization", NeurIPS 2014.
- Levy, Goldberg and Dagan, "Improving Distributional Similarity with Lessons Learned from Word Embeddings", TACL 2015.
- Bojanowski, Grave, Joulin and Mikolov, "Enriching Word Vectors with Subword Information", TACL 2017.
- Bolukbasi, Chang, Zou, Saligrama and Kalai, "Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings", NeurIPS 2016.
- Gonen and Goldberg, "Lipstick on a Pig: Debiasing Methods Cover up Systematic Gender Biases in Word Embeddings But do not Remove Them", NAACL 2019.
