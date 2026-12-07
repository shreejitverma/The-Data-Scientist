---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [text-preprocessing-and-tokenization, logistic-regression, classification-metrics]
est_hours: 3
sources: [Manning Raghavan and Schutze - Introduction to Information Retrieval ch 6 and 13 to 15, Jurafsky and Martin - Speech and Language Processing 3rd ed draft - naive Bayes and logistic regression chapters, Wang and Manning - Baselines and Bigrams - ACL 2012, Weinberger et al - Feature Hashing for Large Scale Multitask Learning - ICML 2009, https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction]
---

# Bag of Words, TF-IDF and Text Classification

A sparse bag-of-words vector fed to a linear model is the baseline every text classifier must beat.
It trains in seconds, explains itself through its coefficients, and is often within a few points of a fine-tuned transformer on topic-style tasks.

## TL;DR

- Bag of words represents a document by its token counts and ignores order; n-grams put short-range order back ("not good").
- TF-IDF reweights counts by $\log(N/\mathrm{df})$ so words in every document count less, then L2-normalizes each row so long documents do not dominate.
- Text matrices are huge and almost empty: store them sparse (CSR), never densify.
- Linear models (logistic regression, linear SVM, naive Bayes) are the right first model: in tens of thousands of dimensions the classes are usually close to linearly separable.
- Fit the vectorizer inside the cross-validation pipeline; vocabulary and IDF are learned statistics.
- Read the top coefficients and the misclassified examples before you reach for a bigger model.

## Learning objectives

- Build count, binary and TF-IDF document-term matrices and compute a TF-IDF value by hand.
- Choose n-gram range, `min_df`, `max_df`, sublinear TF and normalization for a task.
- Train and compare naive Bayes, logistic regression and linear SVM text classifiers in a leakage-free pipeline.
- Explain CSR storage and estimate the memory of a document-term matrix.
- Use the hashing trick and quantify its collision rate.
- Diagnose a text classifier through coefficients and error analysis.

## Core concepts

### From documents to a document-term matrix

Fit a vocabulary of $V$ terms on the training documents.
Each document $d$ becomes a row vector $x_d \in \mathbb{R}^V$ with one column per term:

| Weighting | $x_{d,t}$ | When |
| :--- | :--- | :--- |
| Counts | $\mathrm{tf}(t,d)$, the number of times $t$ occurs in $d$ | Naive Bayes, topic models |
| Binary | $\mathbb{1}[\mathrm{tf}(t,d) > 0]$ | Short texts, Bernoulli NB |
| TF-IDF | $\mathrm{tf}(t,d)\cdot \mathrm{idf}(t)$, then row-normalized | Linear models, retrieval |
| Sublinear TF-IDF | $(1 + \log \mathrm{tf})\cdot \mathrm{idf}(t)$ | Long documents with repeated words |

The order of words is gone; that is the "bag".
**N-grams** restore local order by adding sequences of $n$ adjacent tokens as extra terms: with `ngram_range=(1, 2)`, "the plot was not good" adds "was not" and "not good".
The vocabulary grows fast with $n$, so pair n-grams with `min_df` (drop terms in fewer than k documents) to keep only n-grams that recur.

### TF-IDF

The intuition: a term is informative about a document if it is frequent in that document and rare in the collection.
With $N$ training documents and $\mathrm{df}(t)$ the number containing $t$, the classic inverse document frequency is

$$
\mathrm{idf}(t) = \log \frac{N}{\mathrm{df}(t)} .
$$

scikit-learn's default adds smoothing, as if one extra document contained every term, and adds 1 so no term gets zero weight:

$$
\mathrm{idf}(t) = \ln\frac{1 + N}{1 + \mathrm{df}(t)} + 1, \qquad
x_d = \frac{\mathrm{tf}(\cdot,d)\odot \mathrm{idf}}{\lVert \mathrm{tf}(\cdot,d)\odot \mathrm{idf} \rVert_2} .
$$

The final L2 normalization makes the dot product of two rows their cosine similarity, which is why TF-IDF is also the classic retrieval representation; BM25 adds term-frequency saturation and length normalization on top (see [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md)).

> [!warning] Different libraries, different TF-IDF
> Smoothing, the "+1", log base, sublinear TF and the norm all vary between scikit-learn, Spark, gensim and textbooks.
> Numbers are only comparable within one implementation; state the variant when you report them.

### Sparse matrices

A corpus of 100,000 documents with a 200,000-term vocabulary is $2\times 10^{10}$ cells; as dense float64 that is 160 GB.
A document uses at most a few hundred distinct terms; even at 400 terms per document, 99.8 percent of cells are zero.
Compressed sparse row (CSR) storage keeps three arrays: the nonzero values, their column indices, and a row-pointer array of length $n+1$.
Memory is about $\mathrm{nnz}\times(8 + 4) + 4(n+1)$ bytes for float64 values and int32 indices.

Everything in a text pipeline must stay sparse: scikit-learn's linear models, naive Bayes and `TruncatedSVD` accept CSR directly.
`StandardScaler` with centering, `.toarray()` and many tree libraries densify; centering a sparse matrix destroys its sparsity.

### Linear models for text

| Model | Idea | Strength | Weakness |
| :--- | :--- | :--- | :--- |
| Multinomial naive Bayes | Class-conditional word distributions, independence assumption | Trains in one pass; strong with very little data | Double counts correlated features (a bigram and its unigrams); poor probabilities |
| Logistic regression | Linear log-odds, L2 or L1 penalty | Calibrated-ish probabilities; interpretable weights | Needs regularization tuning (C) |
| Linear SVM | Hinge loss, maximum margin | Often the top sparse baseline | No probabilities without calibration |
| NB-SVM (Wang and Manning 2012) | Scale features by NB log-count ratios, then a linear SVM or LR | Strong on sentiment with short texts | Extra step to implement |

Why linear works: with $V \gg n$, a linear model in $V$ dimensions has enormous capacity already, and documents from different classes use different words.
The regularization strength $C$ is the main hyperparameter; tune it together with the n-gram range and `min_df`.

The mechanics of each model live in [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Naive Bayes](../09-Supervised-Learning/04-Naive-Bayes.md) and [Support Vector Machines](../09-Supervised-Learning/05-Support-Vector-Machines.md).

### The hashing trick

`HashingVectorizer` maps each term to column $h(t) \bmod m$ with no stored vocabulary.
It is stateless (safe for streaming and parallel workers, nothing to fit) and has fixed memory, at the cost of collisions and of losing the column-to-word mapping for interpretation.
For a vocabulary of $V$ words hashed uniformly into $m$ columns, the chance a given word shares its column with at least one other word is

$$
1 - \left(1 - \tfrac{1}{m}\right)^{V-1} \approx 1 - e^{-V/m} .
$$

The default $m = 2^{20}$ keeps collisions rare for vocabularies up to tens of thousands of terms; a signed hash (`alternate_sign=True`) makes collisions cancel in expectation rather than add up.

### Evaluation and error analysis

```mermaid
flowchart LR
    A[Labeled texts] --> B[Stratified split or CV folds]
    B --> C[Pipeline: vectorizer then classifier]
    C --> D[Metric chosen from the decision]
    D --> E[Top coefficients]
    D --> F[Read 50 errors by hand]
    E --> G{Pattern?}
    F --> G
    G -- label noise --> H[Fix labels or guidelines]
    G -- missing signal --> I[n-grams, features, or a contextual model]
    G -- leakage --> J[Remove leaking tokens and resplit]
```

Pick the metric from the decision as in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md); macro F1 is the usual default for multiclass text with skewed classes.
Split by the unit that will be new at prediction time: by author, product, thread or time when near-duplicate texts would otherwise land on both sides.

> [!tip] Intuition
> The top positive and negative coefficients are a free audit.
> If the strongest "spam" feature is a signature line from one sender, the model learned the dataset, not the task.

## Worked examples

All numbers below are computed in [code/bag_of_words_tf_idf_and_text_classification.py](code/bag_of_words_tf_idf_and_text_classification.py).

### Example 1: TF-IDF by hand

Three documents: "the cat sat", "the cat ate the fish", "a dog ate".
The default token pattern keeps tokens of two or more characters, so "a" is dropped and the vocabulary is ate, cat, dog, fish, sat, the.
With $N = 3$:

- "the" appears in 2 documents: $\mathrm{idf} = \ln(4/3) + 1 = 1.288$.
- "fish" appears in 1: $\mathrm{idf} = \ln(4/2) + 1 = 1.693$.
- In document 2, "the" has $\mathrm{tf}=2$, so its raw weight is $2 \times 1.288 = 2.575$, versus 1.693 for "fish".
- After L2 normalization the row is ate 0.360, cat 0.360, fish 0.473, the 0.719, matching `TfidfVectorizer` to floating-point precision.

"the" still gets the largest weight: in a three-document corpus its IDF penalty is mild and its count is double.
On a real corpus "the" appears almost everywhere and its IDF approaches the floor of 1; this is why stop-word lists and `max_df` exist.

### Example 2: five classifiers, and why bigrams matter

The data are 6,000 simulated reviews with known ground truth: each holds one to three opinion phrases such as "the pacing was not boring", 30 percent of phrases are negated, filler words are drawn from real movie-plot word frequencies, the label is the sign of the summed polarity, and 5 percent of labels are flipped.
Training uses 4,000 reviews and testing 2,000 (positive rate 0.500).
The solvers' scores move slightly between platforms, so each value below is about right, within 0.02.

| Model | Test accuracy | Macro F1 |
| :--- | ---: | ---: |
| Naive Bayes, counts, unigrams | 0.58 | 0.58 |
| Logistic regression, counts, unigrams | 0.62 | 0.61 |
| Logistic regression, TF-IDF, unigrams | 0.60 | 0.60 |
| Logistic regression, TF-IDF, unigrams and bigrams | 0.93 | 0.93 |
| Linear SVM, TF-IDF, unigrams and bigrams | 0.93 | 0.93 |

Unigrams cannot tell "was good" from "was not good", so every unigram model sits near 0.6.
Adding bigrams jumps accuracy to about 0.93, close to the 0.95 ceiling set by the 5 percent label noise.
The coefficients show why: "good" has weight about +1.8, "not good" about -10.7, and "not" on its own is nearly neutral (about +0.1).
The six strongest features on each side are all bigrams with weights of magnitude above 10, such as "was bad" and "not good" for negative reviews and "was funny" and "not bad" for positive ones.

The training matrix has shape 4,000 by 8,641 with 111,827 nonzeros, a density of 0.32 percent.
Stored dense in float64 it would take 277 MB; as CSR it takes 1.36 MB.

### Example 3: how much data do the models need?

Training on the first $n$ reviews of the same split, with unigrams and bigrams (each accuracy about right, within 0.02):

| $n$ | Naive Bayes accuracy | Logistic regression accuracy |
| ---: | ---: | ---: |
| 50 | 0.53 | 0.55 |
| 200 | 0.70 | 0.78 |
| 1,000 | 0.79 | 0.90 |
| 4,000 | 0.81 | 0.93 |

Bigram features need data: each negated phrase is a separate feature that must be seen several times.
Naive Bayes plateaus early and lower here because "not good" and its unigrams "not" and "good" vote independently, which the independence assumption counts twice.
Ng and Jordan (2002) showed naive Bayes can win at very small $n$ in some tasks; on this one both are near chance at 50 reviews and logistic regression is ahead from 200 on, so measure rather than assume.

### Example 4: hashing collisions

The 2,000-review vocabulary has 6,499 words.
Hashed into $m$ columns, the share of words that collide with at least one other word is:

| Columns $m$ | Measured | Uniform-hash formula |
| ---: | ---: | ---: |
| $2^{10}$ | 0.998 | 0.998 |
| $2^{14}$ | 0.319 | 0.327 |
| $2^{18}$ | 0.023 | 0.024 |

The formula predicts the measured rate, so you can size $m$ before you hash.

## Pitfalls

- **Fitting the vectorizer on all data, then cross-validating.**
  IDF and the vocabulary see the test fold; put the vectorizer in a `Pipeline` so each fold refits it (see [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md)).
- **Unigrams only for sentiment or negation-heavy tasks.**
  Add bigrams with `min_df`, or use a contextual model.
- **Densifying the matrix.**
  `.toarray()`, centering scalers and some libraries silently allocate the dense matrix; keep CSR end to end.
- **Random splits with near-duplicate texts.**
  Templates, retweets and boilerplate land in both train and test and inflate scores; deduplicate and split by group.
- **Interpreting raw coefficients across features with different scales.**
  With TF-IDF and L2 rows, coefficients are comparable within a model, not across differently preprocessed models.
- **Trusting naive Bayes probabilities.**
  The independence assumption pushes them toward 0 and 1; calibrate if you need probabilities ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
- **Leaky tokens.**
  Signatures, ticket ids, template headers and label words in the text ("[SPAM]") make the model look perfect; check the top coefficients.

## Flashcards

#flashcards/ds/nlp

What information does a bag-of-words representation throw away?
?
Word order and everything that depends on it (negation scope, who did what to whom); n-grams restore only short-range order.

Write scikit-learn's default IDF formula.
?
$\mathrm{idf}(t) = \ln\frac{1+N}{1+\mathrm{df}(t)} + 1$, then each TF-IDF row is L2-normalized.

Why L2-normalize TF-IDF rows?
?
So long documents do not dominate and so the dot product of two rows equals their cosine similarity.

Why are linear models strong baselines for text?
?
With tens of thousands of sparse features the classes are often close to linearly separable, and linear models train fast, regularize well and are interpretable.

How do you make a bag-of-words model handle "not good"?
?
Add bigrams (`ngram_range=(1, 2)`), usually with `min_df` to keep only recurring n-grams, or use a contextual model.

What does CSR store?
?
The nonzero values, their column indices, and a row-pointer array marking where each row starts.

What is the main trade-off of the hashing trick?
?
No vocabulary to fit or store and fixed memory, in exchange for collisions and losing the mapping from columns back to words.

Why must the vectorizer be inside the cross-validation pipeline?
?
The vocabulary and IDF are statistics fitted on data; fitting them on all data leaks the test folds into the features.

Why can naive Bayes underperform when you add bigrams?
?
A bigram and its component unigrams are strongly dependent, and naive Bayes counts their evidence as independent, so it double counts.

## Connections

- Before this: [Text Preprocessing and Tokenization](01-Text-Preprocessing-and-Tokenization.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Next: [Word Embeddings](03-Word-Embeddings.md) for dense representations, [Topic Modeling](04-Topic-Modeling.md) for unsupervised structure, [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) for contextual classifiers.
- Related: [Naive Bayes](../09-Supervised-Learning/04-Naive-Bayes.md), [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md), and LSA via [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md).
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) shows TF-IDF on filings and why similarity is not sentiment.
- In The-Distinguished-Engineer: [Hybrid Retrieval and Reranking](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_05_Hybrid_Retrieval_and_Reranking.md) for why sparse lexical retrieval still matters next to embeddings.
- Labs: [NLP cheat sheet](../90-Archive/12-NLP/NLP) (bag of words and TF-IDF with scikit-learn and spaCy).

## Further reading

- Manning, Raghavan and Schutze, *Introduction to Information Retrieval*, chapter 6 (TF-IDF and the vector space model) and chapters 13 to 15 (naive Bayes, vector space classification, SVMs for text).
- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft, free online), the chapters on naive Bayes and sentiment classification and on logistic regression.
- Wang and Manning, "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification", ACL 2012.
- Ng and Jordan, "On Discriminative vs. Generative classifiers: A comparison of logistic regression and naive Bayes", NeurIPS 2002.
- Weinberger, Dasgupta, Langford, Smola and Attenberg, "Feature Hashing for Large Scale Multitask Learning", ICML 2009.
- [scikit-learn user guide: text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction).
