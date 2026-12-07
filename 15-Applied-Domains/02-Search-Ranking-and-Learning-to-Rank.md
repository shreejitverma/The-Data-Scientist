---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [recommender-systems, bag-of-words-tf-idf-and-text-classification, gradient-boosting-xgboost-lightgbm-and-catboost]
est_hours: 5
sources: [Manning Raghavan and Schutze - Introduction to Information Retrieval - Cambridge 2008 ch 6 8 and 11, Robertson and Zaragoza - The probabilistic relevance framework - BM25 and beyond - FnTIR 2009, Burges - From RankNet to LambdaRank to LambdaMART - an overview - Microsoft Research TR 2010, Joachims Swaminathan and Schnabel - Unbiased learning-to-rank with biased feedback - WSDM 2017, https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html]
---

# Search Ranking and Learning to Rank

Search is a ranking problem with a query: out of millions of documents, put the few that answer this query at the top.
A lexical scorer such as BM25 finds candidates; a learned ranker trained on graded labels or clicks orders them; and every click you collect is distorted by the position you showed the result in.

## TL;DR

- **BM25** scores a document by summing, over query terms, an IDF weight times a term-frequency factor that saturates and is normalized by document length; it is still the strongest untrained baseline.
- **Learning to rank (LTR)** fits a scoring function $s(q, d)$ from features; the loss is **pointwise** (predict each label), **pairwise** (order each pair correctly) or **listwise** (optimize a list metric such as nDCG).
- **LambdaMART** is gradient-boosted trees trained with LambdaRank gradients: pairwise gradients weighted by how much swapping the pair would change nDCG; `lightgbm.LGBMRanker(objective="lambdarank")` implements it.
- Evaluate per query with nDCG@k, MRR or MAP, split **by query**, and average over queries.
- Clicks are **position-biased**: users examine top results more, so raw click-through rate confuses relevance with rank; inverse-propensity weighting by examination probability removes the bias.
- Offline metrics on judged labels choose candidates; **online** A/B tests or interleaving decide.

## Learning objectives

- Compute BM25 for a small corpus by hand and explain the roles of $k_1$ and $b$.
- Distinguish pointwise, pairwise and listwise losses and say why listwise targets the metric.
- Derive the LambdaRank gradient from the RankNet pairwise loss.
- Train a LightGBM LambdaMART ranker with query groups and evaluate it with mean nDCG@10.
- Explain position bias and correct click data with inverse-propensity weighting.
- Choose between offline judgments, A/B tests and interleaving for a ranking change.

## Core concepts

### The ranking stack

```mermaid
flowchart LR
    Q[Query] --> P[Parse, spell-correct, expand]
    P --> R1[Lexical retrieval: BM25 on an inverted index]
    P --> R2[Semantic retrieval: embedding ANN]
    R1 --> M[Merge top 1000 candidates]
    R2 --> M
    M --> L[Learned ranker: LambdaMART or cross-encoder]
    L --> B[Business rules, dedup, diversity]
    B --> S[Top 10 results]
    S --> C[Clicks and dwell logs]
    C -. training data, position-biased .-> L
```

Retrieval favors recall and speed; ranking favors precision at the top.
The index internals (inverted lists, sharding, query-then-fetch) are covered in [The-Distinguished-Engineer Elasticsearch note](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/05-Data-Stores/Elasticsearch-and-Apache-Solr.md); dense retrieval with sentence embeddings is in [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md).

### BM25

For query $q$ and document $d$ of length $|d|$ in a corpus of $N$ documents with average length $\text{avgdl}$:

$$
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t)\cdot \frac{f(t,d)\,(k_1 + 1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)},
\qquad
\text{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right),
$$

where $f(t,d)$ is the term count and $n_t$ the number of documents containing $t$.
This IDF form (the Lucene one) is always positive.

- **IDF** rewards rare terms: matching "cheap" in a corpus where it is rare says more than matching "the".
- **Saturation** ($k_1$, typically 1.2 to 2): the term factor rises with $f$ but approaches $k_1 + 1$, so the hundredth mention adds almost nothing.
  Raw TF-IDF has no such ceiling and rewards keyword stuffing.
- **Length normalization** ($b$, typically 0.75): a long document mentions everything a little; $b = 1$ fully normalizes by length, $b = 0$ ignores it.

> [!tip] Intuition
> BM25 asks three questions per query term: is this term informative (IDF), does the document really discuss it (saturating TF), and is the document just long (length normalization)?

TF-IDF and the vector-space model are taught in [Bag of Words and TF-IDF](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md); BM25 is the probabilistic-relevance refinement (Robertson and Zaragoza 2009).

### Learning to rank

Each training example is a query $q$ with documents $d_1, \dots, d_m$, a feature vector $x_{qd}$ per pair and a graded label $y_{qd} \in \{0, \dots, 4\}$ (from human judges) or a click signal.
Typical features: BM25 per field (title, body, anchor text), embedding similarity, document quality and popularity, freshness, personalization, query features (length, intent class).

| Approach | Loss | Examples | Weakness |
| :--- | :--- | :--- | :--- |
| Pointwise | Regression or classification on each $y_{qd}$ | Linear regression, GBDT regressor | Labels are not comparable across queries; wastes capacity on absolute scores |
| Pairwise | Penalize each mis-ordered pair $y_i > y_j$, $s_i < s_j$ | RankNet, RankSVM | Every pair counts equally, whether at rank 1 or 500 |
| Listwise | Optimize a list metric or a list probability | LambdaRank, LambdaMART, ListNet | More complex; metric is non-smooth |

**From RankNet to LambdaRank.**
RankNet models $P(d_i \succ d_j) = \sigma(s_i - s_j)$ and minimizes cross-entropy over pairs with $y_i > y_j$:

$$
C_{ij} = \log\!\left(1 + e^{-(s_i - s_j)}\right),
\qquad
\frac{\partial C_{ij}}{\partial s_i} = -\frac{1}{1 + e^{s_i - s_j}} .
$$

nDCG depends on scores only through the sort order, so it has zero gradient almost everywhere.
LambdaRank's insight (Burges 2010) is to skip the loss and write the gradient directly, scaling each pairwise gradient by the metric change from swapping the pair:

$$
\lambda_{ij} = -\frac{\lvert \Delta \text{nDCG}_{ij}\rvert}{1 + e^{s_i - s_j}},
\qquad
\lambda_i = \sum_{j:\,y_i > y_j} \lambda_{ij} - \sum_{j:\,y_j > y_i} \lambda_{ji}.
$$

A mis-ordered pair near the top (large $\Delta$nDCG) gets a large push; a pair at ranks 400 and 401 gets almost none.
**LambdaMART** plugs these $\lambda_i$ into gradient-boosted regression trees as pseudo-residuals.
An ensemble of LambdaMART models won the 2010 Yahoo Learning to Rank Challenge, and it remains the default for feature-based ranking.

> [!example] In code
> `lgb.LGBMRanker(objective="lambdarank").fit(X, y, group=sizes)` where `sizes` lists how many consecutive rows belong to each query.
> Rows must be sorted by query; `group` is the single most common source of silent bugs.

### Evaluation

Ranking metrics ([defined in the recommender note](01-Recommender-Systems.md#evaluation)) are computed per query and averaged:

- **nDCG@k** for graded labels; the standard offline metric.
- **MRR** when there is one right answer (navigational queries, question answering).
- **MAP** for binary relevance with many relevant documents.
- **Expected reciprocal rank (ERR)** models a user who stops once satisfied (Chapelle et al. 2009).

Split train and test **by query**, never by row, or documents of the same query land on both sides and the ranker memorizes query-specific patterns.

### Offline versus online evaluation

| Method | Signal | Pros | Cons |
| :--- | :--- | :--- | :--- |
| Human judgments | Graded labels on (query, doc) | Clean, reusable, good for nDCG | Expensive; judges are not users; label drift |
| Click logs replay | Clicks on logged results | Cheap, plentiful | Position bias; only covers what was shown |
| A/B test | Business metrics per user | The final answer | Slow, needs traffic, low sensitivity |
| Interleaving | Clicks on a merged list from rankers A and B | Typically needs an order of magnitude less traffic than A/B to detect a ranking preference | Says which is preferred, not by how much on business metrics |

Team-draft interleaving merges two rankings into one list, alternating picks, and credits clicks to the ranker that contributed each result; each user compares both rankers on the same query, which removes between-user variance.
See [A/B testing fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) for the experiment side.

### Position bias and unbiased learning to rank

The examination hypothesis: a click needs the user to look at the result and find it relevant,

$$
P(\text{click} \mid d, \text{pos}) = P(\text{examine} \mid \text{pos}) \cdot P(\text{relevant} \mid d).
$$

Top positions are examined far more, so a mediocre document at rank 1 can out-click a great one at rank 5.
Training on raw clicks teaches the new ranker to copy the old one.

**Inverse-propensity scoring (IPS).**
If the examination propensity $\theta_k = P(\text{examine} \mid \text{pos} = k)$ is known, weight each click by $1/\theta_k$:

$$
\mathbb{E}\!\left[\frac{\text{click}}{\theta_{\text{pos}}}\right] = P(\text{relevant} \mid d),
$$

an unbiased relevance estimate (Joachims, Swaminathan and Schnabel 2017).
Propensities are estimated with result randomization (swap adjacent results for a small slice of traffic) or from natural variation in positions across rankers.

> [!warning] IPS needs every document to have a chance at being examined
> If a document is never shown above rank 50, its propensity is near zero and its IPS weight explodes or is undefined.
> Clip weights and keep a randomization slice.

## Worked examples

All numbers below are computed in [code/search_ranking_and_learning_to_rank.py](code/search_ranking_and_learning_to_rank.py).

### Example 1: BM25 on five documents

Corpus: d1 "cheap flights to paris" (4 words), d2 "paris travel guide museums and food" (6), d3 "cheap hotels in paris and cheap flights from london to paris" (11), d4 "flights delayed at london airport" (5), d5 "a history of paris" (4).
Query "cheap flights", $k_1 = 1.2$, $b = 0.75$, $\text{avgdl} = 30/5 = 6.0$.

- "cheap" is in 2 documents: $\text{IDF} = \ln(1 + 3.5/2.5) = \ln 2.4 = 0.875$.
- "flights" is in 3: $\text{IDF} = \ln(1 + 2.5/3.5) = 0.539$.
- Scores: d1 1.638, d3 1.377, d4 0.578, d2 and d5 0.

d3 says "cheap" twice and is the only document about cheap hotels and flights, yet ranks below d1: at 11 words it is almost twice the average length, so its term factors are discounted.
d4 matches only the common term and trails both.
At average length, the term factor for 1, 2, 5 and 100 occurrences is 1.00, 1.38, 1.77 and 2.17, approaching the ceiling $k_1 + 1 = 2.2$.

### Example 2: LambdaMART versus pointwise regression

The simulation has 30 documents per query, graded 4 (top 2), 3 (next 3), 2 (next 5), 1 (next 5) or 0 by within-query utility built from text match, quality, freshness and noise.
The text-match feature is multiplied by a random per-query scale, as real BM25 scores are larger for longer queries, so its absolute value is not comparable across queries.
Training uses 400 queries; testing uses 300 fresh ones; both models get the same LightGBM settings (300 trees, learning rate 0.05, 15 leaves).

| Scorer | Mean test nDCG@10 |
| :--- | :--- |
| Random order | 0.366 |
| Text match only (BM25-like) | 0.546 |
| Pointwise `LGBMRegressor` on grades | about 0.751 |
| `LGBMRanker`, LambdaRank objective | **about 0.771** |

- Learning from several features is the big win: from 0.546 to about 0.75.
- The listwise objective adds about 0.02 on top, because it only cares about the order within each query and puts its effort into the top of each list.
  The pointwise model must also explain why absolute text-match scores differ between queries, which is irrelevant to ranking.
- The gap is modest here; it grows when labels are noisy across queries (different judges) or when the top few positions matter most.

### Example 3: position bias and IPS

Two documents answer a query: A is relevant with probability 0.30, B with probability 0.40.
The old ranker shows A first in 90 percent of 100,000 impressions and B first in a 10 percent exploration slice.
Users examine position 1 always and position 2 half the time.

- Naive click-through rates: A 0.285, B 0.221, so a ranker trained on CTR keeps A on top.
- In expectation, A's CTR is $0.9 \cdot 0.30 + 0.1 \cdot 0.5 \cdot 0.30 = 0.285$ and B's is $0.9 \cdot 0.5 \cdot 0.40 + 0.1 \cdot 0.40 = 0.22$.
- IPS estimates, dividing each click by the examination probability of its position: A 0.301 and B 0.402, the true values up to sampling noise.

The better document was losing because of where it was shown, not what it was.

## Pitfalls

- **Splitting by row instead of by query.**
  Documents from the same query leak across the split; group by query (`GroupKFold`).
- **Wrong or unsorted `group` arrays.**
  LightGBM assumes consecutive rows per group; shuffled rows or mismatched sizes train garbage without an error.
- **Training on raw clicks.**
  The model learns to imitate the logging ranker; correct with propensities, or use randomized slices for evaluation.
- **Comparing nDCG across query sets.**
  nDCG depends on how many relevant documents each query has; compare models on the same queries.
- **Averaging over rows, not queries.**
  Head queries with many documents dominate; average the per-query metric.
- **Ignoring queries with no relevant document.**
  IDCG is zero and nDCG is undefined; decide explicitly whether to drop them or score them 0 and report the choice.
- **Shipping on offline gains alone.**
  Judges and users disagree; confirm with interleaving or an A/B test.
- **Features that use the label.**
  "Historical CTR of this doc for this query" computed over the evaluation period leaks the target; compute it strictly from the past.

## Flashcards

#flashcards/ds/app

What do $k_1$ and $b$ control in BM25?
?
$k_1$ controls term-frequency saturation (the factor approaches $k_1 + 1$); $b$ controls length normalization, from none at 0 to full at 1.

Why does BM25 saturate term frequency?
?
After a few mentions, more repetitions add little evidence of relevance, and an unbounded TF rewards keyword stuffing.

Pointwise, pairwise, listwise: which directly targets nDCG?
?
Listwise, for example LambdaRank and LambdaMART, which weight pairwise gradients by the change in nDCG from swapping the pair.

Write the LambdaRank gradient for a pair with $y_i > y_j$.
?
$\lambda_{ij} = -|\Delta \text{nDCG}_{ij}| / (1 + e^{s_i - s_j})$: the RankNet pairwise gradient scaled by the metric change from swapping the two documents.

What is LambdaMART?
?
Gradient-boosted regression trees fit to LambdaRank gradients as pseudo-residuals; the default feature-based ranker, available as LightGBM's lambdarank objective.

Why must LTR train and test sets be split by query?
?
Rows of one query share query-level information; splitting rows leaks it and inflates offline metrics.

State the examination hypothesis.
?
$P(\text{click} \mid d, \text{pos}) = P(\text{examine} \mid \text{pos}) \cdot P(\text{relevant} \mid d)$: a click requires being seen and being relevant.

How does inverse-propensity scoring remove position bias?
?
Weighting each click by $1 / P(\text{examine} \mid \text{pos})$ makes its expectation equal to the relevance probability, independent of where the document was shown.

Why is interleaving more sensitive than an A/B test for ranking?
?
Each user sees both rankers' results merged in one list, so the comparison is within user and query, which removes between-user variance.

## Connections

- Before this: [Recommender Systems](01-Recommender-Systems.md) for ranking metrics, [Bag of Words and TF-IDF](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md) and [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).
- Next: [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) for dense retrieval and cross-encoders, and [ML System Design Interviews](../18-Interview-Playbook/07-ML-System-Design-Interviews.md) for the end-to-end design.
- Related: [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) for online evaluation traps, and [Matching, Propensity Scores and Weighting](../07-Experimentation-and-Causal-Inference/09-Matching-Propensity-Scores-and-Weighting.md) for the same IPS idea in causal inference.
- In The-Distinguished-Engineer: [Elasticsearch and Solr](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/05-Data-Stores/Elasticsearch-and-Apache-Solr.md) for inverted indexes and BM25 at scale, and the [typeahead search design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/12-Typeahead-Search/design.md).
- Labs: [NLP notebooks and cheat sheet](../90-Archive/12-NLP/NLP) for text preprocessing and vectorizers that feed lexical retrieval.

## Further reading

- Manning, Raghavan and Schutze, *Introduction to Information Retrieval* (Cambridge 2008), chapters 6, 8 and 11: scoring, evaluation and probabilistic retrieval; free online.
- Robertson and Zaragoza, "The probabilistic relevance framework: BM25 and beyond", *Foundations and Trends in Information Retrieval* (2009).
- Burges, "From RankNet to LambdaRank to LambdaMART: an overview", Microsoft Research Technical Report MSR-TR-2010-82 (2010).
- Liu, "Learning to rank for information retrieval", *Foundations and Trends in Information Retrieval* (2009): the pointwise, pairwise and listwise taxonomy.
- Joachims, Swaminathan and Schnabel, "Unbiased learning-to-rank with biased feedback", WSDM (2017).
- Chapelle, Metzler, Zhang and Grinspan, "Expected reciprocal rank for graded relevance", CIKM (2009).
- Chapelle, Joachims, Radlinski and Yue, "Large-scale validation and analysis of interleaved search evaluation", *ACM TOIS* (2012).
- [LightGBM LGBMRanker documentation](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html).
