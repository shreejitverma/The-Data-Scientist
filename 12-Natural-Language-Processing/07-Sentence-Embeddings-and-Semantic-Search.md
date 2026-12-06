---
type: concept
level: core
track: [ml, product]
status: solid
prereqs: [word-embeddings, transformer-models-for-nlp, distance-similarity-and-kernels]
est_hours: 4
sources: [Reimers and Gurevych - Sentence-BERT - EMNLP 2019, Karpukhin et al - Dense Passage Retrieval - EMNLP 2020, Robertson and Zaragoza - The Probabilistic Relevance Framework - BM25 and Beyond - FnTIR 2009, Cormack Clarke and Buettcher - Reciprocal Rank Fusion - SIGIR 2009, Jarvelin and Kekalainen - Cumulated gain-based evaluation of IR techniques - ACM TOIS 2002, Jegou Douze and Schmid - Product Quantization for Nearest Neighbor Search - IEEE TPAMI 2011, Malkov and Yashunin - HNSW - IEEE TPAMI 2020, https://www.sbert.net]
---

# Sentence Embeddings and Semantic Search

Semantic search finds the documents that answer a query even when they share few words with it.
The data scientist's job is less about the encoder than about the system around it: a labeled evaluation set, the right metric, a lexical baseline, and an honest read of where dense retrieval helps.

## TL;DR

- A bi-encoder embeds query and document separately, so documents are embedded once and search is a nearest-neighbor lookup; a cross-encoder reads the pair jointly and is more accurate but too slow to score a whole corpus.
- The standard pipeline is retrieve (BM25 and dense, fused) then rerank the top 50 to 100 with a cross-encoder.
- Normalize embeddings and use the dot product; cosine thresholds are model-specific.
- Exact search is fine up to about a million vectors; beyond that, approximate nearest neighbor (ANN) indexes trade recall for speed, so measure recall against exact search.
- Evaluate with labeled queries: recall@k for candidate generation, MRR when one hit suffices, nDCG@10 for graded relevance.
- BM25 is a strong baseline that dense retrievers do not always beat, especially on names, codes and rare terms.

## Learning objectives

- Explain bi-encoders, cross-encoders and late interaction, and where each sits in a search pipeline.
- Implement exact cosine search, BM25 and reciprocal rank fusion.
- Compute recall@k, MRR and nDCG@k by hand and in code.
- Explain IVF, HNSW and product quantization at the level needed to tune them, and measure ANN recall.
- Build an evaluation set for a search or retrieval system.

## Core concepts

### Bi-encoders and cross-encoders

```mermaid
flowchart LR
    subgraph BI[Bi-encoder: retrieval]
    Q1[Query] --> E1[Encoder] --> V1[Query vector]
    D1[Document] --> E2[Encoder] --> V2[Document vector, precomputed]
    V1 --> S1[Dot product]
    V2 --> S1
    end
    subgraph CR[Cross-encoder: reranking]
    P[Query and document together] --> E3[Encoder] --> S2[Relevance score]
    end
```

| | Bi-encoder | Cross-encoder | Late interaction (ColBERT) |
| :--- | :--- | :--- | :--- |
| Encodes | Query and document separately | The pair jointly | Separately, one vector per token |
| Score | Dot product of two vectors | Classifier head | Sum of max token similarities |
| Corpus precompute | Yes | No | Yes, but many vectors per document |
| Cost per query | One encode plus a vector search | One forward pass per candidate | Between the two |
| Use | First-stage retrieval, clustering, dedup | Reranking the top 50 to 100 | High-quality first stage |

Sentence-BERT (Reimers and Gurevych, 2019) made bi-encoders practical by fine-tuning BERT in a siamese setup so that mean-pooled outputs are comparable with cosine.
Modern embedding models are trained contrastively on large sets of (query, relevant passage) pairs with in-batch and hard negatives; DPR (Karpukhin et al., 2020) is the classic retrieval example.

> [!info] Covered in depth elsewhere
> How contrastive training shapes embedding spaces, instruction prefixes, Matryoshka dimensions and model selection: [TDE Volume 02 Chapter 05 Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md).
> RAG systems built on this retrieval stack: [TDE Volume 05 RAG and Knowledge Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/README.md).

Not executed here: sentence-transformers is not installed in this repo's environment, so this snippet only shows the API.

```python
from sentence_transformers import SentenceTransformer, CrossEncoder

bi = SentenceTransformer("all-MiniLM-L6-v2")
D = bi.encode(docs, normalize_embeddings=True)  # once, offline
q = bi.encode(["how do I reset my password"], normalize_embeddings=True)
top = (D @ q.T).ravel().argsort()[::-1][:100]  # exact cosine search
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
scores = ce.predict([(query, docs[i]) for i in top])  # rerank the candidates
```

### Similarity and normalization

For unit vectors, cosine similarity equals the dot product and $\lVert u - v\rVert^2 = 2 - 2\cos(u,v)$, so cosine, dot product and Euclidean ranking all agree.
Normalize once at indexing time and use the dot product, which every vector index supports fastest.
Raw cosine values differ between models and are compressed into a narrow band, so a "similar enough" threshold must be calibrated on labeled pairs for each model (see [Word Embeddings](03-Word-Embeddings.md), Example 1).

### Lexical retrieval and hybrid search

BM25 scores a document $d$ for query terms $t$ as

$$
\mathrm{BM25}(q,d) = \sum_{t\in q} \mathrm{idf}(t)\,\frac{\mathrm{tf}(t,d)\,(k_1+1)}{\mathrm{tf}(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)},
$$

with term-frequency saturation $k_1 \approx 1.2$ and length normalization $b \approx 0.75$ (see [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md)).
It excels exactly where dense models are weak: names, product codes, rare jargon and exact phrases.

Fusing a lexical and a dense ranking is cheap and usually helps.
Reciprocal rank fusion (Cormack et al., 2009) ignores raw scores, which are on incompatible scales, and sums reciprocal ranks:

$$
\mathrm{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60 .
$$

### Approximate nearest neighbor search

Exact search over $N$ vectors of dimension $d$ costs $O(Nd)$ per query, one matrix-vector product that BLAS runs very fast.
Beyond about a million vectors, or under tight latency budgets, use an ANN index:

| Index | Idea | Main knobs | Trade-off |
| :--- | :--- | :--- | :--- |
| IVF | k-means partitions; search the `nprobe` nearest partitions | number of lists, `nprobe` | Recall rises with `nprobe`, and so does cost |
| HNSW | Multi-layer proximity graph, greedy descent | `M`, `efConstruction`, `efSearch` | High recall at low latency; memory heavy |
| Product quantization | Split vectors into subvectors, quantize each to a codebook | subvectors, bits | Much smaller vectors; approximate distances |
| IVF-PQ | Partitions plus compressed vectors | all of the above | Billion-scale on one machine |

Always measure recall@k of the index against exact search on a sample of queries, at the latency you will serve.
Libraries: FAISS, hnswlib, ScaNN, and the vector databases built on them; internals are in [TDE Vector Search Internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_03_Vector_Search_Internals.md).

### Retrieval metrics

For a query with relevance labels and a ranked result list:

- **Recall@k**: fraction of the relevant documents found in the top $k$.
- **Precision@k**: fraction of the top $k$ that are relevant.
- **Reciprocal rank**: $1/\text{rank}$ of the first relevant result (0 if none); **MRR** averages it over queries.
- **nDCG@k**: discounted cumulative gain with graded relevance $r_i$, normalized by the ideal ordering:

$$
\mathrm{DCG@}k = \sum_{i=1}^{k} \frac{2^{r_i} - 1}{\log_2(i+1)}, \qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}.
$$

The ideal DCG is computed from all judged documents for the query, not only those retrieved.
Some libraries use $r_i$ instead of $2^{r_i}-1$ as the gain; the two agree for binary relevance.

> [!tip] Intuition
> Recall@100 measures whether the first stage found the answer at all; nDCG@10 and MRR measure whether the user, or the LLM reading the context, sees it near the top.
> A reranker can only reorder what the first stage found.

### Building an evaluation set

1. Sample real queries from logs, stratified by type (navigational, factual, exploratory) and frequency.
2. Pool candidates from several systems (BM25, dense, hybrid) so judging is not biased toward one.
3. Judge relevance on a graded scale with written guidelines; measure inter-annotator agreement.
4. LLM judges can scale labeling once they are calibrated against human labels ([LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md)).
5. Freeze the set, version it, and report metrics with confidence intervals over queries.

Online, the matching metrics are click-through, successful sessions and reformulation rate, measured in an A/B test ([A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md)).

## Worked examples

All numbers below are computed in [code/sentence_embeddings_and_semantic_search.py](code/sentence_embeddings_and_semantic_search.py).

### Example 1: the metrics by hand

The top 5 results for a query have graded relevance 3, 2, 0, 1, 0, and one more judged document of relevance 2 was not retrieved.

- $\mathrm{DCG@5} = 7/1 + 3/\log_2 3 + 0 + 1/\log_2 5 + 0 = 9.323$.
- The ideal top 5 is 3, 2, 2, 1, 0, so $\mathrm{IDCG@5} = 10.823$ and $\mathrm{nDCG@5} = 0.861$.
- Three queries whose first relevant results are at ranks 1, 3 and nowhere give $\mathrm{MRR} = (1 + 1/3 + 0)/3 = 0.444$.
- A query with 4 relevant documents, 2 of them in the top 5, has recall@5 = 0.50.

### Example 2: lexical, dense and hybrid retrieval on movie plots

From each of 863 movie plots with at least four substantial sentences, one sentence (21.7 words on average) is held out as the query; the rest of the plot is the document, and the query's own plot is the only relevant document.
No pretrained encoder is available offline, so the dense retriever is LSA: TF-IDF reduced to 256 dimensions with truncated SVD and normalized, a stand-in for a learned bi-encoder.
The TF-IDF and BM25 rows are exact; the LSA and fused rows pass through truncated SVD, so each of their values is about right, within 0.01.

| Retriever | Recall@1 | Recall@10 | MRR | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: |
| TF-IDF cosine | 0.78 | 0.89 | 0.83 | 0.84 |
| BM25 | 0.76 | 0.89 | 0.81 | 0.82 |
| LSA dense, 256-d | 0.78 | 0.89 | 0.82 | 0.83 |
| RRF of BM25 and LSA | 0.80 | 0.90 | 0.83 | 0.85 |

- This task is lexical: a held-out sentence shares character names and rare words with its plot, so sparse methods are strong and the 256-dimensional dense model only matches them.
- The two retrievers fail on different queries: LSA ranks the right plot first where BM25 does not for about 6 percent of queries, and the reverse holds for about 4 percent.
  That complementarity is why fusion beats both on recall@1 and MRR.
- With a proper pretrained bi-encoder the dense row would be stronger on paraphrased queries; it would not change the lesson that a hybrid is a safe default.

A pairwise reranker (logistic regression on BM25, dense and TF-IDF scores, shared-word counts, rare-word overlap and name overlap, trained on half the queries) reranks the hybrid top 50 for the other half: MRR stays at about 0.80 and recall@1 at about 0.76, each moving by less than 0.02.
A reranker helps only as much as the new information it brings; a real cross-encoder brings a pretrained model reading both texts together, which is why cross-encoder reranking is a standard stage while this feature-based reranker, built mostly from the first stage's own signals, adds little.

### Example 3: IVF recall versus work

The 863 dense vectors are partitioned into 32 k-means lists, and each vector is used as a query for its 10 nearest neighbors (k-means makes each value about right, within 0.03):

| `nprobe` | Recall@10 vs exact | Share of corpus scanned |
| ---: | ---: | ---: |
| 1 | 0.22 | 0.03 |
| 2 | 0.33 | 0.07 |
| 4 | 0.48 | 0.14 |
| 8 | 0.66 | 0.28 |
| 32 | 1.00 | 1.00 |

These plot embeddings are not strongly clustered, so true neighbors spread across partitions and IVF needs to scan a large share of the data for good recall.
On a corpus this small, exact search is the right answer; on large corpora, the same measurement tells you which `nprobe` buys the recall you need.

## Pitfalls

- **No labeled evaluation set.**
  Eyeballing a few queries hides regressions; build a judged query set before choosing models.
- **Skipping the BM25 baseline.**
  Dense retrieval can lose on names, codes and rare terms; always compare and usually fuse.
- **Mismatched query and document prefixes or models.**
  Many embedding models expect "query:" and "passage:" prefixes; embed queries and documents with the same model version.
- **Reusing cosine thresholds across models.**
  Calibrate thresholds on labeled pairs for each model.
- **Not measuring ANN recall.**
  Index parameters trade recall for speed silently; check recall against exact search on sampled queries.
- **Chunking that splits the answer.**
  Long documents must be chunked; evaluate chunk size and overlap on the labeled set rather than copying defaults.
- **Metric mismatch.**
  Use MRR when one result suffices, nDCG for graded relevance, recall@k for a candidate stage feeding a reranker or LLM.

## Flashcards

#flashcards/ds/nlp

Bi-encoder versus cross-encoder?
?
A bi-encoder embeds query and document separately so documents can be precomputed and searched by dot product; a cross-encoder reads the pair jointly, is more accurate, and is used only to rerank a short candidate list.

Why normalize embeddings before indexing?
?
For unit vectors the dot product equals cosine similarity and Euclidean distance gives the same ranking, so the fastest inner-product search can be used.

Write the reciprocal rank fusion score.
?
$\sum_r 1/(k + \mathrm{rank}_r(d))$ with $k = 60$; it fuses rankings without comparing incompatible raw scores.

Define MRR.
?
The mean over queries of $1/\text{rank}$ of the first relevant result, with 0 when none is retrieved.

Define nDCG@k.
?
DCG@k with gains $(2^{r_i}-1)/\log_2(i+1)$, divided by the DCG of the ideal ordering of all judged documents, so it lies in $[0,1]$.

What does IVF's `nprobe` control?
?
How many of the nearest k-means partitions are searched: higher `nprobe` raises recall and cost.

When is exact nearest-neighbor search good enough?
?
Up to roughly a million vectors on one machine; it has perfect recall and no index to tune.

Why does BM25 remain a strong baseline against dense retrieval?
?
It matches exact rare terms, names and codes that dense models blur, needs no training and is robust out of domain.

What is pooling in building a retrieval evaluation set?
?
Judging the union of top results from several systems, so the labels are not biased toward the system that produced them.

## Connections

- Before this: [Word Embeddings](03-Word-Embeddings.md), [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- Related: [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md) for BM25 and LambdaMART, [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) for two-tower retrieval, [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md) for embedding-based matching.
- Next: [LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md).
- In The-Distinguished-Engineer: [Vector Search Internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_03_Vector_Search_Internals.md), [Hybrid Retrieval and Reranking](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_05_Hybrid_Retrieval_and_Reranking.md), [RAG Evaluation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_06_RAG_Evaluation.md) and [Chunking and Indexing](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_02_Chunking_and_Indexing.md).
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) on duplicates, novelty and how close is close in embedding space.
- Labs: the similarity and TF-IDF matching section of the [NLP cheat sheet](../90-Archive/12-NLP/NLP).

## Further reading

- Manning, Raghavan and Schutze, *Introduction to Information Retrieval*, chapter 8 (evaluation) and chapter 11 (probabilistic retrieval and BM25).
- Reimers and Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP 2019.
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020.
- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", *Foundations and Trends in Information Retrieval*, 2009.
- Cormack, Clarke and Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009.
- Järvelin and Kekäläinen, "Cumulated gain-based evaluation of IR techniques", *ACM TOIS* 20(4), 2002.
- Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", *IEEE TPAMI*, 2020.
- Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS Datasets and Benchmarks 2021.
- [Sentence-Transformers documentation](https://www.sbert.net).
