---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [bag-of-words-tf-idf-and-text-classification, matrix-factorization-svd-and-nmf]
est_hours: 3
sources: [Blei Ng and Jordan - Latent Dirichlet Allocation - JMLR 2003, Blei - Probabilistic Topic Models - Communications of the ACM 2012, Lee and Seung - Learning the parts of objects by non-negative matrix factorization - Nature 1999, Roder Both and Hinneburg - Exploring the Space of Topic Coherence Measures - WSDM 2015, Chang et al - Reading Tea Leaves - NeurIPS 2009, Grootendorst - BERTopic - arXiv 2022, https://scikit-learn.org/stable/modules/decomposition.html#latentdirichletallocation]
---

# Topic Modeling

A topic model summarizes a pile of documents as a small number of word distributions ("topics") and a mixture of topics per document.
It is an exploration tool: it tells you what a corpus is about before you have labels, and its document-topic weights become features or filters.

## TL;DR

- LDA assumes each document is a mixture of topics and each topic a distribution over words; fitting inverts that generative story.
- NMF on a TF-IDF matrix gives similar, often crisper topics, faster and deterministically.
- Topics are only as good as the vocabulary: remove stop words, very rare and very common terms, and boilerplate (and often names) first.
- Coherence (NPMI or $C_V$) measures whether a topic's top words co-occur; it correlates with human judgment better than perplexity does, but it favors few broad topics.
- Choose the number of topics for the use (browsing, features, monitoring), check stability across seeds, and read the documents behind each topic.
- BERTopic-style pipelines (embed, reduce, cluster, then label clusters with class-based TF-IDF) are the modern alternative for short texts.

## Learning objectives

- Write down LDA's generative process and explain what $\alpha$ and $\eta$ control.
- Fit LDA and NMF with scikit-learn and read their outputs.
- Build a vocabulary that produces interpretable topics.
- Compute NPMI coherence from document co-occurrence and use it with human inspection to choose $K$.
- Explain the BERTopic pipeline and when it beats LDA.

## Core concepts

### LDA's generative story

Latent Dirichlet allocation (Blei, Ng and Jordan, 2003) imagines that each document was written like this:

1. For each topic $k = 1..K$, draw a word distribution $\beta_k \sim \mathrm{Dirichlet}(\eta)$.
2. For each document $d$, draw topic proportions $\theta_d \sim \mathrm{Dirichlet}(\alpha)$.
3. For each word position $n$ in $d$: draw a topic $z_{dn} \sim \mathrm{Categorical}(\theta_d)$, then a word $w_{dn} \sim \mathrm{Categorical}(\beta_{z_{dn}})$.

```mermaid
flowchart LR
    A["alpha"] --> T["theta_d: topic mix of document d"]
    T --> Z["z_dn: topic of word n"]
    Z --> W["w_dn: observed word"]
    E["eta"] --> B["beta_k: word distribution of topic k"]
    B --> W
```

Small $\alpha$ (below 1) makes each document concentrate on few topics; small $\eta$ makes each topic concentrate on few words.
Fitting means computing the posterior over $\theta$, $\beta$ and $z$ given the words, which is intractable; scikit-learn uses variational Bayes (batch or online), and Gibbs sampling (MALLET) is the other classic choice.
In scikit-learn, `doc_topic_prior` is $\alpha$ and `topic_word_prior` is $\eta$; both default to $1/K$.

### NMF topics

Non-negative matrix factorization approximates the document-term matrix $X \in \mathbb{R}_{\ge 0}^{n\times V}$ as

$$
X \approx W H, \qquad W \in \mathbb{R}_{\ge 0}^{n\times K},\; H \in \mathbb{R}_{\ge 0}^{K\times V},
$$

minimizing the Frobenius norm or the KL divergence.
Rows of $H$ are topics, rows of $W$ are document weights.
Non-negativity forces an additive, parts-based decomposition (Lee and Seung, 1999), which is why the factors read as topics.
NMF with the generalized KL loss is closely related to probabilistic latent semantic analysis, the non-Bayesian ancestor of LDA.

| | LDA | NMF |
| :--- | :--- | :--- |
| Input | Raw counts (it is a count model) | TF-IDF usually works best |
| Output | Probabilistic $\theta_d$ and $\beta_k$ | Non-negative weights, unnormalized |
| Determinism | Depends on seed and inference | Deterministic with `nndsvd` initialization |
| Speed | Slower | Fast |
| Short texts | Weak: few words per document to infer a mixture | Also weak; prefer embedding-based clustering |
| Extensions | Priors, supervised, dynamic, structural topic models | Regularized and online variants |

### Preparing the vocabulary

Topic models are bag-of-words models (see [Bag of Words and TF-IDF](02-Bag-of-Words-TF-IDF-and-Text-Classification.md)), and vocabulary choices dominate the result:

- Remove stop words and corpus-specific boilerplate ("chapter", "abstract", email headers).
- Drop very rare terms (`min_df`) and terms in most documents (`max_df`).
- Consider removing proper nouns: in fiction and news, character and place names form "topics" of their own.
- Lemmatize for small corpora so inflections pool their counts.
- Long documents dilute topic mixtures; chunk them into paragraphs if topics should be local.

### Evaluating topics

**Perplexity** on held-out documents measures the generative fit; Chang et al. (2009) showed it can be anti-correlated with how interpretable humans find the topics.

**Coherence** scores a topic by how often its top words co-occur in a reference corpus.
Normalized PMI over the top-$N$ words of a topic, estimated from document co-occurrence, is

$$
\mathrm{NPMI}(w_i,w_j) = \frac{\log \frac{P(w_i,w_j)}{P(w_i)P(w_j)}}{-\log P(w_i,w_j)} \in [-1, 1],
$$

averaged over all pairs.
Röder, Both and Hinneburg (2015) compared many such measures against human ratings; $C_V$ (used by gensim) and NPMI-based scores did best.
Coherence is a useful screen, not a verdict: it rewards topics made of words that always appear together (including boilerplate), and it tends to prefer a small number of broad topics.

> [!tip] Intuition
> A topic model is a clustering of words and a soft clustering of documents at the same time.
> Evaluate it the way you evaluate clustering: with internal scores as a screen, then by reading what is inside each cluster.

### Choosing K and checking stability

```mermaid
flowchart TD
    A[Clean vocabulary] --> B[Fit for K in a grid, several seeds each]
    B --> C[Coherence per topic and on average]
    B --> D[Stability: match topics across seeds]
    C --> E[Shortlist K values]
    D --> E
    E --> F[Read top words and the 10 most representative documents per topic]
    F --> G{Topics useful for the purpose?}
    G -- no --> A
    G -- yes --> H[Name topics, document decisions, freeze vocabulary and model]
```

Match topics across two runs with the Hungarian algorithm on cosine similarity of their word distributions; topics that do not reappear are artifacts of the seed.
For monitoring use (what are customers complaining about this week?), fix the model and vocabulary and track topic prevalence over time rather than refitting every week.

### BERTopic and embedding-based topics

For short texts (tweets, reviews, support tickets) a mixture model has too few words per document.
BERTopic (Grootendorst, 2022) instead:

1. Embeds each document with a sentence encoder ([Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md)).
2. Reduces dimension with UMAP.
3. Clusters with HDBSCAN, which also labels outliers ([Density-Based Clustering](../10-Unsupervised-Learning/04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md)).
4. Describes each cluster by class-based TF-IDF: concatenate the cluster's documents and rank terms by TF-IDF against the other clusters.

Not executed here: bertopic, sentence-transformers and umap are not installed in this repo's environment, so this snippet only shows the API.

```python
from bertopic import BERTopic

topic_model = BERTopic(min_topic_size=20)
topics, probs = topic_model.fit_transform(docs)  # one topic id per document, -1 = outlier
topic_model.get_topic_info()
```

Each document gets one topic rather than a mixture, and an LLM can be used to name the clusters, which helps a human but must still be checked against the documents.

## Worked examples

All numbers below are computed in [code/topic_modeling.py](code/topic_modeling.py).

### Example 1: recovering known topics

Draw 1,500 documents of 80 words from the LDA generative process with $K = 5$ topics over 400 words, $\alpha = 0.1$ and $\eta = 0.05$.
Fit LDA and NMF (on the counts) with $K = 5$, match estimated to true topics with the Hungarian algorithm, and compare:

| | LDA | NMF |
| :--- | ---: | ---: |
| Mean cosine between matched and true topic-word vectors | above 0.99 | above 0.99 |
| Documents whose dominant topic is recovered | about 0.97 | about 0.90 |

When the data really come from the model, both recover the topics almost perfectly; LDA's explicit document-mixture prior gives better per-document assignments.
Real text is never generated this way, which is why the next example matters more.

### Example 2: topics in 1,000 movie plots

The vocabulary keeps words written in lower case at least 80 percent of the time (which removes character and place names), drops scikit-learn stop words and words in fewer than 10 or more than half the documents: 2,640 terms and 91,663 nonzeros.
NMF on TF-IDF with $K = 8$ finds the topics below, each with its NPMI over its top 10 words.
The example finds each topic by its three heaviest words and asserts that topic's NPMI within 0.02 of the value shown, so each value is about right.
Near-tied word weights can swap between platforms, so the example asserts only that the first three words listed are each topic's three heaviest, in any order, and that the other five are among its ten heaviest.

| NPMI | Top words | A human label |
| ---: | :--- | :--- |
| 0.21 | school students high student team college teacher game | School and sports |
| 0.20 | ship men crew mission group orders attack base | War and space missions |
| 0.18 | police car man kill murder house killer body | Crime |
| 0.18 | father family son boy mother children daughter life | Family |
| 0.16 | love tells home husband mother wife woman night | Romance and marriage |
| 0.12 | town money horse bank ranch train cattle small | Western |
| 0.06 | film director life early story plot man studio | Films about films, plus meta-text |
| 0.05 | gang gold outlaw prison saloon leader men undercover | Outlaws |

Mean NPMI is about 0.14 for NMF and 0.15 for LDA with the same $K$.
The lowest-coherence topics are the ones a reader also finds weakest, and the example asserts that the film topic is one of the two least coherent: "film director ... plot" is dominated by the word "film", with more than five times the weight of the next word, and mixes plots about filmmaking with summary boilerplate.

Varying $K$ for NMF (each mean NPMI about right, within 0.01):

| $K$ | 4 | 8 | 16 | 32 |
| :--- | ---: | ---: | ---: | ---: |
| Mean NPMI | 0.17 | 0.14 | 0.13 | 0.13 |

Coherence is highest at the smallest $K$ and lower at every larger one, so maximizing it would always pick the coarsest model.
Choose $K$ for the purpose (8 genre-like topics is a sensible browse level here), then use coherence to find weak topics within that $K$.

## Pitfalls

- **Skipping vocabulary work.**
  Stop words, boilerplate and names produce topics that are artifacts; inspect the top terms of the matrix before fitting.
- **Choosing K by perplexity alone.**
  It does not track interpretability; combine coherence, stability across seeds and reading documents.
- **Reading topics as ground truth.**
  A topic is a statistical summary that a human named; validate it against documents and do not report topic prevalence as if it were a measured category.
- **LDA on very short texts.**
  Use embedding-based clustering (BERTopic-style) or pool short texts by author or thread.
- **Refitting every period and comparing topics by index.**
  Topic 3 in one fit is unrelated to topic 3 in the next; freeze the model or match topics explicitly.
- **Using topic weights as features without validation.**
  Fit the topic model inside the cross-validation loop if it feeds a supervised model, or it leaks ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

## Flashcards

#flashcards/ds/nlp

State LDA's generative process.
?
For each topic draw a word distribution from Dirichlet($\eta$); for each document draw topic proportions from Dirichlet($\alpha$); for each word draw a topic from the proportions, then a word from that topic.

What does a small $\alpha$ do in LDA?
?
It makes each document concentrate on few topics (sparse topic mixtures).

How does NMF produce topics?
?
It factors the non-negative document-term matrix as $X \approx WH$; rows of $H$ are topics (word weights) and rows of $W$ are document-topic weights, and non-negativity makes the parts additive and readable.

Which input does LDA expect and which suits NMF?
?
LDA is a count model and expects raw counts; NMF usually gives better topics on TF-IDF.

What is NPMI topic coherence?
?
The average normalized PMI of pairs of a topic's top words, estimated from how often they co-occur in documents; it ranges from -1 to 1.

Why not choose the number of topics by perplexity?
?
Held-out likelihood can be anti-correlated with human interpretability (Chang et al. 2009); use coherence, stability and reading instead.

What are the steps of BERTopic?
?
Embed documents with a sentence encoder, reduce with UMAP, cluster with HDBSCAN, then describe each cluster with class-based TF-IDF.

How do you check that a topic is not an artifact of the random seed?
?
Refit with several seeds and match topics across runs with the Hungarian algorithm on cosine similarity; keep topics that reappear.

## Connections

- Before this: [Bag of Words and TF-IDF](02-Bag-of-Words-TF-IDF-and-Text-Classification.md) and [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md).
- Related: [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md) for internal versus external evaluation, [Gaussian Mixture Models and EM](../10-Unsupervised-Learning/05-Gaussian-Mixture-Models-and-EM.md) for another mixture model, [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for PMI.
- Next: [Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md), the representation BERTopic clusters.
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) for measuring language change in filings, where topic prevalence over time is a common signal.
- Labs: [NLP cheat sheet](../90-Archive/12-NLP/NLP) and the movie plots used here in [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python).

## Further reading

- Blei, "Probabilistic Topic Models", *Communications of the ACM* 55(4), 2012: the best short introduction.
- Blei, Ng and Jordan, "Latent Dirichlet Allocation", *JMLR* 3, 2003.
- Lee and Seung, "Learning the parts of objects by non-negative matrix factorization", *Nature* 401, 1999.
- Chang, Boyd-Graber, Gerrish, Wang and Blei, "Reading Tea Leaves: How Humans Interpret Topic Models", NeurIPS 2009.
- Röder, Both and Hinneburg, "Exploring the Space of Topic Coherence Measures", WSDM 2015.
- Grootendorst, "BERTopic: Neural topic modeling with a class-based TF-IDF procedure", arXiv:2203.05794, 2022.
- [scikit-learn user guide: NMF and LDA](https://scikit-learn.org/stable/modules/decomposition.html#latentdirichletallocation).
