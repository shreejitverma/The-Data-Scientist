---
type: moc
status: solid
sources: []
---

# Natural Language Processing

This section teaches how to turn text into features, labels and search results that support decisions: tokenization, sparse and dense representations, topic models, entity extraction, pretrained transformers and the statistics of using LLMs as instruments.
Most business data that is not a table is text (tickets, reviews, notes, contracts), so these methods are part of every data scientist's toolkit, not a research specialty.
LLM internals, prompting, RAG systems and agents are owned by The-Distinguished-Engineer; this section links to them and adds the data-science angle: baselines, evaluation and error propagation.

## How to study this section

Read 01 and 02 first: tokenization choices and the TF-IDF plus linear baseline are the reference point for every later method.
Then read 03 and 06 for representations, 07 for search and retrieval, and 08 before using an LLM on any labeling or classification task.
On a first pass, 04 (topic models) and 05 (sequence labeling) can be skipped unless your work involves exploring unlabeled corpora or extracting entities.
Every note has a runnable example in [code/](code/); run it, then change one parameter and predict the result before rerunning.

```mermaid
flowchart TD
    A[01 Text Preprocessing and Tokenization] --> B[02 Bag of Words, TF-IDF and Text Classification]
    B --> C[03 Word Embeddings]
    B --> D[04 Topic Modeling]
    A --> E[05 Sequence Labeling and NER]
    C --> F[06 Transformer Models for NLP]
    B --> F
    F --> G[07 Sentence Embeddings and Semantic Search]
    C --> G
    F --> H[08 LLMs for Data Scientists]
    E --> H
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Text Preprocessing and Tokenization](01-Text-Preprocessing-and-Tokenization.md) | concept | core | solid | 3 | [Text Cleaning and Regular Expressions](../04-Data-Acquisition-and-Wrangling/08-Text-Cleaning-and-Regular-Expressions.md) |
| 02 | [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md) | concept | core | solid | 3 | [Text Preprocessing and Tokenization](01-Text-Preprocessing-and-Tokenization.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 03 | [Word Embeddings](03-Word-Embeddings.md) | concept | core | solid | 4 | [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md), [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md), [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) |
| 04 | [Topic Modeling](04-Topic-Modeling.md) | concept | core | solid | 3 | [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md), [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md) |
| 05 | [Sequence Labeling and Named Entity Recognition](05-Sequence-Labeling-and-Named-Entity-Recognition.md) | concept | core | solid | 3 | [Text Preprocessing and Tokenization](01-Text-Preprocessing-and-Tokenization.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 06 | [Transformer Models for NLP](06-Transformer-Models-for-NLP.md) | concept | core | solid | 4 | [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md), [Bag of Words, TF-IDF and Text Classification](02-Bag-of-Words-TF-IDF-and-Text-Classification.md) |
| 07 | [Sentence Embeddings and Semantic Search](07-Sentence-Embeddings-and-Semantic-Search.md) | concept | core | solid | 4 | [Word Embeddings](03-Word-Embeddings.md), [Transformer Models for NLP](06-Transformer-Models-for-NLP.md), [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) |
| 08 | [LLMs for Data Scientists](08-LLMs-for-Data-Scientists.md) | concept | core | solid | 3 | [Transformer Models for NLP](06-Transformer-Models-for-NLP.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md) |

8 notes, about 27 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [TDE Volume 01 LLM Foundations](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/README.md): language modeling, the transformer from scratch, tokenization algorithms, pretraining, post-training and inference mechanics.
- [TDE Volume 02 Working With LLMs](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/README.md): APIs, sampling, prompt engineering, structured output, embedding models and context windows.
- [TDE Volume 05 RAG and Knowledge Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/README.md): chunking, vector search internals, vector databases, hybrid retrieval, reranking and RAG evaluation.
- [TDE Volume 10 Evaluation and Observability](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_10_Evaluation_and_Observability/README.md): eval design, graders, LLM-as-judge calibration and production evaluation.
- [QP NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md): text signals from filings and news, dictionary tone, novelty and text-specific leakage.

## Labs

- [NLP](../90-Archive/12-NLP/NLP): a large NLP cheat sheet (spaCy, NLTK, tokenization, stemming, POS tagging, NER, word vectors, TF-IDF matching) and a tokenizers notebook.
- [Word embedding notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/22_word_embedding): training embeddings in a neural network.
- [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python): the movie plot corpus used throughout this section's examples.
