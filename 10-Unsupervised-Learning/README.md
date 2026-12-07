---
type: moc
status: solid
sources: []
---

# Unsupervised Learning

This section teaches how to find structure in data without a target: clustering rows into groups, compressing columns into a few components, embedding high-dimensional data for a picture, flagging the records that do not fit, and mining items that occur together.
These methods drive segmentation, exploration, anomaly triage, recommendations and feature construction.
Because nothing tells an unsupervised method when it is wrong, every note pairs the algorithm with the checks that keep you honest: null references, stability, held-out reconstruction and multiple-testing control.

## How to study this section

Start with note 01: it defines what a clustering result can and cannot claim and how to evaluate one, and every clustering note assumes it.
Then read 02 (k-means) and 05 (Gaussian mixtures) together, since one is the hard-assignment special case of the other.
Notes 03 (hierarchical) and 04 (density-based) can follow in either order; 04 matters more in practice because HDBSCAN is often the best default for messy data.
Read 06 (PCA) before 07 (t-SNE and UMAP) and 08 (matrix factorization), which build on it.
Note 09 (anomaly detection) uses ideas from 04, 05 and 06; note 10 (association rules) stands alone and can be read any time.
On a first pass, skip the EM derivation in 05, the HDBSCAN internals in 04 and kernel PCA in 06.

```mermaid
flowchart TD
    N01[01 Clustering overview and evaluation] --> N02[02 k-means and variants]
    N01 --> N03[03 Hierarchical clustering]
    N01 --> N04[04 DBSCAN and HDBSCAN]
    N02 --> N05[05 Gaussian mixtures and EM]
    N02 --> N03
    N02 --> N04
    N06[06 PCA in practice] --> N07[07 t-SNE and UMAP]
    N06 --> N08[08 SVD and NMF]
    N04 --> N09[09 Anomaly detection]
    N05 --> N09
    N06 --> N09
    N07 --> N04
    N10[10 Association rules]
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md) | concept | core | solid | 3 | [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md), [The Machine Learning Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md) |
| 02 | [k-Means and Variants](02-k-Means-and-Variants.md) | concept | core | solid | 3 | [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md), [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) |
| 03 | [Hierarchical Clustering](03-Hierarchical-Clustering.md) | concept | core | solid | 2.5 | [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md), [k-Means and Variants](02-k-Means-and-Variants.md) |
| 04 | [Density-Based Clustering: DBSCAN and HDBSCAN](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md) | concept | core | solid | 3 | [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md), [k-Means and Variants](02-k-Means-and-Variants.md) |
| 05 | [Gaussian Mixture Models and EM](05-Gaussian-Mixture-Models-and-EM.md) | concept | core | solid | 3.5 | [k-Means and Variants](02-k-Means-and-Variants.md), [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md) |
| 06 | [PCA in Practice](06-PCA-in-Practice.md) | concept | core | solid | 3 | [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md), [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) |
| 07 | [Manifold Learning: t-SNE and UMAP](07-Manifold-Learning-t-SNE-and-UMAP.md) | concept | advanced | solid | 3 | [PCA in Practice](06-PCA-in-Practice.md), [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) |
| 08 | [Matrix Factorization: SVD and NMF](08-Matrix-Factorization-SVD-and-NMF.md) | concept | core | solid | 3 | [PCA in Practice](06-PCA-in-Practice.md), [Bag of Words, TF-IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md) |
| 09 | [Anomaly Detection](09-Anomaly-Detection.md) | concept | core | solid | 3 | [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [PCA in Practice](06-PCA-in-Practice.md) |
| 10 | [Association Rules and Market Basket Analysis](10-Association-Rules-and-Market-Basket-Analysis.md) | concept | core | solid | 2.5 | [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md) |

10 notes, about 29.5 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep: SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md): the SVD, Eckart-Young and the pseudo-inverse behind notes 06 and 08.
- [The-Quant-Prep: PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md): the three equivalent definitions of PCA and random-matrix noise bounds.
- [The-Quant-Prep: Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md): covariance estimation, used by Gaussian mixtures and Mahalanobis-based anomaly detection.
- [The-Quant-Prep: Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md): the likelihood theory that EM maximizes.
- [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md): false discovery rate control, needed to filter mined association rules.
- [The-Distinguished-Engineer: Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md): clustering and visualizing text embeddings with k-means and HDBSCAN.
- [The-Distinguished-Engineer: Vector Search Internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_05_RAG_and_Knowledge_Systems/Chapter_03_Vector_Search_Internals.md): k-means inside IVF indexes and product quantization.
- [The-Distinguished-Engineer: Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md): running anomaly and drift detectors in production.

## Labs

- [Unsupervised Learning in Python](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python): k-means for exploration, hierarchical clustering and t-SNE, PCA for decorrelation, and NMF on Wikipedia articles and LCD digits.
- [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python): hierarchical and k-means clustering scripts with FIFA and movie-plot datasets.
- [scikit-learn notebooks](../90-Archive/08-Machine-Learning/Scikit-Learn): k-means, Gaussian mixture and PCA walkthroughs.
- [Codebasics k-means](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/13_kmeans) and [Codebasics PCA](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/18_PCA): short tutorial notebooks with exercises.
- [Codecademy unsupervised learning](../90-Archive/18-Career/Data-Scientist-Career-Path/12.%20Foundations%20of%20Machine%20Learning%20Unsupervised%20Learning): k-means and k-means++ built step by step.
- [Time-series anomaly detection notebook](../90-Archive/14-Time-Series/Time-Series-Analysis/Anomaly%20Detection.ipynb): the temporal counterpart to note 09.
