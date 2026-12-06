---
type: moc
status: solid
sources: []
---

# Applied Domains

This section takes the general machinery of statistics, experimentation and machine learning into the domains where data scientists spend most of their working time: recommendations and search, graphs, sequential decisions, location data, customers and marketing.
Each domain has its own data shape (sparse interactions, relationships, trajectories, coordinates, journeys), its own evaluation traps and its own standard models, and interviewers expect you to know them.
Every note is backed by a runnable example in [code/](code/) that computes each quoted number.

## How to study this section

Read the notes in pairs, because each pair shares data structures and evaluation ideas.
Start with Recommender Systems, then Search Ranking and Learning to Rank, which reuses its ranking metrics.
Read Graph Analytics before Graph Neural Networks; the GNN note assumes centrality, homophily and link-prediction evaluation.
Read Customer Analytics before Marketing Analytics, since CLV caps what acquisition is worth.
Reinforcement Learning and Geospatial Data Science stand alone and can be read in any order.
On a first pass, skip the LambdaRank derivation, GraphSAGE and GAT details, policy gradients, and the BG/NBD likelihood; come back when a project needs them.

```mermaid
flowchart LR
    R[01 Recommender Systems] --> S[02 Search Ranking and LTR]
    G[03 Graph Analytics] --> N[04 Graph Neural Networks]
    R --> N
    S --> L[05 Reinforcement Learning]
    C[07 Customer Analytics] --> M[08 Marketing Analytics]
    Geo[06 Geospatial Data Science] --> M
```

## Notes

<!-- vault:moc:start -->
<!-- vault:moc:end -->

## Covered in other vaults

- [QP RL for trading and execution](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md): Bellman contraction, double Q-learning and policy-gradient derivations, applied to execution and market making.
- [QP Markov chains](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/10-Markov-Chains.md): stationary distributions, the theory behind PageRank and MDP dynamics.
- [QP SVD and low-rank approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md): Eckart-Young and the linear algebra of matrix factorization.
- [QP feature importance and interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md): Shapley value axioms and exact computation, used by Shapley attribution.
- [QP machine learning for finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/README.md): the finance applied domain lives there, not here.
- [TDE vector databases and similarity search](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_01_Vector_Databases_and_Similarity_Search_on_Cloud.md): ANN indexes behind two-tower retrieval.
- [TDE Elasticsearch and Solr](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/05-Data-Stores/Elasticsearch-and-Apache-Solr.md): inverted indexes and BM25 at scale.
- [TDE social media feed design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/05-Social-Media-Feed/design.md): serving a ranked feed.
- [TDE ride-sharing design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/06-Ride-Sharing-Service/design.md): H3 and geohash indexes in a production system.
- [TDE post-training](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md): reward models, RLHF with PPO, and DPO.
- [TDE graph algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/tree/main/03-Data-Structures-Algorithms/01-Topics/Graphs): traversal and shortest paths used by graph analytics.

## Labs

- [Unsupervised Learning in Python](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python): its NMF chapter builds article and music-artist recommenders.
- [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python): clustering background for community detection and customer segmentation.
- [Machine Learning With Python](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python): includes a reinforcement learning lesson and project notebook.
- [Telecom churn prediction](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/11_chrun_prediction): a churn classifier on a customer table.
- [Churn EDA notebook](../90-Archive/05-EDA-and-Visualization/Data-Analysis/churn.ipynb) and the [churn dataset](../90-Archive/Legacy/data/churn.csv): exploratory analysis of subscriber churn.
- [Geographic data with Basemap](../90-Archive/05-EDA-and-Visualization/MatPlotLib/04.13-Geographic-Data-With-Basemap.ipynb): map projections and plotting points on maps.
- [NLP notebooks](../90-Archive/12-NLP/NLP): text preprocessing and vectorizers that feed lexical search.
- [Finance labs](../90-Archive/15-Finance): returns, volatility and backtesting notebooks; the finance theory itself lives in The-Quant-Prep.
- [Projects](../90-Archive/19-Projects): DataCamp guided projects and small data-collection projects to adapt as domain exercises.
