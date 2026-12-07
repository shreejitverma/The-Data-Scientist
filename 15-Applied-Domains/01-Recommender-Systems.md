---
type: concept
level: core
track: [ml, product]
status: solid
prereqs: [distance-similarity-and-kernels, matrix-factorization-svd-and-nmf, classification-metrics]
est_hours: 5
sources: [Aggarwal - Recommender Systems - The Textbook - Springer 2016, Koren Bell and Volinsky - Matrix factorization techniques for recommender systems - IEEE Computer 2009, Hu Koren and Volinsky - Collaborative filtering for implicit feedback datasets - ICDM 2008, Covington Adams and Sargin - Deep neural networks for YouTube recommendations - RecSys 2016, Jarvelin and Kekalainen - Cumulated gain-based evaluation of IR techniques - ACM TOIS 2002]
---

# Recommender Systems

A recommender ranks a huge catalog for one user at one moment, using what that user and everyone else did before.
The craft is less in the model than in the data (implicit, biased, sparse), the evaluation (ranking metrics on a time split) and the feedback loop the system creates.

## TL;DR

- Two signal families: **content-based** (item features matched to a user profile) and **collaborative filtering** (users who behaved alike will keep behaving alike); production systems blend both.
- **Matrix factorization** models a rating as $\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i$ and fits it by alternating least squares (ALS), where each step is a ridge regression per user or per item.
- Most real data is **implicit** (clicks, plays, purchases): a missing entry is not a zero rating, so treat it as weak negative evidence with low confidence, or sample negatives.
- Large systems are two-stage: a **two-tower retrieval** model narrows millions of items to hundreds by nearest-neighbor search, then a heavier **ranker** orders them with rich features.
- Evaluate as ranking: precision@k, recall@k, MAP and nDCG on a **time-based** holdout, and always beat a popularity baseline before claiming anything.
- **Cold start** and **popularity bias** are structural: new items have no interactions, and a model trained on its own exposure keeps serving the head of the catalog.

## Learning objectives

- Compute a user-based kNN prediction by hand with mean-centered cosine similarity.
- Write the matrix-factorization objective and derive the ALS update as a ridge regression.
- Explain why implicit feedback needs a different loss and how negatives are chosen.
- Sketch a retrieval-plus-ranking architecture and say what each stage optimizes.
- Compute precision@k, recall@k, average precision and nDCG for a ranked list.
- Diagnose cold start and popularity bias, and name a mitigation for each.

## Core concepts

### The data: a sparse user-item matrix

Arrange interactions as a matrix $R$ with users as rows and items as columns.
A typical density is well under 1 percent: a user has seen a few dozen of a million items.

| Signal | Examples | What a missing entry means |
| :--- | :--- | :--- |
| Explicit | Star ratings, thumbs up or down | Unknown; the user never rated it |
| Implicit | Clicks, plays, dwell time, purchases, add-to-cart | Mostly "not exposed", sometimes "seen and skipped" |

Explicit ratings are rare and biased toward items people chose to rate.
Implicit signals are plentiful but one-sided: you observe positives and must infer negatives.

### Content-based filtering

Describe each item by a feature vector $x_i$ (genre, text embedding, price band, brand).
Build a user profile as a weighted average of the items they engaged with, $\bar x_u = \sum_{i \in I_u} w_{ui} x_i / \sum w_{ui}$, and score candidates by $\text{sim}(\bar x_u, x_j)$.

- Strength: works for a brand-new item the moment it has features (item cold start).
- Weakness: recommends more of the same and cannot discover that people who like A also like a dissimilar B.

### Neighborhood collaborative filtering

User-based kNN predicts a rating from similar users:

$$
\hat r_{ui} = \bar r_u + \frac{\sum_{v \in N_k(u;i)} s_{uv}\,(r_{vi} - \bar r_v)}{\sum_{v \in N_k(u;i)} |s_{uv}|},
$$

where $N_k(u;i)$ is the $k$ users most similar to $u$ who rated $i$ and $s_{uv}$ is a similarity.
Mean-centering (subtracting each user's average) removes the "generous rater versus harsh rater" effect; centered cosine on co-rated items is the Pearson correlation.

Item-based kNN flips the roles: score item $j$ for user $u$ by $\sum_{i \in I_u} s_{ij}$, the summed similarity to the items $u$ already liked.
Item-item similarities are more stable than user-user ones (items accumulate many interactions, users few), can be precomputed, and give a built-in explanation ("because you watched X"), which is why Amazon's early system was item-to-item (Linden, Smith and York 2003).

> [!tip] Intuition
> User kNN asks "what did people like you like?".
> Item kNN asks "what is usually consumed together with what you already consumed?".

### Matrix factorization

Give every user a vector $p_u \in \mathbb{R}^f$ and every item a vector $q_i \in \mathbb{R}^f$ with small $f$ (10 to 200), and model

$$
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i .
$$

The biases absorb "this user rates high" and "this item is liked by everyone"; the dot product captures taste.
Fit on the observed set $\Omega$ only, with L2 regularization:

$$
\min_{b, P, Q} \sum_{(u,i) \in \Omega} \left(r_{ui} - \hat r_{ui}\right)^2 + \lambda\left(\|p_u\|^2 + \|q_i\|^2\right).
$$

This is not a plain SVD: SVD needs a fully observed matrix, and imputing zeros for the missing 99 percent would teach the model that unseen means disliked.
The low-rank approximation theory (Eckart-Young) is in [The-Quant-Prep SVD note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md); here only the observed entries enter the loss.

**Alternating least squares.**
The objective is non-convex jointly but quadratic in $P$ when $Q$ is fixed, and vice versa.
Fix $Q$; for user $u$ with rated items $I_u$, stack $Q_u = Q[I_u]$ and residual ratings $r_u$.
The update is a ridge regression:

$$
p_u = \left(Q_u^\top Q_u + \lambda I\right)^{-1} Q_u^\top r_u .
$$

Then fix $P$ and solve each $q_i$ the same way.
Each sweep lowers the objective, every user (and every item) solves independently so ALS parallelizes perfectly, and that is why Spark MLlib ships ALS.
Stochastic gradient descent over observed entries is the other common solver and is easier to extend with extra terms.

```mermaid
flowchart LR
    A[Init P and Q small random] --> B[Fix Q: ridge solve every user vector]
    B --> C[Fix P: ridge solve every item vector]
    C --> D{Validation RMSE or ranking metric improved?}
    D -- yes --> B
    D -- no --> E[Stop and keep best factors]
```

### Implicit feedback

With clicks, every observed entry is a 1 and the rest are unknown.
Two standard fixes:

- **Weighted matrix factorization** (Hu, Koren and Volinsky 2008): set preference $p_{ui} = 1$ if any interaction else 0, give each entry a confidence $c_{ui} = 1 + \alpha\, n_{ui}$ (with $n_{ui}$ the interaction count), and minimize $\sum_{u,i} c_{ui}(p_{ui} - x_u^\top y_i)^2$ over **all** entries; ALS stays cheap thanks to an algebraic trick that avoids touching every zero.
- **Pairwise ranking losses** such as BPR (Rendle et al. 2009): sample a positive $i$ and an unobserved $j$ and maximize $\log\sigma(\hat x_{ui} - \hat x_{uj})$, which optimizes ranking directly.

> [!warning] Negatives are a modeling choice
> Uniformly sampled negatives are mostly items the user never saw.
> Popularity-weighted or in-batch negatives are harder and better reflect what the model must beat, but they bias scores against popular items unless corrected (the logQ correction in Yi et al. 2019).

### Two-tower retrieval and ranking

At catalog sizes of millions you cannot score every item with a heavy model per request.
The industry pattern is a funnel:

```mermaid
flowchart LR
    U[User and context features] --> UT[User tower]
    I[Item features] --> IT[Item tower, precomputed]
    UT --> E1[User embedding]
    IT --> E2[Item embeddings in an ANN index]
    E1 --> R[Retrieval: top 500 by dot product]
    E2 --> R
    R --> RK[Ranker: GBDT or deep net with cross features]
    RK --> RR[Re-rank: diversity, freshness, business rules]
    RR --> S[Top 20 shown]
```

- **Two-tower retrieval**: a user tower $f(u)$ and an item tower $g(i)$ map into the same space, trained so that $f(u)^\top g(i)$ is high for observed pairs, usually with a sampled-softmax loss over in-batch negatives.
  Because the score is a dot product, item embeddings are precomputed and searched with approximate nearest neighbors; see [The-Distinguished-Engineer vector databases chapter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_01_Vector_Databases_and_Similarity_Search_on_Cloud.md) for index internals.
  Matrix factorization is the special case where each tower is an embedding lookup.
- **Ranking**: a model that sees user, item and cross features (has the user clicked this author before, price relative to the user's usual basket) predicts click, watch time or purchase on a few hundred candidates; it is a [learning-to-rank](02-Search-Ranking-and-Learning-to-Rank.md) problem.
- **Re-ranking**: enforce diversity, freshness, fairness to creators and business constraints that no single score captures.

The serving side of the feed (fan-out, caching, hydration) is covered in [The-Distinguished-Engineer social feed design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/05-Social-Media-Feed/design.md).

### Evaluation

For a user with relevant set $G$ and ranked list $L$ truncated at $k$:

| Metric | Formula | Reads as |
| :--- | :--- | :--- |
| Precision@k | $\lvert L_k \cap G \rvert / k$ | Fraction of shown slots that were good |
| Recall@k | $\lvert L_k \cap G \rvert / \lvert G \rvert$ | Fraction of the user's good items surfaced |
| AP@k | $\frac{1}{\min(\lvert G\rvert, k)} \sum_{j \le k} \text{P@}j \cdot \mathbb{1}[L_j \in G]$ | Precision averaged at each hit; rewards early hits |
| MAP@k | Mean of AP@k over users | The usual single number for binary relevance |
| Reciprocal rank | $1 / \text{rank of first hit}$ | How far to scroll to the first good item |
| nDCG@k | $\text{DCG}_k / \text{IDCG}_k$, $\text{DCG}_k = \sum_{j \le k} \frac{2^{g_j} - 1}{\log_2(j+1)}$ | Graded gains discounted by position, normalized to 1 for the ideal order |

The $\log_2(j+1)$ discount says slot 1 is worth 1, slot 3 is worth 0.5 and slot 7 is worth 0.33, a model of decaying attention (Jarvelin and Kekalainen 2002).
Implementations differ in the AP denominator ($|G|$ or $\min(|G|,k)$) and in the gain ($g$ or $2^g - 1$); state which you use.

**Offline protocol.**
Split by time (train on interactions before day $T$, test on after), not at random, or you will predict yesterday from tomorrow.
Exclude items the user already interacted with in training from the candidate list.
Report beyond-accuracy metrics too: catalog coverage, the share of recommendations from the head of the popularity distribution, novelty and diversity.

Offline gains often fail to move online metrics because the logged data only contains what the old system chose to show.
The decision is made by an [A/B test](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md); offline evaluation picks what is worth testing.

### Cold start and popularity bias

| Problem | Why it happens | Mitigations |
| :--- | :--- | :--- |
| New user | No history, so no $p_u$ | Popular-in-segment lists, onboarding questions, context (device, location, referrer), fast session-based models |
| New item | No interactions, so no $q_i$ | Content features in the item tower, cold-item exploration slots, [bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md) |
| Popularity bias | Head items have more data, look better offline, get shown more, and collect more data | Inverse-propensity weighting in training and evaluation, calibrated or diversity-aware re-ranking, exploration traffic |

The last row is a feedback loop: the model trains on exposure it caused.
Its offline metrics will reward serving the head, so track coverage and the long-tail share as guardrails.

## Worked examples

All numbers below are computed in [code/recommender_systems.py](code/recommender_systems.py).

### Example 1: user kNN by hand

Four users rate five items on a 1 to 5 scale; Ana has not rated item 3.

| User | Item 1 | Item 2 | Item 3 | Item 4 | Item 5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ana | 5 | 4 | ? | 1 | - |
| Ben | 4 | 5 | 4 | 1 | 1 |
| Cat | 1 | 1 | 2 | 5 | 4 |
| Dan | 5 | 4 | 5 | 2 | - |

- Ana's mean over her three ratings is 3.333, so her centered vector on items 1, 2 and 4 is $(1.667, 0.667, -2.333)$.
- Ben's mean over all five ratings is 3, so on the same items he is $(1, 2, -2)$; the centered cosine is $7.667 / (2.944 \times 3) = 0.868$.
- The same computation gives Cat $-0.961$ (opposite taste) and Dan $0.962$.
- With $k = 2$ the neighbors who rated item 3 are Dan and Ben.
  Each rated item 3 exactly one point above his own mean (Dan $5 - 4$, Ben $4 - 3$).
- Prediction: $3.333 + (0.962 \cdot 1 + 0.868 \cdot 1)/(0.962 + 0.868) = 4.33$.

Without centering, Cat's harsh low ratings would look like disagreement even on items she liked relative to her own scale.

### Example 2: ALS on sparse explicit ratings

The simulation draws 600 users and 400 items from $r = \mu + b_u + b_i + p_u^\top q_i + \varepsilon$ with a true rank of 4 and noise standard deviation 0.5, then reveals 8 percent of entries: 15,226 for training and 3,830 for testing.
The noise floor for test RMSE is therefore about 0.5.

| Model | Train RMSE | Test RMSE |
| :--- | :--- | :--- |
| Global mean | - | 0.998 |
| Regularized user and item biases | - | 0.811 |
| ALS rank 4, $\lambda = 5$ | about 0.539 | **about 0.681** |
| ALS rank 20, $\lambda = 5$ | about 0.501 | about 0.697 |
| ALS rank 4, $\lambda = 50$ | about 0.757 | about 0.811 |
| ALS rank 20, $\lambda = 0.1$ | about 0.034 | about 1.105 |

- Biases alone cut test RMSE by 19 percent; this is the baseline every factor model must beat.
- The right rank and penalty cut test error about another 16 percent.
- Too much shrinkage zeroes the factors and collapses to the bias model (about 0.811 again).
- Too little, with too many factors, memorizes the training ratings (about 0.034) and is worse on new ratings than predicting the global mean.
  With about 25 ratings per user, 20 free parameters per user are far too many without a penalty.

### Example 3: ranking metrics for one list

The model shows [A, B, C, D, E]; the user's relevant items are {A, C, F}.

- Precision@5 $= 2/5 = 0.40$ and recall@5 $= 2/3 = 0.667$.
- Hits at ranks 1 and 3 give precisions 1 and 2/3, so AP@5 $= (1 + 0.667)/3 = 0.556$; F is never shown and counts as a zero.
- Reciprocal rank is 1 because the first slot is a hit.
- Binary DCG $= 1/\log_2 2 + 1/\log_2 4 = 1.5$; the ideal list puts three hits first, IDCG $= 1 + 0.631 + 0.5 = 2.131$, so nDCG@5 $= 0.704$, matching scikit-learn's `ndcg_score`.
- With graded relevance (A loved $= 3$, F liked $= 2$, C fine $= 1$) and gain $2^g - 1$: DCG $= 7 + 1/2 = 7.5$, IDCG $= 7 + 3/1.585 + 1/2 = 9.393$, nDCG@5 $= 0.798$.
  Putting the loved item first earns most of the available credit.

### Example 4: implicit feedback, a popularity baseline and popularity bias

2,000 users each click 20 of 500 items; each user prefers one of 8 genres (20 times the affinity) and item popularity follows a Zipf-like curve.
Five clicks per user are held out, and models rank all items the user has not clicked in training.

| Model | Recall@10 | Catalog coverage | Share of recs from top 10 percent of items |
| :--- | :--- | :--- | :--- |
| Most popular | 0.170 | 0.034 | - |
| Item kNN (cosine on co-clicks) | 0.344 | 0.452 | 0.48 |

- The popularity baseline is not trivial: it finds 17 percent of held-out clicks while showing only 17 distinct items to 2,000 people.
- Item kNN doubles recall and covers 45 percent of the catalog.
- Yet 48 percent of its recommendations come from the 10 percent most popular items, while those items receive only 38 percent of the held-out clicks: even a personalized model over-serves the head.
  Retrained on clicks it caused, the gap widens.

## Pitfalls

- **Random splits on interaction logs.**
  They leak future behavior and inflate every metric; split by time, or hold out each user's last interactions.
- **No popularity baseline.**
  Several published neural recommenders lost to tuned kNN and popularity baselines when re-run (Dacrema, Cremonesi and Jannach 2019); always report them.
- **Treating missing as zero in a plain SVD.**
  It trains the model that unseen means disliked; fit on observed entries, or use confidence weighting for implicit data.
- **Sampled metrics.**
  Ranking the positive against 100 random negatives instead of the whole catalog can reverse the order of models (Krichene and Rendle 2020); rank against the full catalog when feasible.
- **Recommending what the user already bought.**
  Filter consumed items unless repeat consumption is the product (groceries, music).
- **Optimizing clicks alone.**
  Clickbait wins; use a richer target (watch time, purchases, satisfaction surveys) and guardrails on long-term retention.
- **Ignoring the feedback loop.**
  Logged data reflects past recommendations; reserve exploration traffic and use propensity weighting when evaluating a policy offline.
- **Under-regularizing sparse users.**
  Users with five interactions get vectors fit to noise; regularization strength should scale with how much data each row has, which the ALS ridge form does naturally.

## Flashcards

#flashcards/ds/app

Why is plain SVD of a ratings matrix with zeros filled in a poor recommender?
?
It treats the 99 percent of unobserved entries as ratings of zero, so it learns that unseen means disliked.
Matrix factorization fits only the observed entries, with regularization.

Write the biased matrix-factorization prediction.
?
$\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i$: global mean, user bias, item bias, and a dot product of latent taste vectors.

Why is each ALS step a ridge regression?
?
With item factors fixed, the loss for one user is a squared error in $p_u$ plus $\lambda\|p_u\|^2$, solved by $p_u = (Q_u^\top Q_u + \lambda I)^{-1} Q_u^\top r_u$.

Why is item-based kNN usually preferred to user-based kNN in production?
?
Items accumulate many interactions so item similarities are stable and precomputable, and "because you liked X" is a natural explanation.

What is the difference between explicit and implicit feedback for modeling?
?
Explicit feedback has real negatives (low ratings); implicit feedback has only positives, so a missing entry is unknown and negatives must be weighted with low confidence or sampled.

What does a two-tower model buy you at serving time?
?
User and item are scored by a dot product of separate embeddings, so item embeddings are precomputed and retrieved with approximate nearest-neighbor search over millions of items.

Compute nDCG@5 for list [A,B,C,D,E] with relevant set {A,C,F}.
?
DCG $= 1 + 1/\log_2 4 = 1.5$, IDCG $= 1 + 1/\log_2 3 + 1/\log_2 4 = 2.131$, so nDCG $= 0.704$.

Why must recommender offline evaluation use a time-based split?
?
Random splits let the model learn from interactions that happen after the ones it predicts, which inflates metrics and never happens in production.

What is popularity bias, and how do you monitor it?
?
Head items get more data, look better and get shown more, a self-reinforcing loop.
Monitor catalog coverage and the share of recommendations from the head as guardrails.

How do you recommend to a brand-new item?
?
Use its content features (in a content-based model or the item tower) and give it exploration traffic until interactions accumulate.

## Connections

- Before this: [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md), [Matrix Factorization: SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md) and [k-Nearest Neighbors](../09-Supervised-Learning/03-k-Nearest-Neighbors.md).
- Next: [Search Ranking and Learning to Rank](02-Search-Ranking-and-Learning-to-Rank.md) for the ranking stage, [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) for embedding retrieval, and [Graph Neural Networks](04-Graph-Neural-Networks.md) for recommendation on interaction graphs.
- Launching it: [A/B testing](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [multi-armed bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md) for exploration, and [ML system design interviews](../18-Interview-Playbook/07-ML-System-Design-Interviews.md), where feed ranking is the classic prompt.
- In The-Quant-Prep: [SVD and low-rank approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md) for the linear algebra behind factor models.
- In The-Distinguished-Engineer: [vector databases and ANN search](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_01_Vector_Databases_and_Similarity_Search_on_Cloud.md) and [feature stores for real-time serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md).
- Labs: [Unsupervised Learning in Python](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python), whose NMF chapter builds an article and music-artist recommender.

## Further reading

- Aggarwal, *Recommender Systems: The Textbook* (Springer 2016): the broadest single reference, neighborhood to model-based to evaluation.
- Koren, Bell and Volinsky, "Matrix factorization techniques for recommender systems", *IEEE Computer* (2009): the Netflix Prize model with biases.
- Hu, Koren and Volinsky, "Collaborative filtering for implicit feedback datasets", ICDM (2008): confidence-weighted ALS.
- Linden, Smith and York, "Amazon.com recommendations: item-to-item collaborative filtering", *IEEE Internet Computing* (2003).
- Rendle, Freudenthaler, Gantner and Schmidt-Thieme, "BPR: Bayesian personalized ranking from implicit feedback", UAI (2009).
- Covington, Adams and Sargin, "Deep neural networks for YouTube recommendations", RecSys (2016): the candidate generation plus ranking funnel.
- Yi et al., "Sampling-bias-corrected neural modeling for large corpus item recommendations", RecSys (2019): two-tower training with in-batch negatives and the logQ correction.
- Dacrema, Cremonesi and Jannach, "Are we really making much progress? A worrying analysis of recent neural recommendation approaches", RecSys (2019).
- Krichene and Rendle, "On sampled metrics for item recommendation", KDD (2020).
- Jarvelin and Kekalainen, "Cumulated gain-based evaluation of IR techniques", *ACM TOIS* (2002): the origin of nDCG.
