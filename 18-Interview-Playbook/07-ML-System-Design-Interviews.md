---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [model-serialization-and-serving, monitoring-drift-and-retraining, recommender-systems, classification-metrics]
est_hours: 5
sources: [Huyen - Designing Machine Learning Systems - O'Reilly 2022, Covington Adams and Sargin - Deep Neural Networks for YouTube Recommendations - RecSys 2016, He et al - Practical Lessons from Predicting Clicks on Ads at Facebook - ADKDD 2014, Aminian and Xu - Machine Learning System Design Interview - ByteByteGo 2023, Sculley et al - Hidden Technical Debt in Machine Learning Systems - NeurIPS 2015]
---

# ML System Design Interviews

An ML system design round asks you to design a product feature powered by a model, end to end, in about 45 minutes.
The interviewer is not looking for the one right architecture; they are watching whether you turn a vague goal into a measurable ML problem, make sound trade-offs at each layer, and know where such systems break.

## TL;DR

- Use one framework in a fixed order: **problem, metrics, data, features, model, evaluation, serving, monitoring**; spend the first 5 to 8 minutes on problem and metrics, because every later choice depends on them.
- Translate the business goal into an ML objective and say the gap out loud: "maximize long-term satisfaction" becomes "predict P(engage) and P(hide)", which is only a proxy.
- Do the arithmetic: 100 million daily users with 10 sessions each is 11,574 feed requests per second on average and about 34,700 at peak; scoring 500 candidates each is 17.4 million model evaluations per second, which forces a multi-stage funnel.
- For rare events, let capacity and costs set the threshold: a fraud model with AUC 0.96 at a 0.1 percent fraud rate catches only 7.4 percent of fraud when limited to 5,000 reviews a day, while the cost-optimal policy would review 214,300; the system design answer is tiered actions, not just a better model.
- Close with monitoring and iteration: label delay (only 29.5 percent of week-old fraud is labeled if chargebacks take 20 days on average), feedback loops, and how you would run the online experiment.

## Learning objectives

- Run an ML system design interview with a clear framework and time plan.
- Frame a product goal as an ML task with an objective, labels and offline and online metrics.
- Size a system with back-of-envelope arithmetic: traffic, candidates, latency budget, data volume.
- Design a multi-stage ranking system and a real-time fraud detection system, and defend the trade-offs.
- Plan evaluation, serving, monitoring and iteration, including label delay and feedback loops.

## Core concepts

### What the round tests

| Signal | What strong candidates do |
| :--- | :--- |
| Problem framing | Clarify the goal, users, scale and constraints before naming any model |
| ML formulation | Choose the prediction target, labels and loss, and name the proxy gap |
| Data sense | Know where labels come from, their delay and bias, and how to sample |
| Modeling judgment | Start with a strong baseline, justify each step up in complexity |
| Evaluation | Offline metric tied to the online goal, a clean split, an A/B test plan |
| Production | Latency, throughput, freshness, training-serving parity, monitoring |
| Communication | Drive the conversation, summarize, and invite the interviewer's priorities |

Infrastructure depth (load balancers, databases, queues, caches) belongs to a general system design round; here, sketch it and link it.
The-Distinguished-Engineer's [System Design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/README.md) track covers that ground.

### The framework

```mermaid
flowchart LR
    P[1 Problem: goal, users, scale, constraints] --> M[2 Metrics: business, online, offline]
    M --> D[3 Data: sources, labels, sampling]
    D --> F[4 Features: entities, freshness, store]
    F --> Mo[5 Model: baseline then stages]
    Mo --> E[6 Evaluation: offline split, then A/B]
    E --> S[7 Serving: batch or online, latency budget]
    S --> Mn[8 Monitoring: drift, delay, feedback loops]
    Mn --> D
```

A time plan for 45 minutes: problem and metrics 8, data and features 10, model 10, evaluation 5, serving 7, monitoring and wrap-up 5.

**1. Problem.**
Ask what the product goal is, who the users are, what the scale is (users, items, requests per second), what latency is acceptable, and what exists today.
Decide whether ML is needed at all; a heuristic baseline is a legitimate first answer.

**2. Metrics.**
Three levels: the business metric (revenue, retention), the online experiment metric (sessions per user, approved-fraud losses), and the offline model metric (NDCG, PR AUC, log loss).
Name guardrails (latency, diversity, false-decline rate) and the gap between levels.
See [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md).

**3. Data.**
Where do labels come from: explicit (ratings, reports), implicit (clicks, dwell), or delayed (chargebacks, churn)?
Each has bias: implicit labels reflect what the current system chose to show (exposure bias), delayed labels lag the world.
Discuss sampling (negative downsampling for rare positives, with a correction), splits by time, and privacy.

**4. Features.**
Organize by entity: user, item, context (time, device), and cross features (user-item history).
State freshness needs: some features are batch (daily aggregates), some streaming (last 5 minutes), some request-time (cart contents).
A feature store gives one definition for training and serving and point-in-time correct training data; see [Feature Stores](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md).

**5. Model.**
Baseline first (popularity, logistic regression, gradient-boosted trees), then justify complexity.
For large candidate sets use stages: cheap retrieval, a light ranker, a heavy ranker, then re-ranking for business rules and diversity.

**6. Evaluation.**
Offline: a time-based split, the metric that matches the decision, slices, and calibration if probabilities are used.
Online: an A/B test with the online metric, guardrails, enough power and duration ([Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md)), and interference awareness.

**7. Serving.**
Batch or online ([Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md)); a latency budget split across the stages; caching; fallbacks when a model or feature is unavailable.

**8. Monitoring.**
Data quality, feature and prediction drift, delayed performance, business metrics, and a retraining policy ([Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md)).
Mention feedback loops: the model's decisions shape its future training data.

### Back-of-envelope arithmetic

Numbers justify architecture.
The useful conversions:

- Requests per second $= \text{DAU} \times \text{requests per user per day} / 86{,}400$; peak is often 2 to 3 times average.
- Model evaluations per second $=$ peak requests per second $\times$ candidates scored per request.
- Training examples per day $=$ impressions (or transactions) per day; storage $=$ examples $\times$ bytes per example.
- Negative downsampling with keep rate $w$: a model trained on the sampled data predicts $p'$; the calibrated probability is $p = p' / (p' + (1 - p')/w)$ (He et al., 2014).

General capacity estimation is covered in The-Distinguished-Engineer's [Capacity Estimation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/00-Concepts/Capacity-Estimation.md).

### Multi-stage ranking

```mermaid
flowchart LR
    A[Millions of items] --> B[Retrieval: ANN on two-tower embeddings, follows, trending]
    B -->|about 2,000| C[Light ranker: small GBDT or two-tower score]
    C -->|about 500| D[Heavy ranker: deep model, many features, multi-task]
    D -->|about 50| E[Re-rank: diversity, freshness, policy, ads]
    E -->|20 shown| F[User]
```

Each stage trades recall for cost: retrieval must not lose good items (measure recall@K), the heavy ranker must order the few that remain well (NDCG, log loss).
Covington, Adams and Sargin (2016) describe the canonical two-stage version for YouTube; the two-tower retrieval model and ranking metrics are in [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) and [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md); approximate nearest-neighbor indexes are in The-Distinguished-Engineer's [Vector Databases and Similarity Search](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_01_Vector_Databases_and_Similarity_Search_on_Cloud.md).

## Worked examples

All numbers below are computed in [code/ml_system_design_interviews.py](code/ml_system_design_interviews.py).

### Example 1: design a news-feed ranking system

**Problem.**
A social app with 100 million daily users wants to rank posts in the home feed to increase meaningful engagement.
Each user opens the feed about 10 times a day and sees about 20 posts per request; the p99 latency target is 200 ms.

**Metrics.**
Business: daily active users and long-term retention.
Online: sessions per user, meaningful interactions (comments, shares, long dwell) per user; guardrails on hides and reports, creator diversity and latency.
Offline: per-task log loss and AUC for each predicted action, NDCG@20 on a held-out day.
The ranking score combines predicted actions: $\text{score} = \sum_a w_a \hat p_a$ with weights for like, comment, share, dwell and negative weights for hide and report, tuned by online experiments.

**Scale.**

| Quantity | Value |
| :--- | :--- |
| Average feed requests per second | 11,574 |
| Peak (3 times average) | 34,722 |
| Heavy-ranker item scorings per second at peak (500 candidates) | 17.4 million |
| Impressions per day (training examples) | 20 billion |

Scoring 17.4 million items a second with a heavy model is expensive, which is why only 500 candidates reach it.

**Data.**
Labels are implicit actions on impressions, joined with a delay window (a click within the session).
Impressions are dominated by negatives, so keep all positives and 10 percent of negatives; a downsampled prediction of 0.20 corresponds to a true probability of 0.0244 after correction.
Exposure bias: the log only contains posts the old ranker chose to show; keep a small random-exploration slice to measure and correct it.

**Features.**
User (interests embedding, activity level), author (follower count, past engagement), post (type, age, text and image embeddings), user-author affinity (past interactions), and context (time, device, session depth).
Freshness: affinity counters updated by streaming jobs within minutes; post engagement velocity in near real time.

**Model.**
Retrieval from followed authors, an approximate nearest-neighbor search over two-tower embeddings, and trending posts; a light GBDT ranker to 500; a multi-task deep ranker (shared bottom, one head per action) to 50; then re-ranking for author diversity, freshness and integrity filters.

**Evaluation.**
Offline: train on days 1 to $T$, evaluate on day $T+1$; a ranking of 5 posts shown with graded relevance (3, 2, 0, 1, 0) has NDCG@5 of 0.9926, so swapping the third and fourth posts would gain little.
Online: A/B test by user, 1 to 2 weeks, watching for novelty and for creator-side effects (a network effect: the ranker changes what creators see as feedback).

**Serving.**

| Stage | p99 budget (ms) |
| :--- | ---: |
| Candidate retrieval | 30 |
| Feature fetch | 40 |
| Light ranker (2,000 items) | 15 |
| Heavy ranker (500 items) | 60 |
| Re-rank and rules | 10 |
| Network and serialization | 25 |
| Headroom | 20 |
| **Total** | **200** |

Fallback: if the heavy ranker times out, serve the light ranker's order.

**Monitoring.**
Prediction calibration per action (the score weights assume calibrated probabilities), feature freshness, engagement and negative-feedback rates by segment, and creator-distribution metrics to catch rich-get-richer feedback loops.

### Example 2: design real-time payment fraud detection

**Problem.**
A payments company processes 50 million card transactions a day; 0.1 percent are fraudulent, with an average loss of 150 dollars.
A decision is needed within the authorization window (about 100 ms), and a review team can check 5,000 cases a day at 5 dollars each.

**Scale and stakes.**
50,000 frauds a day, 7.5 million dollars of daily exposure; peak load about 2,315 transactions per second (4 times the average).
Review capacity covers 0.01 percent of traffic.

**Metrics.**
Business: fraud losses plus the cost of friction (false declines lose sales and customers).
Online: fraud basis points of volume, false-decline rate, review hit rate.
Offline: PR AUC and recall at fixed review capacity or at a fixed false-positive rate; log loss for calibration, because decisions use expected value.

**Data.**
Labels are chargebacks and confirmed fraud reports, which arrive late: if the delay averages 20 days (exponential), only 29.5 percent of week-old fraud is labeled, and 95 percent by day 60.
So train on data at least 60 days old or model label maturity explicitly, and use early proxies (customer disputes, analyst decisions) for monitoring.
Feedback loop: blocked transactions never receive labels; keep a small random holdout that is not blocked (or approved with step-up authentication) to keep unbiased data.

**Features.**
Velocity counters (transactions per card in the last 1 minute, 1 hour, 1 day), amount relative to the card's history, merchant risk, device and IP reputation, geolocation distance from the last transaction, and graph features (cards sharing devices).
Velocity features must be computed in streaming with exactly the same definition in training: this is where training-serving skew usually hides.

**Model.**
Gradient-boosted trees on tabular features are the strong baseline; graph and sequence models add value later.
Rules remain for hard policy constraints and for new attack patterns while the model catches up.

**Decision policy.**
A simulated model whose binormal AUC is 0.961, at a 0.1 percent fraud rate:

| Policy | Flagged per day | Precision | Recall | Net value per day |
| :--- | ---: | ---: | ---: | ---: |
| Review the top 5,000 (capacity) | 5,000 | 0.740 | 0.074 | 530,000 dollars |
| Review whenever expected loss exceeds review cost ($p > 5/150$) | 214,300 | - | 0.446 | 2,281,000 dollars |

The model is not the bottleneck; the action is.
The cost-optimal threshold says reviewing is worth it for 43 times more transactions than the team can handle, so the design answer is a tiered policy: auto-decline the highest scores, step-up authentication (one-time code) for the next band, manual review for the ambiguous ones, and approve the rest.
Threshold mechanics are in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md).

**Serving.**
Online scoring inside the authorization path: features from a low-latency store, the model in process, a strict timeout with a rules-only fallback, and every decision logged with the feature vector for replay.

**Monitoring.**
Score distribution and approval rate in real time (attacks show up as sudden shifts), feature freshness, label-matured precision and recall by cohort, and fraud losses by merchant category; retrain frequently because fraudsters adapt (concept drift).

## Pitfalls

- **Jumping to the model.**
  Naming a transformer in minute two signals inexperience; spend the first minutes on the goal, the metric and the constraints.
- **One metric for everything.**
  Offline log loss, online engagement and business retention are different; say how they connect and where they diverge.
- **No numbers.**
  Without traffic and candidate counts you cannot justify stages, caching or batch versus online; do the arithmetic.
- **Ignoring label delay and feedback loops.**
  Fraud labels mature over weeks and blocked cases never get labels; recommendation logs only contain what was shown.
- **Forgetting the decision layer.**
  A score is not a product; thresholds, actions, capacity and costs often matter more than another point of AUC.
- **Random splits for temporal data.**
  Offline results look great and fail online; split by time.
- **Skipping serving parity.**
  Streaming features computed differently online and offline cause silent degradation; one feature definition, replay tests.
- **Not closing the loop.**
  End with how you would A/B test, monitor and iterate; that is what a senior answer sounds like.

## Flashcards

#flashcards/ds/int

List the eight steps of the ML system design framework.
?
Problem, metrics, data, features, model, evaluation, serving, monitoring.

What three levels of metrics should a design name?
?
Business metric, online experiment metric, and offline model metric, plus guardrails, with the gaps between them stated.

How do you estimate average requests per second from DAU?
?
DAU times requests per user per day divided by 86,400; multiply by 2 to 3 for peak.

Why do large recommenders use multi-stage ranking?
?
Scoring every item with a heavy model is too expensive; cheap retrieval and light rankers cut millions of items to hundreds for the heavy ranker within the latency budget.

How do you correct probabilities after negative downsampling at keep rate $w$?
?
$p = p'/(p' + (1-p')/w)$, where $p'$ is the prediction of the model trained on downsampled data.

Why can a fraud model catch only a small share of fraud even with high AUC?
?
At a very low base rate and limited review capacity, the threshold is set by capacity, not by the model; tiered actions such as step-up authentication extend coverage.

What makes fraud labels hard?
?
They arrive with long delays (chargebacks) and blocked transactions never get labels, creating a feedback loop; keep a holdout and use mature labels.

What is exposure bias in recommender training data?
?
Logs contain only items the current system chose to show, so the model learns the old policy's preferences; random exploration traffic helps measure and correct it.

## Connections

- Before this: [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md), [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md), [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Related: [Machine Learning Interview Questions](03-Machine-Learning-Interview-Questions.md), [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md), [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md) and [Fairness and Bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).
- In The-Distinguished-Engineer: [System Design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/README.md) for infrastructure, the [Social Media Feed case study](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/02-Case-Studies/05-Social-Media-Feed/design.md) for fan-out and storage, [Caching and Invalidation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/00-Concepts/Caching-and-Invalidation.md), [Feature Stores](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) and the [Staff-Plus Interview Arena](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_14_Staff_Plus_Interview_Arena).
- In The-Quant-Prep: [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) for the trading-system version of these concerns.

## Further reading

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022): the best single book for this round.
- Covington, Adams and Sargin, "Deep Neural Networks for YouTube Recommendations", RecSys 2016.
- He et al., "Practical Lessons from Predicting Clicks on Ads at Facebook", ADKDD 2014: negative downsampling, calibration and feature freshness.
- Ali Aminian and Alex Xu, *Machine Learning System Design Interview* (ByteByteGo, 2023): many worked designs in interview format.
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015: feedback loops and the cost of complexity.
