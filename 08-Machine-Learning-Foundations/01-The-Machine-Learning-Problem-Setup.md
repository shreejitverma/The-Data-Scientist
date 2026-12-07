---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [problem-framing-and-success-metrics, descriptive-statistics-and-robust-summaries]
est_hours: 3
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 2 and 7, James Witten Hastie Tibshirani and Taylor - An Introduction to Statistical Learning with Python 2023 ch 2, Vapnik - The Nature of Statistical Learning Theory 1995, Shalev-Shwartz and Ben-David - Understanding Machine Learning 2014 ch 2, Jarvelin and Kekalainen - Cumulated gain-based evaluation of IR techniques - ACM TOIS 2002, https://scikit-learn.org/stable/modules/model_evaluation.html]
---

# The Machine Learning Problem Setup

Machine learning is the business of choosing a function from data so that it does well on data it has not seen.
Almost every mistake later in a project traces back to a vague answer to one of four questions: what is the input, what is the target, what does a mistake cost, and what is the simplest thing that already works.

## TL;DR

- A learning problem is a data source, a hypothesis class, a training loss and an evaluation metric; write all four down before writing code.
- Supervised learning has labels; unsupervised learning finds structure without them; self-supervised learning manufactures labels from the data itself; reinforcement learning learns from rewards for actions.
- The output type decides the task: a number is regression, a category is classification, an order is ranking.
- The loss is what the optimizer minimizes and must be smooth enough to optimize; the metric is what the business judges and can be anything; they often differ on purpose.
- Empirical risk minimization picks the model with the lowest average training loss, and the loss decides what "best" means: squared loss targets the mean, absolute loss the median, pinball loss a quantile.
- Always fit a dummy baseline first: a model that does not clearly beat "predict the mean" or "predict the majority class" has learned nothing worth shipping.

## Learning objectives

- Classify a business problem as supervised, unsupervised, self-supervised or reinforcement learning, and as regression, classification or ranking.
- Distinguish a training loss from an evaluation metric and explain why they can differ.
- State empirical risk minimization and explain how the choice of loss changes the target being estimated.
- Walk through the end-to-end modeling workflow and name what goes wrong at each step.
- Build and interpret dummy baselines for regression, classification and ranking.

## Core concepts

### The four learning paradigms

| Paradigm | What you have | What is learned | Data-science examples |
| :--- | :--- | :--- | :--- |
| Supervised | Inputs $x$ with labels $y$ | A map $f: x \mapsto y$ | Churn prediction, price estimation, fraud scoring |
| Unsupervised | Inputs $x$ only | Structure: clusters, low-dimensional coordinates, densities | Customer segments, anomaly detection, topic discovery |
| Self-supervised | Inputs $x$ only, but labels are carved out of $x$ | A representation useful for later tasks | Masked-word prediction for text, next-step prediction for sequences, contrastive image embeddings |
| Reinforcement | States, actions and rewards from interaction | A policy that maximizes long-run reward | Bidding, recommendation as a sequential decision, dynamic pricing |

Two hybrids are common in practice.
Semi-supervised learning uses a few labels plus many unlabeled rows.
Weak supervision uses noisy, rule-generated labels in place of hand labels.

> [!tip] Intuition
> Supervised learning copies a teacher, unsupervised learning describes the class, self-supervised learning sets its own homework, and reinforcement learning learns from a score at the end of the game.

Most applied data-science work is supervised, and the rest of this section assumes it unless it says otherwise.
Unsupervised methods live in [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md), and reinforcement learning in [Reinforcement Learning Fundamentals](../15-Applied-Domains/05-Reinforcement-Learning-Fundamentals.md).

### The output decides the task

| Task | Target | Typical loss | Typical metric |
| :--- | :--- | :--- | :--- |
| Regression | A real number: revenue, delivery time | Squared error, absolute error, Huber, pinball | MAE, RMSE, MAPE, $R^2$ |
| Binary classification | One of two labels: churn or stay | Log loss (cross-entropy), hinge | Precision, recall, ROC AUC, PR AUC, expected cost |
| Multiclass classification | One of $K$ labels: product category | Softmax cross-entropy | Accuracy, macro-F1, top-$k$ accuracy |
| Multilabel classification | A subset of $K$ labels: article tags | Sum of binary log losses | Per-label F1, Hamming loss |
| Ranking | An order over items for a query or user | Pointwise, pairwise or listwise ranking loss | NDCG@k, MAP, precision@k |
| Count or rate | A non-negative integer: claims per year | Poisson deviance | Poisson deviance, MAE |

The same business question can be framed several ways.
"Which customers will churn?" can be classification (churn within 30 days, yes or no), regression (days until churn), survival analysis (time to churn with censoring) or ranking (who to call first with 200 calls a day).
The framing should follow the decision: if the retention team calls the top 200, a ranking metric such as precision@200 is the one that matters, whatever loss you train on.
[Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) treats this step in depth.

### Loss versus metric

The **loss** $L(y, \hat y)$ is what the training algorithm minimizes.
It must be cheap to compute and, for gradient-based learners, differentiable or at least convex.
The **metric** is what the stakeholder judges the model by.
It can be discontinuous, ranked, thresholded or cost-weighted.

They differ for good reasons:

- Accuracy is a step function of the parameters, so its gradient is zero almost everywhere; classifiers minimize a smooth surrogate such as log loss and are then judged on accuracy, recall or expected cost.
- NDCG depends on the sort order, which is piecewise constant; rankers optimize pairwise or listwise surrogates (LambdaMART is the classic).
- A business cost may depend on a threshold chosen after training, as in [Classification Metrics](08-Classification-Metrics.md).

> [!warning] Common mistake
> Tuning hyperparameters by the training loss and reporting a different metric, or the reverse, without noticing.
> Choose the model and hyperparameters by the metric that matches the decision, and keep the loss as an optimization tool.

### Empirical risk minimization

Assume rows $(x_i, y_i)$ are drawn independently from an unknown distribution $P$.
The **risk** of a function $f$ is its expected loss on new data:

$$
R(f) = \mathbb{E}_{(x,y)\sim P}\big[L(y, f(x))\big].
$$

We cannot compute $R$ because $P$ is unknown, so we minimize the **empirical risk** over a hypothesis class $\mathcal{F}$:

$$
\hat f = \arg\min_{f \in \mathcal{F}} \hat R_n(f), \qquad \hat R_n(f) = \frac{1}{n}\sum_{i=1}^{n} L\big(y_i, f(x_i)\big).
$$

Three things can go wrong, and each has its own note.

- $\mathcal{F}$ is too simple to contain anything close to the truth: high bias, see [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md).
- $\mathcal{F}$ is so rich that $\hat f$ fits the noise, so $\hat R_n(\hat f)$ is far below $R(\hat f)$: overfitting, same note.
- The data you evaluate on is not a fresh draw from the deployment distribution: see [Train, Validation and Test Splits](03-Train-Validation-Test-Splits-and-Cross-Validation.md) and [Data Leakage](04-Data-Leakage.md).

In practice ERM is regularized: minimize $\hat R_n(f) + \lambda\,\Omega(f)$, where $\Omega$ penalizes complexity.
The theory of the generalization gap is in [The-Quant-Prep ML fundamentals note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md); here we use it.

### The loss decides what you estimate

The simplest hypothesis class is the constants, $f(x) = c$.
Minimizing empirical risk over constants shows exactly what each loss is aiming at:

| Loss $L(y, c)$ | Minimizer over constants | Why |
| :--- | :--- | :--- |
| Squared $(y-c)^2$ | Sample mean | Setting the derivative $-2\sum(y_i - c)$ to zero |
| Absolute $\lvert y-c \rvert$ | Sample median | Subgradient: as many points above as below |
| Pinball at level $\tau$ | Sample $\tau$-quantile | A fraction $\tau$ of points lies below |
| Log loss on $y \in \{0,1\}$ | Sample positive rate | Proper scoring rule |

The same holds conditionally: a model trained on squared loss estimates $\mathbb{E}[y \mid x]$, one trained on absolute loss estimates the conditional median.
On skewed targets such as order value or claim size the two answers are far apart, so picking the loss is a business decision, not a technicality.
[Regression Metrics](09-Regression-Metrics.md) develops this for asymmetric costs.

### The end-to-end workflow

```mermaid
flowchart LR
    A[Decision and metric] --> B[Data and target definition]
    B --> C[Split: train, validation, test]
    C --> D[Baselines: dummy and simple model]
    D --> E[Features and pipeline]
    E --> F[Model selection with CV]
    F --> G[Error analysis]
    G -->|new features or data| E
    F --> H[Final test once]
    H --> I[Deploy and monitor]
    I -->|drift or new data| B
```

| Step | Question | Typical failure |
| :--- | :--- | :--- |
| Decision and metric | What action will the prediction change? | Optimizing accuracy when the decision is a top-$k$ list |
| Target definition | What exactly is $y$, and when is it known? | A label that is only known after the prediction time |
| Split | What does "unseen" mean in deployment? | Random split when deployment is next month |
| Baselines | What score does a trivial rule get? | No baseline, so a useless model looks good |
| Features and pipeline | Which inputs exist at prediction time? | Preprocessing fit on all data |
| Model selection | Which model and hyperparameters? | Tuning on the test set |
| Error analysis | Where and why is the model wrong? | Only staring at the aggregate metric |
| Final test | How good is it, honestly? | Re-running the test after every change |
| Deploy and monitor | Is it still good? | No monitoring of input drift or delayed labels |

> [!info] Covered in depth elsewhere
> The lifecycle around this loop, including CRISP-DM, is in [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md); deployment and monitoring are in [17 ML in Production](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).

### Baselines

A baseline answers "how good is good?".
Build three, in order:

1. **Dummy baseline**: ignore the features.
   Predict the training mean or median (regression), the majority class or the class prior (classification), or popularity (ranking and recommendation).
2. **Heuristic baseline**: the rule the business already uses, such as "last month's value" for forecasting or "flag transactions over 1,000" for fraud.
3. **Simple model**: linear or logistic regression on a handful of sensible features.

scikit-learn ships `DummyRegressor` and `DummyClassifier` with these strategies, and they plug into pipelines and cross-validation like any other estimator.

> [!tip] Report skill, not just score
> Skill $= 1 - \text{metric}_{\text{model}}/\text{metric}_{\text{baseline}}$ for an error metric.
> "MAE 45" means little; "23 percent lower MAE than predicting the median" is a sentence a stakeholder can weigh.

The prior baseline has a neat information-theoretic reading: its log loss equals the entropy of the label distribution, $-\pi\log\pi - (1-\pi)\log(1-\pi)$, the uncertainty you have before looking at any feature.
A model's log loss below that number is the information it extracted from the features (see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md)).

## Worked examples

All numbers below are computed in [code/the_machine_learning_problem_setup.py](code/the_machine_learning_problem_setup.py).

### Example 1: the loss picks the estimate

Draw 1,001 skewed values from a log-normal distribution, like order values, and search a fine grid for the constant that minimizes each empirical risk.

- Squared loss is minimized at 30.67, which is the sample mean.
- Absolute loss is minimized at 18.65, which is the sample median.
- Pinball loss at $\tau = 0.9$ is minimized at 68.68, which is the sample 90th percentile.

A team that trains on squared loss and reports "the typical order" is quoting a number 64 percent above the median order.

### Example 2: a regression baseline on the diabetes data

scikit-learn's diabetes data has 442 patients, 10 standardized features and a disease-progression score.
On a 25 percent test split:

| Model | Test MAE | Test $R^2$ |
| :--- | :--- | :--- |
| Dummy (training mean) | 58.3 | -0.000 |
| Dummy (training median) | 58.3 | -0.038 |
| Linear regression | 45.1 | 0.359 |

- The mean baseline has $R^2 \approx 0$ by construction, since $R^2$ compares against predicting the mean; the median baseline is slightly negative because it is not the mean.
- The linear model cuts MAE by 23 percent relative to the median baseline.
  That is real but modest, and it frames the question for every fancier model: how much of the remaining error can it remove?

### Example 3: a classification baseline on the breast-cancer data

569 tumors, 30 features, 62.9 percent benign in the stratified test split.

| Model | Accuracy | Log loss | ROC AUC |
| :--- | :--- | :--- | :--- |
| Most frequent class | 0.629 | 13.359 | 0.500 |
| Class prior | 0.629 | 0.659 | 0.500 |
| Scaled logistic regression | about 0.96 | about 0.09 | about 0.99 |

- The majority-class baseline already scores 62.9 percent accuracy, so "96 percent accurate" must be read against 62.9, not against 50.
- Majority-class predictions are hard 0 or 1 probabilities, so every minority case costs a clipped $-\log(\epsilon)$ and the log loss explodes to 13.4.
  The prior baseline predicts the base rate for everyone and scores 0.659, close to the training label entropy of 0.661 nats.
- The logistic model drives log loss to about 0.09, so the features remove about 87 percent of the prior uncertainty.

### Example 4: a ranking metric by hand

Five documents A to E have graded relevance 3, 2, 0, 0, 1.
A model scores them 0.6, 0.9, 0.7, 0.1, 0.2, so it ranks B, C, A, E, D.
Discounted cumulative gain at 3 weights position $k$ by $1/\log_2(k+1)$:

$$
\text{DCG@3} = \frac{2}{\log_2 2} + \frac{0}{\log_2 3} + \frac{3}{\log_2 4} = 2 + 0 + 1.5 = 3.500 .
$$

The ideal order A, B, E gives $\text{IDCG@3} = 3 + 2/\log_2 3 + 1/2 = 4.762$, so $\text{NDCG@3} = 3.5/4.762 = 0.735$, matching `ndcg_score`.
Swapping A and B alone would lift it further; the metric rewards getting the most relevant item to the top.
This is the linear-gain variant; some libraries use gain $2^{rel}-1$, so always state which.

## Pitfalls

- **Skipping the baseline.**
  Every reported score needs a dummy baseline beside it; put `DummyClassifier` or `DummyRegressor` into the same cross-validation loop as the real model.
- **Training on one objective and selecting on another by accident.**
  Pass the business metric as `scoring=` to model selection, and keep the training loss as an optimization tool.
- **Framing by data availability instead of by decision.**
  Start from the action the prediction drives, then pick the target and the metric; a regression on "days to churn" is wasted effort if the team only ever calls the top 200.
- **A target that is not known at prediction time.**
  Write down the timestamp at which each feature and the label become available; anything after the prediction time is leakage ([Data Leakage](04-Data-Leakage.md)).
- **Assuming independent and identically distributed rows.**
  ERM and random splits assume i.i.d. rows; repeated customers, time order and geography break that, and the split must follow ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
- **Using squared loss on a heavily skewed target without thinking.**
  It estimates the mean, which a few large values dominate; consider absolute or pinball loss, or a log transform of the target, depending on what the decision needs.
- **Reaching for ML when a rule or a query would do.**
  If a three-line rule matches the model within noise, ship the rule; it is cheaper to maintain and easier to explain.

## Flashcards

#flashcards/ds/ml

What distinguishes self-supervised from unsupervised learning?
?
Self-supervised learning creates prediction targets from the data itself (a masked word, the next frame) and trains a supervised-style model on them, usually to learn a representation.
Unsupervised learning has no prediction target at all and looks for structure such as clusters or densities.

What is the difference between a loss and a metric?
?
The loss is what the training algorithm minimizes and must be tractable to optimize.
The metric is what stakeholders judge the model by and can be discontinuous or cost-weighted, such as accuracy, NDCG or expected profit.

State empirical risk minimization.
?
Choose $\hat f = \arg\min_{f\in\mathcal F} \frac1n\sum_i L(y_i, f(x_i))$, the function in the hypothesis class with the lowest average training loss, as a proxy for the unknown expected loss on new data.

Which constant minimizes squared loss, absolute loss and pinball loss at level tau?
?
The mean, the median and the tau-quantile of the training targets, respectively.

What is the log loss of a classifier that always predicts the training base rate?
?
Approximately the entropy of the label distribution, $-\pi\log\pi-(1-\pi)\log(1-\pi)$.
It is the uncertainty before using any feature.

Why does a most-frequent-class dummy have a huge log loss but a reasonable accuracy?
?
It outputs hard probabilities of 0 and 1, so every minority-class case is a confident mistake costing $-\log\epsilon$.
Accuracy only counts the majority-class hits.

What does R squared equal for a model that always predicts the training mean?
?
About zero on new data, since $R^2$ measures improvement over predicting the mean.
It is exactly zero only if the training and test means coincide.

Name three baselines to build before any real model.
?
A dummy that ignores features (mean, median, majority class or prior), the existing business heuristic, and a simple linear or logistic model.

Why is accuracy not used as a training loss?
?
It is piecewise constant in the parameters, so its gradient is zero almost everywhere and it cannot guide optimization.
Classifiers minimize a smooth surrogate such as log loss or hinge loss instead.

## Connections

- Before this: [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) and [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md).
- Next: [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md), [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Classification Metrics](08-Classification-Metrics.md) and [Regression Metrics](09-Regression-Metrics.md).
- Used in: every model in [09 Supervised Learning](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md) and the [End-to-End Project Checklist](../19-Projects-and-Case-Studies/01-End-to-End-Project-Checklist.md).
- In The-Quant-Prep: [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) derives the generalization gap and shows how losses map to trading objectives.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn), [Machine Learning Codebasics](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics) (linear and logistic regression notebooks) and [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle).

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023), chapter 2: the gentlest rigorous account of the supervised setup.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., chapters 2 and 7: loss functions, risk and model assessment.
- Shalev-Shwartz and Ben-David, *Understanding Machine Learning: From Theory to Algorithms* (2014), chapter 2: empirical risk minimization stated formally.
- Vapnik, *The Nature of Statistical Learning Theory* (1995): the origin of the ERM framing.
- Jarvelin and Kekalainen, "Cumulated gain-based evaluation of IR techniques", *ACM Transactions on Information Systems* 20(4) (2002): the source of DCG and NDCG.
- [scikit-learn user guide: metrics and scoring, including dummy estimators](https://scikit-learn.org/stable/modules/model_evaluation.html).
