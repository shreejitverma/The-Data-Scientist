---
type: concept
level: core
track: [product, ml]
status: solid
prereqs: [classification-metrics, imbalanced-data, train-validation-test-splits-and-cross-validation]
est_hours: 3
sources: [Niculescu-Mizil and Caruana - Predicting good probabilities with supervised learning - ICML 2005, Platt - Probabilistic outputs for support vector machines - Advances in Large Margin Classifiers 1999, Zadrozny and Elkan - Transforming classifier scores into accurate multiclass probability estimates - KDD 2002, Murphy - A new vector partition of the probability score - Journal of Applied Meteorology 1973, Guo Pleiss Sun and Weinberger - On calibration of modern neural networks - ICML 2017, Naeini Cooper and Hauskrecht - Obtaining well calibrated probabilities using Bayesian binning - AAAI 2015, https://scikit-learn.org/stable/modules/calibration.html]
---

# Probability Calibration

A classifier is calibrated when its probabilities mean what they say: of all cases scored 0.3, about 30 percent are positive.
Ranking quality (AUC) and calibration are different properties, and any decision that multiplies a probability by a cost, a price or a capacity needs the second.

## TL;DR

- Calibration means $P(Y = 1 \mid \hat p = p) = p$; check it with a reliability diagram and summarize with the expected calibration error (ECE).
- Discrimination and calibration are independent: a model can rank perfectly and be badly miscalibrated, or be perfectly calibrated and barely better than the base rate.
- The Brier score decomposes into reliability (miscalibration, lower is better) minus resolution (discrimination, higher is better) plus uncertainty (the base rate's variance).
- Naive Bayes tends to be overconfident, random forests and AdaBoost-style boosted trees push predictions away from 0 and 1 (a sigmoid-shaped distortion), SVM decision scores are not probabilities at all until calibrated, and logistic regression is usually close to calibrated.
- Fix calibration with Platt scaling (a logistic fit on the score, few parameters, good for small data) or isotonic regression (a monotone step function, flexible, needs more data), fit on data the model was not trained on: `CalibratedClassifierCV` with cross-validation, or `FrozenEstimator` plus a held-out set.
- Resampling and class weights wreck calibration; correct with the prior-shift formula or recalibrate on data with the natural class ratio.

## Learning objectives

- Read a reliability diagram and compute ECE by hand.
- Decompose the Brier score into reliability, resolution and uncertainty, and interpret each term.
- Predict how common model families are miscalibrated.
- Calibrate a classifier with Platt scaling or isotonic regression without leakage.
- Repair probabilities after undersampling or class weighting.

## Core concepts

### What calibration means and why it matters

A scoring model is **calibrated** if

$$
P\big(Y = 1 \mid \hat p(X) = p\big) = p \quad \text{for all } p .
$$

It matters whenever the number itself is used:

- Expected value: expected loss $= p \times$ exposure, expected revenue $= p \times$ price.
- Cost-based thresholds: flag when $p > c_{FP}/(c_{FP} + c_{FN})$, which assumes calibrated $p$ ([Classification Metrics](08-Classification-Metrics.md)).
- Capacity planning: "we expect 340 churners this month" is $\sum p_i$.
- Combining models or feeding probabilities into downstream models, auctions or bandits.

It does not matter when only the order is used, such as ranking a fixed top-$k$ list; any monotone transform of the scores leaves ROC AUC unchanged.

> [!tip] Intuition
> Discrimination is whether the forecaster can tell rainy days from dry ones; calibration is whether "70 percent chance of rain" means it rains 7 days in 10.
> A forecaster who always says "30 percent" in a city where it rains 30 percent of the time is perfectly calibrated and useless.

### Reliability diagrams and ECE

Bin predictions (usually 10 equal-width bins), and for each bin plot the mean predicted probability against the observed fraction of positives.
A calibrated model lies on the diagonal.

![Reliability diagram and prediction histograms for logistic regression, naive Bayes, random forest and isotonic-calibrated naive Bayes](assets/reliability-diagram.png)

- Points **below** the diagonal at high predictions and **above** at low ones (a flattened S) mean **overconfidence**: probabilities too extreme, as for naive Bayes here.
- Points above at high predictions and below at low ones (a steep S) mean **underconfidence**: probabilities pulled toward the middle, as for the random forest here.

The **expected calibration error** summarizes the diagram:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{n}\,\big\lvert \bar y_b - \bar p_b \big\rvert .
$$

ECE depends on the binning (equal-width or equal-mass, number of bins), so compare models with the same choice, and read the diagram, not only the number.
Always pair a reliability diagram with a histogram of predictions: a bin with 30 cases tells you little.

### The Brier score decomposition

For forecasts that take finitely many values $f_k$, each used $n_k$ times with observed positive rate $\bar o_k$, and overall base rate $\bar o$, Murphy (1973) showed

$$
\text{Brier} = \underbrace{\frac1n\sum_k n_k (f_k - \bar o_k)^2}_{\text{reliability}} - \underbrace{\frac1n\sum_k n_k (\bar o_k - \bar o)^2}_{\text{resolution}} + \underbrace{\bar o(1 - \bar o)}_{\text{uncertainty}} .
$$

- **Reliability** is miscalibration; recalibration drives it toward zero.
- **Resolution** is how far the bins' outcomes move away from the base rate: discrimination; only a better model raises it.
- **Uncertainty** depends only on the data, so it is the Brier score of always forecasting the base rate.

### How model families are miscalibrated

| Model | Typical miscalibration | Why |
| :--- | :--- | :--- |
| Logistic regression | Close to calibrated if well specified | It directly minimizes log loss, a proper scoring rule |
| Gaussian naive Bayes | Overconfident, pushed to 0 and 1 | The independence assumption double-counts correlated evidence |
| Random forest | Underconfident near 0 and 1 | Averaging trees rarely gives all-0 or all-1 votes |
| SVM (decision function) | Not a probability at all | Margins are unbounded distances |
| Boosted trees | AdaBoost-style boosting pushes predictions away from 0 and 1 (sigmoid-shaped); log-loss gradient boosting is closer, but can turn overconfident with many rounds | Boosting maximizes margins (Niculescu-Mizil and Caruana, 2005); long log-loss training fits the training labels aggressively |
| Deep neural networks | Often overconfident | Large capacity plus cross-entropy training past zero error (Guo et al., 2017) |
| Any model trained on resampled or weighted data | Shifted toward the minority class | The learned prior is wrong ([Imbalanced Data](11-Imbalanced-Data.md)) |

Niculescu-Mizil and Caruana (2005) is the classic empirical comparison.

### Recalibration methods

A recalibrator is a one-dimensional map $g$ from the model's score $s$ to a probability, fit on data the model did not train on.

| Method | Map | Parameters | Use when |
| :--- | :--- | :--- | :--- |
| Platt (sigmoid) scaling | $g(s) = 1/(1 + e^{-(as + b)})$ | 2 | Small calibration sets; S-shaped distortions |
| Isotonic regression | Any non-decreasing step function (pool-adjacent-violators) | Up to one per distinct score | Larger calibration sets (thousands of rows); arbitrary monotone distortions |
| Temperature scaling | Divide logits by $T$ before the softmax | 1 | Multiclass neural networks |
| Beta calibration, spline calibration | Flexible parametric maps | 3 or more | When sigmoid is too rigid and isotonic too noisy |

All are monotone, so applied to one fixed model they never change the ranking (ROC AUC stays the same up to ties that isotonic steps create).
`CalibratedClassifierCV` with `cv=5` is different: it averages several refit models, so its ranking can move slightly.

```mermaid
flowchart TD
    A[Trained model] --> B{Is there a spare labeled set with the deployment class ratio?}
    B -- yes --> C[Wrap in FrozenEstimator, fit CalibratedClassifierCV on that set]
    B -- no --> D[CalibratedClassifierCV with cv=5 on the training data]
    C --> E{Calibration rows?}
    D --> E
    E -- under about 1000 --> F[method = sigmoid]
    E -- more --> G[method = isotonic]
    F --> H[Check reliability diagram and Brier or log loss on the test set]
    G --> H
```

> [!warning] Calibrate on unseen data
> Fitting the recalibrator on the model's own training predictions learns the training-set overconfidence, not the real one.
> `CalibratedClassifierCV(cv=5)` fits the model and calibrator on different folds; with a prefit model, wrap it in `FrozenEstimator` and fit on a separate calibration set.

### Calibration after resampling

If training kept a fraction $\beta$ of negatives, scores satisfy $p = \beta p_s / (\beta p_s - p_s + 1)$ (Dal Pozzolo et al., 2015).
Either apply that correction, or recalibrate on a held-out set with the natural class ratio; both restore calibration without changing the ranking.
The same applies when the deployment base rate differs from the training base rate (prior shift), with $\beta$ set from the two base rates.

## Worked examples

All numbers below are computed in [code/probability_calibration.py](code/probability_calibration.py).
The data has 40,000 rows from `make_classification` (20 features, 4 informative, 10 redundant), split into 10,000 training, 10,000 calibration and 20,000 test rows.
The model metrics can move in the last quoted digit on another platform.

### Example 1: three models, three kinds of calibration

| Model | ROC AUC | Brier | Log loss | ECE |
| :--- | :--- | :--- | :--- | :--- |
| Logistic regression | about 0.746 | about 0.204 | 0.59 | about 0.020 |
| Gaussian naive Bayes | about 0.821 | about 0.221 | 0.97 | about 0.199 |
| Random forest | about 0.982 | about 0.048 | 0.19 | about 0.030 |

- Logistic regression is the best calibrated and the worst ranker: calibration and discrimination are separate.
- Naive Bayes ranks better than logistic regression but has ten times its ECE, and its log loss is the worst of the three because it is confidently wrong.
- The forest ranks best and its Brier score is lowest because of high resolution, despite visible underconfidence in the figure.

### Example 2: the Murphy decomposition

Rounding naive Bayes' test probabilities to one decimal (as a weather service reports them), the Brier score of the rounded forecasts is

$$
0.224 \approx 0.047 \;(\text{reliability}) - 0.073 \;(\text{resolution}) + 0.250 \;(\text{uncertainty}),
$$

with the first three values asserted to within 0.002.
The base rate is close to 0.5, so uncertainty is 0.25.
The model's resolution (about 0.073) is real, but its miscalibration (about 0.047) gives back almost two thirds of it.

### Example 3: Platt and isotonic recalibration

| Model | ROC AUC | Brier | Log loss | ECE |
| :--- | :--- | :--- | :--- | :--- |
| Naive Bayes, raw | about 0.821 | about 0.221 | 0.97 | about 0.199 |
| Naive Bayes + sigmoid, `cv=5` | about 0.821 | about 0.180 | 0.54 | about 0.031 |
| Naive Bayes + isotonic, `cv=5` | about 0.821 | about 0.170 | 0.51 | about 0.018 |
| Random forest, raw | about 0.982 | about 0.048 | 0.19 | about 0.030 |
| Forest + sigmoid on held-out set | about 0.982 | about 0.047 | 0.17 | about 0.010 |
| Forest + isotonic on held-out set | about 0.982 | about 0.047 | 0.17 | about 0.005 |

- ROC AUC moves by less than 0.002 in every row.
  For the forest, each calibrator is one monotone map of the frozen model's scores, so the ranking survives, apart from the ties isotonic's flat steps create.
  The `cv=5` rows are not a monotone map of the raw naive Bayes: they average five naive Bayes models, each refit on four fifths of the training rows and calibrated on the fifth, so the ranking can shift slightly.
- Isotonic calibration cuts naive Bayes' ECE from about 0.199 to about 0.018 and its log loss from 0.97 to 0.51.
- On the cross-validated naive Bayes rows, isotonic edges out sigmoid on both Brier and ECE.
  On the forest the two tie on Brier at about 0.047, and isotonic is ahead only on ECE.
- For the forest, a prefit model wrapped in `FrozenEstimator` and calibrated on the separate 10,000-row set cuts ECE from about 0.030 to about 0.005.

### Example 4: repairing an undersampled model

A logistic model on a 6.41 percent positive problem, trained on a 50/50 undersample that kept $\beta = 0.0686$ of the negatives:

| Probabilities | Mean predicted | ECE |
| :--- | :--- | :--- |
| Raw, from the undersampled model | about 0.344 | about 0.280 |
| Prior-corrected with $\beta$ | about 0.064 | about 0.001 |
| Isotonic on a held-out natural-ratio set | about 0.065 | about 0.004 |

ROC AUC is about 0.846, identical before and after the correction: the ranking was always fine, only the probabilities were wrong.

## Pitfalls

- **Treating a high AUC as good probabilities.**
  AUC is blind to calibration; check a reliability diagram and log loss or Brier score.
- **Calibrating on training predictions.**
  The recalibrator then learns nothing about the real miscalibration; use cross-validation or a held-out set.
- **Isotonic regression on a few hundred rows.**
  It overfits into a jagged step function; use sigmoid scaling for small calibration sets.
- **Using resampled or class-weighted models as risk scores.**
  Apply the prior correction or recalibrate on natural-ratio data.
- **Calibrating once and forgetting.**
  Base rates drift (seasonality, new markets); monitor calibration in production and recalibrate ([Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md)).
- **Over-reading ECE.**
  It depends on the binning and is noisy in sparse bins; report the diagram with counts, and a proper score (log loss, Brier) alongside.
- **Calibrating on all data, then evaluating on the same data.**
  Keep the test set separate from both the model fit and the calibration fit.

## Flashcards

#flashcards/ds/ml

What does it mean for a classifier to be calibrated?
?
Among cases with predicted probability $p$, the fraction that are positive is $p$, for every $p$.

Define the expected calibration error.
?
The bin-size-weighted average of the absolute gap between mean predicted probability and observed positive rate across bins: $\sum_b (n_b/n)\,\lvert \bar y_b - \bar p_b\rvert$.

Name the three terms of the Murphy decomposition of the Brier score.
?
Reliability (miscalibration, lower is better), minus resolution (discrimination, higher is better), plus uncertainty (the base rate's variance $\bar o(1-\bar o)$).

Which way is Gaussian naive Bayes usually miscalibrated, and why?
?
Overconfident, with probabilities pushed to 0 and 1, because it treats correlated features as independent evidence.

Which way are random-forest probabilities usually miscalibrated?
?
Underconfident near 0 and 1, because averaging many trees rarely produces unanimous votes.

Platt scaling or isotonic regression for 500 calibration rows?
?
Platt (sigmoid) scaling: two parameters are stable on small data, while isotonic regression would overfit.

Why does recalibration not change ROC AUC?
?
Platt, isotonic and temperature scaling are monotone maps of the score, so they preserve the ranking (isotonic can create ties).

How do you calibrate an already-trained model without retraining it?
?
Wrap it in `FrozenEstimator` and fit `CalibratedClassifierCV` on a separate labeled calibration set.

A model is perfectly calibrated but has low resolution. What does that mean?
?
Its probabilities are honest but stay close to the base rate, so it barely distinguishes positives from negatives.

## Connections

- Before this: [Classification Metrics](08-Classification-Metrics.md), [Imbalanced Data](11-Imbalanced-Data.md) and [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- Related: [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md) for calibration of predictive distributions, and [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for why log loss is a proper scoring rule.
- In The-Quant-Prep: [Labeling, Triple Barrier and Meta-Labeling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/06-Labeling-Triple-Barrier-and-Meta-Labeling.md), where meta-label probabilities size positions and must be calibrated.
- In The-Distinguished-Engineer: [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md).
- Labs: [logistic regression notebooks](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/7_logistic_reg) and [naive Bayes notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/14_naive_bayes).

## Further reading

- Niculescu-Mizil and Caruana, "Predicting good probabilities with supervised learning", ICML (2005): which models are miscalibrated, and how Platt and isotonic fix them.
- Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods", in *Advances in Large Margin Classifiers* (1999).
- Zadrozny and Elkan, "Transforming classifier scores into accurate multiclass probability estimates", KDD (2002): isotonic calibration.
- Murphy, "A new vector partition of the probability score", *Journal of Applied Meteorology* 12(4) (1973): the Brier decomposition.
- Guo, Pleiss, Sun and Weinberger, "On calibration of modern neural networks", ICML (2017): overconfidence and temperature scaling.
- Naeini, Cooper and Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning", AAAI (2015): the ECE metric.
- [scikit-learn user guide: probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
