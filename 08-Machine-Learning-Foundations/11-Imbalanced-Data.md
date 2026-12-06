---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [classification-metrics, train-validation-test-splits-and-cross-validation, data-leakage]
est_hours: 3
sources: [He and Garcia - Learning from imbalanced data - IEEE TKDE 2009, Chawla Bowyer Hall and Kegelmeyer - SMOTE - synthetic minority over-sampling technique - JAIR 2002, Elkan - The foundations of cost-sensitive learning - IJCAI 2001, Dal Pozzolo Caelen Johnson and Bontempi - Calibrating probability with undersampling for unbalanced classification - IEEE SSCI 2015, Lin Goyal Girshick He and Dollar - Focal loss for dense object detection - ICCV 2017, van den Goorbergh et al - The harm of class imbalance corrections for risk prediction models - JAMIA 2022, https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html]
---

# Imbalanced Data

When positives are rare (fraud, churn, defects, disease), the default habits of classification quietly fail: accuracy looks great, the default threshold flags almost nothing, and resampling tricks change less than they appear to.
The fix is mostly about evaluation and the decision threshold, not about rebalancing the data.

## TL;DR

- Imbalance hurts through three channels: misleading metrics (accuracy), a default 0.5 threshold that is wrong for rare classes, and too few positive examples to learn from.
- Class weights, random oversampling, undersampling and SMOTE all shift the model's scores toward the minority class; for a well-specified model they barely change the ranking (ROC AUC, PR AUC).
- Most of their apparent benefit at threshold 0.5 is just threshold moving: tune the threshold on validation data and the plain model matches them.
- Rebalancing destroys calibration: probabilities from a model trained on 50/50 data are inflated roughly tenfold for a 3 percent problem; correct them with the prior-shift formula or recalibrate.
- Evaluate with PR AUC, precision and recall at the operating threshold, or expected cost; resample only inside training folds.
- Real gains for rare classes come from more positive data, better features and flexible models, not from rebalancing.

## Learning objectives

- Explain why class imbalance makes accuracy and the 0.5 threshold misleading.
- Apply class weights, random over- and undersampling, and SMOTE, and predict their effect on ranking, threshold metrics and calibration.
- Choose a decision threshold on validation data to meet a precision, recall or cost target.
- Correct probabilities after undersampling with the prior-shift formula.
- Design a leakage-free evaluation for an imbalanced problem.

## Core concepts

### Why imbalance hurts

| Channel | What happens | Fix |
| :--- | :--- | :--- |
| Metric | Accuracy rewards predicting the majority class | Precision, recall, PR AUC, expected cost ([Classification Metrics](08-Classification-Metrics.md)) |
| Threshold | A calibrated model rarely outputs $p > 0.5$ for a rare class, so almost nothing is flagged | Move the threshold to $c_{FP}/(c_{FP}+c_{FN})$ or to a capacity or recall target |
| Information | 300 positives cannot support a complex decision boundary, whatever the negative count | More positive data, simpler models, strong regularization, better features |
| Optimization | Some learners (unregularized trees, neural nets with tiny batches) can ignore a rare class | Class weights, focal loss, stratified batches |

The first two are fixable without touching the training data; only the last two are genuinely about learning.

> [!tip] Intuition
> A calibrated fraud model saying "12 percent" is not wrong for staying below 0.5; it is telling you the case is four times riskier than average.
> Whether to act on 12 percent is a business decision, set by the threshold.

### Class weights

Weighting each class by $w_c$ multiplies its contribution to the loss.
`class_weight="balanced"` uses

$$
w_c = \frac{n}{K \, n_c},
$$

so with 980 negatives and 20 positives the weights are 0.51 and 25: every positive counts as 49 negatives.
In expectation, weighting is equivalent to resampling, without duplicating rows or discarding data, and it is supported by almost every scikit-learn classifier and gradient-boosting library (`scale_pos_weight` in XGBoost and LightGBM).

### Resampling

| Method | What it does | Downside |
| :--- | :--- | :--- |
| Random oversampling | Duplicates minority rows until the classes balance | Exact duplicates encourage overfitting in flexible models |
| Random undersampling | Discards majority rows | Throws away information; noisier estimates |
| SMOTE | Creates synthetic minority points on line segments between a minority point and one of its $k$ minority neighbors | Can create points in majority regions; meaningless for categorical features without variants; no gain for strong learners in many benchmarks |
| Hybrids (SMOTE + Tomek links, ENN) | Oversample, then clean overlapping points | More knobs, same basic trade-off |

SMOTE (Chawla et al., 2002) generates, for a minority point $x_i$ and a random minority neighbor $x_{nn}$,

$$
x_{\text{new}} = x_i + \lambda\,(x_{nn} - x_i), \qquad \lambda \sim U(0, 1).
$$

The `imbalanced-learn` library implements these with a `Pipeline` that resamples only during `fit`; it is not installed in this vault's environment, so the example file implements random resampling and a minimal SMOTE in NumPy.

```python
from imblearn.over_sampling import SMOTE  # not executed here: imbalanced-learn is not installed
from imblearn.pipeline import make_pipeline as make_imb_pipeline

pipe = make_imb_pipeline(StandardScaler(), SMOTE(random_state=0), LogisticRegression())
cross_val_score(
    pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="average_precision"
)
```

> [!warning] Resample inside the training fold only
> Oversampling before the split copies minority rows into both training and test sets, so the test set contains near-twins of training points.
> Always split first, then resample the training part, or use a pipeline that resamples inside `fit` ([Data Leakage](04-Data-Leakage.md)).

### Threshold moving

A model that ranks well can be tuned to any precision-recall trade-off by choosing the threshold.

```mermaid
flowchart TD
    A[Fit on the natural class ratio] --> B[Score a validation set]
    B --> C{What constrains the decision?}
    C -- known costs --> D[Threshold minimizing expected cost]
    C -- review capacity --> E[Threshold giving the top k cases per day]
    C -- recall floor --> F[Highest threshold with recall at or above target]
    C -- no constraint --> G[Threshold maximizing F1 or F-beta]
    D --> H[Report test metrics at that threshold once]
    E --> H
    F --> H
    G --> H
```

`TunedThresholdClassifierCV` in scikit-learn tunes the threshold by cross-validation for a chosen scorer; `FixedThresholdClassifier` applies a chosen one.

### Rebalancing and calibration

Training on a rebalanced sample changes the class prior the model learns, so its probabilities describe the rebalanced world.
If undersampling keeps a fraction $\beta$ of negatives, the model's probability $p_s$ relates to the true probability $p$ by (Dal Pozzolo et al., 2015)

$$
p = \frac{\beta\, p_s}{\beta\, p_s - p_s + 1}.
$$

For class weights and oversampling the same correction applies with $\beta$ replaced by the inverse of the positive-class weight ratio.
Alternatively, recalibrate on an untouched validation set ([Probability Calibration](12-Probability-Calibration.md)).
van den Goorbergh and colleagues (2022) show that in clinical risk models, imbalance corrections worsened calibration without improving discrimination, and recommend against them when probabilities are used.

### Focal loss

For deep networks, focal loss (Lin et al., 2017) multiplies the cross-entropy by $(1 - p_t)^\gamma$, down-weighting easy, well-classified examples so that training concentrates on hard ones, which are often the rare class.
It is standard in dense object detection; see [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md).

### Evaluation checklist for imbalanced problems

1. Use stratified splits and stratified CV ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
2. Report PR AUC and the positive rate together, and precision and recall at the operating threshold.
3. Pool out-of-fold predictions before computing metrics if folds contain few positives.
4. Choose the threshold on validation data, never on the test set.
5. Report how many positives the test set contains; with 50 positives, recall has a standard error of up to 7 points.

## Worked examples

All numbers below are computed in [code/imbalanced_data.py](code/imbalanced_data.py).

### Example 1: balanced class weights

With 980 negatives and 20 positives, `compute_class_weight("balanced")` gives $1000/(2\times980) = 0.5102$ and $1000/(2\times20) = 25.0$.

### Example 2: what rebalancing really changes

60,000 rows from a true logistic model with 8 features, split 50/25/25 into training, validation and test; the training set has 897 positives (2.99 percent).
All models are logistic regressions.
Metrics of fitted models are quoted to two decimals; the baseline's precision, recall and F1 rest on a few dozen flagged cases or a tuned threshold, so they are asserted only within 0.03 and quoted with "about".

| Method | Threshold | ROC AUC | PR AUC | Precision | Recall | F1 | Mean predicted $p$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline | 0.50 | 0.86 | 0.26 | about 0.7 | about 0.04 | about 0.08 | 0.03 |
| Baseline | about 0.16 (tuned) | 0.86 | 0.26 | about 0.29 | about 0.35 | about 0.31 | 0.03 |
| Class weight balanced | 0.50 | 0.86 | 0.26 | 0.09 | 0.78 | 0.17 | 0.31 |
| Random oversampling | 0.50 | 0.86 | 0.26 | 0.09 | 0.78 | 0.17 | 0.31 |
| Random undersampling | 0.50 | 0.86 | 0.26 | 0.09 | 0.77 | 0.16 | 0.32 |
| SMOTE | 0.50 | 0.86 | 0.26 | 0.10 | 0.77 | 0.17 | 0.30 |

What the table shows:

- **Ranking is unchanged.**
  ROC AUC and PR AUC move by less than 0.002: every method orders the cases almost identically.
- **Rebalancing is threshold moving in disguise.**
  At 0.5 the rebalanced models flag far more cases (recall about 0.77, precision about 0.09), which looks like an improvement in F1 from about 0.08 to about 0.17.
  But the baseline with a threshold tuned for F1 on the validation set reaches about 0.31, beating all of them at 0.5.
- **Tuned thresholds bring everything back together.**
  With their own validation-tuned thresholds (between 0.8 and 0.9), the rebalanced models score test F1 of about 0.32, within noise of the tuned baseline.
- **Calibration is destroyed.**
  The base rate of positives is about 3 percent, but the rebalanced models predict an average of 30 to 32 percent, and their Brier score is about 0.15 against the baseline's 0.025.

### Example 3: repairing undersampled probabilities

Undersampling kept a fraction $\beta = 0.0308$ of the negatives (897 of 29,103).
Applying $p = \beta p_s / (\beta p_s - p_s + 1)$ to the undersampled model's scores brings the mean prediction from about 0.32 back to about 0.03 and the Brier score back to about 0.025, the same as the baseline, with ROC AUC unchanged.

## Pitfalls

- **Reporting accuracy or ROC AUC alone.**
  Report PR AUC with the base rate, and precision and recall at the threshold you will use.
- **Resampling before splitting or before cross-validation.**
  Test folds then contain copies or interpolations of training rows; resample inside the training fold only.
- **Comparing a rebalanced model at 0.5 with a baseline at 0.5.**
  That compares thresholds, not models; tune each threshold on validation data before comparing.
- **Using rebalanced probabilities as risks.**
  They are inflated; apply the prior correction or recalibrate on data with the natural class ratio.
- **SMOTE on categorical or one-hot features.**
  Interpolating between categories creates impossible rows; use SMOTE-NC or class weights instead.
- **Tuning the threshold on the test set.**
  The threshold is a hyperparameter; choose it on validation data and score the test set once.
- **Ignoring the absolute number of positives.**
  With a few dozen positives, every metric has wide uncertainty; collect more labels or report intervals.

## Flashcards

#flashcards/ds/ml

What three problems does class imbalance cause?
?
Misleading metrics such as accuracy, a default 0.5 threshold that flags almost nothing, and too few positive examples to learn a complex boundary.

What weights does `class_weight="balanced"` assign?
?
$w_c = n/(K n_c)$; for 980 negatives and 20 positives, 0.51 and 25.

Do class weights or resampling usually improve ROC AUC for a well-specified logistic regression?
?
No.
They shift scores toward the minority class but barely change the ranking, so ROC AUC and PR AUC stay almost the same.

Why does a rebalanced model look better at threshold 0.5?
?
Rebalancing raises all scores, which is equivalent to lowering the threshold.
A tuned threshold on the original model achieves the same trade-off.

How does SMOTE create a synthetic example?
?
It picks a minority point and one of its k nearest minority neighbors and places a new point at a random position on the segment between them.

What happens to predicted probabilities after training on a 50/50 undersample of a 3 percent problem?
?
They are inflated about tenfold on average, so the model is badly miscalibrated.
Correct with $p = \beta p_s/(\beta p_s - p_s + 1)$ or recalibrate.

Where must resampling happen in a cross-validation workflow?
?
Inside each training fold only, after the split, typically in an imbalanced-learn pipeline, so test folds never contain synthetic or duplicated training rows.

What does focal loss do?
?
It multiplies cross-entropy by $(1-p_t)^\gamma$, down-weighting easy examples so training focuses on hard ones.

## Connections

- Before this: [Classification Metrics](08-Classification-Metrics.md), [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) and [Data Leakage](04-Data-Leakage.md).
- Next: [Probability Calibration](12-Probability-Calibration.md) for repairing probabilities, and [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for when positives are too rare to label.
- Used in: [Case Study: Churn Prediction](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md), [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) and [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).
- In The-Quant-Prep: [Labeling, Triple Barrier and Meta-Labeling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/06-Labeling-Triple-Barrier-and-Meta-Labeling.md), where rare trade signals and sample weights raise the same issues.
- Labs: [imbalanced classes notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/14_imbalanced), [precision and recall notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/12_precision_recall) and [churn prediction notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/11_chrun_prediction).

## Further reading

- He and Garcia, "Learning from imbalanced data", *IEEE Transactions on Knowledge and Data Engineering* 21(9) (2009): the standard survey.
- Chawla, Bowyer, Hall and Kegelmeyer, "SMOTE: synthetic minority over-sampling technique", *Journal of Artificial Intelligence Research* 16 (2002).
- Elkan, "The foundations of cost-sensitive learning", IJCAI (2001): why rebalancing and threshold moving are equivalent for a calibrated model.
- Dal Pozzolo, Caelen, Johnson and Bontempi, "Calibrating probability with undersampling for unbalanced classification", IEEE Symposium Series on Computational Intelligence (2015).
- van den Goorbergh, van Smeden, Timmerman and Van Calster, "The harm of class imbalance corrections for risk prediction models", *Journal of the American Medical Informatics Association* 29(9) (2022).
- Lin, Goyal, Girshick, He and Dollar, "Focal loss for dense object detection", ICCV (2017).
- [scikit-learn: compute_class_weight](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html) and [imbalanced-learn documentation](https://imbalanced-learn.org/stable/).
