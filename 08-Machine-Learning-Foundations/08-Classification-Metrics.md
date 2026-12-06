---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup, train-validation-test-splits-and-cross-validation]
est_hours: 3
sources: [Provost and Fawcett - Data Science for Business ch 7 and 8, Fawcett - An introduction to ROC analysis - Pattern Recognition Letters 2006, Saito and Rehmsmeier - The precision-recall plot is more informative than the ROC plot on imbalanced datasets - PLOS ONE 2015, Elkan - The foundations of cost-sensitive learning - IJCAI 2001, https://scikit-learn.org/stable/modules/model_evaluation.html]
---

# Classification Metrics

A classifier is only as good as the metric you judge it by.
Pick the metric from the decision the model supports, not from habit.

## TL;DR

- Every threshold metric comes from the confusion matrix: precision $= TP/(TP+FP)$ asks "when I flag, am I right?", recall $= TP/(TP+FN)$ asks "of the real positives, how many did I catch?".
- Accuracy misleads under class imbalance: with 2 percent positives, predicting "negative" always scores 98 percent.
- ROC AUC is the probability that a random positive is scored above a random negative; it ignores the threshold and the class ratio.
- PR AUC (average precision) moves with the positive rate and is the better summary when positives are rare and you care about the flagged list.
- Log loss and the Brier score judge the probabilities themselves; use them when the scores will be read as probabilities.
- Choose the operating threshold from costs: for a calibrated model, flag when $p > c_{FP}/(c_{FP}+c_{FN})$, not at 0.5.

## Learning objectives

- Build a confusion matrix and derive precision, recall, specificity, F1 and accuracy from it.
- Explain what ROC AUC and PR AUC measure and when each is the right summary.
- Compute ROC AUC by hand as a pairwise ranking probability.
- Choose a decision threshold from misclassification costs.
- Pick a metric for a new problem and defend the choice to a stakeholder.

## Core concepts

### The confusion matrix

A binary classifier with a threshold sorts every case into one of four cells.

|  | Predicted positive | Predicted negative |
| :--- | :--- | :--- |
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

Every threshold metric is a ratio of these four counts:

| Metric | Formula | Question it answers |
| :--- | :--- | :--- |
| Accuracy | $\frac{TP+TN}{TP+FP+FN+TN}$ | What fraction of all calls are right? |
| Precision (PPV) | $\frac{TP}{TP+FP}$ | When the model flags, how often is it right? |
| Recall (sensitivity, TPR) | $\frac{TP}{TP+FN}$ | Of the real positives, how many are flagged? |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | Of the real negatives, how many are cleared? |
| False positive rate | $\frac{FP}{FP+TN} = 1 - \text{specificity}$ | How often is a negative wrongly flagged? |
| F1 | $\frac{2 \cdot P \cdot R}{P + R}$ | Harmonic mean of precision and recall |

> [!tip] Intuition
> Precision is about the people you bother; recall is about the people you miss.
> A spam filter needs high precision (never bin a real email); a cancer screen needs high recall (never miss a tumor), and a second test fixes its false alarms.

F1 is the harmonic mean, so it is dragged toward the weaker of the two.
The general $F_\beta = (1+\beta^2)\frac{PR}{\beta^2 P + R}$ weights recall $\beta$ times as much as precision.

### Threshold-free metrics: ROC and PR curves

Most classifiers output a score; the threshold turns it into a decision.
Sweeping the threshold from high to low traces a curve:

- The **ROC curve** plots TPR (recall) against FPR.
  A random scorer lies on the diagonal; a perfect one hugs the top-left corner.
- The **precision-recall curve** plots precision against recall.
  A random scorer is a flat line at the positive rate $\pi$.

The area under the ROC curve has a clean meaning:

$$
\text{ROC AUC} = P(s(X^+) > s(X^-)),
$$

the probability that a randomly chosen positive gets a higher score than a randomly chosen negative, with ties counting one half.
It is the Mann-Whitney $U$ statistic divided by $n_+ n_-$.
Because it compares positives only with negatives, it does not change when you add more negatives; that invariance is a strength for comparing rankers and a weakness when positives are rare.

Average precision (AP, the usual estimate of PR AUC) averages precision at each recall level reached by a true positive.
Its baseline is $\pi$, not 0.5, so a PR AUC of 0.31 at $\pi \approx 0.05$ is about six times better than random while the matching ROC AUC of 0.84 sounds merely good.

![ROC and precision-recall curves for the same model on data with 5 percent positives](assets/roc-vs-pr-imbalanced.png)

> [!warning] ROC AUC can flatter a model on rare-event data
> With 1 positive in 1,000, an FPR of 1 percent means 10 false alarms per true catch.
> The ROC curve barely moves; the PR curve shows the collapse in precision.

### Probabilistic metrics

When the scores will be used as probabilities (pricing, expected value, risk), measure the probabilities directly:

$$
\text{Log loss} = -\frac{1}{n}\sum_i \left[y_i \log p_i + (1-y_i)\log(1-p_i)\right], \qquad
\text{Brier} = \frac{1}{n}\sum_i (p_i - y_i)^2 .
$$

Both are proper scoring rules: they are minimized in expectation by reporting the true probability.
Log loss punishes confident mistakes without limit; Brier is bounded and easier to explain.
A model can have a high AUC and poor log loss if its ranking is right but its probabilities are miscalibrated; see [Probability Calibration](12-Probability-Calibration.md).

### Choosing the threshold from costs

Let a false positive cost $c_{FP}$ and a false negative cost $c_{FN}$.
For a case with true probability $p$, flagging costs $c_{FP}(1-p)$ in expectation and not flagging costs $c_{FN}\,p$.
Flag when the second exceeds the first:

$$
p > t^* = \frac{c_{FP}}{c_{FP} + c_{FN}} .
$$

With a miss ten times as costly as a false alarm, $t^* = 1/11 \approx 0.09$.
This rule assumes the model's $p$ is calibrated; with an uncalibrated model, choose the threshold empirically on a validation set, or calibrate first.

### Multiclass metrics

For $K$ classes, compute per-class precision and recall one-versus-rest, then average:

- **Macro**: unweighted mean over classes; every class counts equally, so rare classes matter.
- **Weighted**: mean weighted by class support; close to accuracy-like behavior.
- **Micro**: pool all TP, FP and FN first; for single-label problems micro-F1 equals accuracy.

Multiclass log loss generalizes directly; multiclass ROC AUC is usually reported one-versus-rest, macro-averaged.

### Picking a metric

```mermaid
flowchart TD
    A[What does the model's output drive?] --> B{A ranked list or top-k queue?}
    B -- yes --> C[Precision at k, recall at k, PR AUC]
    B -- no --> D{Scores used as probabilities?}
    D -- yes --> E[Log loss or Brier, plus a calibration plot]
    D -- no --> F{Known costs for each error type?}
    F -- yes --> G[Expected cost at the cost-optimal threshold]
    F -- no --> H{Positives rare, under 10 percent?}
    H -- yes --> I[PR AUC, then precision and recall at the chosen threshold]
    H -- no --> J[ROC AUC for ranking, F1 or balanced accuracy at the threshold]
```

Report one primary metric that matches the decision, and a few guardrail metrics that catch obvious failure (for example, recall must not fall below a floor).

## Worked examples

All numbers below are computed in [code/classification_metrics.py](code/classification_metrics.py).

### Example 1: accuracy hides a weak fraud model

A fraud screen reviews 1,000 transactions, 20 of them fraudulent.
The model flags 50 and catches 15 of the 20 frauds.

- $TP = 15$, $FN = 5$, $FP = 50 - 15 = 35$, $TN = 1000 - 15 - 5 - 35 = 945$.
- Precision $= 15/50 = 0.30$: seven of every ten flags are false alarms.
- Recall $= 15/20 = 0.75$.
- $F_1 = 2(0.30)(0.75)/(1.05) \approx 0.429$.
- Accuracy $= (15 + 945)/1000 = 0.96$, which is worse than the 0.98 earned by never flagging anything.

Accuracy says the model is worse than useless; precision and recall say it catches three quarters of fraud at the price of 50 manual reviews, 35 of them false alarms, which may be an excellent trade.

### Example 2: ROC AUC by counting pairs

Scores for three positives are 0.9, 0.6 and 0.4; for four negatives 0.7, 0.3, 0.2 and 0.1.
There are $3 \times 4 = 12$ positive-negative pairs.

- 0.9 beats all four negatives: 4 wins.
- 0.6 beats 0.3, 0.2 and 0.1 but loses to 0.7: 3 wins.
- 0.4 beats 0.3, 0.2 and 0.1: 3 wins.

$\text{AUC} = 10/12 \approx 0.833$, matching `roc_auc_score`.

### Example 3: the cost-optimal threshold

A logistic regression is fit on 20,000 cases with about 5 percent positives, drawn from a true logistic model so the fitted probabilities are calibrated.
A further 10,000 cases form a validation set for choosing the threshold, and the last 10,000 are a test set scored once.
On the test set it scores ROC AUC about 0.84, PR AUC about 0.31 and log loss about 0.16.
A missed positive costs 10 and a false alarm costs 1.

- Theory says flag when $p > 1/11 \approx 0.091$.
- Sweeping thresholds from 0.01 to 0.99 on the validation set, the cheapest is 0.10, right next to the theory value.
- On the test set, expected cost at the default 0.5 is about 5,000; at 0.09 it is about 3,300; at the validation-tuned 0.10 it is about 3,200.
- Moving the threshold from 0.5 to the validation-tuned value cuts the test cost by about 36 percent with the same model.
- The validation-tuned threshold costs within 3 percent of the best threshold found by peeking at the test set, so the honest choice gives up almost nothing.

The model did not change; the decision rule did.

## Pitfalls

- **Reporting accuracy on imbalanced data.**
  Always compare against the majority-class baseline, and lead with precision, recall or PR AUC.
- **Using 0.5 as the threshold by default.**
  0.5 is optimal only when errors cost the same and the model is calibrated; derive the threshold from costs or capacity (for example, "the review team can check 200 cases a day").
- **Tuning the threshold on the test set.**
  The threshold is a hyperparameter: choose it on validation data or in cross-validation, then report the test metric once.
- **Comparing PR AUC across datasets with different positive rates.**
  Its baseline is the positive rate, so normalize by it or compare on the same data.
- **Treating a high ROC AUC as good probabilities.**
  AUC is invariant to any monotone transform of the scores; check log loss and a reliability plot before using scores as probabilities.
- **Macro-averaging when one tiny class is noise.**
  A class with 5 examples can swing the macro-F1; report per-class metrics alongside the average.
- **Averaging F1 across cross-validation folds with very few positives.**
  Pool the out-of-fold predictions and compute the metric once, or the estimate is biased and noisy.

## Flashcards

#flashcards/ds/ml

Define precision and recall in words.
?
Precision: of the cases the model flags, the fraction that are truly positive.
Recall: of the truly positive cases, the fraction the model flags.

Why is accuracy a poor metric when 2 percent of cases are positive?
?
Always predicting negative already scores 98 percent while catching nothing.
Compare against the majority baseline and use precision, recall or PR AUC.

What probability does ROC AUC equal?
?
The probability that a randomly chosen positive is scored higher than a randomly chosen negative, with ties counted as one half.

What is the baseline (random-classifier) value of PR AUC?
?
The positive rate of the data, not 0.5.

Derive the cost-optimal threshold for a calibrated classifier.
?
Flagging costs $c_{FP}(1-p)$ and not flagging costs $c_{FN} p$, so flag when $p > c_{FP}/(c_{FP}+c_{FN})$.
With a miss ten times as costly, the threshold is $1/11 \approx 0.09$.

When should you prefer log loss or the Brier score over AUC?
?
When the scores are used as probabilities, for pricing, expected value or risk.
AUC only measures ranking and ignores calibration.

Why is F1 the harmonic rather than the arithmetic mean of precision and recall?
?
The harmonic mean is dominated by the smaller value, so a model cannot hide terrible recall behind high precision.

Micro, macro and weighted averaging: which treats every class equally?
?
Macro averaging: it is the unweighted mean of per-class metrics, so rare classes count as much as common ones.

## Connections

- Before this: [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) and [Train, Validation and Test Splits](03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Probability Calibration](12-Probability-Calibration.md) for trustworthy probabilities, [Imbalanced Data](11-Imbalanced-Data.md) for resampling and class weights, and [Regression Metrics](09-Regression-Metrics.md) for continuous targets.
- Used in: [Experiment metrics](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md) and [ML interview questions](../18-Interview-Playbook/03-Machine-Learning-Interview-Questions.md).
- In The-Quant-Prep: [why hit rate is not the objective](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) when the payoff of each prediction differs.
- Labs: [precision and recall notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/12_precision_recall) and [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn).

## Further reading

- Provost and Fawcett, *Data Science for Business*, chapters 7 and 8: expected-value framing of classifier evaluation.
- Fawcett, "An introduction to ROC analysis", *Pattern Recognition Letters* 27 (2006): the standard reference on ROC curves.
- Saito and Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets", *PLOS ONE* (2015).
- Elkan, "The foundations of cost-sensitive learning", IJCAI (2001): the threshold derivation and its generalizations.
- [scikit-learn user guide: metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html).
