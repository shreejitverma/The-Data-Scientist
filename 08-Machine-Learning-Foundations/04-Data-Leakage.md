---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [train-validation-test-splits-and-cross-validation, the-machine-learning-problem-setup]
est_hours: 3
sources: [Kaufman Rosset Perlich and Stitelman - Leakage in data mining - formulation detection and avoidance - ACM TKDD 2012, Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 7.10.2, Kapoor and Narayanan - Leakage and the reproducibility crisis in machine-learning-based science - Patterns 2023, Ambroise and McLachlan - Selection bias in gene extraction on the basis of microarray gene-expression data - PNAS 2002, https://scikit-learn.org/stable/common_pitfalls.html]
---

# Data Leakage

Leakage is information in training or evaluation that will not be available when the model is used.
It makes offline scores look excellent and production performance disappoint, and it is the most common reason a model that "worked" fails.

## TL;DR

- Leakage is any path by which the evaluation sees information the deployed model will not have: the label itself, the future, the test rows, or a twin of a test row.
- Target leakage puts a consequence of the label into the features; train-test contamination lets the test rows shape preprocessing; temporal leakage trains on the future; duplicate leakage puts near-copies on both sides of the split.
- Fitting any data-dependent step (feature selection, target encoding, imputation, scaling, resampling) outside the cross-validation loop leaks; how much depends on how much the step learns from the labels.
- On pure noise, selecting 20 of 5,000 features before CV gives about 87 percent accuracy; doing it inside CV gives about the true 50 percent.
- Detection: a score that is too good, one feature that dominates importance, a large gap between random and grouped or time-based CV, and a feature whose timestamp is after the prediction time.

## Learning objectives

- Name the four main kinds of leakage and give a realistic example of each.
- Explain why every fitted preprocessing step belongs inside the cross-validation loop, and which steps leak the most.
- Build a pipeline that keeps feature selection and target encoding inside CV.
- Design splits that prevent group, duplicate and temporal leakage.
- Run a leakage checklist before trusting an offline score.

## Core concepts

### What counts as leakage

Kaufman and colleagues (2012) define leakage as the introduction of information about the target that will not be legitimately available at prediction time.
Two questions catch most of it:

1. **Availability**: at the moment the prediction is made in production, would this exact value exist?
2. **Independence**: did any row in the evaluation set influence the model, including its preprocessing and its hyperparameters?

```mermaid
flowchart TD
    A[Information reaching the model] --> B{Known at prediction time?}
    B -- no --> C[Target or temporal leakage]
    B -- yes --> D{Derived only from training rows?}
    D -- no --> E[Train-test contamination]
    D -- yes --> F{Test rows independent of training rows?}
    F -- no --> G[Group or duplicate leakage]
    F -- yes --> H[Legitimate]
```

### Target leakage

A feature is a consequence or a proxy of the label rather than a cause available beforehand.

| Domain | Leaky feature | Why it leaks |
| :--- | :--- | :--- |
| Churn | "Cancellation ticket opened", "retention offer sent" | Recorded after the customer decided to leave |
| Credit default | "Number of collection calls", "account charged off" | Collections start after missed payments |
| Medical diagnosis | "Took antibiotic X" | Prescribed because of the diagnosis |
| Fraud | "Chargeback amount" | Only exists once fraud is confirmed |
| Sales forecasting | Monthly total including the forecast day | The target is part of the aggregate |
| Images | Hospital-specific scanner marks | The scanner correlates with the patient population, not the disease |

The fix is to define a **prediction time** for every row and build every feature as of that moment.
A feature store or a point-in-time join (an "as-of" join) enforces this mechanically; see [The-Quant-Prep Point-in-Time Data and Survivorship](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/02-Point-in-Time-Data-and-Survivorship.md) for the same discipline in finance.

### Train-test contamination through preprocessing

Any step that is **fit** on data learns something from it.
If it is fit on all rows before splitting, the test rows have shaped the features.

| Step fit outside CV | What leaks | Typical inflation |
| :--- | :--- | :--- |
| Standard scaling, min-max scaling | Test means and variances | Usually negligible |
| Mean or median imputation | Test means | Small |
| PCA | Test covariance | Small to moderate |
| Feature selection using the label | Which features correlate with the test labels | Large, unbounded with many features |
| Target or impact encoding | Test labels, through category means | Large for high-cardinality categories |
| Oversampling (SMOTE, duplication) before splitting | Copies or interpolations of test rows in training | Large |
| Hyperparameter tuning on the test set | The test set itself | Grows with the number of trials |

The rule is simple and absolute: **every fitted step goes inside the pipeline, and the pipeline goes inside cross-validation.**
scikit-learn's `Pipeline` exists for this reason ([scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md)).

> [!tip] Intuition
> Feature selection on all rows is like a student who reads the exam, studies only those questions, and then reports their exam score as proof of general knowledge.

The classic statement is ESL section 7.10.2, "The wrong and right way to do cross-validation", and Ambroise and McLachlan (2002) showed the same error inflating published gene-expression classifiers.

### Temporal leakage

When the deployed model predicts the future, any evaluation that lets it train on rows after the test rows is optimistic.

- Shuffled k-fold on time-ordered data trains on tomorrow to predict today.
- Features computed with a centered or full-sample window (a rolling mean that includes future values, a z-score with the full-period mean) leak future information into every row.
- Labels that span a window (30-day churn, 5-day return) overlap the next rows' features; finance handles this with purging and embargo, see [The-Quant-Prep Time-Series Cross-Validation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md).

Use `TimeSeriesSplit` or a rolling-origin backtest ([Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md)), and compute features with trailing windows only.

### Group and duplicate leakage

Rows that share an entity (a patient, a customer, a device, a photo session) or are near-copies are not independent.
A random split puts the same entity on both sides, so the model can score by recognizing the entity instead of learning the pattern.

- Use `GroupKFold` or `StratifiedGroupKFold` with the entity ID as the group.
- Deduplicate exact and near-duplicate rows before splitting, or group them ([Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md)).
- For images and text, near-duplicates (resized copies, retweets, templated emails) are common and need perceptual or MinHash matching.

### The leakage checklist

Run this before trusting any offline score.

1. Write down the prediction time and confirm every feature's timestamp is before it.
2. List every fitted step and confirm each is inside the CV pipeline.
3. Compare a random split with a grouped split and a time-based split; a big gap means the random split leaks.
4. Look at feature importance: a single feature with outsized importance is a leakage suspect until proven otherwise.
5. Check whether a too-good score has a plausible mechanism; an AUC of 0.99 on a hard human problem is a bug until shown otherwise.
6. Search for IDs, timestamps, row numbers and file paths among the features; models exploit them.
7. Score the model on a later, untouched time period before launch.

> [!warning] Leakage in science, not just in industry
> Kapoor and Narayanan (2023) found leakage in hundreds of published ML-based scientific papers across 17 fields, most often from missing test sets, preprocessing on all data, and non-independence between train and test.

## Worked examples

All numbers below are computed in [code/data_leakage.py](code/data_leakage.py).

### Example 1: feature selection outside CV on pure noise

100 rows, 5,000 standard-normal features, labels from a coin flip: nothing is predictable.

- Wrong: select the 20 features with the highest ANOVA F-score using all 100 labels, then 5-fold cross-validate a logistic regression on those 20.
  Accuracy: about 0.87.
- Right: put `SelectKBest` inside the pipeline, so each fold selects on its own training rows.
  Accuracy: about 0.50, which is the truth.

With 5,000 candidates, some features correlate with any 100 labels by chance, and selecting on all labels guarantees the test folds share those chance correlations.

### Example 2: scaling outside CV

On the breast-cancer data, standardizing all rows before 5-fold CV and standardizing inside the pipeline both give accuracy about 0.98.
Scaling learns only means and variances, which barely differ between folds of 569 rows, so the leak is negligible here.
That is not a license: the habit of fitting outside CV is what later leaks through selection or encoding, so put every step in the pipeline.

### Example 3: target encoding outside CV

A categorical ID with 2,000 levels and 5,000 rows, with labels from a coin flip.

- Wrong: replace each ID with the mean label of all rows with that ID (the row's own label included), then cross-validate.
  ROC AUC: 0.837.
- Right: `TargetEncoder` inside the pipeline, which fits on the training fold and cross-fits within it.
  ROC AUC: about 0.49, chance level, which is the truth.

With 2.5 rows per level, each row's own label is a large part of its encoded value, so the encoding nearly copies the label.
[Feature Engineering](06-Feature-Engineering.md) shows how cross-fitting and smoothing make target encoding safe.

### Example 4: target leakage in a churn model

10,000 customers, 16.2 percent churn driven by usage and tenure.
A "closure ticket opened" flag is set for 90 percent of churners and 1 percent of stayers, but only after the decision to leave.

| Features | Test ROC AUC |
| :--- | :--- |
| Usage, tenure, closure ticket | about 0.97 |
| Usage, tenure | about 0.75 |

The 0.97 is unreachable in production, because the ticket does not exist when the retention team needs the score.
The honest model is the 0.75 one, and that is the number the business case must use.

### Example 5: duplicate leakage

600 customers, each appearing three times with tiny jitter, with a weak signal and noisy labels.
A 1-nearest-neighbor classifier scores about 0.98 with random 5-fold CV, because each test row's twin is in the training folds.
Grouping the folds by customer drops it to about 0.54, the honest score of a 1-nearest-neighbor model that must find one weak signal among ten features.
The best possible rule, the sign of the signal feature, would score about 0.65, so the grouped score is low because 1-NN is a weak learner here, not because of leakage.

### Example 6: temporal leakage

A random walk of 1,000 steps, predicted from the time index with a random forest.

- Shuffled 5-fold CV: $R^2$ above 0.99, because every test day sits between training days and the forest interpolates.
- `TimeSeriesSplit` (always train on the past, test on the next block): $R^2$ below -2, worse than predicting the test-block mean.

The model has learned nothing about the future; shuffled CV measured its ability to fill in gaps.

## Pitfalls

- **Calling `fit_transform` on the full dataset before `train_test_split`.**
  Split first, or better, put the step in a pipeline and cross-validate the pipeline.
- **Oversampling before splitting.**
  Duplicated or interpolated minority rows end up in both train and test; resample only inside the training fold ([Imbalanced Data](11-Imbalanced-Data.md)).
- **Feature engineering in a notebook, then modeling in another.**
  Aggregates computed on the full table (customer lifetime spend, category frequency) include the test period; compute them as of the prediction time.
- **Trusting a random split for grouped or temporal data.**
  Compare random, grouped and time-based CV; use the one that matches deployment.
- **Tuning on the test set through repeated peeking.**
  Every look at the test set and every change that follows it leaks; keep a final holdout that you score once ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
- **Leaky IDs and row order.**
  Sequential IDs, file names and timestamps often encode the label (later IDs are newer accounts, folder names encode the class); drop them or test whether the model uses them.
- **Leakage through the label definition.**
  If "churned" is defined using activity in the prediction window, features from that window leak; align feature and label windows explicitly.

## Flashcards

#flashcards/ds/ml

Define data leakage.
?
Information available during training or evaluation that will not be available, or not independent, when the model makes real predictions.
It inflates offline scores and fails in production.

Name four kinds of leakage.
?
Target leakage (features caused by the label), train-test contamination (preprocessing fit on test rows), temporal leakage (training on the future), and group or duplicate leakage (the same entity on both sides of the split).

Which preprocessing steps leak the most when fit outside cross-validation?
?
Steps that use the label: supervised feature selection and target encoding, plus resampling before the split.
Unsupervised scaling usually leaks only a little.

On 100 rows of pure noise with 5,000 features, what does selecting 20 features before CV do?
?
It produced about 87 percent CV accuracy in the worked example, versus about the true 50 percent when selection happens inside each fold.

How do you prevent target leakage systematically?
?
Fix a prediction time for each row and build every feature as of that time, with point-in-time joins.

Why does shuffled k-fold overstate performance on a random walk?
?
Test points sit between training points, so the model interpolates neighbors in time rather than forecasting the future.

A random split scores far higher than a GroupKFold split. What do you conclude?
?
Rows of the same group share information, and the random split is leaking; report the grouped score.

Name three warning signs of leakage.
?
A score that is implausibly high for the problem, one feature dominating importance, and a large gap between random and grouped or time-based validation.

## Connections

- Before this: [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) and [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md).
- Next: [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) to make leakage-proof preprocessing the default, [Feature Engineering](06-Feature-Engineering.md) for safe target encoding, and [Feature Selection](07-Feature-Selection.md).
- Used in: [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md), [Case Study: Churn Prediction](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md) and [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md).
- In The-Quant-Prep: [Time-Series Cross-Validation: Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) for overlapping labels, [Point-in-Time Data and Survivorship](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/02-Point-in-Time-Data-and-Survivorship.md) for as-of data, and [Backtesting Methodology and Pitfalls](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/07-Backtesting-Methodology-and-Pitfalls.md) for look-ahead bias in trading research.
- In The-Distinguished-Engineer: [Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) for point-in-time correct feature serving.
- Labs: [Supervised Learning with scikit-learn: preprocessing and pipelines](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn/Preprocessing_and_pipelines.py) and [K-fold cross-validation notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/12_KFold_Cross_Validation).

## Further reading

- Kaufman, Rosset, Perlich and Stitelman, "Leakage in data mining: formulation, detection, and avoidance", *ACM Transactions on Knowledge Discovery from Data* 6(4) (2012): the standard taxonomy, with competition case studies.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., section 7.10.2: the wrong and right way to do cross-validation.
- Kapoor and Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 4(9) (2023): a survey of leakage across published science, with a model-info-sheet checklist.
- Ambroise and McLachlan, "Selection bias in gene extraction on the basis of microarray gene-expression data", *PNAS* 99(10) (2002).
- [scikit-learn user guide: common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).
