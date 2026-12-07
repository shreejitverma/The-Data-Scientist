---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup, bias-variance-overfitting-and-regularization]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 7, Varma and Simon - Bias in error estimation when using cross-validation for model selection - BMC Bioinformatics 2006, Cawley and Talbot - On over-fitting in model selection and subsequent selection bias in performance evaluation - JMLR 2010, Roberts et al - Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure - Ecography 2017, Bates Hastie and Tibshirani - Cross-validation - what does it estimate and how well does it do it - JASA 2024, https://scikit-learn.org/stable/modules/cross_validation.html]
---

# Train, Validation and Test Splits and Cross-Validation

An evaluation is only as honest as the split behind it.
The split must imitate how the model will meet new data in deployment: new rows, new customers, next month, or a new region.

## TL;DR

- Use three roles: training data fits parameters, validation data (or cross-validation) chooses hyperparameters and models, and a test set is scored once at the end.
- A single holdout score is noisy; k-fold cross-validation averages over $k$ splits and uses every row for both fitting and evaluation.
- Stratify classification folds so each has the class ratio; group folds by entity when rows share a customer, patient or session; split by time when the model will forecast.
- The best cross-validated score after tuning is optimistically biased; nested cross-validation (tuning inside each outer fold) gives an honest estimate of the whole procedure.
- Spatial and other autocorrelated data need blocked folds, or CV measures interpolation instead of generalization to new places.

## Learning objectives

- Assign train, validation and test roles and explain why the test set is used once.
- Choose among holdout, k-fold, stratified, group, time-series and spatial splits from how the model will be deployed.
- Quantify the variance of a holdout estimate and the optimism of non-nested CV.
- Implement nested cross-validation with scikit-learn.
- Recognize when a random split silently measures the wrong thing.

## Core concepts

### Three roles for data

| Role | Used for | Touched |
| :--- | :--- | :--- |
| Training set | Fitting parameters (weights, splits, encodings) | Every fit |
| Validation set or CV folds | Choosing hyperparameters, features, models, thresholds, early-stopping rounds | Many times |
| Test set | Reporting the final, unbiased estimate | Once |

Every time a decision is made by looking at a score, that score's data stops being unbiased.
The validation score is spent on choices; the test score is the only one left for the report.

> [!warning] Common mistake
> Iterating on the test set: score, tweak, score again.
> After 20 rounds the test set is a validation set, and you have no honest estimate left.
> If you must iterate, carve a fresh holdout or use nested CV.

### Holdout and k-fold cross-validation

A **holdout** split (say 80/20) is simple and is the right choice for very large datasets or expensive models, but its score depends on which rows landed in the test set.
**k-fold cross-validation** splits the data into $k$ folds, trains on $k-1$ and scores the remaining one, $k$ times:

$$
\widehat{\text{CV}}_k = \frac{1}{k}\sum_{j=1}^{k} \text{Score}\big(\hat f^{(-j)}, \text{fold}_j\big).
$$

- $k = 5$ or $10$ is the usual compromise: each model trains on 80 to 90 percent of the data, so the estimate is slightly pessimistic for the final model trained on all of it.
- Leave-one-out ($k = n$) is nearly unbiased but has high variance and is expensive, except for models with closed-form shortcuts (ridge, k-NN).
- Repeated k-fold reshuffles and averages, which lowers the variance of the estimate.
- The fold scores are not independent (training sets overlap), so the standard deviation across folds understates the uncertainty; Bates, Hastie and Tibshirani (2024) give a nested scheme for valid intervals.

After choosing a model by CV, refit it on all training data before the final test.

### Stratified, group and time-series splits

```mermaid
flowchart TD
    A[How will the model meet new data?] --> B{Future time periods?}
    B -- yes --> C[TimeSeriesSplit or rolling-origin backtest]
    B -- no --> D{New entities: customers, patients, stores?}
    D -- yes --> E[GroupKFold, or StratifiedGroupKFold]
    D -- no --> F{New locations?}
    F -- yes --> G[Spatial block CV: GroupKFold on blocks]
    F -- no --> H{Classification?}
    H -- yes --> I[StratifiedKFold]
    H -- no --> J[KFold with shuffle]
```

| Splitter | Guarantees | Use when |
| :--- | :--- | :--- |
| `KFold(shuffle=True)` | Random, equal-size folds | i.i.d. rows, regression |
| `StratifiedKFold` | Each fold has the overall class ratio | Classification, especially with rare classes |
| `GroupKFold` | No group appears in both train and test | Repeated measures per entity |
| `StratifiedGroupKFold` | Groups kept together, class ratio approximately kept | Both of the above |
| `TimeSeriesSplit` | Training rows always precede test rows; optional `gap` | Forecasting, any temporal deployment |
| `GroupKFold` on spatial blocks | Test regions are spatially separated from training | Geospatial data, sensors, satellite images |

Time series need more than ordering when labels span a window: rows near the boundary must be purged, and an embargo added after the test block.
That machinery is derived in [The-Quant-Prep Time-Series Cross-Validation: Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md); `TimeSeriesSplit(gap=...)` is the simple version.
Forecast backtesting designs are in [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).

> [!tip] Intuition
> The question a split answers is "how well does the model do on data that differs from training in the way deployment data will differ?"
> If deployment brings new customers, the test must contain customers the model has never seen.

### Nested cross-validation

Tuning picks the configuration with the best CV score.
That maximum is biased upward: among many noisy scores, the largest is partly luck (the winner's curse).
**Nested CV** wraps the whole tuning procedure in an outer loop:

```mermaid
flowchart LR
    A[Outer fold j: hold out test fold] --> B[Inner CV on the remaining folds]
    B --> C[Pick best hyperparameters]
    C --> D[Refit on all outer-training rows]
    D --> E[Score once on outer test fold j]
    E --> F[Average over outer folds]
```

- The outer score estimates the performance of "tune by inner CV, then fit", which is what you will deploy.
- It does not produce one model; it evaluates a procedure.
  Fit the final model by running the inner search on all data.
- Cost is $k_{\text{outer}} \times k_{\text{inner}} \times$ (number of candidates) fits; use it when data is small and the decision matters, or when comparing model families honestly.
- In scikit-learn, nested CV is one line: `cross_val_score(GridSearchCV(...), X, y, cv=outer)`.

Cawley and Talbot (2010) showed the optimism of non-nested scores can be as large as the differences between the algorithms being compared.

### Spatial and other dependent data

Nearby locations are more alike than distant ones (Tobler's first law).
With random folds, every test point has training neighbors a few meters away, so a model can score well by interpolating, which says nothing about a new region.
Blocked CV assigns whole spatial blocks to folds; Roberts and colleagues (2017) recommend blocks at least as large as the range of residual autocorrelation.
The same logic applies to phylogenetic, network and hierarchical structure.
[Geospatial Data Science](../15-Applied-Domains/06-Geospatial-Data-Science.md) treats spatial modeling.

### How big should each split be?

| Data size | Typical design |
| :--- | :--- |
| Hundreds of rows | Nested or repeated k-fold, no separate test set, or a small test set plus nested CV |
| Thousands to hundreds of thousands | Hold out a test set (10 to 20 percent), k-fold CV on the rest |
| Millions | Fixed train, validation and test splits; 1 percent can already be tens of thousands of rows |

The test set must be large enough for its estimate to be useful: a proportion near $p$ on $n$ rows has standard error $\sqrt{p(1-p)/n}$, so distinguishing 0.80 from 0.82 accuracy needs thousands of test rows.

## Worked examples

All numbers below are computed in [code/train_validation_test_splits_and_cross_validation.py](code/train_validation_test_splits_and_cross_validation.py).

### Example 1: how noisy is a single holdout?

A scaled logistic regression on the 569-row breast-cancer data, scored 100 ways:

- 100 random 80/20 holdouts: mean accuracy about 0.98, standard deviation about 0.013, range about 0.92 to 1.00.
- 100 reshuffled 5-fold CV runs: mean about 0.98, standard deviation about 0.0025.

The same model "scores" anywhere from 92 to 100 percent depending on the split seed; the CV mean is about five times as stable.
Two models within a point of each other on one holdout are statistically indistinguishable.

### Example 2: stratification with rare positives

1,000 rows with 30 positives (3 percent), 10 folds:

- `KFold`: positives per fold are 4, 4, 1, 4, 2, 3, 5, 3, 1, 3, so a fold with 1 positive yields a recall of either 0 or 1.
- `StratifiedKFold`: exactly 3 per fold.

### Example 3: group leakage with repeated measurements

100 patients with 10 visits each; each patient's visits share a stable signature, and the label is a patient trait unrelated to the features.
An RBF support vector machine scores about 0.88 accuracy with random `KFold`, because it recognizes patients it has seen.
`GroupKFold` by patient gives about 0.45, consistent with no signal: on new patients the model knows nothing.

### Example 4: time-series folds

`TimeSeriesSplit(n_splits=4, test_size=3, gap=1)` on 20 time-ordered rows:

| Fold | Train rows | Gap | Test rows |
| :--- | :--- | :--- | :--- |
| 1 | 0 to 6 | 7 | 8 to 10 |
| 2 | 0 to 9 | 10 | 11 to 13 |
| 3 | 0 to 12 | 13 | 14 to 16 |
| 4 | 0 to 15 | 16 | 17 to 19 |

The training window expands, the test block always follows it, and one row is skipped between them so that a one-step-ahead label cannot overlap.

### Example 5: the optimism of non-nested CV

120 rows of pure noise (20 features, coin-flip labels), an RBF SVM tuned over a 5-by-5 grid of $C$ and $\gamma$.

- Best inner 5-fold CV score: about 0.53.
- Nested CV score of the same procedure: about 0.47.
- Averaged over 10 fresh noise datasets, the non-nested score exceeds the nested one by about 4 accuracy points.

On noise any score above 0.5 is luck, and choosing the best of 25 lucky draws reports that luck as skill.

### Example 6: spatial blocks

2,000 points on a 10-by-10 map with a smooth spatial field plus noise, predicted from coordinates by 10-nearest-neighbors.

- Random 5-fold CV: $R^2 = 0.856$.
- 5-fold CV over 16 spatial blocks of 2.5-by-2.5: $R^2 = 0.146$.

Random folds answer "can you fill in gaps on a map you have mostly seen?"; blocked folds answer "can you predict a region you have never seen?"
Only the second matches deployment to a new region.

## Pitfalls

- **Iterating on the test set.**
  Use it once; if you need more rounds, split off a new holdout or use nested CV.
- **Random splits for grouped data.**
  Ask what a deployment row is (a new customer? a new visit by a known customer?) and group accordingly.
- **Shuffling time series.**
  Use forward-chaining splits and trailing-window features; add a gap when labels span multiple periods.
- **Reporting the best `GridSearchCV.best_score_` as the expected performance.**
  It is optimistic; report a nested CV score or a held-out test score.
- **Preprocessing before splitting.**
  Fit every step inside the CV loop via a pipeline ([Data Leakage](04-Data-Leakage.md)).
- **Computing a ratio metric per fold on tiny folds.**
  For rare positives, pool out-of-fold predictions (`cross_val_predict`) and compute the metric once, as [Classification Metrics](08-Classification-Metrics.md) recommends.
- **Treating fold standard deviation as a confidence interval.**
  Folds share training data, so it understates the uncertainty; use repeated CV, nested schemes or a large test set.

## Flashcards

#flashcards/ds/ml

What are the roles of the training, validation and test sets?
?
Training fits parameters, validation (or CV) chooses hyperparameters and models, and the test set gives one final unbiased estimate.

Why is the best grid-search CV score optimistic?
?
It is the maximum of many noisy estimates, so it includes selection luck (the winner's curse).
Nested CV or a fresh test set removes the bias.

What does nested cross-validation evaluate?
?
The whole procedure of tuning by inner CV and refitting, not a single model.
Outer folds score models whose hyperparameters were chosen without seeing them.

When must you use GroupKFold?
?
When several rows share an entity (patient, customer, session) and deployment will meet new entities; otherwise the model is scored on entities it has seen.

Why does stratification matter with rare classes?
?
Unstratified folds can contain very few or zero positives, making per-fold recall and precision extremely noisy or undefined.

What does TimeSeriesSplit guarantee, and what is the gap parameter for?
?
Training rows always precede test rows.
The gap skips rows between them so labels that span several periods cannot overlap the test block.

Why does random k-fold overstate accuracy on spatial data?
?
Test points have nearby training neighbors with correlated values, so the model interpolates; blocked CV holds out whole regions to measure extrapolation.

How did one model's accuracy vary across 100 random 80/20 holdouts in the worked example?
?
From about 0.92 to 1.00, with standard deviation about 0.013, versus about 0.0025 for repeated 5-fold CV.

## Connections

- Before this: [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) and [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md).
- Next: [Data Leakage](04-Data-Leakage.md), [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) and [Hyperparameter Optimization](10-Hyperparameter-Optimization.md).
- Used in: [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md), [Geospatial Data Science](../15-Applied-Domains/06-Geospatial-Data-Science.md) and [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md).
- In The-Quant-Prep: [Time-Series Cross-Validation: Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) for overlapping labels, and [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) for resampling-based uncertainty.
- Labs: [K-fold cross-validation notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/12_KFold_Cross_Validation), [train-test split notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/6_train_test_split) and [scikit-learn validation notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-validation.ipynb).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., chapter 7: cross-validation, the bootstrap and what they estimate.
- Varma and Simon, "Bias in error estimation when using cross-validation for model selection", *BMC Bioinformatics* 7 (2006): the case for nested CV.
- Cawley and Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation", *JMLR* 11 (2010).
- Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 40(8) (2017): blocked CV design.
- Bates, Hastie and Tibshirani, "Cross-validation: what does it estimate and how well does it do it?", *Journal of the American Statistical Association* (2024): why naive CV intervals are too narrow.
- [scikit-learn user guide: cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
