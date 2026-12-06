---
type: problem-set
level: core
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup, train-validation-test-splits-and-cross-validation, data-leakage, classification-metrics, regression-metrics, hyperparameter-optimization, imbalanced-data, probability-calibration, model-interpretability-and-explainability]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed, James Witten Hastie Tibshirani and Taylor - An Introduction to Statistical Learning with Python 2023, Provost and Fawcett - Data Science for Business 2013, Huyen - Designing Machine Learning Systems 2022]
---

# Machine Learning Problem Set

Twenty-two problems across the whole section, from baselines and splits to calibration and Shapley values.
Try each before opening the solution; numeric answers are computed in [code/machine_learning_problem_set.py](code/machine_learning_problem_set.py).

## TL;DR

- Baselines, constants and costs: know the number a trivial model scores and the statistic each loss targets.
- Validation: count rows and fits, and recognize when a split or a preprocessing step leaks.
- Features: one-hot widths, smoothed target encodings and why noise features can look predictive.
- Metrics and decisions: adjusted $R^2$, MAPE asymmetry, precision at low prevalence, cost-optimal thresholds and newsvendor quantiles.
- Imbalance, calibration and interpretation: class weights, prior correction, ECE, and Shapley values by hand.

## Problems

### Problem 1: baselines on an imbalanced label

A dataset has 1,200 negatives and 300 positives.
What accuracy, log loss and Brier score does a model get that ignores the features (majority class for accuracy, the base rate as the probability for the others)?

> [!success]- Solution
> The base rate is $\pi = 300/1500 = 0.2$.
> Majority-class accuracy is $1200/1500 = 0.800$.
> The prior log loss is the label entropy, $-(0.2\ln 0.2 + 0.8\ln 0.8) = 0.5004$ nats.
> The prior Brier score is $\pi(1-\pi) = 0.16$.
> Any real model must beat all three, and "80 percent accuracy" is the floor, not an achievement.

### Problem 2: mean or median?

Targets are 2, 3, 3, 4 and 100.
Compare MAE and RMSE when predicting the median versus the mean for every row.

> [!success]- Solution
> Median 3, mean 22.4.
> MAE at the median is 19.80 and at the mean 31.04; RMSE at the median is 43.38 and at the mean 38.81.
> Each metric prefers its own minimizer: MAE the median, RMSE the mean.
> The outlier 100 pulls the mean far from four of the five points, which is why MAE punishes it.

### Problem 3: the newsvendor

A bakery loses 4 per unit of unmet demand and 1 per unsold unit.
Demand is uniform between 0 and 100.
How much should it bake, and which metric should its forecast model be judged by?

> [!success]- Solution
> The optimal quantity is the $\tau = c_u/(c_u + c_o) = 4/5 = 0.8$ quantile of demand, which is 80 units.
> Train and evaluate with pinball loss at $\tau = 0.8$, and check that about 80 percent of actual demand falls below the forecasts ([Regression Metrics](09-Regression-Metrics.md)).

### Problem 4: k-nearest-neighbor variance

At a point where a $k$-NN regressor has zero bias, the noise variance is $\sigma^2 = 4$ and $k = 4$.
What are the variance of the prediction and the expected test MSE at that point?

> [!success]- Solution
> The prediction averages $k$ independent noisy targets, so its variance is $\sigma^2/k = 1.0$.
> Expected test MSE is noise plus bias squared plus variance, $4 + 0 + 1 = 5.0$.
> Raising $k$ lowers the variance but, away from flat regions, raises the bias ([Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md)).

### Problem 5: out-of-bag rows

In a bootstrap sample of size $n = 1000$ drawn with replacement, what is the probability that a given row is never drawn?

> [!success]- Solution
> $(1 - 1/n)^n = 0.3677$, close to the limit $1/e = 0.3679$.
> So each bootstrap sample contains about 63.2 percent of distinct rows, and the remaining 36.8 percent are a free validation set for that tree (out-of-bag error).

### Problem 6: counting fits

With 1,000 rows, how many rows does each model train on in 5-fold and 10-fold CV?
How many model fits does nested CV with 5 outer folds, 3 inner folds and a 4-by-5 grid take, counting one refit of the best configuration per outer fold?

> [!success]- Solution
> 800 rows for 5-fold and 900 for 10-fold.
> Nested CV fits $5 \times (3 \times 20 + 1) = 305$ models.
> That cost is why nested CV is reserved for small data or high-stakes comparisons ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).

### Problem 7: why selection on noise works

You have 100 rows, a coin-flip binary label and 5,000 pure-noise features.
How large is the biggest absolute correlation between a feature and the label likely to be?

> [!success]- Solution
> The maximum of many near-normal correlations with standard error $1/\sqrt{n}$ is about $\sqrt{2\ln p / n} = 0.413$.
> In the simulation the largest is 0.399, and 50 features exceed 0.25.
> Selecting those features on all rows and then cross-validating reports strong accuracy on pure noise; selection must happen inside each training fold ([Data Leakage](04-Data-Leakage.md), [Feature Selection](07-Feature-Selection.md)).
> The reliable way is to make the selector a step of the pipeline you cross-validate ([scikit-learn Pipelines](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md)).

### Problem 8: one-hot width

Three categorical columns have 3, 4 and 12 levels.
How many one-hot columns are produced, with and without `drop="first"`?

> [!success]- Solution
> 19 columns without dropping and 16 with `drop="first"`.
> Dropping one level per feature avoids perfect collinearity with an intercept; regularized models and trees do not need it, and dropping makes unseen-category handling awkward.

### Problem 9: smoothing a target encoding

A category has 4 rows with mean target 0.75; the global mean is 0.20; the smoothing weight is $m = 10$.
What is the smoothed encoding?

> [!success]- Solution
> $(4 \times 0.75 + 10 \times 0.20)/(4 + 10) = 5/14 = 0.3571$.
> With only 4 rows the encoding stays much closer to the global mean than to the raw 0.75 ([Feature Engineering](06-Feature-Engineering.md)).

### Problem 10: adjusted R squared

A model with 10 features on 50 rows has training $R^2 = 0.40$.
What is its adjusted $R^2$?

> [!success]- Solution
> $1 - (1 - 0.40)\frac{49}{39} = 0.2462$.
> The penalty is large because 10 features on 50 rows is a lot of freedom; held-out $R^2$ is still the honest check.

### Problem 11: MAPE and sMAPE asymmetry

The actual is 80.
Compare MAPE and sMAPE for forecasts of 100 and 60.

> [!success]- Solution
> MAPE is 0.250 for both.
> sMAPE is 0.222 for 100 and 0.286 for 60, so sMAPE punishes the under-forecast more, despite its "symmetric" name.
> Prefer WAPE or MASE for comparing forecasts.

### Problem 12: how many random trials?

How many random-search trials give a 99 percent chance that at least one lands in the top 1 percent of the space?

> [!success]- Solution
> The smallest $n$ with $1 - 0.99^n \ge 0.99$ is $\lceil \ln 0.01 / \ln 0.99 \rceil = 459$.
> Halving the target fraction roughly doubles the trials needed, regardless of the number of hyperparameters ([Hyperparameter Optimization](10-Hyperparameter-Optimization.md)).

### Problem 13: a successive halving schedule

Successive halving starts 64 candidates on 100 rows with factor $\eta = 4$.
Write the schedule, and compare its total row-evaluations with training all 64 on the final budget.

> [!success]- Solution
> Rounds: 64 candidates on 100 rows, 16 on 400, 4 on 1,600, 1 on 6,400.
> Each round costs 6,400 row-evaluations, so the total is 25,600.
> Training all 64 on 6,400 rows costs 409,600, so halving uses 6.25 percent of that budget.

### Problem 14: precision at low prevalence

A screening model has sensitivity 0.90 and specificity 0.95; the condition affects 1 percent of people.
What fraction of flagged people actually have it?

> [!success]- Solution
> True positives per person: $0.90 \times 0.01 = 0.009$; false positives: $0.05 \times 0.99 = 0.0495$.
> Precision $= 0.009/(0.009 + 0.0495) = 0.1538$.
> Even a good test flags mostly false alarms at low prevalence; precision depends on the base rate, recall and specificity do not ([Classification Metrics](08-Classification-Metrics.md)).

### Problem 15: balanced class weights

A training set has 9,500 negatives and 500 positives.
What weights does `class_weight="balanced"` assign?

> [!success]- Solution
> $w_c = n/(K n_c)$: $10000/(2 \times 9500) = 0.5263$ for negatives and $10000/(2 \times 500) = 10.0$ for positives.
> Each positive counts as 19 negatives in the loss.

### Problem 16: correcting an undersampled probability

A model was trained after keeping 10 percent of negatives ($\beta = 0.1$).
It outputs 0.5 for a case.
What is the probability on the original population?

> [!success]- Solution
> $p = \beta p_s/(\beta p_s - p_s + 1) = 0.05/0.55 = 0.0909$.
> A "coin flip" in the rebalanced world is a 9 percent risk in reality ([Imbalanced Data](11-Imbalanced-Data.md)).

### Problem 17: ECE from a table

Three bins have (mean predicted, observed rate, count) of (0.1, 0.05, 400), (0.5, 0.60, 200) and (0.9, 0.80, 400).
What is the expected calibration error, and how is the model miscalibrated?

> [!success]- Solution
> ECE $= 0.4 \times 0.05 + 0.2 \times 0.10 + 0.4 \times 0.10 = 0.080$.
> The miscalibration is not one-directional.
> At the low end, 0.1 should have been 0.05, so the model is not extreme enough there; in the middle it underpredicts; at the top, 0.9 should have been 0.8, so it is too extreme there.
> One summary word hides this, which is why you read the reliability diagram and not just the ECE ([Probability Calibration](12-Probability-Calibration.md)).

### Problem 18: Shapley values by hand

For $f(x_1, x_2) = x_1 x_2$, a baseline of $(0, 0)$ and the point $x = (2, 3)$, compute both Shapley values.

> [!success]- Solution
> $v(\varnothing) = 0$, $v(\{1\}) = f(2, 0) = 0$, $v(\{2\}) = f(0, 3) = 0$, $v(\{1,2\}) = 6$.
> $\phi_1 = \tfrac12[v(\{1\}) - v(\varnothing)] + \tfrac12[v(\{1,2\}) - v(\{2\})] = 0 + 3 = 3.0$, and by symmetry $\phi_2 = 3.0$.
> They sum to $f(x) - f(\text{baseline}) = 6$: the interaction's credit is split equally ([Model Interpretability](13-Model-Interpretability-and-Explainability.md)).

### Problem 19: the cost-optimal threshold

A false positive costs 1 and a false negative costs 4.
At what calibrated probability should the model flag a case?

> [!success]- Solution
> Flag when $p > c_{FP}/(c_{FP} + c_{FN}) = 1/5 = 0.2$.
> If the model is not calibrated, choose the threshold empirically on validation data instead.

### Problem 20: read the learning curve

Training error is 0.02 and flat; validation error falls from 0.30 to 0.18 as training rows grow from 1,000 to 16,000 and is still falling.
What do you do next?

> [!success]- Solution
> The large, closing gap is high variance and the curve has not flattened, so the model is data-limited.
> Get more data or augment, or add regularization; adding capacity would make it worse ([Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md)).

### Problem 21: spot the leak

A churn model scores ROC AUC 0.98 in random 5-fold CV.
Its top feature is `days_since_last_login`, computed from the full activity log on the extraction date.
What is wrong and how do you fix it?

> [!success]- Solution
> Churners stop logging in, and the feature was computed after the churn window, so it encodes the label: target and temporal leakage.
> Fix the prediction time for each customer, compute every feature as of that time from earlier events only, and validate with a time-based split ([Data Leakage](04-Data-Leakage.md)).

### Problem 22: choose the split

You predict equipment failure from sensor readings: 200 machines, readings every minute for a year, and the model will be deployed on newly installed machines.
Which cross-validation scheme do you use?

> [!success]- Solution
> Group k-fold by machine, so no machine appears in both training and validation, because deployment meets machines the model has never seen.
> If failures also depend on calendar time (seasonality, firmware updates), combine it with a forward-in-time split ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).

## Flashcards

#flashcards/ds/ml

What fraction of distinct rows does a bootstrap sample contain for large n?
?
About 63.2 percent, since each row is missed with probability $(1-1/n)^n \to 1/e \approx 0.368$.

How large is the largest chance correlation among p noise features with n rows?
?
About $\sqrt{2\ln p/n}$; for $p = 5000$ and $n = 100$ that is 0.41.

How many fits does nested CV with 5 outer folds, 3 inner folds and 20 candidates take?
?
$5 \times (3 \times 20 + 1) = 305$, including one refit per outer fold.

What is the precision of a 90 percent sensitive, 95 percent specific test at 1 percent prevalence?
?
About 15 percent: $0.009/(0.009 + 0.0495)$.

What order quantity minimizes cost when understock costs 4 and overstock costs 1?
?
The 0.8 quantile of demand.

How many random trials give 99 percent odds of hitting the top 1 percent?
?
459.

What does successive halving with 64 candidates and factor 4 cost relative to training all candidates fully?
?
6.25 percent: four rounds of 6,400 row-evaluations against 409,600.

For f equal to x1 times x2 at (2, 3) with a zero baseline, what are the Shapley values?
?
3 and 3: the interaction effect of 6 is split equally.

## Connections

- Covers every note in [Machine Learning Foundations](README.md): [01](01-The-Machine-Learning-Problem-Setup.md), [02](02-Bias-Variance-Overfitting-and-Regularization.md), [03](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [04](04-Data-Leakage.md), [05](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md), [06](06-Feature-Engineering.md), [07](07-Feature-Selection.md), [08](08-Classification-Metrics.md), [09](09-Regression-Metrics.md), [10](10-Hyperparameter-Optimization.md), [11](11-Imbalanced-Data.md), [12](12-Probability-Calibration.md) and [13](13-Model-Interpretability-and-Explainability.md).
- Next: [Machine Learning Interview Questions](../18-Interview-Playbook/03-Machine-Learning-Interview-Questions.md) and [Statistics Problem Set](../06-Statistics-for-Data-Science/13-Statistics-Problem-Set.md).
- In The-Quant-Prep: [ML Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/11-ML-Problem-Set.md) for finance-flavored ML problems.
- Labs: [Machine Learning Codebasics exercises](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics) and [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn).

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023): end-of-chapter conceptual exercises for chapters 2, 5 and 6.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., chapter 7 exercises.
- Provost and Fawcett, *Data Science for Business* (2013): expected-value problems in chapters 7 and 11.
- Huyen, *Designing Machine Learning Systems* (2022): leakage, splits and evaluation in production settings.
