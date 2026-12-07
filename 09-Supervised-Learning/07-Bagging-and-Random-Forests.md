---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [decision-trees, train-validation-test-splits-and-cross-validation]
est_hours: 3
sources: [Breiman - Bagging predictors - Machine Learning 1996, Breiman - Random forests - Machine Learning 2001, Geurts Ernst and Wehenkel - Extremely randomized trees - Machine Learning 2006, Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 8.7 and 15, Probst Wright and Boulesteix - Hyperparameters and tuning strategies for random forest - WIREs Data Mining and Knowledge Discovery 2019, https://scikit-learn.org/stable/modules/ensemble.html#random-forests-and-other-randomized-tree-ensembles]
---

# Bagging and Random Forests

A random forest averages hundreds of deep, deliberately different decision trees.
It is the most forgiving strong model in tabular machine learning: it works well with default settings, rarely overfits as trees are added, and gives a free validation estimate.

## TL;DR

- Bagging fits each tree to a bootstrap sample and averages; it cuts variance and leaves bias roughly unchanged, so it helps unstable learners (deep trees) and does nothing for stable ones (a bagged linear regression had test MSE about 7.0, same as unbagged).
- The ensemble variance is $\rho\sigma^2 + (1-\rho)\sigma^2/B$: more trees shrink only the second term, so the floor is set by the correlation $\rho$ between trees.
- Random forests lower $\rho$ by drawing a random subset of `max_features` candidates at each split; decorrelation is not free, because each tree gets weaker.
- Each tree leaves out about 36.8 percent of rows; scoring each row with the trees that never saw it gives the out-of-bag (OOB) estimate, which matched 5-fold CV (both about 0.89).
- Adding trees never overfits; the hyperparameters that matter are `max_features`, `min_samples_leaf` and `max_samples`.
- scikit-learn's `RandomForestRegressor` defaults to `max_features=1.0`, which is plain bagging; set it deliberately.

## Learning objectives

- Explain bagging as variance reduction and say which learners it helps.
- Use the correlated-average variance formula to reason about trees, $\rho$ and $B$.
- Describe how random forests and extra trees decorrelate trees.
- Compute and interpret the out-of-bag estimate, and know when it fails.
- Tune a random forest in the right order and recognize settings that do not matter.

## Core concepts

### Bagging

Bootstrap aggregation (Breiman 1996):

1. Draw $B$ bootstrap samples, each $n$ rows sampled with replacement.
2. Fit a model to each.
3. Average the predictions (regression) or the predicted probabilities (classification).

If each model's prediction at a point has variance $\sigma^2$ and any two have correlation $\rho$, the average has variance

$$
\operatorname{Var}\Big(\frac{1}{B}\sum_{b=1}^B T_b(x)\Big) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 .
$$

Averaging leaves the bias of a single model essentially unchanged and removes variance down to the floor $\rho\sigma^2$.
So bagging pays off for low-bias, high-variance learners such as deep trees, and barely moves stable learners such as linear regression or kNN with large $k$.

> [!info] Covered in depth elsewhere
> The derivation of the variance formula, the 63.2 percent in-bag fraction $1 - (1 - 1/n)^n \to 1 - e^{-1}$, and the warning that OOB scores leak when financial labels overlap in time are in [The-Quant-Prep: Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md).
> Bootstrap theory is in [The-Quant-Prep: Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md).

> [!tip] Intuition
> Asking 500 experts helps only if they do not all read the same newspaper.
> Bootstrap samples make the trees disagree a little; random feature subsets make them disagree more.

### Random forests: decorrelating the trees

Bagged trees are still correlated: with one strong feature, every tree splits on it at the root.
A random forest (Breiman 2001) considers only a random subset of $m$ features at each split, so different trees are forced down different paths.

- Smaller $m$: lower $\rho$, but each tree is weaker (higher bias and $\sigma^2$).
- $m = p$: plain bagging.
- Common defaults: $m = \sqrt{p}$ for classification, $m = p/3$ for regression (ESL section 15.3).

When many features are noise, small $m$ can starve the trees: at a split, all $m$ candidates may be noise.

### Extremely randomized trees

Extra trees (Geurts, Ernst and Wehenkel 2006) also draw the split threshold at random for each candidate feature and keep the best of those random splits, and by default fit each tree on the full data without bootstrapping.
The extra randomness lowers variance further and makes training faster (no sorting for thresholds); bias rises slightly.
On smooth regression targets they often beat random forests; try both.

### Out-of-bag estimation

A bootstrap sample of size $n$ misses a given row with probability $(1 - 1/n)^n \to 1/e$, so each row is absent from about 36.8 percent of the bootstrap samples.
Predicting each row with only those trees and scoring the result gives the OOB estimate of generalization error, at no extra training cost (`oob_score=True`).

It is close to cross-validation when rows are independent.
It fails in the same situations as shuffled CV: grouped rows (several rows per customer), time series and overlapping labels, where an out-of-bag row has near-copies in the bag.
In those cases use grouped or time-ordered validation ([Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
OOB is also slightly pessimistic for small forests, since each row is scored by only about $0.37B$ trees.

### Hyperparameters that matter

Probst, Wright and Boulesteix (2019) found random forests among the least tunable strong models: defaults are close to optimal, and most of the gain comes from a few knobs.

| Hyperparameter | What it does | Guidance |
| :--- | :--- | :--- |
| `n_estimators` | Number of trees | Not a tuning parameter: more is never worse, only slower; stop when the OOB score flattens (a few hundred) |
| `max_features` | Candidates per split | The main knob; try $\sqrt p$, $p/3$, $0.5p$ and $p$ |
| `min_samples_leaf` | Minimum leaf size | Larger on noisy data; also smooths probabilities |
| `max_samples` | Rows per bootstrap sample | Below 1.0 decorrelates trees and speeds training on large data |
| `max_depth` | Depth cap | Usually leave unlimited and control with `min_samples_leaf` |
| `class_weight` | Reweights classes | `"balanced_subsample"` for imbalanced classification |
| `criterion` | Split impurity | Rarely matters |

```mermaid
flowchart TD
    A[Tabular problem, need a strong baseline] --> B[RandomForest with 300 to 500 trees, oob_score on]
    B --> C{Rows independent?}
    C -- no --> D[Validate with group or time-ordered CV, ignore OOB]
    C -- yes --> E[Use OOB or CV]
    D --> F[Tune max_features, then min_samples_leaf]
    E --> F
    F --> G[Try ExtraTrees on the same folds]
    G --> H[Compare with gradient boosting and a linear baseline]
```

### Strengths and limits

Strengths: few failure modes, little tuning, built-in validation, parallel training, no scaling, robust to outliers in features and to many irrelevant features (with enough trees).

Limits:

- Large models (hundreds of deep trees) are slow to predict and heavy to store.
- Usually a little less accurate than a tuned gradient-boosted model on large tabular data.
- Cannot extrapolate, like every tree model.
- Impurity-based `feature_importances_` are in-sample and biased toward continuous and high-cardinality features; use permutation importance on held-out data ([Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md)).
- Probabilities from a forest are pulled away from 0 and 1 (averaging), so calibrate if you use them ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).

## Worked examples

All numbers below are computed in [code/bagging_and_random_forests.py](code/bagging_and_random_forests.py).
Tree fits can differ slightly between platforms, so the code asserts variances, MSEs and accuracies within 1 to 3 percent, the tree correlations $\rho$ within 0.015 and the small ensemble variances within 0.04.
The note quotes them with "about" at that precision, and gives $\rho$ as the asserted range.

### Example 1: checking the variance formula

Draw 40 independent training sets of 300 rows from Friedman's benchmark (10 features, 5 of them pure noise, noise standard deviation 1).
On each, fit 50 bagged trees and a 50-tree forest with `max_features=0.33`.
At 200 fixed test points, measure $\sigma^2$ (variance of one tree's prediction across training sets), $\rho$ (correlation between two trees of the same ensemble across training sets) and the actual variance of the ensemble average.

| Ensemble | Single-tree $\sigma^2$ | $\rho$ | Formula $\rho\sigma^2 + (1-\rho)\sigma^2/50$ | Measured ensemble variance | MSE of one tree | MSE of ensemble |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bagging | about 9.3 | 0.075 to 0.105 | about 1.0 | about 1.2 | about 13 | about 5.0 |
| Forest, $m = 0.33p$ | about 14.3 | 0.025 to 0.055 | about 0.8 | about 0.8 | about 19 | about 5.6 |

What the table shows:

- The formula predicts the measured variance closely (within 15 percent for bagging, within 5 percent for the forest).
- Averaging cuts the variance by a factor of about 8 for bagging and about 18 for the forest.
- Random feature subsets cut $\rho$ by at least 40 percent, but made each tree much weaker ($\sigma^2$ and error up), so on this problem, where half the features are noise, the forest's lower variance did not pay for its extra bias: about 5.6 against about 5.0.

Decorrelation is a trade, not a free lunch, which is why `max_features` must be tuned.

### Example 2: OOB against cross-validation

A 20-feature classification problem with 2,100 training and 900 test rows and label noise from `flip_y=0.05` (5 percent of labels redrawn at random, so about half of those actually change); 300-tree forest:

- Each tree left out 36.8 percent of the training rows on average, matching $(1 - 1/n)^n$ for $n = 2100$, so each row was scored by about 110 of the 300 trees.
- OOB accuracy about 0.89.
- 5-fold CV accuracy about 0.89 (fold standard deviation about 0.01), which cost five extra fits.
- Held-out test accuracy about 0.88.

All three agree to within 0.02, about the size of the fold-to-fold spread; with independent rows the OOB estimate is a free substitute for CV.

### Example 3: more trees never hurt

Test MSE of a forest on Friedman data (500 training rows) as trees are added:

| Trees | 1 | 5 | 25 | 100 | 400 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Test MSE | about 16 | about 8.8 | about 6.3 | about 6.0 | about 5.8 |

The error falls quickly and then flattens at the floor set by bias and $\rho\sigma^2$; it never turns back up.
Contrast boosting, where extra rounds eventually overfit ([Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md)).

### Example 4: max_features and extra trees

Same setup, 300 trees each:

| Model | Test MSE |
| :--- | ---: |
| Forest, $m = 1$ | about 9.0 |
| Forest, $m = 3$ | about 5.2 |
| Forest, $m = 5$ | about 4.9 |
| Forest, $m = 10$ (bagging) | about 5.0 |
| Extra trees, $m = 10$ | about 4.4 |

With $m = 1$ a split often has only a noise feature to choose from, and the forest collapses.
A moderate $m$ does about as well as bagging all 10 features here, and extra trees, randomizing thresholds instead of features, wins on this smooth target.

### Example 5: bagging only helps unstable learners

On the same data, 200 bootstrap fits:

- Linear regression: test MSE about 7.0 alone and the same bagged.
- Fully grown tree: test MSE about 11 alone and about 4.4 bagged.

The linear model has almost no variance to remove; the tree has plenty.

## Pitfalls

- **Treating `n_estimators` as a tuning parameter.**
  Set it large enough that the OOB curve is flat; tune `max_features` and `min_samples_leaf` instead.
- **Trusting OOB with grouped or temporal data.**
  Near-duplicates sit in the bag; use group or time-ordered CV.
- **Assuming `RandomForestRegressor()` decorrelates its trees.**
  Its default `max_features=1.0` is bagging; set a fraction.
- **Reading impurity importances as truth.**
  Use permutation importance on held-out data, and cluster correlated features first.
- **Using forest probabilities as calibrated.**
  Averaging shrinks them toward the middle; check a reliability diagram.
- **Shipping a 2 GB forest.**
  Cap depth or leaf size, reduce trees to where OOB flattens, or distill into a smaller model.

## Flashcards

#flashcards/ds/sup

What does bagging reduce, and which learners does it help?
?
Variance; it helps unstable, low-bias learners like deep trees and barely changes stable ones like linear regression.

Write the variance of an average of $B$ models with variance $\sigma^2$ and pairwise correlation $\rho$.
?
$\rho\sigma^2 + (1-\rho)\sigma^2/B$; as $B$ grows it falls to the floor $\rho\sigma^2$.

How does a random forest differ from bagged trees?
?
At each split it considers only a random subset of `max_features` features, which lowers the correlation between trees.

What is the cost of a smaller max_features?
?
Each tree gets weaker (higher bias and variance), and with many noise features a split may have no useful candidate.

What is the out-of-bag estimate?
?
Each row is scored only by the trees whose bootstrap sample excluded it (about 36.8 percent of them), giving a near-free estimate of test performance.

When is the OOB estimate misleading?
?
When rows are not independent: grouped entities, time series or overlapping labels put near-copies of the held-out row into the bag.

Can adding trees overfit a random forest?
?
No: more trees only reduce Monte Carlo noise toward the forest's limiting error; boosting, by contrast, does overfit with more rounds.

What do extra trees randomize beyond a random forest?
?
The split threshold: candidate thresholds are drawn at random, and by default trees use the full sample without bootstrapping.

What is scikit-learn's default max_features for RandomForestRegressor?
?
1.0, all features, which makes it plain bagging; the classifier defaults to $\sqrt p$.

## Connections

- Before this: [Decision Trees](06-Decision-Trees.md) and [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), the bias-reducing counterpart, and [Ensembles: Stacking and Blending](09-Ensembles-Stacking-and-Blending.md).
- Related: [Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for permutation importance and SHAP on forests, [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for isolation forests, and [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md).
- In The-Quant-Prep: [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md) for the variance and OOB derivations, and [Feature Importance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for MDI and MDA.
- Labs: [Codebasics random forest](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/11_random_forest), [Codebasics bagging](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/19_Bagging), [scikit-learn random forest notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-random-forest.ipynb) and [Tree-Based Models in Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python).

## Further reading

- Breiman, "Bagging predictors", *Machine Learning* 24(2), 1996, and "Random forests", *Machine Learning* 45(1), 2001.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), section 8.7 (bagging) and chapter 15 (random forests, OOB, variance analysis).
- Geurts, Ernst and Wehenkel, "Extremely randomized trees", *Machine Learning* 63(1), 2006.
- Probst, Wright and Boulesteix, "Hyperparameters and tuning strategies for random forest", *WIREs Data Mining and Knowledge Discovery* 9(3), 2019.
- Louppe, *Understanding Random Forests: From Theory to Practice* (PhD thesis, University of Liege, 2014): a thorough modern treatment by a scikit-learn author.
- [scikit-learn user guide: random forests and other randomized tree ensembles](https://scikit-learn.org/stable/modules/ensemble.html#random-forests-and-other-randomized-tree-ensembles).
