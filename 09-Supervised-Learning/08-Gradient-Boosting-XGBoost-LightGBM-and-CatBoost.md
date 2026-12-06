---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [decision-trees, bagging-and-random-forests, hyperparameter-optimization]
est_hours: 4
sources: [Friedman - Greedy function approximation a gradient boosting machine - Annals of Statistics 2001, Chen and Guestrin - XGBoost a scalable tree boosting system - KDD 2016, Ke et al - LightGBM a highly efficient gradient boosting decision tree - NeurIPS 2017, Prokhorenkova et al - CatBoost unbiased boosting with categorical features - NeurIPS 2018, Grinsztajn Oyallon and Varoquaux - Why do tree-based models still outperform deep learning on typical tabular data - NeurIPS 2022, https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html, https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting]
---

# Gradient Boosting: XGBoost, LightGBM and CatBoost

Gradient-boosted decision trees (GBDTs) are the default strong model for tabular data.
This note is the practitioner's view: what the libraries do differently, which hyperparameters matter and in what order to tune them, and how to handle early stopping, categoricals and constraints.

## TL;DR

- Boosting adds shallow trees one at a time, each fit to the negative gradient of the loss at the current predictions, scaled by a learning rate.
- The modern libraries share histogram-based split finding; they differ in tree growth (LightGBM leaf-wise, XGBoost depth-wise by default, CatBoost symmetric trees), in categorical handling and in defaults.
- Tune in order: fix a learning rate and let early stopping pick the rounds, then tree size and leaf minimums, then row and column subsampling, then penalties; lower the learning rate last.
- Never boost without early stopping: at learning rate 0.3, 1,000 rounds gave test log loss about 1.1 against about 0.555 at the early-stopped best round (about 20).
- Native categorical support is convenient, not automatically best: on a 200-level category, scikit-learn's native split (log loss about 0.561) lost to one-hot (about 0.522) and cross-fitted target encoding (about 0.526), and did about as well as dropping the feature (about 0.558).
- Monotonic constraints encode domain knowledge at no measurable cost: the constrained model was monotone on all 300 probed test rows, and its test log loss and AUC stayed within 0.01 of the unconstrained model's.

## Learning objectives

- Explain gradient boosting as stagewise fitting of negative gradients and relate the learning rate to the number of rounds.
- Compare scikit-learn's HistGradientBoosting, XGBoost, LightGBM and CatBoost on split finding, tree growth and categorical handling.
- Tune a GBDT in a principled order with early stopping on a proper validation set.
- Choose a categorical strategy and verify it on validation data.
- Apply monotonic and interaction constraints.
- Decide between GBDTs and deep learning for a tabular problem.

## Core concepts

### Boosting in one paragraph

Start from a constant prediction $F_0$.
At round $m$, compute pseudo-residuals $r_i = -\partial L(y_i, F)/\partial F$ at $F = F_{m-1}(x_i)$, fit a small regression tree $h_m$ to them, and update $F_m = F_{m-1} + \eta\, h_m$.
For squared error the pseudo-residuals are ordinary residuals; for log loss they are $y_i - p_i$.
XGBoost and LightGBM use second-order (Newton) steps: leaf values are $-G/(H + \lambda)$ with $G$ and $H$ the summed gradients and Hessians in the leaf.

> [!info] Covered in depth elsewhere
> Boosting by hand on four points, the XGBoost leaf weight and split gain derived from the second-order objective, and how default boosted trees overfit low signal-to-noise data are in [The-Quant-Prep: Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md).
> This note does not repeat those derivations.

> [!tip] Intuition
> A random forest asks many independent experts and averages them; boosting hires experts one after another, each told to fix what the team still gets wrong.
> The learning rate is how much the team trusts each new hire, so a cautious team needs more hires but makes fewer rash mistakes.

Unlike a random forest, a boosted model overfits as rounds increase, so the number of rounds must be chosen on held-out data.

### What the libraries do differently

| Feature | scikit-learn `HistGradientBoosting*` | XGBoost | LightGBM | CatBoost |
| :--- | :--- | :--- | :--- | :--- |
| Split finding | Histograms (up to 255 bins) | Histograms (`tree_method="hist"`, the default) or exact | Histograms, plus GOSS row sampling and exclusive feature bundling | Histograms (borders) |
| Tree growth | Leaf-wise (best-first, `max_leaf_nodes`) | Depth-wise by default (`max_depth=6`); `grow_policy="lossguide"` for leaf-wise | Leaf-wise (`num_leaves`) | Symmetric (oblivious) trees: one split per level |
| Categorical features | Native (`categorical_features`, pandas category dtype) | Native with `enable_categorical=True` | Native (gradient-sorted partitions, `cat_smooth`) | Ordered target statistics plus combinations |
| Missing values | Learned default direction | Learned default direction | Learned default direction | Treated as min or max |
| Monotonic and interaction constraints | Both | Both | Both | Monotonic |
| Distinctive idea | Ships with scikit-learn, pipelines and CV | Regularized second-order objective, wide ecosystem, GPU | Speed on large data | Ordered boosting to remove target leakage |

**Histogram splits.**
Each feature is bucketed into at most 255 bins once, before training.
Finding a split then scans bins instead of sorted values, so its cost depends on the number of bins, not rows, and gradients are summed per bin.
This is why modern GBDTs train on tens of millions of rows; the binning slightly coarsens thresholds, which rarely matters.

**Leaf-wise growth.**
Depth-wise growth splits every node at a level; leaf-wise growth always splits the leaf with the largest loss reduction anywhere in the tree.
Leaf-wise trees reach lower training loss with the same number of leaves but can grow deep, narrow branches that overfit small data, so cap `num_leaves` and set a minimum leaf size.

```mermaid
flowchart LR
    subgraph Depth-wise
        A1[root] --> B1[split]
        A1 --> C1[split]
        B1 --> D1[leaf]
        B1 --> E1[leaf]
        C1 --> F1[leaf]
        C1 --> G1[leaf]
    end
    subgraph Leaf-wise
        A2[root] --> B2[split]
        A2 --> C2[leaf]
        B2 --> D2[split]
        B2 --> E2[leaf]
        D2 --> F2[leaf]
        D2 --> G2[leaf]
    end
```

**Ordered boosting (CatBoost).**
Target statistics for categories, and the gradients used to grow each tree, are computed for each row using only rows that come before it in a random permutation.
This removes the target leakage (prediction shift) that naive target encoding causes, which is why CatBoost is strong on categorical-heavy data with defaults (Prokhorenkova et al. 2018).

### Hyperparameters and the order to tune them

| Role | LightGBM | XGBoost | scikit-learn HGB | CatBoost |
| :--- | :--- | :--- | :--- | :--- |
| Step size | `learning_rate` | `learning_rate` (`eta`) | `learning_rate` | `learning_rate` |
| Rounds | `n_estimators` + early stopping | `n_estimators` + `early_stopping_rounds` | `max_iter` + `early_stopping` | `iterations` + `od_wait` |
| Tree size | `num_leaves`, `max_depth` | `max_depth`, `max_leaves` | `max_leaf_nodes`, `max_depth` | `depth` |
| Leaf minimum | `min_child_samples` | `min_child_weight` (Hessian sum) | `min_samples_leaf` | `min_data_in_leaf` |
| Row subsampling | `subsample` + `subsample_freq` | `subsample` | none | `subsample`, `bagging_temperature` |
| Column subsampling | `colsample_bytree` | `colsample_bytree`, `colsample_bynode` | `max_features` (per split) | `rsm` |
| Penalties | `reg_lambda`, `reg_alpha`, `min_split_gain` | `reg_lambda`, `reg_alpha`, `gamma` | `l2_regularization` | `l2_leaf_reg` |

A tuning order that works on most problems:

1. Set the learning rate to 0.05 or 0.1 and use early stopping to choose the number of rounds.
2. Tune tree size (`num_leaves` 15 to 255, or `max_depth` 3 to 8) and the leaf minimum (20 to a few hundred rows) together; these matter most.
3. Add row and column subsampling (0.5 to 0.9), which regularizes and speeds training.
4. Try L2 and L1 penalties and a minimum split gain if the validation curve still shows overfitting.
5. For the final model, lower the learning rate (for example 0.02) and let early stopping raise the rounds; this usually buys a little more accuracy.

Use random search or Bayesian optimization over steps 2 to 4 rather than a grid ([Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md)).

### Early stopping done right

Early stopping monitors a validation metric and stops when it has not improved for a set number of rounds (patience), keeping the best round.

- The validation set must be held out from training but drawn like the test data: a later time block for temporal data, separate groups for grouped data.
- Early stopping tunes a hyperparameter on that validation set, so the validation score is optimistic; report performance on a separate test set or with nested CV.
- When refitting on all the data, either keep the found number of rounds or scale it up slightly for the larger training set; there is no longer a validation set to stop on.
- scikit-learn's `HistGradientBoosting*` turns on early stopping automatically above 10,000 rows (`early_stopping="auto"`) using an internal random split; set it explicitly when rows are not independent.

### Categorical features

| Strategy | Good when | Risk |
| :--- | :--- | :--- |
| One-hot | Low cardinality (under about 50 levels) | Many sparse columns; each split isolates one level |
| Native categorical split | Moderate cardinality, convenient pipelines | Can overfit high-cardinality features with few rows per level |
| Target encoding with cross-fitting | High cardinality | Leakage if not cross-fitted; use `TargetEncoder` (cross-fits internally) |
| Ordered target statistics (CatBoost) | Many categorical features | Slower training |
| Integer codes as numeric | Trees only, quick baseline | Splits group arbitrary levels; sometimes works surprisingly well |

There is no universal winner; compare candidates on the same validation folds ([Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md)).

### Constraints: monotonic and interaction

A **monotonic constraint** forces the prediction to be non-decreasing (or non-increasing) in a feature, holding the others fixed.
Use it when domain knowledge or regulation demands it (price elasticity, credit risk rising with debt ratio); it often also improves generalization by ruling out noise-driven wiggles.

An **interaction constraint** lists which features may appear together in a tree branch.
`interaction_cst="no_interactions"` makes the model additive in its features, which turns a GBDT into an interpretable boosted GAM ([Interpretable Models](10-Interpretable-Models-GAMs-and-Rule-Lists.md)).

### GBDTs versus deep learning on tabular data

On medium-sized tabular data (thousands to millions of rows, heterogeneous features), tuned GBDTs still match or beat deep networks in broad benchmarks (Grinsztajn, Oyallon and Varoquaux 2022; Shwartz-Ziv and Armon 2022).
The reasons given are that tabular targets are often irregular functions of individual features, many features are uninformative, and features are not rotation-invariant, all of which favor axis-aligned trees.
Deep learning wins when the data has structure trees cannot exploit (images, text, sequences), when tabular features are mixed with such inputs, or at very large scale with embeddings; tabular foundation models are an active area for small datasets.
A strong default: GBDT first, a regularized linear model as a sanity baseline, and a neural network only if the problem gives it an edge.

```mermaid
flowchart TD
    A[Tabular prediction problem] --> B{Mostly text, images or sequences?}
    B -- yes --> C[Deep learning, possibly with GBDT on derived features]
    B -- no --> D[GBDT with early stopping, plus a linear baseline]
    D --> E{Many categorical features?}
    E -- yes --> F[Compare one-hot, native, target encoding; try CatBoost]
    E -- no --> G[LightGBM or HistGradientBoosting]
    F --> H[Tune tree size and leaf minimum, then subsampling]
    G --> H
    H --> I{Domain demands monotone effects?}
    I -- yes --> J[Add monotonic constraints]
    I -- no --> K[Final fit with lower learning rate]
    J --> K
```

### CatBoost (not installed here)

CatBoost is not available in this environment, so it is shown as a non-executed snippet; no number in this note comes from it.

```python
# Not executed: CatBoost is not installed in this vault's environment.
from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=3000,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    od_type="Iter",
    od_wait=100,
    verbose=False,
)
model.fit(X_train, y_train, cat_features=["shop"], eval_set=(X_valid, y_valid))
```

## Worked examples

All numbers below are computed in [code/gradient_boosting_xgboost_lightgbm_and_catboost.py](code/gradient_boosting_xgboost_lightgbm_and_catboost.py), single-threaded so the results are reproducible.
The data is a synthetic binary problem with 10,000 training, 5,000 validation and 20,000 test rows: eight numeric features with nonlinear effects and one interaction, plus a 200-level categorical feature `shop` with real signal.
Boosted fits can move on another platform, so they are given approximately.
Log losses are asserted within 0.003 and AUCs within 0.002 (a few units in the third decimal), except the unstopped log loss in Example 2, asserted within 0.03.
Early-stopped round counts can jump by tens of percent, so they are asserted only within wide ranges, for example 35 to 65 for the XGBoost count of about 50.

### Example 1: three libraries on the same data

Each library uses learning rate 0.05, native categorical handling and early stopping with patience 50, but the setups are not identical.
LightGBM and XGBoost train on all 10,000 training rows, stop on the separate 5,000-row validation set and predict with their best round.
scikit-learn's model holds out 20 percent of the training rows for its own stopping check (`validation_fraction=0.2`) and keeps every tree it grew, including the last 50 that did not improve the validation loss.
LightGBM and scikit-learn cap trees at 31 leaves; XGBoost grows depth-wise to `max_depth=6`, up to 64 leaves.

| Model | Rounds kept | Test log loss | Test ROC AUC |
| :--- | ---: | ---: | ---: |
| scikit-learn HistGradientBoosting | about 310 | about 0.561 | about 0.798 |
| LightGBM | about 210 | about 0.538 | about 0.807 |
| XGBoost (depth-wise, `max_depth=6`) | about 50 | about 0.588 | about 0.754 |
| Logistic regression on splines plus one-hot (no interaction) | | about 0.556 | about 0.787 |

With near-default settings the libraries differ more than their algorithms suggest, but this table cannot say why: library defaults and the uneven stopping and tree-size setups above are confounded.
LightGBM did best, possibly helped by the smoothing in its native categorical splits (`cat_smooth`, `min_data_per_group`), while XGBoost stopped earliest and did worst.
A fair ranking would give every library the same training and validation rows and tune each one; treat this table as a reminder that untuned defaults matter, not as a verdict on the libraries.
The spline logistic regression beats XGBoost and comes within about 0.01 of scikit-learn's model because the truth has only one interaction; always run the linear baseline.

### Example 2: learning rate against rounds

LightGBM with early stopping (patience 100):

| Learning rate | Best round | Test log loss |
| ---: | ---: | ---: |
| 0.3 | about 20 | about 0.555 |
| 0.1 | about 70 | about 0.543 |
| 0.03 | about 300 | about 0.539 |
| 0.3, 1,000 rounds, no early stopping | 1,000 | about 1.1 |

Dividing the learning rate by 3 multiplies the rounds by roughly 2.5 to 5.5; going from 0.3 to 0.1 buys a small improvement, and going on to 0.03 changes the log loss by less than 0.01.
Without early stopping, the 0.3 model keeps fitting noise and its log loss is more than twice its value at the best round.

### Example 3: categorical strategies for a 200-level feature

scikit-learn `HistGradientBoostingClassifier` with identical settings and only the treatment of `shop` changed:

| Treatment | Test log loss | Test ROC AUC |
| :--- | ---: | ---: |
| Native categorical splits | about 0.561 | about 0.798 |
| Integer codes treated as numeric | about 0.541 | about 0.802 |
| One-hot (200 columns) | about 0.522 | about 0.817 |
| Target encoding, cross-fitted (`TargetEncoder`) | about 0.526 | about 0.816 |
| Category dropped | about 0.558 | about 0.786 |

The category carries real signal: one-hot encoding it improves log loss by about 0.04 over dropping it.
Native splits sort the 200 levels by gradient at each node and can carve out partitions that fit noise when each level has only about 40 rows (8,000 training rows after the 20 percent early-stopping holdout, over 200 levels); here their log loss was about the same as dropping the feature, although their ranking (AUC) was better.
One-hot and cross-fitted target encoding (which compresses each level into one smoothed number estimated on other folds) were the best two, within about 0.005 of each other.
The lesson is not that native handling is bad (LightGBM's smoothed native splits did well in Example 1), but that categorical strategy is a hyperparameter to validate.

### Example 4: a monotonic constraint

The risk truly rises with `x3`.
For 300 test rows, sweep `x3` from -2.5 to 2.5 with the other features fixed and check whether the model's score ever decreases:

| Model | Rows with a decreasing curve | Test log loss | Test ROC AUC |
| :--- | ---: | ---: | ---: |
| Unconstrained (300 rounds, 63-leaf trees) | 300 of 300 | about 0.573 | about 0.775 |
| `monotonic_cst` increasing in `x3` | 0 of 300 | about 0.570 | about 0.780 |

Every unconstrained curve has at least one noise-driven dip; the constraint removes them all at no cost: test log loss and AUC are both within about 0.01 of the unconstrained model's.
For a credit or pricing model, the unconstrained version would be impossible to defend to a regulator even if its accuracy were equal.

## Pitfalls

- **Boosting without early stopping, or stopping on the test set.**
  Hold out a validation set drawn like production data, and report the final score on data the stopping rule never saw.
- **Random validation splits on temporal or grouped data.**
  Early stopping then picks too many rounds; use a later time block or group split.
- **Tuning many hyperparameters at a large learning rate and shipping it.**
  Tune at 0.05 to 0.1, then refit at a lower rate with more rounds.
- **Leaf-wise trees on small data with default `num_leaves`.**
  Cap `num_leaves` and raise `min_child_samples`; leaf-wise growth overfits quickly.
- **Assuming native categorical handling is always best.**
  Compare it with one-hot, target encoding and CatBoost on the same folds.
- **Target-encoding categories on the full training set.**
  Cross-fit the encoding, or the model sees its own labels ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- **Skipping the linear baseline.**
  If a spline logistic regression is within noise of the GBDT, prefer the simpler model.
- **Reading `feature_importances_` (split or gain counts) as relevance.**
  Use permutation importance or SHAP on held-out data ([Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md)).

## Flashcards

#flashcards/ds/sup

What does each new tree in gradient boosting fit?
?
The negative gradient of the loss at the current predictions (pseudo-residuals); for log loss that is $y - p$.

How do learning rate and number of rounds interact?
?
A smaller learning rate needs more rounds (roughly 2.5 to 5.5 times more for a 3 times smaller rate in the example) and usually generalizes slightly better; choose the rounds by early stopping.

What is the difference between leaf-wise and depth-wise tree growth?
?
Depth-wise splits every node at a level; leaf-wise always splits the single leaf with the largest loss reduction.
Leaf-wise reaches lower loss per leaf but can overfit small data with deep narrow branches.

Why are histogram-based GBDTs fast?
?
Features are pre-binned into at most 255 buckets, so split search scans bins rather than sorted values and its cost no longer grows with the number of rows.

What problem does CatBoost's ordered boosting solve?
?
Target leakage (prediction shift) from computing target statistics and gradients on the same rows; each row uses only rows earlier in a random permutation.

In what order should you tune a GBDT?
?
Fix a learning rate with early stopping, then tree size and leaf minimum, then row and column subsampling, then penalties, then lower the learning rate for the final fit.

What does a monotonic constraint guarantee?
?
The prediction never decreases (or never increases) as that feature rises, holding the others fixed; it encodes domain knowledge and often generalizes better.

Is native categorical handling always the best choice?
?
No: on a 200-level feature scikit-learn's native splits lost to one-hot encoding (log loss about 0.561 against about 0.522); treat the categorical strategy as a hyperparameter.

When do GBDTs usually beat deep learning?
?
On medium-sized heterogeneous tabular data with uninformative features and irregular targets; deep learning wins on images, text, sequences and very large scale.

Why can a boosted model overfit as rounds increase while a random forest cannot?
?
Boosting keeps reducing training loss by fitting residual noise; a forest only averages more independent trees, which reduces Monte Carlo noise.

## Connections

- Before this: [Decision Trees](06-Decision-Trees.md), [Bagging and Random Forests](07-Bagging-and-Random-Forests.md) and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- Next: [Ensembles: Stacking and Blending](09-Ensembles-Stacking-and-Blending.md), [Interpretable Models](10-Interpretable-Models-GAMs-and-Rule-Lists.md) for boosted GAMs, and [Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md) for LambdaMART.
- Applications: [Forecasting with ML](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md) and the [churn case study](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md).
- Related: [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md), [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) and [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- In The-Quant-Prep: [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md) for boosting and XGBoost derivations by hand, and [Time-Series Cross-Validation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) for validation sets on financial data.
- Labs: [Tree-Based Models in Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python) (boosting and model tuning chapters) and [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle).

## Further reading

- Friedman, "Greedy function approximation: a gradient boosting machine", *Annals of Statistics* 29(5), 2001.
- Chen and Guestrin, "XGBoost: a scalable tree boosting system", *KDD* 2016.
- Ke et al., "LightGBM: a highly efficient gradient boosting decision tree", *NeurIPS* 2017.
- Prokhorenkova, Gusev, Vorobev, Dorogush and Gulin, "CatBoost: unbiased boosting with categorical features", *NeurIPS* 2018.
- Grinsztajn, Oyallon and Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?", *NeurIPS Datasets and Benchmarks* 2022.
- Shwartz-Ziv and Armon, "Tabular data: deep learning is not all you need", *Information Fusion* 81, 2022.
- [LightGBM parameter tuning guide](https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html), [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html) and [scikit-learn histogram gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting).
