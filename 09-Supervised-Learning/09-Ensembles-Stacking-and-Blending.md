---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [bagging-and-random-forests, gradient-boosting-xgboost-lightgbm-and-catboost, data-leakage]
est_hours: 3
sources: [Wolpert - Stacked generalization - Neural Networks 1992, Breiman - Stacked regressions - Machine Learning 1996, van der Laan Polley and Hubbard - Super learner - Statistical Applications in Genetics and Molecular Biology 2007, Caruana Niculescu-Mizil Crew and Ksikes - Ensemble selection from libraries of models - ICML 2004, Dietterich - Ensemble methods in machine learning - Multiple Classifier Systems 2000, https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization]
---

# Ensembles: Stacking and Blending

Bagging and boosting combine many copies of one learner.
Voting, stacking and blending combine different learners, so that one model's mistakes are covered by another's strengths.
Done right, stacking is a reliable last few percent; done wrong, it is a textbook case of leakage.

## TL;DR

- Voting averages predictions (soft voting averages probabilities); stacking learns how to combine them with a meta-learner.
- The meta-learner must be trained on out-of-fold predictions: trained on in-sample predictions it trusted an overfit 1-NN model and its test log loss nearly doubled (about 0.40 against about 0.21).
- Blending uses a single holdout set instead of cross-validation: simpler and leak-free, but it trains the combiner on less data.
- Averaging only helps when errors are not too correlated relative to the accuracy gap: averaging gradient boosting with a model whose MSE was about 3.3 times larger made things worse.
- Stack strong, diverse models with a simple, constrained meta-learner (logistic or non-negative linear), and stop when validation gains fall within noise.

## Learning objectives

- Explain hard voting, soft voting, stacking and blending and when to use each.
- Build a stacked model with out-of-fold predictions and explain the leakage of the naive version.
- Quantify when averaging two models helps from their error correlation and accuracy gap.
- Choose a meta-learner and decide when to pass the original features through.
- Judge whether an ensemble is worth its cost in production.

## Core concepts

### Voting and averaging

- **Hard voting**: each classifier votes for a class; the majority wins.
- **Soft voting**: average the predicted probabilities and take the arg max; usually better because it uses confidence.
- **Weighted averaging**: give stronger models more weight, with weights chosen on validation data.

Averaging is the simplest ensemble and needs no extra training, but it cannot learn that one model is better in one region and another elsewhere.

### Why diversity matters

For two regression models with unbiased errors of standard deviation $\sigma_a$ and $\sigma_b$ and error correlation $\rho$, the equal average has

$$
\text{MSE}_{\text{avg}} = \frac{\sigma_a^2 + \sigma_b^2 + 2\rho\,\sigma_a\sigma_b}{4} .
$$

With $\sigma_b = k\,\sigma_a$ and $k \ge 1$, the average beats the better model only if

$$
\rho < \frac{3 - k^2}{2k} .
$$

Two equally good models ($k = 1$) always gain unless their errors are identical.
A model with $\sqrt3 \approx 1.73$ times the error standard deviation can only help if the errors are negatively correlated, which almost never happens.
This is the same correlated-average algebra as random forests, applied to different models ([Bagging and Random Forests](07-Bagging-and-Random-Forests.md)).

> [!tip] Intuition
> An ensemble is a committee: it helps when members are competent and disagree for different reasons.
> Adding a weak member with equal voting rights drags the committee down; stacking is the committee learning whose vote to trust.

Sources of diversity, roughly from most to least useful: different model families (linear, kernel, tree, neighbors, neural), different feature representations, different training subsets, and different random seeds of the same model.

### Stacking

Stacked generalization (Wolpert 1992; Breiman 1996 for regression) has two levels:

1. **Level 0**: fit several base models.
2. **Level 1**: fit a meta-learner whose inputs are the base models' predictions and whose target is the original label.

The key is what predictions the meta-learner sees.
If the base models predict on rows they were trained on, an overfit model looks perfect, and the meta-learner learns to trust it.
At test time that model is far worse, and the stack fails.

The fix is **out-of-fold (OOF) predictions**: split the training data into $K$ folds, and for each fold, train the base models on the other $K - 1$ folds and predict the held-out fold.
Every training row then gets a prediction from models that never saw it, which mimics test-time behavior.
After the meta-learner is trained, refit each base model on all the training data for use at prediction time.

```mermaid
flowchart TD
    A[Training data] --> B[Split into K folds]
    B --> C[For each fold: fit base models on other folds, predict this fold]
    C --> D[Out-of-fold prediction matrix, one column per base model]
    D --> E[Fit meta-learner on OOF predictions and true labels]
    A --> F[Refit every base model on all training data]
    F --> G[Base predictions on new data]
    G --> H[Meta-learner combines them]
    E --> H
```

scikit-learn's `StackingClassifier` and `StackingRegressor` do exactly this with `cross_val_predict`; pass the CV splitter you would use for the problem (grouped or temporal when needed).
If you build the stack by hand, the whole procedure, including the OOF step, must sit inside any outer cross-validation used to evaluate it ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

**Choosing the meta-learner.**
Keep it simple and constrained: logistic regression on probabilities or log-odds for classification, non-negative least squares or ridge for regression.
Non-negativity prevents the meta-learner from exploiting tiny correlations with negative weights that do not generalize.
A flexible meta-learner (a GBDT on OOF predictions) can work with lots of data but overfits easily.
`passthrough=True` also feeds the original features to the meta-learner, letting it learn which model to trust where; use it with a regularized meta-learner.

The **super learner** (van der Laan, Polley and Hubbard 2007) is stacking with a cross-validated, non-negative, sum-to-one meta-learner, with an oracle guarantee: asymptotically it performs as well as the best weighted combination of its candidates.

### Blending

Blending replaces cross-validation with one holdout split:

1. Split training data into a base part (for example 80 percent) and a holdout (20 percent).
2. Fit base models on the base part and predict the holdout.
3. Fit the meta-learner on the holdout predictions.

It is simpler, leak-free by construction, and cheaper (each base model is trained once).
The costs: base models see less data, the meta-learner is fit on few rows, and results depend on one random split.
It is common in competitions where many people contribute models to a shared holdout.

### When ensembles stop helping

- **Base models are near copies**: two gradient boosters with different seeds have error correlation near 1.
- **One model dominates**: the others cannot help unless the meta-learner can learn to down-weight them, and even then the gain is small.
- **Little data**: the meta-learner's own variance eats the gain; prefer a fixed simple average of two or three strong models.
- **Production costs**: every base model must be trained, versioned, monitored and served, and latency adds up.
  A stack that wins 0.002 AUC may not be worth five models in a real-time system ([From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md)).

Caruana et al. (2004) offer a practical alternative: greedy forward selection from a library of models, adding with replacement the model that most improves the validation metric, which gives a robust weighted average.

## Worked examples

All numbers below are computed in [code/ensembles_stacking_and_blending.py](code/ensembles_stacking_and_blending.py).
Examples 1 and 2 use a synthetic 20-feature classification problem with 3,000 training and 3,000 test rows and label noise from `flip_y=0.05` (5 percent of labels redrawn at random, so about half of those actually change).
Fitted weights and scores can move in the last quoted digit on another platform.

### Example 1: the leaky stack

Three base models: logistic regression, 1-nearest-neighbor and a 100-tree random forest.

| Base model | Training AUC | Test AUC |
| :--- | ---: | ---: |
| Logistic regression | about 0.936 | about 0.938 |
| 1-NN | about 1.000 | about 0.866 |
| Random forest | about 1.000 | about 0.966 |

A logistic meta-learner trained on each kind of base prediction:

| Meta-features | Weights (logistic, 1-NN, forest) | Test log loss | Test AUC |
| :--- | :--- | ---: | ---: |
| In-sample predictions | about 1.2, 6.6, 4.7 | about 0.40 | about 0.956 |
| 5-fold out-of-fold predictions | about 0.4, 0.8, 7.2 | about 0.21 | about 0.966 |

On in-sample predictions, 1-NN looks perfect, so the meta-learner gives it the largest weight; at test time 1-NN is the worst model, and the stack's log loss is almost twice as bad.
Out-of-fold predictions reveal 1-NN's real quality, and the meta-learner correctly leans on the forest.

### Example 2: voting, stacking and blending

Five diverse base models, each evaluated on the same test set:

| Model | Test log loss | Test AUC |
| :--- | ---: | ---: |
| Logistic regression | about 0.319 | about 0.938 |
| kNN ($k = 25$) | about 0.354 | about 0.962 |
| RBF SVM (calibrated) | about 0.213 | about 0.968 |
| Random forest | about 0.269 | about 0.966 |
| Gradient boosting | about 0.206 | about 0.970 |
| Soft vote of all five | about 0.232 | about 0.968 |
| Stacking (logistic meta-learner, 5-fold OOF) | about 0.188 | about 0.971 |
| Blending (80/20 holdout) | about 0.194 | about 0.971 |

Soft voting is worse than the best single model: equal weights let the weak logistic and kNN models dilute the strong ones.
Stacking learns weights (about logistic -1.7, kNN 1.5, SVM 3.3, forest 2.4, boosting 2.0 on the probabilities) and beats every base model on log loss, cutting it by 6 to 12 percent relative to boosting alone, while matching the best base AUC.
Blending captures most of that gain with a single holdout.
The negative weight on logistic regression is the meta-learner subtracting a component the other models share; it worked here, but with less data a non-negative constraint is the safer choice.

### Example 3: diversity and the averaging threshold

Regression on Friedman's benchmark (1,000 training and 3,000 test rows):

| Model | Test MSE |
| :--- | ---: |
| Random forest | about 3.65 |
| Extra trees | about 3.51 |
| Gradient boosting | about 2.15 |
| kNN | about 7.01 |
| Ridge | about 7.07 |

Equal averages of pairs:

| Pair | Error correlation | Averaging helps only if correlation below | MSE of average | Better single model |
| :--- | ---: | ---: | ---: | ---: |
| Forest + extra trees | about 0.93 | about 0.96 | about 3.45 | about 3.51 |
| Forest + boosting | about 0.81 | about 0.50 | about 2.58 | about 2.15 |
| Boosting + kNN | about 0.57 | about -0.07 | about 3.38 | about 2.15 |
| Boosting + ridge | about 0.59 | about -0.08 | about 3.44 | about 2.15 |

The threshold column uses $k = \sqrt{\text{MSE}_b/\text{MSE}_a}$ in $\rho < (3 - k^2)/(2k)$, and every MSE of an average matches the formula above, plus the small squared mean error, exactly.
Forest and extra trees are almost equally good but so correlated (about 0.93, just under the threshold of about 0.96) that averaging gains only about 0.06.
kNN's errors are much less correlated with boosting's (about 0.57), but kNN is so much worse that averaging would need negative correlation to help.
A non-negative linear stack of all five models (5-fold out-of-fold predictions) reaches test MSE about 2.12, on par with boosting's about 2.15, with weights of about boosting 0.9, extra trees 0.1, kNN 0.1, and forest and ridge 0: it leans on the strong model, adds small slices of diverse ones, and drops the redundant and the weak.

## Pitfalls

- **Training the meta-learner on in-sample base predictions.**
  Always use out-of-fold predictions or a separate holdout.
- **Choosing the stack's CV folds differently from the problem's structure.**
  With groups or time, the OOF predictions must come from grouped or temporal folds too.
- **Evaluating the stack on the data used to tune it.**
  The meta-learner is a model; evaluate the whole pipeline on untouched test data or with nested CV.
- **Flexible meta-learners on small data.**
  Use logistic regression or non-negative least squares; a GBDT on five columns of OOF predictions overfits.
- **Ensembling near-duplicates.**
  Five seeds of the same booster add cost, not accuracy; diversify model families or features.
- **Equal-weight averaging with a weak model.**
  Check the accuracy gap and error correlation, or let a constrained meta-learner set the weights.
- **Ignoring operational cost.**
  Count the models you must retrain, monitor and serve before shipping a stack for a marginal gain.

## Flashcards

#flashcards/ds/sup

What is the difference between soft voting and stacking?
?
Soft voting averages predicted probabilities with fixed weights; stacking trains a meta-learner on base predictions to learn the combination.

Why must a stacking meta-learner be trained on out-of-fold predictions?
?
In-sample predictions make overfit base models look perfect, so the meta-learner over-trusts them; out-of-fold predictions show their real accuracy.

In the leaky-stack example, what happened to 1-NN's weight with out-of-fold predictions?
?
It fell from about 6.6 to about 0.8, and test log loss improved from about 0.40 to about 0.21.

What is blending?
?
Stacking with a single holdout split instead of cross-validation: base models train on one part, the meta-learner on predictions for the holdout.

Write the MSE of the equal average of two unbiased models.
?
$(\sigma_a^2 + \sigma_b^2 + 2\rho\sigma_a\sigma_b)/4$, where $\rho$ is the error correlation.

When does averaging two models beat the better one?
?
When $\rho < (3 - k^2)/(2k)$ with $k = \sigma_b/\sigma_a \ge 1$; with $k \ge \sqrt3$ it requires negative error correlation.

What makes a good meta-learner?
?
A simple, regularized, often non-negative linear model such as logistic regression or non-negative least squares; flexible meta-learners overfit the few meta-features.

Name three situations where ensembles stop helping.
?
Base models are highly correlated, one model dominates, or there is too little data for the meta-learner; production cost can also outweigh a tiny gain.

What does `passthrough=True` do in scikit-learn stacking?
?
Feeds the original features to the meta-learner alongside the base predictions, so it can learn which model to trust in which region.

## Connections

- Before this: [Bagging and Random Forests](07-Bagging-and-Random-Forests.md), [Gradient Boosting](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- Related: [Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) for the fold design the stack must respect, [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) since stacks of probabilities need calibrated inputs, and [Support Vector Machines](05-Support-Vector-Machines.md) and [k-Nearest Neighbors](03-k-Nearest-Neighbors.md) as diverse base models.
- Next: [ML Interview Questions](../18-Interview-Playbook/03-Machine-Learning-Interview-Questions.md), where stacking leakage is a favorite question, and [ML in Production](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) for the cost of serving ensembles.
- In The-Quant-Prep: [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) for why ensembles and shrinkage win at low signal-to-noise.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) and [Tree-Based Models in Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python) (its bagging and boosting chapters); try stacking the models from the [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle) lab.

## Further reading

- Wolpert, "Stacked generalization", *Neural Networks* 5(2), 1992.
- Breiman, "Stacked regressions", *Machine Learning* 24(1), 1996: non-negative weights for stacking.
- van der Laan, Polley and Hubbard, "Super learner", *Statistical Applications in Genetics and Molecular Biology* 6(1), 2007.
- Caruana, Niculescu-Mizil, Crew and Ksikes, "Ensemble selection from libraries of models", *ICML* 2004.
- Dietterich, "Ensemble methods in machine learning", *Multiple Classifier Systems* (LNCS 1857), 2000: why ensembles work.
- [scikit-learn user guide: stacked generalization and voting](https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization).
