---
type: concept
level: core
track: [ml]
status: solid
prereqs: [train-validation-test-splits-and-cross-validation, bias-variance-overfitting-and-regularization, scikit-learn-api-pipelines-and-columntransformer]
est_hours: 4
sources: [Bergstra and Bengio - Random search for hyper-parameter optimization - JMLR 2012, Bergstra Bardenet Bengio and Kegl - Algorithms for hyper-parameter optimization - NeurIPS 2011, Snoek Larochelle and Adams - Practical Bayesian optimization of machine learning algorithms - NeurIPS 2012, Jamieson and Talwalkar - Non-stochastic best arm identification and hyperparameter optimization - AISTATS 2016, Li Jamieson DeSalvo Rostamizadeh and Talwalkar - Hyperband - JMLR 2018, Akiba et al - Optuna - a next-generation hyperparameter optimization framework - KDD 2019, Jones Schonlau and Welch - Efficient global optimization of expensive black-box functions - Journal of Global Optimization 1998, https://scikit-learn.org/stable/modules/grid_search.html]
---

# Hyperparameter Optimization

Hyperparameters are the settings a model does not learn from data: regularization strength, tree depth, learning rate.
Tuning them is an optimization problem with a noisy, expensive objective, and the goal is a good configuration found with few evaluations, without fooling yourself about how good it is.

## TL;DR

- Random search beats grid search when only a few hyperparameters matter, because it tries a new value of every hyperparameter on every trial; 60 random trials land in the top 5 percent of the space with 95 percent probability.
- Bayesian optimization (Gaussian-process or TPE surrogates with an acquisition function such as expected improvement) spends evaluations where they are most promising, and wins when each evaluation is expensive.
- Successive halving and Hyperband evaluate many configurations cheaply on a small budget (rows, epochs, trees) and promote only the best, which cuts compute severalfold.
- Search spaces matter as much as search algorithms: use log scales for scale-like parameters, sensible bounds and conditional structure.
- Every configuration you score is a look at the validation data; the best validation score is optimistic, so report a nested CV or an untouched test score.

## Learning objectives

- Choose between grid, random, Bayesian and multi-fidelity search for a given budget and model.
- Explain the Bergstra-Bengio argument for random search and compute the number of trials needed.
- Describe how a surrogate model and an acquisition function drive Bayesian optimization.
- Run successive halving in scikit-learn and read its schedule.
- Design a search space and protect the final estimate from validation-set overfitting.

## Core concepts

### What is being optimized

For hyperparameters $\lambda$, the objective is the validation score of a model trained with them,

$$
\lambda^* = \arg\max_{\lambda \in \Lambda} \; \widehat{\text{CV}}\big(\mathcal{A}_\lambda, D_{\text{train}}\big),
$$

where $\mathcal{A}_\lambda$ is the learning algorithm.
The objective is a black box (no gradients), noisy (the CV estimate has variance), expensive (each point is a full training run) and often has only a few dimensions that matter.

| Method | Idea | Best when | Weakness |
| :--- | :--- | :--- | :--- |
| Grid search | Every combination of a few values per parameter | 1 or 2 parameters, cheap models | Exponential in dimensions; wastes trials on unimportant parameters |
| Random search | Sample configurations from distributions | Default choice; many parameters, few important ones | No learning from past trials |
| Bayesian optimization (GP, TPE) | Fit a surrogate of score versus $\lambda$, pick the next point by an acquisition function | Expensive evaluations, under about 20 dimensions | Sequential; overhead; surrogate can be misled by noise |
| Successive halving, Hyperband | Many configurations on a small budget, keep the best fraction, give them more | Budget is divisible: rows, epochs, trees | Small-budget ranking must predict large-budget ranking |
| BOHB, ASHA | Bayesian sampling plus Hyperband, asynchronous halving | Large-scale parallel tuning | Infrastructure |
| Population-based training | Evolve configurations during training | Deep learning schedules | Compute hungry |

### Grid versus random search

Bergstra and Bengio (2012) observed that the validation score usually depends strongly on only a few hyperparameters, and which ones varies by dataset.
A $3 \times 3$ grid tries only 3 distinct values of each parameter; 9 random trials try 9 distinct values of each.

```mermaid
flowchart LR
    A[9 grid trials] --> B[3 distinct values of the important parameter]
    C[9 random trials] --> D[9 distinct values of the important parameter]
```

If the best 5 percent of the space is a target, each random trial hits it with probability 0.05, so

$$
P(\text{at least one hit in } n \text{ trials}) = 1 - 0.95^n,
$$

which is 0.370 for $n = 9$ and 0.954 for $n = 60$; 59 trials are enough for 95 percent.
That argument does not depend on the number of hyperparameters.

### Bayesian optimization

Bayesian optimization (Jones et al., 1998; Snoek et al., 2012) loops:

1. Fit a probabilistic surrogate to the configurations scored so far: a Gaussian process gives a mean $\mu(\lambda)$ and uncertainty $\sigma(\lambda)$ everywhere.
2. Pick the next configuration by maximizing an acquisition function that balances exploitation (high $\mu$) and exploration (high $\sigma$).
   Expected improvement over the best score $f^*$ is
   $$
   \text{EI}(\lambda) = (\mu - f^*)\,\Phi(z) + \sigma\,\phi(z), \qquad z = \frac{\mu - f^*}{\sigma}.
   $$
3. Evaluate it, add it to the data, repeat.

The Tree-structured Parzen Estimator (TPE, Bergstra et al., 2011) instead models the density of good and bad configurations, $\ell(\lambda)$ and $g(\lambda)$, and picks points that maximize $\ell/g$; it handles conditional and categorical spaces naturally and is Optuna's default sampler.

```python
import optuna  # not executed here: Optuna is not installed in this environment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score


def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 256, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-8, 10.0, log=True),
    }
    model = HistGradientBoostingClassifier(
        max_iter=2000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, **params
    )
    return cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=100)
```

### Successive halving and Hyperband

Successive halving (Jamieson and Talwalkar, 2016) starts many candidates on a small resource $r$ (a subset of rows, a few epochs, a few trees), keeps the best $1/\eta$, multiplies the resource by $\eta$, and repeats.
With $n$ candidates and factor $\eta$, round $k$ evaluates $n/\eta^k$ candidates on resource $r\eta^k$, so every round costs about the same.
Hyperband (Li et al., 2018) runs several halving brackets with different starting budgets, hedging against the risk that small-budget scores mislead.
scikit-learn provides `HalvingGridSearchCV` and `HalvingRandomSearchCV` (behind `sklearn.experimental.enable_halving_search_cv`).

### Designing the search space

- **Log scales** for parameters that act multiplicatively: learning rate, regularization strength $C$ or $\alpha$, kernel width $\gamma$, minimum leaf size; sample them with `scipy.stats.loguniform`.
- **Integers** on a log scale when the range spans orders of magnitude (number of leaves, neighbors).
- **Bounds** from experience, then widen if the best value lands on an edge.
- **Conditional parameters**: `l1_ratio` matters only for elastic net; `degree` only for a polynomial kernel.
  TPE and Optuna handle this; grids do not.
- **Fix what does not need tuning**: for boosting, set a large number of trees with early stopping instead of tuning `n_estimators`.

| Model | Parameters that usually matter most |
| :--- | :--- |
| Ridge, lasso, logistic regression | Regularization strength (log scale), `l1_ratio` |
| RBF SVM | `C` and `gamma`, both log scale |
| Random forest | `max_features`, `min_samples_leaf`; more trees never hurt accuracy |
| Gradient boosting (LightGBM, XGBoost) | Learning rate with early stopping, `num_leaves` or `max_depth`, `min_child_samples`, subsampling, L2 penalty |
| Neural networks | Learning rate and its schedule, batch size, weight decay, width and depth |

### Overfitting the validation set

Every configuration scored is a hypothesis tested on the same validation data.
With hundreds of trials, the best score is partly selection luck: the winner's curse.
Remedies:

- Report a **nested CV** score or a **test set touched once** ([Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
- Use repeated CV or larger validation sets when many configurations are close.
- Prefer the simplest configuration within one standard error of the best (the one-standard-error rule).
- Log every trial, including failures; the number of trials is part of the result.
  In trading research, the same effect is corrected with the deflated Sharpe ratio ([The-Quant-Prep Overfitting and Deflated Sharpe](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/08-Overfitting-and-Deflated-Sharpe.md)).

> [!warning] Common mistake
> Tuning a threshold, a feature set and model hyperparameters on the test set "just once each".
> Each is a fitted choice; together they turn the test set into a validation set.

## Worked examples

All numbers below are computed in [code/hyperparameter_optimization.py](code/hyperparameter_optimization.py).

### Example 1: how many random trials?

$1 - 0.95^9 = 0.370$ and $1 - 0.95^{60} = 0.954$; the smallest $n$ with $1 - 0.95^n \ge 0.95$ is $\lceil \log 0.05 / \log 0.95 \rceil = 59$.

### Example 2: a grid that misses the peak

A two-parameter objective on $[0,1]^2$ with a narrow peak in parameter $a$ at 0.37 and almost no dependence on $b$, with 25 trials each:

- A $5 \times 5$ grid tries only $a \in \{0, 0.25, 0.5, 0.75, 1\}$; its best score is 0.023, because no grid point is near the peak.
- 25 uniform random trials have a median best score of 0.947, and they beat the grid in 99 percent of 1,000 repetitions.

The grid spent 20 of its 25 trials re-testing the same five values of $a$ with different values of an irrelevant $b$.

### Example 3: grid, random and successive halving in scikit-learn

An RBF SVM on the 1,797-image digits data (70 percent training), 3-fold stratified CV, with $C$ and $\gamma$ searched on log scales.

| Search | Candidates | Rows used summed over candidates | Best CV accuracy | Test accuracy |
| :--- | :--- | :--- | :--- | :--- |
| Grid, $6 \times 6$ | 36 | 45,252 | about 0.98 | about 0.99 |
| Random, log-uniform | 36 | 45,252 | about 0.98 | about 0.99 |
| Successive halving, factor 3 | 108 | 17,280 | about 0.98 | about 0.99 |

- Halving evaluates three times as many candidates with 38 percent of the row budget.
  Its schedule is 108 candidates on 40 rows, 36 on 120, 12 on 360, and 4 on 1,080.
- Its best CV score is not comparable to the others' (it is measured on the last round's 1,080 rows), so compare the searches on the test set.
- All three are within a few test errors of each other on 540 test images: once the space contains good regions, the search method matters less than the space.

### Example 4: Bayesian optimization versus random search

A smooth one-dimensional objective with one interior peak (about 0.95 at $x \approx 0.81$) and a lower boundary maximum (0.3 at $x = 0$), 15 evaluations per run, 20 runs each:

- Gaussian-process Bayesian optimization with expected improvement: median regret (distance from the true maximum) below 0.001; within 0.01 of the maximum in at least 17 of the 20 runs.
- Random search: median regret 0.0209; within 0.01 in 8 of the 20 runs.

With an expensive objective and a smooth landscape, a surrogate that learns where the good region is pays for itself quickly.

### Example 5: the winner's curse in validation scores

200 configurations, all with true accuracy 0.700, each scored on the same-size validation set:

| Validation rows | Mean best observed accuracy | Optimism |
| :--- | :--- | :--- |
| 200 | 0.786 | 8.6 points |
| 2,000 | 0.728 | 2.8 points |

The "winning" configuration is no better than any other, yet its validation score claims 8.6 points of improvement on a 200-row validation set.

## Pitfalls

- **Grid search over many parameters.**
  The cost is exponential and most trials re-test unimportant parameters; use random or Bayesian search.
- **Linear scales for scale parameters.**
  Searching $C$ uniformly on $[0.01, 1000]$ puts 99.9 percent of samples above 1; use log-uniform.
- **Reporting the best CV score as the expected performance.**
  It is optimistic; report nested CV or a held-out test score.
- **Tuning `n_estimators` for boosting by grid.**
  Use a large cap with early stopping on a validation split.
- **Preprocessing outside the searched pipeline.**
  Put scalers, encoders and selectors in the pipeline being tuned, or the search leaks ([Data Leakage](04-Data-Leakage.md)).
- **Optimizing the wrong metric.**
  Pass the business metric as `scoring=`; the default (accuracy or $R^2$) is rarely it.
- **Ignoring the best value sitting on a boundary.**
  If the optimum is at the edge of the space, widen the range and search again.

## Flashcards

#flashcards/ds/ml

Why does random search usually beat grid search for the same budget?
?
Only a few hyperparameters matter, and random search tries a new value of each on every trial, while a grid repeats the same few values of the important ones.

How many random trials give a 95 percent chance of hitting the top 5 percent of the space?
?
59, because $1 - 0.95^n \ge 0.95$ first holds at $n = 59$; 60 trials give 95.4 percent.

What are the two components of Bayesian optimization?
?
A probabilistic surrogate of the score as a function of the hyperparameters, such as a Gaussian process or TPE, and an acquisition function, such as expected improvement, that picks the next point.

What does TPE model instead of the score?
?
The densities of good and bad configurations, $\ell(\lambda)$ and $g(\lambda)$; it proposes points with a high ratio $\ell/g$.

Describe successive halving.
?
Evaluate many candidates on a small resource, keep the best $1/\eta$, multiply the resource by $\eta$, and repeat until one or a few remain.

What extra does Hyperband add over successive halving?
?
It runs several halving brackets with different trade-offs between the number of candidates and the starting budget, hedging against misleading small-budget scores.

Why should C, alpha and the learning rate be searched on a log scale?
?
Their effect is multiplicative, so equal ratios matter equally; a linear scale wastes almost all samples at the large end.

Why is the best validation score after many trials optimistic?
?
It is the maximum of many noisy estimates, so it includes selection luck.
In the worked example, 200 equally good configurations showed a best score 8.6 points above the truth.

## Connections

- Before this: [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md) and [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md).
- Next: [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md) and [Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md) to log every trial.
- Math: [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).
- In The-Quant-Prep: [Overfitting and Deflated Sharpe](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/08-Overfitting-and-Deflated-Sharpe.md) and [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for the statistics of searching many configurations.
- Labs: [grid search notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/15_gridsearch), [tree model tuning script](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python/Model_Tuning.py) and [Supervised Learning with scikit-learn: fine-tuning your model](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn/Fine-tuning_your_model.py).

## Further reading

- Bergstra and Bengio, "Random search for hyper-parameter optimization", *JMLR* 13 (2012).
- Bergstra, Bardenet, Bengio and Kegl, "Algorithms for hyper-parameter optimization", NeurIPS (2011): TPE.
- Snoek, Larochelle and Adams, "Practical Bayesian optimization of machine learning algorithms", NeurIPS (2012).
- Jones, Schonlau and Welch, "Efficient global optimization of expensive black-box functions", *Journal of Global Optimization* 13 (1998): expected improvement.
- Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, "Hyperband: a novel bandit-based approach to hyperparameter optimization", *JMLR* 18 (2018).
- Akiba, Sano, Yanase, Ohta and Koyama, "Optuna: a next-generation hyperparameter optimization framework", KDD (2019).
- [scikit-learn user guide: tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html).
