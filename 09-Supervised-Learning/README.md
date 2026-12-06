---
type: moc
status: solid
sources: []
---

# Supervised Learning

This section teaches the classical supervised learners a data scientist reaches for every week: penalized linear and logistic models, nearest neighbors, naive Bayes, support vector machines, trees and the ensembles built from them, and the interpretable models that regulated settings require.
Each note explains how the algorithm works, which hyperparameters matter and why, where it fails, and when it is the right tool, with every number backed by a runnable example.
On tabular data these models, not deep networks, are still the strongest and most common choice, so knowing their behavior and failure modes is core to the job.

## How to study this section

Start with linear and logistic regression: they are the baselines every other model must beat, and they introduce penalties, scaling and cross-validated tuning that recur everywhere.
Then read decision trees, random forests and gradient boosting in order, since each builds on the previous one.
Read stacking after the individual models it combines, and interpretable models last, since they reuse splines, boosting and logistic regression.
On a first pass you can skim naive Bayes and support vector machines; come back to them for text problems and small-data or kernel work.

```mermaid
flowchart LR
    LR[01 Linear and regularized regression] --> LOG[02 Logistic regression]
    LOG --> NB[04 Naive Bayes]
    LOG --> SVM[05 Support vector machines]
    KNN[03 k-nearest neighbors] --> SVM
    DT[06 Decision trees] --> RF[07 Bagging and random forests]
    RF --> GB[08 Gradient boosting]
    GB --> ENS[09 Stacking and blending]
    RF --> ENS
    LOG --> ENS
    LR --> GAM[10 GAMs, EBMs and rule lists]
    GB --> GAM
    DT --> GAM
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Linear and Regularized Regression for Prediction](01-Linear-and-Regularized-Regression-for-Prediction.md) | concept | core | solid | 4 | [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md), [scikit-learn API, Pipelines and ColumnTransformer](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) |
| 02 | [Logistic Regression](02-Logistic-Regression.md) | concept | core | solid | 4 | [Linear and Regularized Regression for Prediction](01-Linear-and-Regularized-Regression-for-Prediction.md), [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 03 | [k-Nearest Neighbors](03-k-Nearest-Neighbors.md) | concept | core | solid | 2.5 | [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md), [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md) |
| 04 | [Naive Bayes](04-Naive-Bayes.md) | concept | core | solid | 2.5 | [Logistic Regression](02-Logistic-Regression.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 05 | [Support Vector Machines](05-Support-Vector-Machines.md) | concept | core | solid | 4 | [Logistic Regression](02-Logistic-Regression.md), [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) |
| 06 | [Decision Trees](06-Decision-Trees.md) | concept | core | solid | 3 | [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md), [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md) |
| 07 | [Bagging and Random Forests](07-Bagging-and-Random-Forests.md) | concept | core | solid | 3 | [Decision Trees](06-Decision-Trees.md), [Train, Validation and Test Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 08 | [Gradient Boosting: XGBoost, LightGBM and CatBoost](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) | concept | core | solid | 4 | [Decision Trees](06-Decision-Trees.md), [Bagging and Random Forests](07-Bagging-and-Random-Forests.md), [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md) |
| 09 | [Ensembles: Stacking and Blending](09-Ensembles-Stacking-and-Blending.md) | concept | advanced | solid | 3 | [Bagging and Random Forests](07-Bagging-and-Random-Forests.md), [Gradient Boosting: XGBoost, LightGBM and CatBoost](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| 10 | [Interpretable Models: GAMs, EBMs, Rule Lists and Scorecards](10-Interpretable-Models-GAMs-and-Rule-Lists.md) | concept | advanced | solid | 3 | [Linear and Regularized Regression for Prediction](01-Linear-and-Regularized-Regression-for-Prediction.md), [Logistic Regression](02-Logistic-Regression.md), [Gradient Boosting: XGBoost, LightGBM and CatBoost](08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) |

10 notes, about 33 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep: Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md): the OLS estimator, its sampling distribution, Gauss-Markov and omitted-variable bias.
- [The-Quant-Prep: Regularization, Ridge and Lasso](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md): ridge in closed form and the SVD basis, lasso soft-thresholding, elastic net and the Bayesian priors behind them.
- [The-Quant-Prep: Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md): maximum-likelihood theory used by logistic regression.
- [The-Quant-Prep: Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md): the bootstrap behind bagging and out-of-bag estimates.
- [The-Quant-Prep: Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md): Bayes' rule and conditional independence for naive Bayes.
- [The-Quant-Prep: Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md): Lagrangian duality and complementary slackness behind the SVM dual.
- [The-Quant-Prep: Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md): Gini splits, the correlated-average variance formula, boosting and XGBoost leaf weights by hand, and overfitting on low signal-to-noise data.
- [The-Quant-Prep: Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md): MDI and MDA bias and exact Shapley values.
- [The-Quant-Prep: Online Learning and Linear Models at Scale](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/04-Online-Learning-and-Linear-Models-at-Scale.md): recursive least squares and SGD for linear models that are refit continuously.

## Labs

- [Machine-Learning-Codebasics](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics): one notebook folder per algorithm, including linear and logistic regression, SVM, decision trees, random forests, naive Bayes, kNN, regularization and bagging, each with an exercise.
- [Supervised-Learning-with-Scikit-Learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn): classification, regression, tuning and pipelines in scikit-learn, with slides and datasets.
- [Machine-Learning-with-Tree-Based-Models-in-Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python): CART, the bias-variance trade-off, bagging, random forests, boosting and model tuning.
- [Machine-Learning-With-Python](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python): lesson and project notebooks for kNN, linear classifiers, SVMs and linear regression.
- [Scikit-Learn](../90-Archive/08-Machine-Learning/Scikit-Learn): notebooks on linear regression, SVMs, random forests and validation.
- [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle): an end-to-end tabular classification exercise to try these models on.
