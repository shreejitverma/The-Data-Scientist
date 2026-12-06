---
type: moc
status: solid
sources: []
---

# Machine Learning Foundations

This section teaches the model-agnostic core of applied machine learning: how to frame a learning problem, how to estimate performance honestly, how to build leakage-proof pipelines and features, how to choose and tune a model, and how to judge, calibrate and explain its predictions.
Every later modeling section (supervised, unsupervised, deep learning, forecasting) assumes it.
Most failed ML projects fail here, through a wrong metric, a leaky split or an untested assumption, not through a weak algorithm.

## How to study this section

Read notes 01 to 05 in order first; they are the evaluation and tooling backbone that everything else uses.
Then read the two metric notes (08 and 09) before any modeling section.
Notes 06 and 07 (features) and 10 (tuning) can be read when you start building real models.
Notes 11 and 12 belong together and matter most for rare-event and risk problems; skip them on a first pass if you only do regression.
Read 13 once you have a model worth explaining, and use 14 to test yourself at the end.

```mermaid
flowchart TD
    N01[01 Problem setup] --> N02[02 Bias, variance, regularization]
    N01 --> N03[03 Splits and cross-validation]
    N02 --> N03
    N03 --> N04[04 Data leakage]
    N04 --> N05[05 scikit-learn pipelines]
    N05 --> N06[06 Feature engineering]
    N06 --> N07[07 Feature selection]
    N01 --> N08[08 Classification metrics]
    N01 --> N09[09 Regression metrics]
    N03 --> N10[10 Hyperparameter optimization]
    N05 --> N10
    N08 --> N11[11 Imbalanced data]
    N11 --> N12[12 Probability calibration]
    N08 --> N12
    N07 --> N13[13 Interpretability]
    N10 --> N14[14 Problem set]
    N12 --> N14
    N13 --> N14
    N09 --> N14
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) | concept | foundation | solid | 3 | [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md) |
| 02 | [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md) | concept | foundation | solid | 4 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) |
| 03 | [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) | concept | foundation | solid | 4 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md) |
| 04 | [Data Leakage](04-Data-Leakage.md) | concept | core | solid | 3 | [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) |
| 05 | [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) | concept | foundation | solid | 4 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Data Leakage](04-Data-Leakage.md), [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md) |
| 06 | [Feature Engineering](06-Feature-Engineering.md) | concept | core | solid | 5 | [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md), [Data Leakage](04-Data-Leakage.md), [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md) |
| 07 | [Feature Selection](07-Feature-Selection.md) | concept | core | solid | 3 | [Feature Engineering](06-Feature-Engineering.md), [Data Leakage](04-Data-Leakage.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 08 | [Classification Metrics](08-Classification-Metrics.md) | concept | core | solid | 3 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 09 | [Regression Metrics](09-Regression-Metrics.md) | concept | core | solid | 3 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md) |
| 10 | [Hyperparameter Optimization](10-Hyperparameter-Optimization.md) | concept | core | solid | 4 | [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md), [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) |
| 11 | [Imbalanced Data](11-Imbalanced-Data.md) | concept | core | solid | 3 | [Classification Metrics](08-Classification-Metrics.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Data Leakage](04-Data-Leakage.md) |
| 12 | [Probability Calibration](12-Probability-Calibration.md) | concept | core | solid | 3 | [Classification Metrics](08-Classification-Metrics.md), [Imbalanced Data](11-Imbalanced-Data.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 13 | [Model Interpretability and Explainability](13-Model-Interpretability-and-Explainability.md) | concept | core | solid | 5 | [Feature Selection](07-Feature-Selection.md), [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| 14 | [Machine Learning Problem Set](14-Machine-Learning-Problem-Set.md) | problem-set | core | solid | 4 | [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Train, Validation and Test Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Data Leakage](04-Data-Leakage.md), [Classification Metrics](08-Classification-Metrics.md), [Regression Metrics](09-Regression-Metrics.md), [Hyperparameter Optimization](10-Hyperparameter-Optimization.md), [Imbalanced Data](11-Imbalanced-Data.md), [Probability Calibration](12-Probability-Calibration.md), [Model Interpretability and Explainability](13-Model-Interpretability-and-Explainability.md) |

14 notes, about 51 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep: ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md): the bias-variance proof, the generalization gap, and why low signal-to-noise changes model choice.
- [The-Quant-Prep: Time-Series Cross-Validation, Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md): validation with overlapping labels.
- [The-Quant-Prep: Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md): MDI and MDA in detail, Shapley values by hand, clustered importance.
- [The-Quant-Prep: Regularization, Ridge, Lasso and Elastic Net](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md): closed forms and the Bayesian view of penalties.
- [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md): the statistics behind overfitting a validation set.
- [The-Quant-Prep: Overfitting and Deflated Sharpe](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/08-Overfitting-and-Deflated-Sharpe.md): correcting for the number of configurations tried.
- [The-Distinguished-Engineer: Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md): point-in-time correct feature serving in production.
- [The-Distinguished-Engineer: Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md): evaluation and monitoring as platform services.

## Labs

- [Machine Learning Codebasics](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics): short notebooks on train-test split, k-fold CV, one-hot encoding, grid search, regularization and saving models.
- [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn): classification, regression, fine-tuning and preprocessing-pipeline scripts with slides.
- [Machine Learning with Tree-Based Models in Python](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python): the bias-variance trade-off, bagging, boosting and model tuning.
- [Scikit-Learn notebooks](../90-Archive/08-Machine-Learning/Scikit-Learn): validation, linear models, random forests and SVMs in the classic tutorial style.
- [Case Study: School Budgeting with Machine Learning](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python): a multi-label text and tabular pipeline end to end.
- [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python): lessons on feature scaling, feature selection and model selection with projects.
- [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle): a first full modeling workflow on a classic dataset.
