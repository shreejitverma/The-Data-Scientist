---
type: problem-set
level: core
track: [ml, product]
status: solid
prereqs: [bias-variance-overfitting-and-regularization, train-validation-test-splits-and-cross-validation, data-leakage, classification-metrics]
est_hours: 6
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed - Springer 2009, James Witten Hastie and Tibshirani - An Introduction to Statistical Learning 2nd ed - Springer 2021, Bergstra and Bengio - Random Search for Hyper-Parameter Optimization - JMLR 2012, Strobl et al - Bias in random forest variable importance measures - BMC Bioinformatics 2007, Huyen - Designing Machine Learning Systems - O'Reilly 2022]
---

# Machine Learning Interview Questions

ML rounds for data scientists probe three things: whether you understand why models generalize, whether you can evaluate them without fooling yourself, and whether you can explain a trade-off to someone who will act on it.
These 27 questions cover the ground most loops draw from; each model answer is the version you would say aloud in two minutes, with a link to the note that teaches the idea properly.

## TL;DR

- Answer in the order **definition, intuition, trade-off, how you would check it**; the last step is what separates practitioners from people who memorized a glossary.
- Most "why is my model bad in production" questions are evaluation questions: leakage, the wrong split, or the wrong metric.
- Leakage is dramatic: selecting 20 of 5,000 noise features before cross-validation produced about 0.89 accuracy on random labels; selecting inside the folds gave about 0.44.
- Splitting rows instead of users inflated AUC from about 0.50 (honest, grouped) to about 0.90 when rows from the same user shared a fingerprint.
- Know the numbers that make arguments concrete: $e^{0.7} \approx 2$ for odds ratios, $0.25^{10} \approx 10^{-6}$ for sigmoid gradients, $1 - 0.95^{60} \approx 0.95$ for random search, and $\rho\sigma^2 + (1-\rho)\sigma^2/B$ for forest variance.

## Problems

Numbers are computed in [code/machine_learning_interview_questions.py](code/machine_learning_interview_questions.py).
Problems run from fundamentals to evaluation, models, unsupervised learning, deep learning and production.

### Problem 1: diagnosing bias and variance

Your model has training MSE about 0.06 and validation MSE about 0.13.
A simpler one has about 0.08 and 0.11, and the simplest about 0.28 and 0.26.
Which is which, and what would you do?

> [!success]- Solution
> These are polynomial fits of degree 15, 5 and 1 to 60 noisy points from a sine curve.
> Degree 1 **underfits** (high bias): both errors are high and close together.
> Degree 15 **overfits** (high variance): the lowest training error but a large gap to validation.
> Degree 5 is best on validation.
> For high variance: more data, regularization, fewer features, simpler model, bagging; for high bias: more features or a more flexible model.
> Confirm with a learning curve: if validation error is still falling as data grow, more data will help.
> Taught in [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md); the decomposition is derived in The-Quant-Prep's [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md).

### Problem 2: L1 versus L2 regularization

Why does lasso set coefficients exactly to zero while ridge does not?

> [!success]- Solution
> Geometrically, the L1 constraint region is a diamond whose corners lie on the axes, so the loss contours usually first touch it at a corner, where some coefficients are zero; the L2 ball is round, so the touching point generically has every coordinate nonzero.
> Algebraically, the L1 penalty's subgradient at zero is the interval $[-\lambda, \lambda]$, so a coefficient stays at zero unless its gradient exceeds $\lambda$.
> On 200 rows with 50 features of which 5 matter, lasso ($\alpha = 0.1$) kept about 12 nonzero coefficients including all 5 true ones; ridge kept all 50.
> Trade-offs: lasso selects features but is unstable among correlated features (it picks one arbitrarily); elastic net mixes both.
> Taught in [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md); theory in The-Quant-Prep's [Regularization: Ridge and Lasso](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md).

### Problem 3: why cross-validation, and which kind?

Your data has 10 sessions per user and you predict a user-level outcome.
How should you cross-validate?

> [!success]- Solution
> Use group k-fold with the user as the group, so no user appears in both training and validation.
> With a random row split the model can memorize user-specific patterns and score them again in validation.
> In a simulation where each user's rows share a feature fingerprint, a random forest scored AUC about 0.90 with row-level k-fold and about 0.50 with group k-fold: the true skill was zero.
> Rules: split by the unit you will predict for (user, patient, store), by time when the future is predicted from the past, and stratify when classes are rare.
> Taught in [Train, Validation and Test Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).

### Problem 4: feature selection and leakage

A candidate selects the 20 features most correlated with the label from 5,000, then reports 5-fold cross-validated accuracy of about 0.89 with 100 rows.
What is wrong?

> [!success]- Solution
> Selection used the labels of all rows, including those later used for validation, so the validation folds are no longer unseen.
> The labels in this example are pure noise: selecting inside each training fold (a pipeline) gives about 0.44, chance level.
> Every step that looks at the target (selection, target encoding, tuning, oversampling) must sit inside the cross-validation loop.
> Taught in [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md).

### Problem 5: other forms of leakage

Name three leaks you have seen or would look for.

> [!success]- Solution
> **Target leakage**: a feature recorded after the outcome (a "cancellation reason" field when predicting churn).
> **Temporal leakage**: random splits on time-ordered data, or features computed with future values (a rolling mean centered on today).
> **Preprocessing leakage**: scaling, imputation or encoding fitted on the full dataset.
> **Duplicate leakage**: near-identical rows in train and test.
> Detection: suspiciously high scores, a single dominant feature, and a check that every feature is available at prediction time.
> Taught in [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

### Problem 6: one percent positives

You are predicting a 1 percent event.
What changes in your approach?

> [!success]- Solution
> Metrics first: accuracy is useless (always negative scores 99 percent); use PR AUC, precision and recall at an operating point, or expected cost.
> Splits: stratify, and make sure validation has enough positives for stable estimates.
> Training: class weights or resampling can help some models, but they distort probabilities, so recalibrate; often the better lever is threshold choice on a calibrated model.
> Features: rare events often need better signals more than clever resampling.
> Taught in [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

### Problem 7: what ROC AUC means

Scores for labels (1, 0, 1, 0, 0) are (0.8, 0.6, 0.4, 0.3, 0.1).
What is the AUC, and what does it measure?

> [!success]- Solution
> AUC is the probability that a random positive is scored above a random negative.
> There are $2 \times 3 = 6$ positive-negative pairs; only (0.4 versus 0.6) is misordered, so AUC $= 5/6 = 0.833$.
> It ignores the threshold and the class ratio, which makes it good for comparing rankers and poor for judging a rare-event model's flagged list.
> Taught in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

### Problem 8: calibration

When do you need calibrated probabilities, and how do you get them?

> [!success]- Solution
> When the probability itself drives a decision: expected-value thresholds, pricing, risk limits, or combining models.
> Check with a reliability diagram and the Brier score or log loss; fix with Platt scaling (a logistic fit on scores) or isotonic regression on held-out data.
> Naive Bayes is a classic offender: on a 20-feature problem with redundant features it scored Brier about 0.088; isotonic calibration lowered it to about 0.081 with AUC essentially unchanged at about 0.953, because an isotonic map roughly preserves the ranking (up to ties it creates and the averaging of the 5 cross-validation fold models).
> Taught in [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).

### Problem 9: interpreting a logistic regression coefficient

A coefficient on "number of support tickets" is 0.7.
Explain it to a product manager.

> [!success]- Solution
> Each additional ticket multiplies the odds of churn by $e^{0.7} = 2.01$, holding the other features fixed.
> Odds, not probability: at a 5 percent baseline the probability roughly doubles, at 50 percent it rises to about 67 percent.
> It is an association: tickets may mark frustrated users rather than cause churn, and correlated features change the coefficient's meaning.
> Taught in [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) and [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md).

### Problem 10: multicollinearity

Two features have correlation 0.95.
What happens to a linear model, and does it matter for prediction?

> [!success]- Solution
> Coefficients become unstable and their standard errors inflate; the variance inflation factor is $1/(1-R_j^2)$, about $1/(1 - 0.95^2) = 10.3$ in the population and about 9.7 in a sample of 2,000.
> Predictions are fine as long as the correlation holds in production; interpretation is not, because the model cannot separate the two effects.
> Remedies: drop or combine one, use ridge, or interpret the pair jointly.
> Taught in [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md); theory in The-Quant-Prep's [Regression Diagnostics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md).

### Problem 11: a decision tree split by hand

A node has 50 positives and 50 negatives.
A split sends 40 positives and 10 negatives left, and 10 positives and 40 negatives right.
What is the Gini gain?

> [!success]- Solution
> Parent Gini $= 1 - 0.5^2 - 0.5^2 = 0.5$.
> Each child: $1 - 0.8^2 - 0.2^2 = 0.32$; weighted average $0.32$.
> Gain $= 0.5 - 0.32 = 0.18$.
> Trees pick the split with the largest impurity decrease; entropy gives similar choices.
> Taught in [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md); the worked Gini example is in The-Quant-Prep's [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md).

### Problem 12: random forests versus gradient boosting

How do they differ, and why does a forest stop improving with more trees?

> [!success]- Solution
> A random forest averages deep, decorrelated trees to cut **variance**; boosting adds shallow trees sequentially, each fitting the current errors, to cut **bias**.
> The variance of an average of $B$ trees each with variance $\sigma^2$ and pairwise correlation $\rho$ is $\rho\sigma^2 + (1-\rho)\sigma^2/B$.
> With $\rho = 0.3$: 1.0 for one tree, 0.370 for 10, 0.307 for 100, and a floor of 0.3; random feature subsets help by lowering $\rho$.
> More trees never hurt a forest, but boosting overfits with too many rounds, so it needs early stopping and a small learning rate.
> Taught in [Bagging and Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md) and [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).

### Problem 13: tuning gradient boosting

What would you tune first in LightGBM or XGBoost, and how?

> [!success]- Solution
> Fix a moderate learning rate (0.05 to 0.1) and use early stopping on a validation set to choose the number of trees.
> Then tune tree complexity (number of leaves or depth, minimum samples per leaf), then sampling (row and column subsampling), then regularization terms.
> Finally lower the learning rate and raise the trees for the last bit of accuracy.
> Use the right split for early stopping (grouped or temporal) or it will overfit the validation set.
> Taught in [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).

### Problem 14: k-means and feature scaling

You cluster customers on age (years) and income (dollars).
The clusters look like income bands.
Why?

> [!success]- Solution
> k-means minimizes Euclidean distance, so the feature with the largest numeric spread dominates.
> In a simulation with three true age groups and an irrelevant income feature, unscaled k-means had adjusted Rand index about 0 (pure income bands), standardized k-means about 0.42, and age alone about 0.98.
> Lessons: scale features, and choose features deliberately, because an irrelevant feature still pulls the clusters once scaled.
> Taught in [k-Means and Variants](../10-Unsupervised-Learning/02-k-Means-and-Variants.md) and [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md).

### Problem 15: PCA and standardization

Should you standardize before PCA?

> [!success]- Solution
> Usually yes, when features are in different units: PCA finds directions of maximum variance, so a feature measured in large units takes the first component.
> With one feature of standard deviation 1,000 and two of 1, the first component explains essentially all the variance unscaled; standardized, the three independent features share it and the first explains about 0.35.
> Do not standardize when the units are comparable and variance is meaningful (pixel intensities, returns in the same currency).
> Taught in [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md); the math is in The-Quant-Prep's [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md).

### Problem 16: the curse of dimensionality

Why does k-nearest neighbors degrade with many features?

> [!success]- Solution
> In high dimensions distances concentrate: the nearest and farthest points become almost equally far.
> For 500 uniform points and a random query, (max minus min) over min distance is about 57.8 in 2 dimensions, about 0.38 in 100, and about 0.12 in 1,000, so "nearest" carries little information.
> Remedies: feature selection, dimensionality reduction, learned embeddings, or models that do not rely on raw distances.
> Taught in [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) and [k-Nearest Neighbors](../09-Supervised-Learning/03-k-Nearest-Neighbors.md).

### Problem 17: feature importance traps

A random forest ranks a customer ID column as the second most important feature.
What is going on?

> [!success]- Solution
> Impurity-based importance (MDI) is computed on training data and favors features with many possible split points, such as IDs and continuous noise (Strobl et al., 2007).
> In a simulation with one real signal and a unique random ID, MDI gave the ID about 0.34 of total importance; permutation importance on held-out data gave it about 0 and the signal about 0.21.
> Use permutation importance or SHAP on held-out data, and remember that correlated features share or steal importance.
> Taught in [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md); MDI versus MDA detail in The-Quant-Prep's [Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md).

### Problem 18: missing values

How do you handle missing data in a model?

> [!success]- Solution
> First ask why it is missing: missing completely at random, at random given observed data, or not at random (the value itself drives missingness).
> Options: simple imputation plus a missing indicator (the indicator often carries signal), model-based imputation (KNN, iterative), or models that handle missing values natively (histogram gradient boosting, LightGBM, XGBoost).
> Fit imputers inside the cross-validation pipeline, and impute identically in serving.
> Taught in [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md).

### Problem 19: a categorical feature with 50,000 levels

How would you encode a zip-code or merchant-ID feature?

> [!success]- Solution
> One-hot explodes the width and starves rare levels.
> Options: target (mean) encoding computed out of fold with smoothing toward the global mean, frequency encoding, hashing, grouping rare levels into "other", or learned embeddings; CatBoost's ordered target statistics avoid the leak automatically.
> The trap is target encoding on the full training set, which leaks the label into the feature.
> Taught in [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).

### Problem 20: why naive Bayes works

Its independence assumption is almost always false.
Why does it still classify well?

> [!success]- Solution
> Classification needs only the right **ranking** of class posteriors, not correct probabilities.
> Violated independence double-counts correlated evidence, which pushes probabilities toward 0 and 1 (poor calibration) but often leaves the argmax correct.
> It is fast, needs little data, and is a strong baseline for text.
> Calibrate it if you need probabilities (Problem 8).
> Taught in [Naive Bayes](../09-Supervised-Learning/04-Naive-Bayes.md).

### Problem 21: support vector machines

What do $C$ and $\gamma$ control in an RBF SVM?

> [!success]- Solution
> $C$ trades margin width against training errors: large $C$ fits the training data tightly (low bias, high variance), small $C$ allows more violations for a wider margin.
> $\gamma$ sets the RBF kernel's reach: large $\gamma$ makes each support vector's influence local and the boundary wiggly; small $\gamma$ makes it smooth.
> Tune them together on a log grid, and always scale features first.
> Taught in [Support Vector Machines](../09-Supervised-Learning/05-Support-Vector-Machines.md).

### Problem 22: vanishing gradients

Why did deep sigmoid networks train poorly, and what fixed it?

> [!success]- Solution
> Backpropagation multiplies one local derivative per layer; the sigmoid's derivative is at most 0.25, so through 10 layers the gradient can shrink by $0.25^{10} = 9.54 \times 10^{-7}$.
> Fixes: ReLU-family activations, careful initialization (Xavier, He), normalization layers, residual connections, and for sequences, gated units (LSTM, GRU).
> Taught in [Neural Network Fundamentals](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md) and [Recurrent Networks](../11-Deep-Learning/06-Recurrent-Networks-LSTM-and-GRU.md).

### Problem 23: dropout and batch normalization

What do they do, and how do they behave at inference?

> [!success]- Solution
> Dropout randomly zeros activations during training, which acts like training an ensemble of subnetworks and reduces co-adaptation; at inference it is turned off (with scaling handled during training in the inverted form).
> Batch normalization normalizes each feature over the mini-batch, stabilizing and speeding training; at inference it uses running averages of the mean and variance.
> The classic bug is forgetting `model.eval()`, which leaves dropout on and batch statistics live.
> Taught in [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md) and [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md).

### Problem 24: random versus grid search

Why is random search usually better than grid search?

> [!success]- Solution
> Usually only a few hyperparameters matter; a grid wastes trials repeating the same values of the important ones, while random search tries a new value of every parameter on each trial (Bergstra and Bengio, 2012).
> If the best 5 percent of the space counts as a success, 60 random trials hit it with probability $1 - 0.95^{60} = 0.954$; 59 trials suffice for 95 percent, whatever the dimension.
> Beyond that, Bayesian optimization and successive halving spend trials more cleverly.
> Taught in [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).

### Problem 25: offline gains, no online gain

Your new ranking model improves offline AUC by 2 points, but the A/B test shows no lift.
Why might that be?

> [!success]- Solution
> The offline metric may not track the business metric (AUC over all items versus clicks on the top 3 slots); offline data come from the old model's exposure, so they are biased toward what it showed (position and selection bias); training-serving skew or stale features in production; novelty or learning effects; or the test was underpowered for the realistic effect.
> Check: compute the offline metric on the slots users actually see, replay with counterfactual estimators, verify feature parity, and size the test for the expected effect.
> Taught in [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md) and [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md).

### Problem 26: a model that decays in production

A churn model's precision fell from 0.40 to 0.25 over three months.
How do you investigate?

> [!success]- Solution
> Rule out data problems first (schema changes, nulls, pipeline breaks), then check input and prediction drift, then performance by segment once labels arrive.
> Distinguish covariate shift (new kinds of users), label shift (the churn rate itself changed, which moves precision at a fixed threshold even if the model is fine) and concept drift (the same users now behave differently).
> Remedies range from recalibration or a threshold change (label shift) to retraining on recent data (concept drift); put a retraining policy and monitoring in place.
> Taught in [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).

### Problem 27: explaining a model to stakeholders

A loan officer asks why an applicant was declined.
How do you explain the prediction?

> [!success]- Solution
> Give a local explanation: SHAP values (additive contributions that sum to the prediction minus the baseline) or the top reason codes, phrased in business terms.
> Add a counterfactual ("approval would need utilization below 40 percent") if the features are actionable.
> Caveats: explanations describe the model, not the world; correlated features split credit arbitrarily; regulated decisions may require an inherently interpretable model or monotonic constraints, and a fairness review.
> Taught in [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md), [Interpretable Models](../09-Supervised-Learning/10-Interpretable-Models-GAMs-and-Rule-Lists.md) and [Fairness and Bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).

## Flashcards

#flashcards/ds/int

Training error low, validation error much higher: what is it and what helps?
?
High variance (overfitting); more data, regularization, simpler models, fewer features or bagging help.

Why does L1 regularization produce exact zeros?
?
Its constraint region has corners on the axes and its subgradient at zero is $[-\lambda, \lambda]$, so small-gradient coefficients stay exactly at zero.

How should you cross-validate when each user contributes many rows?
?
Group k-fold by user, so no user appears in both training and validation.

Name four kinds of data leakage.
?
Target leakage, temporal leakage, preprocessing leakage (fitting transforms on all data) and duplicate leakage.

What does ROC AUC equal?
?
The probability that a randomly chosen positive is scored above a randomly chosen negative.

Interpret a logistic coefficient of 0.7.
?
One more unit multiplies the odds of the outcome by $e^{0.7} \approx 2$, holding other features fixed.

Why does a random forest's variance stop falling as you add trees?
?
The ensemble variance is $\rho\sigma^2 + (1-\rho)\sigma^2/B$, which floors at $\rho\sigma^2$ set by tree correlation.

Why is impurity-based feature importance misleading?
?
It is computed on training data and favors high-cardinality or continuous features, even pure noise such as an ID; use permutation importance on held-out data.

Why is random search better than grid search?
?
Few hyperparameters matter, and random search tries a new value of each on every trial; 60 trials find the top 5 percent with probability 0.95.

## Connections

- Before this: [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md), [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- More practice: [Machine Learning Problem Set](../08-Machine-Learning-Foundations/14-Machine-Learning-Problem-Set.md).
- Next: [ML System Design Interviews](07-ML-System-Design-Interviews.md) for the open-ended version of these questions.
- In The-Quant-Prep: [ML Problem Set for finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/11-ML-Problem-Set.md) for the same ideas under non-stationary, low signal-to-noise data.
- In The-Distinguished-Engineer: [LLM foundations](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations) for transformer and LLM questions in ML-engineer loops.
- Labs: [Machine Learning Codebasics](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics) (one folder per algorithm) and [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn).

## Further reading

- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning*, 2nd edition (Springer, 2021): the clearest source for most of these answers.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd edition (Springer, 2009): the deeper version.
- Bergstra and Bengio, "Random Search for Hyper-Parameter Optimization", *JMLR* 13 (2012).
- Strobl, Boulesteix, Zeileis and Hothorn, "Bias in random forest variable importance measures", *BMC Bioinformatics* 8 (2007).
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022): production-flavored follow-ups.
