---
type: reference
status: solid
sources: []
---

# Glossary

Data science terms from A to Z, each defined in one line and linked to the note that teaches it.
Use it to decode jargon in a paper or an interview question, then follow the link for the full treatment.
Terms owned by a sibling vault (probability theory, OLS derivations, LLM internals) are defined here only as far as a data scientist needs them; the linked note points onward.

## A

- **A/A test**: An experiment where both groups get the same experience, used to validate the randomization and the analysis pipeline; see [AB Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).
- **A/B test**: A randomized controlled experiment comparing a control and a treatment on a pre-registered metric; see [AB Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).
- **Accuracy**: The fraction of all predictions that are correct; misleading when classes are imbalanced; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Activation function**: The nonlinearity (ReLU, sigmoid, tanh, GELU) applied after each linear layer of a neural network; see [Neural Network Fundamentals and Backpropagation](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md).
- **Adam**: An optimizer that combines momentum with per-parameter step sizes scaled by a running estimate of squared gradients; see [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).
- **Adjusted R-squared**: R-squared penalized for the number of predictors, so adding useless features lowers it; see [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- **Alpha spending**: A rule that allocates the total false-positive budget across interim looks at an experiment; see [Sequential Testing and Always Valid Inference](../07-Experimentation-and-Causal-Inference/06-Sequential-Testing-and-Always-Valid-Inference.md).
- **Anomaly detection**: Finding observations that do not fit the pattern of the rest of the data, usually with few or no labels; see [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md).
- **Apriori**: An algorithm that finds frequent itemsets by pruning any set whose subsets are infrequent; see [Association Rules and Market Basket Analysis](../10-Unsupervised-Learning/10-Association-Rules-and-Market-Basket-Analysis.md).
- **ARIMA**: A forecasting model combining autoregression, differencing and moving-average terms; see [ARIMA and SARIMA in Practice](../14-Time-Series-and-Forecasting/03-ARIMA-and-SARIMA-in-Practice.md).
- **Attention**: A soft lookup that weights value vectors by the similarity between a query and a set of keys; see [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md).
- **Autocorrelation (ACF)**: The correlation of a series with its own lagged values, plotted against the lag; see [Time Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md).
- **Autoencoder**: A network trained to reconstruct its input through a bottleneck, learning a compressed representation; see [Autoencoders and Variational Autoencoders](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md).
- **Average precision (PR AUC)**: The area under the precision-recall curve; its random baseline is the positive rate; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

## B

- **Backpropagation**: The chain rule applied in reverse through a computation graph to get gradients of the loss; see [Neural Network Fundamentals and Backpropagation](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md).
- **Bag of words**: A text representation that counts word occurrences and ignores order; see [Bag of Words TF IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md).
- **Bagging**: Training models on bootstrap resamples and averaging them to reduce variance; see [Bagging and Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md).
- **Baseline model**: The simplest reasonable predictor (majority class, mean, last value) that any real model must beat; see [The Machine Learning Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md).
- **Batch normalization**: Normalizing each feature across the mini-batch to stabilize and speed up training; see [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).
- **Bayesian inference**: Updating a prior distribution with the likelihood of the data to obtain a posterior distribution; see [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md).
- **Bias-variance trade-off**: Expected error splits into bias, variance and noise; reducing one of the first two often increases the other; see [Bias Variance Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- **BM25**: A ranking function that scores documents by saturated term frequency, inverse document frequency and length normalization; see [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md).
- **Bootstrap**: Resampling the data with replacement to estimate the sampling distribution of a statistic; see [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md).
- **Box plot**: A plot of the median, quartiles and outlying points of a distribution; see [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md).
- **BPE (byte-pair encoding)**: A subword tokenizer that repeatedly merges the most frequent adjacent symbol pair; see [Text Preprocessing and Tokenization](../12-Natural-Language-Processing/01-Text-Preprocessing-and-Tokenization.md).
- **Brier score**: The mean squared difference between predicted probabilities and binary outcomes; see [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).

## C

- **Calibration**: Agreement between predicted probabilities and observed frequencies; see [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).
- **Categorical encoding**: Turning categories into numbers, for example one-hot, ordinal, target or hashing encoding; see [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- **Censoring**: Incomplete observation of an event time, for example a customer who has not churned yet; see [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md).
- **Central limit theorem**: The sample mean of many independent draws is approximately normal, more slowly when the data are skewed; see [Sampling and the Central Limit Theorem in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).
- **Change-point detection**: Locating times where the statistical behavior of a series shifts; see [Time Series Anomaly and Change Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).
- **Chi-square test**: A test comparing observed and expected counts in a contingency table; see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).
- **Churn**: Customers stopping their use of a product, defined over a chosen inactivity window; see [Customer Analytics Churn CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md).
- **CLIP**: A model trained to align images and captions in a shared embedding space, enabling zero-shot classification; see [Vision Transformers and Multimodal Models](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md).
- **Cluster randomization**: Randomizing groups of units together to contain interference between them; see [Experiment Pitfalls SRM Peeking Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Clustering**: Grouping observations so that members of a group are more similar to each other than to others; see [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md).
- **Cohen's d**: A standardized mean difference, the gap between means divided by the pooled standard deviation; see [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).
- **Cohort analysis**: Tracking groups of users who started in the same period to compare behavior over their lifetime; see [Funnels Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).
- **Collider**: A variable caused by two others; conditioning on it creates a spurious association between them; see [Causal Inference Foundations Potential Outcomes and DAGs](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- **Concept drift**: A change in the relationship between features and target after deployment; see [Monitoring Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- **Conditional average treatment effect (CATE)**: The average treatment effect for units with a given set of covariates; see [Heterogeneous Treatment Effects and Uplift Modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md).
- **Confidence interval**: A range produced by a procedure that covers the true parameter in a stated fraction of repeated samples; see [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).
- **Conformal prediction**: A distribution-free method that turns any model's residuals into intervals with guaranteed coverage; see [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).
- **Confounder**: A common cause of treatment and outcome that biases naive comparisons; see [Causal Inference Foundations Potential Outcomes and DAGs](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- **Confusion matrix**: The table of true and false positives and negatives at a given threshold; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Convolution**: Sliding a small learned filter over an input so the same weights detect a pattern anywhere; see [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md).
- **Copy-on-write**: The pandas 3 rule that derived objects never modify their parent, so chained assignment never works; see [pandas Data Model Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md).
- **Correlation**: A measure of association between two variables, linear (Pearson) or monotonic (Spearman, Kendall); see [Correlation Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md).
- **Cosine similarity**: The cosine of the angle between two vectors, ignoring their lengths; see [Distance Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- **Cost-complexity pruning**: Removing tree branches whose impurity reduction does not justify their size under a penalty alpha; see [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md).
- **CRISP-DM**: A six-phase process model: business understanding, data understanding, preparation, modeling, evaluation, deployment; see [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md).
- **Cross-entropy**: The expected code length under a model distribution; minimizing it is maximum likelihood for classification; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- **Cross-validation**: Rotating which part of the data is held out to estimate generalization error more stably; see [Train Validation Test Splits and Cross Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- **CUPED**: Adjusting an experiment metric with a pre-period covariate, cutting variance by the squared correlation; see [Variance Reduction CUPED and Stratification](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md).
- **Curse of dimensionality**: In high dimensions distances concentrate, data become sparse and neighborhoods stop being local; see [Distance Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- **Customer lifetime value (CLV)**: The expected total margin a customer generates over their relationship with the business; see [Customer Analytics Churn CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md).

## D

- **Data contract**: An agreed, enforced schema and set of guarantees between a data producer and its consumers; see [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md).
- **Data drift**: A change in the input feature distribution after deployment; see [Monitoring Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- **Data leakage**: Information in training that would not be available at prediction time, inflating offline scores; see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- **DBSCAN**: A clustering algorithm that grows clusters from dense core points and labels sparse points as noise; see [Density Based Clustering DBSCAN and HDBSCAN](../10-Unsupervised-Learning/04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md).
- **Decision tree**: A model that predicts by applying a sequence of learned if-then splits on features; see [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md).
- **Delta method**: A first-order approximation for the variance of a function of estimates, used for ratio metrics; see [Metrics for Experiments Guardrails and OEC](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).
- **Dice coefficient**: Twice the overlap of two masks divided by their total size, a segmentation metric and loss; see [Image Segmentation](../13-Computer-Vision/05-Image-Segmentation.md).
- **Difference-in-differences**: Estimating an effect as the change in the treated group minus the change in a comparison group; see [Difference in Differences and Synthetic Control](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md).
- **Differential privacy**: A guarantee that an output barely changes when any one person's data is added or removed; see [Privacy Preserving Data Science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md).
- **Diffusion model**: A generative model trained to reverse a gradual noising process, step by step; see [Diffusion Models](../11-Deep-Learning/11-Diffusion-Models.md).
- **Dimensionality reduction**: Mapping data to fewer features while keeping most of the useful structure; see [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md).
- **Dropout**: Randomly zeroing units during training so the network cannot rely on any single one; see [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).

## E

- **Early stopping**: Halting training when validation loss stops improving, a simple form of regularization; see [Bias Variance Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- **Effect size**: The magnitude of a difference or association, reported with its uncertainty, independent of sample size; see [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).
- **Elastic net**: Linear regression with a mix of L1 and L2 penalties; see [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md).
- **Embedding**: A dense learned vector that represents a discrete item such as a word, user or product; see [Word Embeddings](../12-Natural-Language-Processing/03-Word-Embeddings.md).
- **Empirical risk minimization**: Choosing the model that minimizes average loss on the training data, as a proxy for expected loss; see [The Machine Learning Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md).
- **Entity resolution**: Deciding which records refer to the same real-world entity; see [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md).
- **Entropy**: The expected surprise of a distribution, the minimum average bits needed to encode its outcomes; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- **Epoch**: One full pass over the training data; see [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md).
- **Exploratory data analysis (EDA)**: Question-driven summarizing and plotting to understand data before modeling; see [Exploratory Data Analysis Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md).
- **Exponential smoothing (ETS)**: Forecasting with exponentially weighted averages of level, trend and seasonality; see [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md).

## F

- **F1 score**: The harmonic mean of precision and recall; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Fairness metric**: A group-level criterion such as demographic parity or equalized odds that compares model behavior across groups; see [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).
- **False discovery rate**: The expected fraction of rejected hypotheses that are actually null; see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).
- **Feature engineering**: Creating model inputs from raw data using domain knowledge and transformations; see [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- **Feature importance**: A score of how much a model relies on each feature, for example permutation importance; see [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md).
- **Feature selection**: Choosing a subset of features with filter, wrapper or embedded methods, inside cross-validation; see [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md).
- **Fine-tuning**: Continuing to train a pretrained model on a new task, often with a small learning rate; see [Transfer Learning and Fine Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md).
- **Forecast horizon**: How far ahead a forecast predicts; see [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- **Funnel**: A sequence of steps users must complete, analyzed by conversion and drop-off at each step; see [Funnels Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).

## G

- **GAN**: A generator and a discriminator trained against each other until generated samples look real; see [Generative Adversarial Networks](../11-Deep-Learning/10-Generative-Adversarial-Networks.md).
- **Gaussian mixture model**: A density model made of weighted Gaussian components, fitted with EM; see [Gaussian Mixture Models and EM](../10-Unsupervised-Learning/05-Gaussian-Mixture-Models-and-EM.md).
- **Generalized additive model (GAM)**: A model that sums smooth functions of each feature, keeping per-feature effects readable; see [Interpretable Models GAMs and Rule Lists](../09-Supervised-Learning/10-Interpretable-Models-GAMs-and-Rule-Lists.md).
- **Generalized linear model (GLM)**: A linear predictor linked to the mean of an exponential-family outcome, such as logistic or Poisson regression; see [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md).
- **Gini impurity**: The probability that two random draws from a node have different classes, used to choose splits; see [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md).
- **Gradient boosting**: Building an ensemble by fitting each new tree to the negative gradient of the loss of the current ensemble; see [Gradient Boosting XGBoost LightGBM and CatBoost](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).
- **Gradient descent**: Iteratively moving parameters against the gradient of the loss; see [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).
- **Graph neural network**: A network that updates node representations by passing and aggregating messages along edges; see [Graph Neural Networks](../15-Applied-Domains/04-Graph-Neural-Networks.md).
- **Group k-fold**: Cross-validation that keeps all rows of a group in the same fold to avoid leakage; see [Train Validation Test Splits and Cross Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- **Guardrail metric**: A metric that must not degrade for a launch, regardless of the primary metric; see [Metrics for Experiments Guardrails and OEC](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

## H

- **Hierarchical clustering**: Building a tree of nested clusters by repeatedly merging the closest groups; see [Hierarchical Clustering](../10-Unsupervised-Learning/03-Hierarchical-Clustering.md).
- **Holt-Winters**: Exponential smoothing with level, trend and seasonal components; see [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md).
- **Hyperparameter**: A setting chosen before training, such as tree depth or learning rate, tuned on validation data; see [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).

## I

- **Imputation**: Filling missing values with estimates, ideally inside the cross-validation pipeline; see [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md).
- **Information gain**: The reduction in entropy from a split, used by decision trees; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- **Instrumental variable**: A variable that moves treatment but affects the outcome only through treatment; see [Regression Discontinuity and Instrumental Variables](../07-Experimentation-and-Causal-Inference/11-Regression-Discontinuity-and-Instrumental-Variables.md).
- **Interaction term**: A product of predictors that lets the effect of one depend on the level of another; see [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- **Interquartile range (IQR)**: The spread between the 25th and 75th percentiles; see [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md).
- **Intersection over union (IoU)**: The overlap area of two boxes or masks divided by the area of their union; see [Object Detection](../13-Computer-Vision/04-Object-Detection.md).
- **Isolation forest**: An anomaly detector that scores points by how few random splits isolate them; see [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md).

## J

- **Jaccard similarity**: The size of the intersection of two sets divided by the size of their union; see [Distance Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- **Jacobian**: The matrix of partial derivatives of a vector-valued function with respect to its inputs; see [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md).

## K

- **k-means**: Clustering by alternating between assigning points to the nearest centroid and recomputing centroids; see [k Means and Variants](../10-Unsupervised-Learning/02-k-Means-and-Variants.md).
- **k-nearest neighbors**: Predicting from the labels of the k closest training points; see [k Nearest Neighbors](../09-Supervised-Learning/03-k-Nearest-Neighbors.md).
- **Kaplan-Meier estimator**: A nonparametric estimate of the survival curve that handles right censoring; see [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md).
- **Kernel trick**: Computing inner products in a high-dimensional feature space through a kernel function, without building the features; see [Distance Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- **KL divergence**: The expected extra code length from using one distribution to encode another; not symmetric; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).

## L

- **Lasso**: Linear regression with an L1 penalty, which sets some coefficients exactly to zero; see [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md).
- **Layer normalization**: Normalizing across the features of each example, the normalization used in transformers; see [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).
- **Learning curve**: Training and validation score plotted against training set size, diagnosing bias versus variance; see [Bias Variance Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- **Learning rate**: The step size of an optimizer, the most important deep learning hyperparameter; see [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md).
- **Learning to rank**: Training models to order items, with pointwise, pairwise or listwise losses; see [Search Ranking and Learning to Rank](../15-Applied-Domains/02-Search-Ranking-and-Learning-to-Rank.md).
- **Lift (association rules)**: How much more often two items co-occur than if they were independent; see [Association Rules and Market Basket Analysis](../10-Unsupervised-Learning/10-Association-Rules-and-Market-Basket-Analysis.md).
- **Log loss**: The negative mean log-probability assigned to the true labels; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Logistic regression**: A linear model of the log-odds of a binary outcome, fitted by maximum likelihood; see [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md).
- **LoRA**: Fine-tuning by learning a low-rank update to frozen weight matrices; see [Transfer Learning and Fine Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md).
- **LSTM**: A recurrent unit with gates that control what to keep, forget and output, easing vanishing gradients; see [Recurrent Networks LSTM and GRU](../11-Deep-Learning/06-Recurrent-Networks-LSTM-and-GRU.md).

## M

- **MAE**: Mean absolute error, the average absolute residual; minimized by the median; see [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- **Mahalanobis distance**: Distance that accounts for feature scales and correlations through the inverse covariance matrix; see [Distance Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).
- **MAPE**: Mean absolute percentage error; undefined at zero actuals and biased toward under-forecasting; see [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- **MASE**: Mean absolute scaled error, forecast error divided by the in-sample error of a naive forecast; see [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- **Matrix factorization**: Approximating a matrix as a product of low-rank factors, for example SVD or NMF; see [Matrix Factorization SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md).
- **Mean average precision (mAP)**: The detection metric averaging precision over recall levels, classes and IoU thresholds; see [Object Detection](../13-Computer-Vision/04-Object-Detection.md).
- **Merge (join)**: Combining tables on key columns, with inner, left, right or outer semantics; see [pandas Joins Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md).
- **Minimum detectable effect (MDE)**: The smallest true effect an experiment of a given size detects with the target power; see [Power Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).
- **Missing at random (MAR)**: Missingness that depends only on observed data, not on the missing values themselves; see [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md).
- **Mixed-effects model**: A regression with random effects that partially pool estimates across groups; see [Mixed Effects and Hierarchical Models](../06-Statistics-for-Data-Science/10-Mixed-Effects-and-Hierarchical-Models.md).
- **Model card**: A short document stating a model's intended use, data, evaluation and limitations; see [Ethics Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).
- **Model registry**: A versioned store of trained models with their lineage and deployment stage; see [Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md).
- **Multi-armed bandit**: Sequentially allocating traffic among options to balance exploring and exploiting; see [Multi Armed Bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md).
- **Multicollinearity**: Strong correlation among predictors, which inflates coefficient standard errors; see [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).

## N

- **Naive Bayes**: A classifier applying Bayes' rule under the assumption that features are conditionally independent; see [Naive Bayes](../09-Supervised-Learning/04-Naive-Bayes.md).
- **Named entity recognition**: Labeling spans of text as people, organizations, places and other entity types; see [Sequence Labeling and Named Entity Recognition](../12-Natural-Language-Processing/05-Sequence-Labeling-and-Named-Entity-Recognition.md).
- **nDCG**: Normalized discounted cumulative gain, a ranking metric that rewards relevant items near the top; see [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md).
- **Nested cross-validation**: An outer loop for evaluation around an inner loop for tuning, avoiding optimistic scores; see [Train Validation Test Splits and Cross Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- **Non-maximum suppression**: Removing overlapping detection boxes that are not the highest-scoring in their neighborhood; see [Object Detection](../13-Computer-Vision/04-Object-Detection.md).
- **North star metric**: The single metric that best captures the value a product delivers to users; see [Metrics Design North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md).
- **Novelty effect**: A temporary change in behavior caused by a feature being new rather than better; see [Experiment Pitfalls SRM Peeking Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Null hypothesis**: The default claim of no effect that a test tries to reject; see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).

## O

- **Odds ratio**: The ratio of the odds of an outcome between two groups, the exponentiated logistic coefficient; see [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md).
- **One-hot encoding**: Representing a category as a vector with a single 1 in its own column; see [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- **Out-of-bag error**: Error measured on the rows each bootstrap sample left out, a free validation estimate for forests; see [Bagging and Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md).
- **Outlier**: A value far from the rest, which may be an error or a genuine extreme; see [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md).
- **Overall evaluation criterion (OEC)**: The single agreed metric, or weighted combination, that decides an experiment; see [Metrics for Experiments Guardrails and OEC](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).
- **Overfitting**: Fitting noise in the training data so performance on new data suffers; see [Bias Variance Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).

## P

- **p-value**: The probability of a result at least as extreme as observed if the null hypothesis were true; see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).
- **Parquet**: A compressed columnar file format with a schema, the default for analytical data; see [Reading and Writing Data Files](../04-Data-Acquisition-and-Wrangling/01-Reading-and-Writing-Data-Files.md).
- **Partial dependence plot**: The average model prediction as one feature varies, holding the data distribution of the others; see [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md).
- **PCA**: Projecting data onto the orthogonal directions of maximum variance; see [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md).
- **Peeking**: Checking significance repeatedly and stopping at the first win, which inflates false positives; see [Experiment Pitfalls SRM Peeking Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Permutation test**: Building a null distribution by shuffling labels and recomputing the statistic; see [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md).
- **Perplexity**: The exponentiated cross-entropy of a language model, an effective branching factor; see [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- **Pinball loss**: The asymmetric loss minimized by a quantile forecast; see [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).
- **Pipeline (scikit-learn)**: A chain of transformers and an estimator fitted as one object, preventing preprocessing leakage; see [scikit learn API Pipelines and ColumnTransformer](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md).
- **Population stability index (PSI)**: A binned divergence between training and live feature distributions used to flag drift; see [Monitoring Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- **Power**: The probability that a test rejects the null when a specified true effect exists; see [Power Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).
- **Precision**: Of the cases flagged positive, the fraction that are truly positive; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Propensity score**: The probability of receiving treatment given covariates, used for matching or weighting; see [Matching Propensity Scores and Weighting](../07-Experimentation-and-Causal-Inference/09-Matching-Propensity-Scores-and-Weighting.md).

## Q

- **Q-learning**: Learning action values from experience with the Bellman optimality update, without a model of the environment; see [Reinforcement Learning Fundamentals](../15-Applied-Domains/05-Reinforcement-Learning-Fundamentals.md).
- **QQ plot**: A plot of sample quantiles against theoretical quantiles; a straight line means the distribution fits; see [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md).
- **Quantile forecast**: A forecast of a chosen quantile of the future distribution rather than its mean; see [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).

## R

- **Random forest**: Bagged decision trees that also sample features at each split to decorrelate the trees; see [Bagging and Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md).
- **Recall**: Of the truly positive cases, the fraction the model flags; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Recommender system**: A model that ranks items for a user from past interactions and item or user features; see [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md).
- **Regression discontinuity**: Estimating an effect by comparing units just above and below a treatment cutoff; see [Regression Discontinuity and Instrumental Variables](../07-Experimentation-and-Causal-Inference/11-Regression-Discontinuity-and-Instrumental-Variables.md).
- **Regularization**: Constraining a model, for example with a penalty, to reduce variance and overfitting; see [Bias Variance Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md).
- **Reinforcement learning**: Learning a policy that maximizes cumulative reward through interaction with an environment; see [Reinforcement Learning Fundamentals](../15-Applied-Domains/05-Reinforcement-Learning-Fundamentals.md).
- **Residual connection**: Adding a layer's input to its output so very deep networks remain trainable; see [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md).
- **Retention curve**: The fraction of a cohort still active after each period since it started; see [Funnels Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).
- **RMSE**: Root mean squared error, which penalizes large errors more than MAE; see [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- **ROC AUC**: The probability that a random positive is scored above a random negative; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

## S

- **Sample ratio mismatch (SRM)**: A significant gap between the planned and observed split of units, signaling a broken experiment; see [Experiment Pitfalls SRM Peeking Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
- **Seasonality**: A pattern that repeats with a fixed period, such as day of week; see [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md).
- **Self-attention**: Attention in which queries, keys and values all come from the same sequence; see [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md).
- **Semantic search**: Retrieving documents by embedding similarity rather than keyword overlap; see [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md).
- **SHAP**: Shapley-value attributions that split a prediction among features fairly; see [Model Interpretability and Explainability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md).
- **Silhouette score**: A per-point measure of how much closer a point is to its own cluster than to the next one; see [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md).
- **Simpson's paradox**: A trend that appears in every subgroup but reverses when the groups are combined; see [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md).
- **SMOTE**: Oversampling the minority class by interpolating between neighboring minority examples; see [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md).
- **Stacking**: Training a meta-model on out-of-fold predictions of several base models; see [Ensembles Stacking and Blending](../09-Supervised-Learning/09-Ensembles-Stacking-and-Blending.md).
- **Standard error**: The standard deviation of an estimate's sampling distribution; see [Sampling and the Central Limit Theorem in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).
- **Stationarity**: A series whose statistical properties do not change over time; see [Time Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md).
- **Stratified sampling**: Sampling separately within subgroups to guarantee their representation and reduce variance; see [Sampling and the Central Limit Theorem in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).
- **Support vector machine**: A classifier that finds the maximum-margin boundary, optionally in a kernel feature space; see [Support Vector Machines](../09-Supervised-Learning/05-Support-Vector-Machines.md).
- **Survival analysis**: Modeling time until an event when some event times are censored; see [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md).
- **Synthetic control**: Building a weighted combination of untreated units that tracks the treated unit before the intervention; see [Difference in Differences and Synthetic Control](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md).

## T

- **t-SNE**: A nonlinear embedding that preserves local neighborhoods for visualization, not global distances; see [Manifold Learning t SNE and UMAP](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md).
- **t-test**: A test for a difference in means, with Welch's version for unequal variances; see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).
- **Target encoding**: Replacing a category with the mean target for that category, computed out of fold to avoid leakage; see [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- **TF-IDF**: Term frequency weighted by inverse document frequency, so common words count less; see [Bag of Words TF IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md).
- **Thompson sampling**: A bandit strategy that plays each arm with the posterior probability that it is best; see [Multi Armed Bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md).
- **Threshold (decision)**: The score cutoff that turns a probability into a decision, best chosen from costs; see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- **Tidy data**: One variable per column, one observation per row and one type of unit per table; see [pandas Reshaping Pivot Melt and Tidy Data](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md).
- **Time-series cross-validation**: Rolling-origin evaluation that always trains on the past and tests on the future; see [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- **Tokenization**: Splitting text into units such as words or subwords for a model; see [Text Preprocessing and Tokenization](../12-Natural-Language-Processing/01-Text-Preprocessing-and-Tokenization.md).
- **Topic model**: A model that represents documents as mixtures of latent topics, such as LDA or NMF; see [Topic Modeling](../12-Natural-Language-Processing/04-Topic-Modeling.md).
- **Train-serving skew**: A difference between how features are computed in training and in production; see [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md).
- **Transfer learning**: Reusing a model trained on one task as the starting point for another; see [Transfer Learning and Fine Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md).
- **Transformer**: An architecture built from self-attention and feed-forward blocks with residual connections; see [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md).
- **Type I and type II errors**: A false positive (rejecting a true null) and a false negative (missing a real effect); see [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md).

## U

- **UMAP**: A fast nonlinear embedding based on a fuzzy nearest-neighbor graph; see [Manifold Learning t SNE and UMAP](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md).
- **Uplift modeling**: Predicting the change in outcome caused by treatment, to target who benefits most; see [Heterogeneous Treatment Effects and Uplift Modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md).

## V

- **Validation set**: Held-out data for tuning and model selection, separate from the final test set; see [Train Validation Test Splits and Cross Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- **Variational autoencoder**: An autoencoder with a probabilistic latent space trained by maximizing the ELBO; see [Autoencoders and Variational Autoencoders](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md).
- **Vectorization**: Replacing Python loops with whole-array operations executed in compiled code; see [NumPy Arrays Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md).
- **Vision transformer (ViT)**: A transformer applied to a sequence of image patches; see [Vision Transformers and Multimodal Models](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md).

## W

- **Weight decay**: Shrinking weights toward zero each step; decoupled from the gradient in AdamW; see [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).
- **Window function**: A SQL computation over a set of related rows, such as a running total or rank, without collapsing them; see [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md).
- **Winsorizing**: Capping extreme values at chosen percentiles instead of removing them; see [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md).
- **Word2vec**: Learning word vectors by predicting context words, typically with negative sampling; see [Word Embeddings](../12-Natural-Language-Processing/03-Word-Embeddings.md).

## X

- **XGBoost**: A regularized, highly optimized gradient boosting library; see [Gradient Boosting XGBoost LightGBM and CatBoost](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).

## Y

- **YOLO**: A family of one-stage detectors that predict boxes and classes in a single network pass; see [Object Detection](../13-Computer-Vision/04-Object-Detection.md).

## Z

- **z-score**: The number of standard deviations a value lies from the mean; see [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md).
