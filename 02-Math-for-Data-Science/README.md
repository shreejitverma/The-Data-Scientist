---
type: moc
status: solid
sources: []
---

# Math for Data Science

This section is mostly a bridge: probability, statistics theory and linear algebra are taught once, in The-Quant-Prep, and the tables below map every prerequisite to the note that owns it, with one line on why a data scientist needs it.
The four notes written here cover the math that is specific to machine learning and that The-Quant-Prep does not: matrix calculus and automatic differentiation, information theory, distances and kernels, and the stochastic and adaptive optimizers used to train models.

## How to study this section

Do not try to finish all the math before starting the rest of the vault; learn each prerequisite when a note that needs it sends you here.
For the analyst and product tracks, the probability and statistics tables are what matter, with linear algebra needed only for regression.
For the ML track, read the four notes in this section in order after QP 03-01 and 03-07, then return to the tables as later sections link back.
On a first pass, skip the QP notes marked "advanced use" in the tables; they matter for specific later topics, not for getting started.

```mermaid
flowchart LR
    LA[QP 03 linear algebra] --> MC[01 Matrix calculus and gradients]
    CALC[QP 03-07 calculus] --> MC
    PROB[QP 01 probability] --> IT[02 Information theory]
    MC --> IT
    LA --> DIST[03 Distance, similarity and kernels]
    MC --> OPT[04 Optimization for ML]
    CVX[QP 03-08 and 03-10 optimization] --> OPT
    STAT[QP 02 statistics] --> S06[Section 06 statistics for DS]
    PROB --> S06
    OPT --> S11[Section 11 deep learning]
    DIST --> S09[Section 09 kNN and SVMs]
    IT --> S09
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md) | concept | core | solid | 4 |  |
| 02 | [Information Theory for ML](02-Information-Theory-for-ML.md) | concept | core | solid | 3 | [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md) |
| 03 | [Distance, Similarity and Kernels](03-Distance-Similarity-and-Kernels.md) | concept | core | solid | 3 |  |
| 04 | [Optimization for Machine Learning](04-Optimization-for-Machine-Learning.md) | concept | core | solid | 4 | [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md) |

4 notes, about 14 hours of focused study.
<!-- vault:moc:end -->

## Prerequisite map: probability (The-Quant-Prep 01)

| Note | Why a data scientist needs it |
| :--- | :--- |
| [01 Counting and Combinatorics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/01-Counting-and-Combinatorics.md) | Counting outcomes underlies exact tests, permutation tests and probability interview questions. |
| [02 Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) | Base-rate reasoning for classifiers and diagnostic tests, naive Bayes, and every Bayesian method. |
| [03 Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) | Choosing the right model for counts, durations and proportions, and the likelihoods behind GLMs. |
| [04 Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md) | Expected-value framing of decisions, variance of estimators and metrics, the delta method's inputs. |
| [05 Joint Distributions and Transformations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/05-Joint-Distributions-and-Transformations.md) | Covariance, correlation and change of variables for feature transforms and generative models. |
| [06 Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md) | The law of large numbers and the CLT justify standard errors, A/B test z-tests and sample-size planning. |
| [07 Generating Functions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/07-Generating-Functions.md) | Advanced use: deriving moments and sums of random variables. |
| [08 Order Statistics and Extremes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/08-Order-Statistics-and-Extremes.md) | Percentiles, maxima, selection effects and why the best of many variants looks too good. |
| [09 Geometric Probability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/09-Geometric-Probability.md) | Advanced use: interview puzzles and intuition for high-dimensional geometry. |
| [10 Markov Chains](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/10-Markov-Chains.md) | User journeys and churn states, PageRank, MCMC sampling, and the MDPs of reinforcement learning. |
| [11 Random Walks and Gambler's Ruin](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/11-Random-Walks-and-Gamblers-Ruin.md) | Advanced use: intuition for peeking in sequential tests and for drift in random processes. |
| [12 Martingales and Optional Stopping](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/12-Martingales-and-Optional-Stopping.md) | The theory behind always-valid p-values and sequential testing. |
| [13 Poisson Processes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/13-Poisson-Processes.md) | Arrival and event counts: traffic, support tickets, failures, and count models for forecasting. |
| [14 Classic Expectation Problems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/14-Classic-Expectation-Problems.md) | Interview staples (coupon collector, expected draws) that test fluency with indicators and linearity. |
| [15 Probability Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/15-Probability-Problem-Set.md) | Practice for data-science statistics interviews. |

## Prerequisite map: statistics (The-Quant-Prep 02)

| Note | Why a data scientist needs it |
| :--- | :--- |
| [01 Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) | Maximum likelihood is how logistic regression, GLMs and most ML losses are derived. |
| [02 Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md) | Every reported metric needs an interval; the basis of experiment readouts. |
| [03 Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) | The framework behind A/B tests, test selection and false-discovery control across many metrics. |
| [04 Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) | The workhorse model for inference and the baseline for prediction. |
| [05 Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) | Residual checks and robust standard errors so regression conclusions survive real data. |
| [06 Regularization, Ridge and Lasso](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md) | Shrinkage theory behind regularized models, feature selection and the bias-variance trade-off. |
| [07 Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) | Priors, posteriors and MCMC for the applied Bayesian workflow and Bayesian A/B testing. |
| [08 Time Series, Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md) | Autocorrelation and stationarity, the theory under ARIMA forecasting. |
| [09 Volatility Models and GARCH](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) | Advanced use: time-varying variance, for forecast intervals on volatile series. |
| [10 Cointegration and VAR](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/10-Cointegration-and-VAR.md) | Advanced use: multivariate time series and spurious regression between trending series. |
| [11 State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md) | The framework behind ETS forecasting and online tracking of a changing level. |
| [12 Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) | Intervals for any metric, including model scores and ratio metrics, without distributional formulas. |
| [13 Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) | Revenue, latency and claim sizes are heavy-tailed; means and variances mislead without this. |
| [14 Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md) | Practice for statistics interview rounds. |

## Prerequisite map: linear algebra and optimization (The-Quant-Prep 03)

| Note | Why a data scientist needs it |
| :--- | :--- |
| [01 Vectors, Matrices and Linear Maps](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/01-Vectors-Matrices-and-Linear-Maps.md) | Data are matrices; every model from regression to neural networks is built from matrix products. |
| [02 Eigendecomposition and the Spectral Theorem](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/02-Eigendecomposition-and-Spectral-Theorem.md) | Curvature and conditioning of losses, PCA, spectral clustering and PageRank. |
| [03 SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md) | PCA, latent semantic analysis, matrix-factorization recommenders and model compression. |
| [04 Covariance Matrices and PSD](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/04-Covariance-Matrices-and-PSD.md) | Mahalanobis distance, Gaussian models, kernel Gram matrices and convexity checks. |
| [05 PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) | The math of the dimensionality reduction used in practice in section 10. |
| [06 Numerical Linear Algebra](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/06-Numerical-Linear-Algebra.md) | Why solvers use QR and Cholesky instead of inverses, and why ill-conditioned features break regressions. |
| [07 Calculus and Taylor Expansions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/07-Calculus-and-Taylor-Expansions.md) | Gradients and Hessians, the starting point for [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md). |
| [08 Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md) | Why convex losses have one minimum, and the duality behind SVMs and constrained fitting. |
| [09 Quadratic Programming and Portfolio Solvers](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/09-Quadratic-Programming-and-Portfolio-Solvers.md) | Advanced use: the QP form of the SVM and of budget-allocation problems. |
| [10 Numerical Optimization and Root Finding](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/10-Numerical-Optimization-and-Root-Finding.md) | Convergence of gradient descent, Newton and BFGS, the deterministic base of [Optimization for Machine Learning](04-Optimization-for-Machine-Learning.md). |
| [11 Linear Algebra Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/11-Linear-Algebra-Problem-Set.md) | Practice for the linear-algebra questions in ML interviews. |

## Covered in other vaults

- [The-Quant-Prep 01 Probability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/README.md): probability theory, distributions and limit theorems.
- [The-Quant-Prep 02 Statistics and Econometrics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/README.md): estimation, testing, regression and time-series theory.
- [The-Quant-Prep 03 Linear Algebra and Optimization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/README.md): linear algebra, SVD, convex and numerical optimization.
- [The-Quant-Prep 10 Machine Learning for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/README.md): the bias-variance derivation, boosting by hand and backpropagation on market data.
- [The-Distinguished-Engineer LLM Foundations](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/README.md): the same gradients, losses and perplexity applied at language-model scale.

## Labs

- [Linear Algebra](../90-Archive/02-Math/Linear-Algebra): a notebook of vector and matrix operations in NumPy.
- [Math for Data Science](../90-Archive/02-Math/Math-for-Data-Science): a short list of courses and books for learning the math (Khan Academy, Strang, ISLR, ESL, Bishop).
- [Maths for Machine Learning](../90-Archive/02-Math/Maths-For-Machine-Learning): short notebooks on logarithms, the normal and log-normal distributions, percentiles, cosine similarity and the modified z-score.
