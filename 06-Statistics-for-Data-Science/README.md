---
type: moc
status: solid
sources: []
---

# Statistics for Data Science

This section teaches applied statistics the way a working data scientist uses it: choosing summaries, distributions, tests and models that fit the data and the decision, running them in scipy and statsmodels, and reporting effects with honest uncertainty.
The theory (probability, estimation, testing, OLS, Bayesian inference, the bootstrap) lives in The-Quant-Prep, and every note links to it instead of re-deriving it.
What this section adds is the practice: which tool for which data, the traps that make real analyses wrong, and runnable code that produces every number quoted.

## How to study this section

Read notes 01 to 05 in order first; they are the core every data scientist needs, and together they cover describing data, modeling it with distributions, quantifying uncertainty, testing and reporting.
Then read 06 (resampling) and 07 (association) in either order.
Notes 08 and 09 (regression and GLMs) are the workhorses for analysts and product data scientists; read them before anything in experimentation or causal inference.
Notes 10 to 12 are advanced; on a first pass, skim 10 for the idea of partial pooling, and read 11 and 12 when a project needs Bayesian analysis or time-to-event data.
Finish with the problem set (13), and come back to it before interviews.

```mermaid
flowchart TD
    N01[01 Descriptive statistics] --> N02[02 Distributions in practice]
    N01 --> N03[03 Sampling and the CLT]
    N02 --> N03
    N03 --> N04[04 Choosing statistical tests]
    N04 --> N05[05 Effect sizes]
    N04 --> N06[06 Nonparametric and permutation]
    N05 --> N06
    N01 --> N07[07 Correlation and association]
    N04 --> N07
    N07 --> N08[08 Regression for inference]
    N05 --> N08
    N08 --> N09[09 Generalized linear models]
    N02 --> N09
    N08 --> N10[10 Mixed effects models]
    N03 --> N10
    N10 --> N11[11 Bayesian data analysis]
    N02 --> N11
    N09 --> N12[12 Survival analysis]
    N02 --> N12
    N12 --> N13[13 Problem set]
    N11 --> N13
    N06 --> N13
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md) | concept | foundation | solid | 3 | [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) |
| 02 | [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) | concept | core | solid | 4 | [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md) |
| 03 | [Sampling and the Central Limit Theorem in Practice](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) | concept | core | solid | 4 | [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md), [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) |
| 04 | [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md) | concept | core | solid | 4 | [Sampling and the Central Limit Theorem in Practice](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) |
| 05 | [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md) | concept | core | solid | 3 | [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md) |
| 06 | [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md) | concept | core | solid | 4 | [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md), [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md) |
| 07 | [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md) | concept | core | solid | 3 | [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md), [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md) |
| 08 | [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md) | concept | core | solid | 5 | [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md), [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md) |
| 09 | [Generalized Linear Models](09-Generalized-Linear-Models.md) | concept | core | solid | 5 | [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md), [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) |
| 10 | [Mixed Effects and Hierarchical Models](10-Mixed-Effects-and-Hierarchical-Models.md) | concept | advanced | solid | 5 | [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md), [Sampling and the Central Limit Theorem in Practice](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) |
| 11 | [Bayesian Data Analysis in Practice](11-Bayesian-Data-Analysis-in-Practice.md) | concept | advanced | solid | 6 | [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md), [Mixed Effects and Hierarchical Models](10-Mixed-Effects-and-Hierarchical-Models.md) |
| 12 | [Survival Analysis](12-Survival-Analysis.md) | concept | advanced | solid | 5 | [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md), [Generalized Linear Models](09-Generalized-Linear-Models.md) |
| 13 | [Statistics Problem Set](13-Statistics-Problem-Set.md) | problem-set | core | solid | 6 | [Descriptive Statistics and Robust Summaries](01-Descriptive-Statistics-and-Robust-Summaries.md), [Choosing and Running Statistical Tests](04-Choosing-and-Running-Statistical-Tests.md), [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md), [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md), [Generalized Linear Models](09-Generalized-Linear-Models.md), [Survival Analysis](12-Survival-Analysis.md) |

13 notes, about 57 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [QP Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md): definitions, moments and relationships of the named distributions.
- [QP Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md): population moments, covariance and correlation.
- [QP Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md): the law of large numbers, the CLT, Berry-Esseen and the delta method.
- [QP Poisson Processes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/13-Poisson-Processes.md): the arrival mechanism behind count and waiting-time models.
- [QP Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md): bias, variance, MLE theory, Fisher information.
- [QP Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md): pivots and the t, chi-square and F intervals.
- [QP Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md): the testing framework, power, Bonferroni, Holm and Benjamini-Hochberg.
- [QP Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md): the OLS derivation, Gauss-Markov and omitted-variable bias.
- [QP Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md): sandwich, HC, HAC and clustered standard errors, leverage, VIF, robust regression.
- [QP Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md): conjugate families, shrinkage, empirical Bayes, James-Stein and Metropolis.
- [QP Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md): the plug-in principle, interval accuracy, block bootstraps and permutation theory.
- [QP Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md): power-law tails, tail-index estimation and peaks over threshold.
- [QP Statistics Problem Set](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/14-Statistics-Problem-Set.md): theory-side problems on estimation and testing.

## Labs

- [SciPy (Think Stats)](../90-Archive/06-Statistics/SciPy): notebooks on sampling distributions, hypothesis testing and effect sizes using the NSFG pregnancy data and the `thinkstats2` helpers.
- [Statistical Thinking in Python, part 1](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-1): graphical and quantitative EDA, discrete and continuous distributions, with slides and datasets.
- [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2): parameter estimation by optimization, bootstrap confidence intervals, permutation and hypothesis tests, and a closing case study.
