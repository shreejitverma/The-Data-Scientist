---
type: moc
status: solid
sources: []
---

# Experimentation and Causal Inference

This section teaches how to answer "what happens if we do X?" with data: designing and analyzing randomized experiments, and estimating causal effects when randomization is impossible.
It is the core of the product and decision-science track, and the difference between a dashboard that shows what happened and an analysis that says what to do.
Every causal method note simulates data with a known true effect, so you can watch each estimator recover it and see the specific assumption whose failure breaks it.

## How to study this section

Start with notes 01 to 05 in order: they are the working toolkit of every experimentation team.
Note 06 (sequential testing) and note 07 (bandits) are advanced and can wait until you need to monitor experiments continuously or optimize allocation.
Then read note 08, which every later causal note builds on.
Notes 09 to 11 are alternative designs for observational data; read them in order, since note 11 builds on note 10.
Note 12 needs both the experiment notes and note 09.
Finish with the problem set, and redo any problem you cannot solve without looking.

```mermaid
flowchart TD
    N01[01 A/B testing fundamentals] --> N02[02 Power and MDE]
    N01 --> N03[03 Metrics, guardrails, OEC]
    N02 --> N04[04 CUPED and stratification]
    N03 --> N04
    N02 --> N05[05 SRM, peeking, novelty, interference]
    N05 --> N06[06 Sequential testing]
    N06 --> N07[07 Multi-armed bandits]
    N01 --> N08[08 Potential outcomes and DAGs]
    N08 --> N09[09 Matching and weighting]
    N08 --> N10[10 DiD and synthetic control]
    N10 --> N11[11 RD and IV]
    N09 --> N12[12 Heterogeneous effects and uplift]
    N04 --> N13[13 Problem set]
    N05 --> N13
    N10 --> N13
    N12 --> N13
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md) | concept | foundation | solid | 3 | [Choosing and Running Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [Sampling and the Central Limit Theorem in Practice](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) |
| 02 | [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) | concept | core | solid | 3 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md) |
| 03 | [Metrics for Experiments: Guardrails and the OEC](03-Metrics-for-Experiments-Guardrails-and-OEC.md) | concept | core | solid | 3 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) |
| 04 | [Variance Reduction: CUPED and Stratification](04-Variance-Reduction-CUPED-and-Stratification.md) | concept | core | solid | 3 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) |
| 05 | [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) | concept | core | solid | 4 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md) |
| 06 | [Sequential Testing and Always-Valid Inference](06-Sequential-Testing-and-Always-Valid-Inference.md) | concept | advanced | solid | 4 | [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md), [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) |
| 07 | [Multi-Armed Bandits](07-Multi-Armed-Bandits.md) | concept | advanced | solid | 3 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Sequential Testing and Always-Valid Inference](06-Sequential-Testing-and-Always-Valid-Inference.md) |
| 08 | [Causal Inference Foundations: Potential Outcomes and DAGs](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) | concept | core | solid | 4 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md) |
| 09 | [Matching, Propensity Scores and Weighting](09-Matching-Propensity-Scores-and-Weighting.md) | concept | advanced | solid | 4 | [Causal Inference Foundations: Potential Outcomes and DAGs](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) |
| 10 | [Difference-in-Differences and Synthetic Control](10-Difference-in-Differences-and-Synthetic-Control.md) | concept | advanced | solid | 5 | [Causal Inference Foundations: Potential Outcomes and DAGs](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md), [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md) |
| 11 | [Regression Discontinuity and Instrumental Variables](11-Regression-Discontinuity-and-Instrumental-Variables.md) | concept | advanced | solid | 5 | [Causal Inference Foundations: Potential Outcomes and DAGs](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md), [Difference-in-Differences and Synthetic Control](10-Difference-in-Differences-and-Synthetic-Control.md) |
| 12 | [Heterogeneous Treatment Effects and Uplift Modeling](12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) | concept | advanced | solid | 4 | [Matching, Propensity Scores and Weighting](09-Matching-Propensity-Scores-and-Weighting.md), [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Gradient Boosting: XGBoost, LightGBM and CatBoost](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) |
| 13 | [Experimentation Problem Set](13-Experimentation-Problem-Set.md) | problem-set | core | solid | 5 | [A/B Testing Fundamentals and Design](01-AB-Testing-Fundamentals-and-Design.md), [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md), [Variance Reduction: CUPED and Stratification](04-Variance-Reduction-CUPED-and-Stratification.md), [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md), [Difference-in-Differences and Synthetic Control](10-Difference-in-Differences-and-Synthetic-Control.md) |

13 notes, about 50 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md): type I and II errors, power theory, Bonferroni, Holm and Benjamini-Hochberg.
- [The-Quant-Prep: Confidence Intervals and Sampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/02-Confidence-Intervals-and-Sampling.md): sampling distributions and interval construction behind every experiment readout.
- [The-Quant-Prep: Inequalities and Limit Theorems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/06-Inequalities-and-Limit-Theorems.md): the central limit theorem and the delta method used for ratio metrics.
- [The-Quant-Prep: Martingales and Optional Stopping](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/12-Martingales-and-Optional-Stopping.md): the theory behind peeking and always-valid tests.
- [The-Quant-Prep: Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md): omitted variable bias and Frisch-Waugh-Lovell, the algebra behind regression adjustment and fixed effects.
- [The-Quant-Prep: Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md): heteroskedasticity-robust and clustered standard errors.
- [The-Quant-Prep: Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md): Beta-Binomial updating for Thompson sampling and normal shrinkage for Twyman's law.
- [The-Quant-Prep: Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md): resampling theory for metric intervals.
- [The-Distinguished-Engineer: Progressive Delivery and Feature Flags](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Progressive-Delivery-Rollbacks-and-Feature-Flags.md): how experiment assignment and ramps are served in production.

## Labs

- [Experimental Design exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design): baseline conversion, minimum detectable effect and simulation-based A/B testing scripts.
- [Statistical Thinking in Python, Part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2): bootstrap confidence intervals and permutation-based A/B tests.
- [Dr. Semmelweis and the Discovery of Handwashing](../90-Archive/19-Projects/DataCamp-Projects/Dr.%20Semmelweis%20and%20the%20Discovery%20of%20Handwashing): a historical before-and-after comparison across two clinics, a natural DiD exercise.
