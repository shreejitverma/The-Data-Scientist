---
type: concept
level: advanced
track: [analyst, product, ml]
status: solid
prereqs: [regression-modeling-for-inference, sampling-and-the-central-limit-theorem-in-practice]
est_hours: 5
sources: [Gelman and Hill - Data Analysis Using Regression and Multilevel Hierarchical Models 2007, Raudenbush and Bryk - Hierarchical Linear Models 2nd ed 2002, Efron and Morris - Stein's paradox in statistics - Scientific American 1977, Bates Maechler Bolker and Walker - Fitting linear mixed-effects models using lme4 - Journal of Statistical Software 2015, https://www.statsmodels.org/stable/mixed_linear.html]
---

# Mixed Effects and Hierarchical Models

Data come in groups: customers in stores, sessions in users, students in schools, measurements in patients.
A mixed effects model lets every group have its own parameters while learning how much groups really differ, so small groups borrow strength from the rest and standard errors respect the grouping.

## TL;DR

- Use a mixed model when observations are clustered and you care about the groups, the population of groups, or both: $y_{ij} = \beta_0 + u_j + \varepsilon_{ij}$ with $u_j \sim N(0, \tau^2)$.
- Partial pooling: each group's estimate is a precision-weighted blend of its own mean and the overall mean, with weight $\lambda_j = \tau^2/(\tau^2 + \sigma^2/n_j)$ on its own data.
  A 3-customer store keeps 22 percent of its own mean; a 198-customer store keeps 95 percent.
- Partial pooling beats both extremes on accuracy: RMSE against the true store means is about 0.407, versus 0.754 for raw store means and 0.542 for one grand mean.
- When a treatment varies only between groups, a mixed model gives honest standard errors (about 0.330 against a naive 0.120), like cluster-robust OLS.
- Random slopes let effects vary by group; ignoring that variation makes the average effect look about three times more precise than it is.

## Learning objectives

- Recognize clustered data and choose between pooled OLS, fixed effects, cluster-robust errors and a mixed model.
- Write and fit random-intercept and random-slope models with statsmodels `MixedLM`.
- Compute the shrinkage weight and the intraclass correlation from estimated variance components, and reproduce the fitted group effects by hand.
- Interpret variance components and predict for existing and new groups.
- Know when REML versus ML is appropriate and how many groups the model needs.

## Core concepts

### Three ways to handle groups

| Approach | Model for group $j$ | Strength | Weakness |
| :--- | :--- | :--- | :--- |
| Complete pooling | One mean for all groups | Precise | Ignores real differences; SEs wrong for group-level effects |
| No pooling (fixed effects) | Separate mean $\alpha_j$ per group | Unbiased per group | Noisy for small groups; cannot estimate group-level covariates |
| Partial pooling (random effects) | $\alpha_j \sim N(\mu, \tau^2)$ | Accurate for all groups, honest SEs, predicts new groups | Assumes groups are exchangeable draws; random effects uncorrelated with covariates |

> [!tip] Intuition
> If a store with 3 customers reports the highest satisfaction in the chain, it is probably lucky, not best.
> The model asks: how much do stores truly differ ($\tau$), and how noisy is this store's mean ($\sigma/\sqrt{n_j}$)?
> It then trusts the store's data in proportion.

### The random-intercept model and shrinkage

$$
y_{ij} = \mu + u_j + \varepsilon_{ij}, \qquad u_j \sim N(0, \tau^2), \quad \varepsilon_{ij} \sim N(0, \sigma^2).
$$

Given the variance components, the best linear unbiased predictor (BLUP) of group $j$'s mean is

$$
\hat\mu_j = \hat\mu + \lambda_j(\bar y_j - \hat\mu), \qquad \lambda_j = \frac{\tau^2}{\tau^2 + \sigma^2/n_j}.
$$

This is exactly the normal-normal posterior mean of [QP Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md), with the prior ($\mu$, $\tau^2$) estimated from all groups: empirical Bayes, the regression cousin of James-Stein shrinkage.
Small groups (small $n_j$) and homogeneous populations (small $\tau$) shrink hard; large groups and very different groups keep their own means.

The **intraclass correlation**

$$
\rho = \frac{\tau^2}{\tau^2 + \sigma^2}
$$

is the correlation between two observations in the same group, and drives the design effect $1 + (m-1)\rho$ from [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).

### Random slopes

If the effect of $x$ also varies by group,

$$
y_{ij} = (\beta_0 + u_{0j}) + (\beta_1 + u_{1j})x_{ij} + \varepsilon_{ij}, \qquad (u_{0j}, u_{1j}) \sim N(0, \Sigma).
$$

$\beta_1$ is the average effect, $\sqrt{\Sigma_{11}}$ how much it varies across groups, and $\beta_1 \pm 1.96\sqrt{\Sigma_{11}}$ the range where most groups' slopes lie.
Fitting only random intercepts when slopes vary treats the slope as known to within its within-group precision and understates the uncertainty about the average.

### Fitting in statsmodels

```python
import statsmodels.formula.api as smf

# random intercept per store
m1 = smf.mixedlm("score ~ promo", df, groups=df["store"]).fit(reml=True)
# random intercept and random slope for price
m2 = smf.mixedlm("y ~ price", df, groups=df["store"], re_formula="~price").fit(reml=True)
m1.cov_re, m1.scale  # tau^2 and sigma^2
m1.random_effects  # predicted u_j for every store
```

- **REML** (restricted maximum likelihood, the default) gives less biased variance components; use it for the final model.
- **ML** (`reml=False`) is needed to compare models with different fixed effects by likelihood ratio or AIC.
- Variance components need groups: with fewer than about 5 to 10 groups $\tau$ is poorly estimated (often 0), and fixed effects or a Bayesian prior on $\tau$ are safer.
- Check `result.converged`; MixedLM warns when the optimizer struggles, and a different `method` often fixes it.
  The flag is not proof: in this note's first example, L-BFGS alone reported convergence on Linux at a zero store variance, a sign-flipped intercept and an infinite log-likelihood, while macOS found the sensible optimum.
  The example therefore fits with several optimizers and keeps the converged fit with the highest finite likelihood; check that estimates are plausible and that optimizers agree.
- Binary and count outcomes need generalized linear mixed models; statsmodels has Bayesian approximations (`BinomialBayesMixedGLM`, `PoissonBayesMixedGLM`), and R's `lme4` or a full Bayesian model in PyMC or Stan ([Bayesian Data Analysis](11-Bayesian-Data-Analysis-in-Practice.md)) are the usual tools.

### Fixed effects, random effects or cluster-robust OLS?

```mermaid
flowchart TD
    A[Observations grouped] --> B{Need estimates for individual groups?}
    B -- yes, many small groups --> C[Mixed model: partial pooling]
    B -- no --> D{Covariate of interest varies within groups?}
    D -- yes --> E{Worried group effects correlate with it?}
    E -- yes --> F[Fixed effects: group dummies, within-group estimate]
    E -- no --> G[Mixed model or OLS with cluster-robust SEs]
    D -- no, only between groups --> H{Enough groups, about 30 or more?}
    H -- yes --> I[Cluster-robust OLS or mixed model]
    H -- no --> J[Mixed model with care, or wild cluster bootstrap]
```

"Fixed" and "random" mean different things to economists and statisticians.
In econometrics, fixed effects (group dummies) are preferred for causal questions because they remove all stable group-level confounding; random effects assume the group effects are unrelated to the covariates, which is a strong assumption in observational data.
In prediction and measurement problems (rank stores, estimate per-user rates, forecast for a new region), partial pooling is usually the better tool.

## Worked examples

All numbers below are computed in [code/mixed_effects_and_hierarchical_models.py](code/mixed_effects_and_hierarchical_models.py).

### Example 1: satisfaction scores across 40 stores

40 stores with 3 to 198 surveyed customers each (2,150 in total); true store means vary with SD 0.5 around 7, individual scores have noise SD 2.

The random-intercept model estimates $\hat\tau \approx 0.605$, $\hat\sigma \approx 1.997$, $\hat\mu \approx 7.075$, so $\rho \approx 0.084$: 8 percent of the variation in a score is between stores.

| Store | $n$ | Raw mean | Weight on own mean $\lambda_j$ | Partially pooled | True mean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Smallest | 3 | 7.40 | about 0.22 | about 7.15 | 7.39 |
| Largest | 198 | 8.06 | about 0.95 | about 8.01 | 7.79 |

The pooled estimates computed by hand from $\lambda_j$ match `MixedLM`'s predicted random effects exactly.
Accuracy against the true store means over all 40 stores:

| Method | RMSE |
| :--- | :--- |
| No pooling (each store's raw mean) | 0.754 |
| Complete pooling (one grand mean) | 0.542 |
| Partial pooling (mixed model) | about 0.407 |

For the smallest store shrinkage happened to pull a lucky-looking but correct mean toward the center; that is the cost in individual cases.
Across the chain it wins, which is the James-Stein result: a better total error, not a better estimate for every unit.

### Example 2: a remodel assigned to whole stores

15 of 30 stores are remodeled; each has 40 customer scores; store effects have SD 0.8, individual noise SD 2; the true effect is 0.5.

| Method | Estimate | SE | p-value |
| :--- | :--- | :--- | :--- |
| OLS, classic SE | 0.485 | 0.120 | below 0.001 |
| OLS, cluster-robust SE | 0.485 | 0.325 | 0.135 |
| Mixed model | about 0.485 | about 0.330 | about 0.142 |

The naive analysis claims overwhelming evidence from what is really a 30-store experiment.
The mixed model and the cluster-robust SE agree: there is suggestive but inconclusive evidence, and the experiment needed more stores, not more customers per store (see [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md)).

### Example 3: price sensitivity that varies by store

50 stores, 60 transactions each, standardized price; the average slope is $-1$ and slopes vary across stores with SD 0.4.

- Random intercepts and slopes: mean slope about $-0.985$ (SE about 0.062), slope SD about 0.420, intercept SD about 0.881.
- About 95 percent of stores have slopes between about $-1.81$ and about $-0.16$.
  Almost every store (about 99 percent under the fitted distribution) is price-sensitive, and a store at the 2.5th percentile of slope is more than ten times as sensitive as one at the 97.5th.
- A random-intercept-only model reports the mean slope with SE about 0.020, about three times too optimistic, because it ignores that the 50 stores are a sample of possible slopes.

Store-level slopes (the predicted random effects) are what a pricing team would use to set store-specific discounts.

## Pitfalls

- **Ignoring clustering.**
  Group-level covariates analyzed at the row level get SEs that are several times too small.
- **Using a mixed model with very few groups.**
  With fewer than about 5 to 10 groups $\tau$ is unreliable; use fixed effects or a Bayesian prior on $\tau$.
- **Comparing fixed-effect structures with REML likelihoods.**
  REML likelihoods are only comparable for models with identical fixed effects; refit with ML.
- **Random intercepts only when slopes vary.**
  The average slope looks far more precise than it is; test or include random slopes for the effect you report.
- **Treating random effects as causal controls in observational data.**
  Random effects assume group effects are uncorrelated with covariates; if that is doubtful, use fixed effects for the causal estimate.
- **Reading shrunken estimates as raw data.**
  Partially pooled group means are deliberately biased toward the center; say so when ranking groups.
- **Ignoring convergence warnings.**
  Check `converged`, try another optimizer, simplify the random-effects structure if variances hit zero.

## Flashcards

#flashcards/ds/stat

What is partial pooling?
?
Estimating each group's parameter as a blend of its own data and the population average, weighted by the group's precision; small or noisy groups are pulled toward the mean.

What is the shrinkage weight on a group's own mean in a random-intercept model?
?
$\lambda_j = \tau^2/(\tau^2 + \sigma^2/n_j)$: near 1 for large groups or very different groups, near 0 for small groups or homogeneous populations.

Define the intraclass correlation.
?
$\rho = \tau^2/(\tau^2 + \sigma^2)$: the share of variance between groups, equal to the correlation between two observations from the same group.

Why does partial pooling beat raw group means on average?
?
It trades a little bias for a large reduction in variance for small groups; like James-Stein, it lowers total squared error across groups even if a few individual estimates get worse.

When do you need random slopes?
?
When the effect of a covariate plausibly differs by group; otherwise the average effect's SE is far too small and group-specific effects are lost.

REML versus ML in mixed models?
?
REML gives less biased variance components and is the default for the final model; ML is required to compare models with different fixed effects.

Fixed effects versus random effects for a causal question in observational data?
?
Fixed effects (group dummies) remove all stable group confounding; random effects assume group effects are uncorrelated with covariates, which often fails.

How many groups does a mixed model need?
?
Enough to estimate the between-group variance, roughly 5 to 10 at the very least and preferably dozens; with fewer, use fixed effects or an informative prior.

## Connections

- Before this: [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md) and [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) (design effects).
- Next: [Bayesian Data Analysis in Practice](11-Bayesian-Data-Analysis-in-Practice.md), where hierarchical models get full posterior uncertainty for $\tau$.
- Applied: [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) (cluster randomization), [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) (shrinking item and user means), and [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).
- In The-Quant-Prep: [Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) for the normal-normal model, empirical Bayes and James-Stein, and [Regression Diagnostics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) for clustered errors and the Moulton factor.
- Labs: no archive lab covers mixed models; the code file above is the lab.

## Further reading

- Gelman and Hill, *Data Analysis Using Regression and Multilevel/Hierarchical Models* (2007): chapters 11 to 13 on partial pooling, the clearest applied treatment.
- Raudenbush and Bryk, *Hierarchical Linear Models*, 2nd ed. (2002): the standard reference for random-intercept and random-slope models.
- Efron and Morris, "Stein's paradox in statistics", *Scientific American* 236(5) (1977): the batting-average example of shrinkage.
- Bates, Maechler, Bolker and Walker, "Fitting linear mixed-effects models using lme4", *Journal of Statistical Software* 67(1) (2015).
- [statsmodels MixedLM documentation](https://www.statsmodels.org/stable/mixed_linear.html).
