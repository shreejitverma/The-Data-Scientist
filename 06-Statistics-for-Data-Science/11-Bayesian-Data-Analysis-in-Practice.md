---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [probability-distributions-in-practice, mixed-effects-and-hierarchical-models]
est_hours: 6
sources: [Gelman Carlin Stern Dunson Vehtari and Rubin - Bayesian Data Analysis 3rd ed 2013, Gelman et al - Bayesian workflow - arXiv 2011.01808 2020, Vehtari Gelman Simpson Carpenter and Burkner - Rank-normalization folding and localization an improved R-hat - Bayesian Analysis 2021, Gabry Simpson Vehtari Betancourt and Gelman - Visualization in Bayesian workflow - JRSS A 2019, McElreath - Statistical Rethinking 2nd ed 2020]
---

# Bayesian Data Analysis in Practice

Bayes' rule is one line; doing Bayesian data analysis well is a workflow.
You state a model including priors, check that the priors imply sensible data, fit, check that the fit is trustworthy, check that the model reproduces the data, and only then read the posterior.

## TL;DR

- The workflow: model, prior predictive check, fit, computational diagnostics (R-hat, ESS, divergences), posterior predictive check, then decisions from the posterior.
  Skipping a step means trusting numbers you have not earned.
- Priors are assumptions you can test: simulate data from the prior alone and ask whether it looks like any data you could plausibly see.
- Diagnose MCMC with several chains from dispersed starts: split $\hat R$ below 1.01 and bulk ESS above about 400 before reading any number; a badly tuned sampler here gives $\hat R = 2.50$ and an ESS of 3 out of 20,000 draws.
- Posterior predictive checks catch wrong models that fit the mean perfectly: a Poisson model of overdispersed signups reproduces the mean ($p = 0.52$) and never reproduces the variance ($p = 0$).
- For decisions, report posterior probabilities and expected loss ("shipping B risks 0.00008 conversions per user"), and show how much the answer depends on the prior.

## Learning objectives

- Run the Bayesian workflow end to end on a small model.
- Choose and justify priors, and test them with prior predictive simulation.
- Compute posteriors by conjugacy, grid approximation and random-walk Metropolis in numpy.
- Diagnose MCMC with split $\hat R$, effective sample size and divergences, and fix common problems.
- Run posterior predictive checks and turn posteriors into decisions with probabilities and expected loss.

## Core concepts

### The workflow

```mermaid
flowchart TD
    A[Question and data] --> B[Write the generative model and priors]
    B --> C[Prior predictive check: simulate data from priors]
    C -->|implausible data| B
    C --> D[Fit: conjugate, grid, or MCMC]
    D --> E[Computational checks: R-hat, ESS, divergences, trace plots]
    E -->|problems| F[Reparameterize, tune, run longer, or simplify]
    F --> D
    E --> G[Posterior predictive check against the real data]
    G -->|systematic misfit| B
    G --> H[Sensitivity to priors and model choices]
    H --> I[Decisions: posterior probabilities, intervals, expected loss]
```

Bayes' rule, conjugate families, the posterior predictive, shrinkage, and the Metropolis algorithm are derived in [QP Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md).
This note is about using them on real problems (Gelman et al. 2020, "Bayesian workflow").

### Choosing priors

| Prior type | Example | Use |
| :--- | :--- | :--- |
| Flat or "noninformative" | Beta(1, 1), uniform on a wide range | Small problems where the likelihood dominates; can be badly improper or implausible in hierarchical models |
| Weakly informative | Normal(0, 2.5) on standardized logistic coefficients; half-normal on a group SD | The default: rules out absurd values, lets the data speak |
| Informative | Beta(5, 95) for a conversion rate known to be around 5 percent from past launches | When genuine prior data exist; state the source |
| Skeptical | Prior on a lift centered at 0 with small spread | Guarding against overclaiming from small tests |

A prior is a modeling assumption with consequences, not a confession of bias.
Write it on the scale where you have intuition (conversion rate, not log-odds), and check it by simulation.

### Prior predictive checks

Draw parameters from the prior, then data from the likelihood, and look at the simulated data.
If a prior on a conversion rate implies that 40 percent of visitors might convert, or a prior on a regression implies negative revenue, change the prior before seeing the real data.
With many parameters, individually "vague" priors can jointly imply absurd data, which is why the check looks at data, not at parameters.

### Computing the posterior

| Method | When | Cost |
| :--- | :--- | :--- |
| Conjugate update | Beta-binomial, gamma-Poisson, normal-normal | Instant, exact |
| Grid approximation | One to three parameters | Exact up to grid resolution; explodes with dimension |
| Random-walk Metropolis | Low dimension, quick prototypes | Simple; slow mixing with correlated parameters |
| Hamiltonian Monte Carlo (NUTS) | Most real models; the engine of Stan and PyMC | Efficient in high dimensions; needs gradients |
| Variational inference, Laplace | Very large models, quick approximations | Fast; underestimates uncertainty |

### MCMC diagnostics

Run at least four chains from dispersed starting points and compare them.

- **Split $\hat R$**: split each chain in half, then compare between-chain and within-chain variance.
  If the chains explore the same distribution, $\hat R \approx 1$; require $\hat R < 1.01$ (Vehtari et al. 2021 also rank-normalize to catch heavy tails).
- **Effective sample size (ESS)**: autocorrelated draws carry less information than independent ones; $\text{ESS} = mn/(1 + 2\sum_t \rho_t)$. Require a bulk ESS of a few hundred (about 400 for four chains) before trusting means and intervals, more for tail quantiles.
- **Divergences** (HMC only): the sampler hit a region of high curvature it could not integrate accurately, typically the funnel of a hierarchical model when the group SD is near 0.
  Any divergence means the posterior may be biased; the usual fix is a non-centered parameterization ($\theta_j = \mu + \tau z_j$, $z_j \sim N(0,1)$) or a higher `target_accept`.
- **Trace and rank plots**: chains should look like overlapping, hairy caterpillars with no trends.

> [!warning] The sampler always returns numbers
> A chain that never left its starting point still produces a posterior mean and an interval.
> Only the diagnostics, computed across several chains, tell you whether those numbers mean anything.

### Posterior predictive checks

Simulate replicated datasets $y^{\text{rep}}$ from the posterior and compare a test statistic $T$ (mean, variance, number of zeros, maximum, a quantile) with its observed value.
The posterior predictive p-value $P(T(y^{\text{rep}}) \ge T(y))$ near 0 or 1 flags a feature of the data the model cannot reproduce.
Choose $T$ to probe what the model might get wrong and what the decision depends on; checking the statistic the model was fitted to match (the mean for a Poisson) tells you nothing.

### From posterior to decision

The posterior answers the questions stakeholders actually ask:

- "How likely is B better than A?": $P(p_B > p_A \mid \text{data})$.
- "How big is the lift?": a credible interval for $p_B/p_A - 1$.
- "What do we risk by shipping?": the **expected loss** $E[\max(p_A - p_B, 0)]$, the conversions per user you expect to lose if B is actually worse.
  A common rule ships when the expected loss falls below a threshold of caring.

These are statements about the parameter given the model and prior; they are only as good as both, which is why the checks above come first.
How Bayesian A/B testing interacts with stopping rules and peeking is in [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).

### Probabilistic programming

Real models go to a probabilistic programming language.
A non-executed PyMC sketch of the A/B model (PyMC is not installed in this vault's environment; no number in this note comes from it):

```python
# Not executed: requires PyMC.
import pymc as pm
import arviz as az

with pm.Model() as ab:
    p = pm.Beta("p", alpha=5, beta=95, shape=2)  # prior for A and B
    pm.Binomial("conv", n=[2000, 2000], p=p, observed=[100, 128])
    lift = pm.Deterministic("lift", p[1] / p[0] - 1)
    prior = pm.sample_prior_predictive()
    idata = pm.sample(chains=4, draws=2000, target_accept=0.9)
    pm.sample_posterior_predictive(idata, extend_inferencedata=True)

az.summary(idata, var_names=["p", "lift"])  # r_hat, ess_bulk, ess_tail
az.plot_ppc(idata)
```

Stan (via CmdStanPy), NumPyro and brms (R) follow the same workflow; ArviZ computes $\hat R$, ESS and the plots for all of them.

## Worked examples

All numbers below are computed in [code/bayesian_data_analysis_in_practice.py](code/bayesian_data_analysis_in_practice.py), using only numpy and scipy.

### Example 1: a Bayesian A/B test

Past launches suggest conversion around 5 percent, so the prior is Beta(5, 95), worth 100 visitors of evidence.

- **Prior predictive check**: for an arm of 2,000 visitors the prior implies between 39 and 182 conversions (90 percent range), plausible but wide.
  A Beta(1, 1) prior would allow anything from 0 to 2,000.
- **Data**: A converts 100 of 2,000, B 128 of 2,000.
- **Posterior**: means 0.0500 and 0.0633; $P(p_B > p_A) = 0.970$.
- **Lift**: 95 percent credible interval $-1.0$ to $62.9$ percent.
- **Expected loss**: shipping B loses 0.00008 conversions per user in expectation; keeping A forgoes 0.01343.

Shipping B is the clear decision, even though the lift could be anywhere from about zero to over 60 percent.

### Example 2: how much the prior matters with little data

A smaller test: 12 of 300 conversions for A and 21 of 300 for B.

| Prior on each rate | $P(B > A)$ | Posterior median lift |
| :--- | :--- | :--- |
| Flat Beta(1, 1) | 0.945 | 71.1 percent |
| Weak Beta(5, 95) | 0.923 | 54.0 percent |
| Strong Beta(50, 950) | 0.790 | 14.6 percent |

With 300 visitors per arm the prior moves the headline lift fivefold.
Report the sensitivity, and prefer a prior justified by past experiments over a flat one that lets a small test claim a 70 percent lift.

### Example 3: grid approximation for a mean and SD

Twelve latency measurements with mean 251.5 ms.
A 701 by 576 grid over the mean and SD with the reference prior $p(\mu, \sigma) \propto 1/\sigma$ gives a 95 percent interval for the mean of [230.6, 272.2], matching the classical t-interval [230.7, 272.3].
That agreement is a theorem for this prior, and a useful check that the grid code is right before extending it to a model without a closed form.

### Example 4: MCMC diagnostics on the bioassay model

The bioassay data of Racine et al. (1986), analyzed in BDA3 section 3.7: 5 animals at each of 4 doses, with 0, 1, 3 and 5 deaths, and a logistic dose-response model with a flat prior.
Four random-walk Metropolis chains of 10,000 iterations from dispersed starts, keeping the second half (20,000 draws):

| Sampler | Split $\hat R$ (slope) | ESS (slope) | Acceptance |
| :--- | :--- | :--- | :--- |
| Tiny step | 2.50 | 3 | 0.99 |
| Tuned step | 1.002 | 1,056 | 0.48 |

The tiny-step sampler accepts almost every proposal and goes nowhere: high acceptance is a symptom, not a success.
With the tuned sampler, the slope is positive with posterior probability 1.000 and the LD50 (the dose killing half the animals, $-\alpha/\beta$) has a 95 percent interval of $-0.27$ to $0.12$.

### Example 5: a posterior predictive check that fails

Sixty days of signups (mean about 20, but overdispersed), modeled as Poisson with a conjugate gamma prior.

- Replicated datasets match the mean: posterior predictive p-value 0.52.
- They never match the variance: observed variance 165.0, while 99 percent of replicated variances are below 31.7; the p-value is 0 in 4,000 replications.

The Poisson model would give intervals for tomorrow's signups that are less than half as wide as they should be.
A negative binomial likelihood ([Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md)) fixes it.

## Pitfalls

- **Skipping the prior predictive check.**
  Vague-looking priors can imply impossible data, especially on transformed scales such as log-odds.
- **Reading a single chain.**
  Convergence problems are invisible without several chains from dispersed starts; always compute $\hat R$ and ESS.
- **Ignoring divergences.**
  Even a few mean the posterior may be biased; reparameterize (non-centered) rather than hide them.
- **Taking high acceptance as good mixing.**
  Tiny steps are accepted almost always and explore almost nothing; look at ESS.
- **Checking the posterior predictive on the fitted statistic.**
  Test features the model could get wrong (variance, zeros, tails), not the mean it was built to match.
- **Flat priors on small data.**
  They let small samples produce extreme claims; use priors informed by past data and show sensitivity.
- **Treating "probability B is better" as the decision.**
  95 percent probability of a negligible lift is not worth shipping; combine probabilities with effect sizes and expected loss.
- **Believing Bayesian methods are immune to peeking and multiple comparisons.**
  Posterior probabilities are coherent given the model, but frequentist error rates of stop-when-convinced rules still inflate; see the experimentation section.

## Flashcards

#flashcards/ds/stat

What are the main steps of the Bayesian workflow?
?
Write the model and priors, prior predictive check, fit, computational diagnostics, posterior predictive check, sensitivity analysis, then decisions from the posterior.

What is a prior predictive check?
?
Simulating datasets from the prior and likelihood alone, before seeing data, to confirm the priors imply plausible data.

What does split R-hat measure and what threshold is used?
?
Agreement between chains (and halves of chains): between-chain versus within-chain variance.
Require $\hat R < 1.01$.

What is effective sample size?
?
The number of independent draws carrying the same information as the autocorrelated chain, $mn/(1 + 2\sum\rho_t)$; aim for a few hundred (about 400) at least.

What does a divergence in HMC indicate and what is the usual fix?
?
The sampler could not accurately follow the posterior in a region of high curvature, so results may be biased; reparameterize (non-centered for hierarchical models) or raise `target_accept`.

Why is a very high Metropolis acceptance rate bad?
?
It usually means the steps are tiny, so the chain barely moves and autocorrelation is huge; ESS is tiny even though nearly every proposal is accepted.

How does a posterior predictive check work?
?
Simulate replicated data from the posterior, compute a test statistic on each, and compare with the observed statistic; p-values near 0 or 1 flag misfit.

What is the expected loss of shipping B in a Bayesian A/B test?
?
$E[\max(p_A - p_B, 0)]$ under the posterior: the expected conversions per user lost if B is actually worse.

When does the prior matter most?
?
When data are scarce relative to the prior's weight; show results under several defensible priors.

## Connections

- Before this: [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) and [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md), whose partial pooling is the empirical-Bayes version of a hierarchical model.
- Next: [Survival Analysis](12-Survival-Analysis.md), and in experimentation [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) and [Multi-Armed Bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md), where Thompson sampling uses these posteriors.
- Applied: [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md) (Bayesian optimization) and [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).
- In The-Quant-Prep: [Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) for conjugate families, shrinkage, ridge as a posterior mean and a validated Metropolis sampler, and [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md).
- Labs: no archive lab covers the Bayesian workflow; the code file above is the lab.

## Further reading

- Gelman, Carlin, Stern, Dunson, Vehtari and Rubin, *Bayesian Data Analysis*, 3rd ed. (2013): chapters 1 to 6 and 11; the bioassay example is section 3.7.
- Gelman et al., "Bayesian workflow", arXiv:2011.01808 (2020): the workflow in this note, in depth.
- McElreath, *Statistical Rethinking*, 2nd ed. (2020): the most readable introduction, grid approximation to HMC.
- Vehtari, Gelman, Simpson, Carpenter and Burkner, "Rank-normalization, folding, and localization: an improved $\hat R$ for assessing convergence of MCMC", *Bayesian Analysis* 16(2) (2021).
- Gabry, Simpson, Vehtari, Betancourt and Gelman, "Visualization in Bayesian workflow", *JRSS Series A* 182(2) (2019): prior and posterior predictive checks in pictures.
