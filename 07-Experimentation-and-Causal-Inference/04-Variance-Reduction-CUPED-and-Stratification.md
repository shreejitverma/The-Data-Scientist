---
type: concept
level: core
track: [product, analyst]
status: solid
prereqs: [ab-testing-fundamentals-and-design, power-sample-size-and-mde]
est_hours: 3
sources: [Deng Xu Kohavi and Walker - Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data - WSDM 2013, Lin - Agnostic notes on regression adjustments to experimental data - Annals of Applied Statistics 2013, Freedman - On regression adjustments to experimental data - Advances in Applied Mathematics 2008, Miratrix Sekhon and Yu - Adjusting treatment effect estimates by post-stratification in randomized experiments - JRSS B 2013, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments 2020 ch 18]
---

# Variance Reduction: CUPED and Stratification

Most of the noise in an experiment metric comes from differences between users that existed before the experiment started.
Variance reduction subtracts that predictable part, so the same experiment detects smaller effects or finishes sooner, at no cost in bias.

## TL;DR

- CUPED adjusts each unit's outcome by a pre-experiment covariate: $Y^{cv} = Y - \theta(X - \bar X)$ with $\theta = \operatorname{Cov}(Y, X)/\operatorname{Var}(X)$.
- The variance of the estimated effect falls by the factor $1 - \rho^2$, where $\rho$ is the correlation between the covariate and the outcome; at $\rho = 0.7$ that halves the required sample.
- It stays unbiased because a pre-period covariate cannot be affected by the treatment, so it is balanced across arms in expectation.
- CUPED is regression adjustment: OLS of $Y$ on the treatment indicator and the centered covariate gives nearly the same estimate; Lin's interacted version is safe even with unequal arms.
- Post-stratification removes the between-strata share of variance; in our example strata explained 67 percent and the variance fell to a third.
- Never adjust for anything measured after assignment: in our simulation it erased a true effect of 0.5 completely.

## Learning objectives

- Derive the CUPED estimator and the optimal $\theta$, and show the variance reduction is $\rho^2$.
- Implement CUPED in a few lines and show it equals regression adjustment.
- Translate a variance reduction into a power gain and a shorter experiment.
- Apply stratified randomization and post-stratification, and explain when each helps.
- Recognize covariates that are unsafe to adjust for.

## Core concepts

### Where the variance comes from

A user's spend during a two-week test is mostly explained by who they were before the test: heavy users stay heavy.
That between-user variation is noise for the treatment comparison, but it is predictable from pre-period data.
If we can predict part of each user's outcome without using the treatment, we can subtract the prediction and keep only the part that the treatment could have changed.

> [!tip] Intuition
> Comparing raw spend is like timing runners on different courses.
> Comparing each runner with their own personal best removes most of the course-to-course noise, and the coin flip that assigned the new shoes is untouched.

### The CUPED estimator

CUPED (controlled-experiment using pre-experiment data; Deng, Xu, Kohavi and Walker 2013) borrows the control-variates idea from Monte Carlo.
For a covariate $X$ with known (or common) mean, define

$$
\hat Y^{cv} = \bar Y - \theta(\bar X - E[X]) .
$$

For any $\theta$ it has the same expectation as $\bar Y$.
Its variance is

$$
\operatorname{Var}(\hat Y^{cv}) = \operatorname{Var}(\bar Y) + \theta^2 \operatorname{Var}(\bar X) - 2\theta \operatorname{Cov}(\bar Y, \bar X),
$$

minimized at $\theta^* = \operatorname{Cov}(Y, X)/\operatorname{Var}(X)$, the slope of the regression of $Y$ on $X$.
Substituting back,

$$
\operatorname{Var}(\hat Y^{cv}) = \operatorname{Var}(\bar Y)\,(1 - \rho^2), \qquad \rho = \operatorname{corr}(Y, X) .
$$

In an experiment we apply the same $\theta$ to both arms and take the difference:

$$
\hat\Delta^{cv} = (\bar Y_T - \bar Y_C) - \theta(\bar X_T - \bar X_C) .
$$

Because $X$ is measured before assignment, randomization makes $E[\bar X_T - \bar X_C] = 0$, so $\hat\Delta^{cv}$ is unbiased for the treatment effect whatever $\theta$ is.
Estimate $\theta$ from the pooled data of both arms; the small dependence this creates vanishes in large samples.

> [!info] What makes a good covariate
> The best covariate is usually the same metric measured in a pre-period of the same length (spend in the two weeks before the test predicts spend during it).
> Any pre-assignment variable works: signup age, country, a model's prediction from pre-period features (the CUPAC idea).
> Users with no pre-period data get $X = 0$ plus an indicator, or are adjusted with a separate $\theta$.

### Translating variance into power and time

Variance multiplies the required sample size, so a reduction of $\rho^2$ saves the same fraction of users or days:

| $\rho$ | Variance factor $1 - \rho^2$ | Sample needed | Standard error factor |
| :--- | :--- | :--- | :--- |
| 0.3 | 0.91 | 91 percent | 0.95 |
| 0.5 | 0.75 | 75 percent | 0.87 |
| 0.7 | 0.51 | 51 percent | 0.71 |
| 0.9 | 0.19 | 19 percent | 0.44 |

Correlations of 0.5 to 0.8 are common for engagement and revenue metrics with a pre-period of matching length; conversion metrics for new users have little pre-period signal and gain much less.

![Simulated CUPED variance ratio against the 1 minus rho squared curve](assets/cuped-variance-ratio.png)

### CUPED is regression adjustment

The OLS regression

$$
Y_i = \alpha + \tau T_i + \beta (X_i - \bar X) + \varepsilon_i
$$

estimates $\tau$ as the CUPED difference with $\theta = \hat\beta$.
Freedman (2008) showed that this can be slightly biased in small samples and, with unequal arms and heterogeneous effects, can even be less precise than the raw difference.
Lin (2013) fixed both concerns: add the treatment-by-covariate interaction, $Y \sim T + X_c + T \cdot X_c$, and use heteroskedasticity-robust (HC2) standard errors.
The interacted estimator is never asymptotically less precise than the raw difference, and its robust standard errors are valid.
With the many thousands of units of an online test, all three versions give nearly the same answer.

Regression adjustment also extends naturally to several covariates; the theory of OLS and robust standard errors lives in [The-Quant-Prep: Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) and [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md).

### Stratification and post-stratification

When a categorical variable (platform, country, new versus returning) shifts the outcome mean, the between-strata variation is noise for the comparison.

- **Stratified randomization** randomizes separately within each stratum, so every stratum is exactly balanced.
  It requires the stratum at assignment time.
- **Post-stratification** randomizes normally, then estimates the effect within each stratum and averages with known population weights $w_k$:

$$
\hat\Delta^{ps} = \sum_k w_k\,(\bar Y_{T,k} - \bar Y_{C,k}) .
$$

With large strata, post-stratification is almost as efficient as stratified randomization (Miratrix, Sekhon and Yu 2013).
It removes the share of variance explained by the strata means, exactly what CUPED does with stratum indicators as covariates.

```mermaid
flowchart TD
    A[Noisy metric] --> B{Pre-period value of the same metric available?}
    B -- yes --> C[CUPED with the pre-period metric]
    B -- no --> D{Pre-assignment categories that shift the mean?}
    D -- yes --> E[Post-stratify, or stratify the randomization]
    D -- no --> F{Can you predict the outcome from pre-period features?}
    F -- yes --> G[CUPAC: use the model prediction as the covariate]
    F -- no --> H[Cap or binarize the metric; trigger the analysis]
    C --> I[Check: covariate measured strictly before assignment]
    E --> I
    G --> I
```

### Safe and unsafe covariates

A covariate is safe only if the treatment cannot affect it.
Anything measured after assignment (sessions during the test, an engagement score updated daily, whether the user saw the new page) may carry part of the treatment effect.
Adjusting for it subtracts part of the effect along with the noise; the bias can be any size and any sign.
In causal terms, a post-treatment variable is a mediator or a collider, and [Causal Inference Foundations](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) shows why conditioning on it breaks the comparison.

## Worked examples

All numbers below are computed in [code/variance_reduction_cuped_and_stratification.py](code/variance_reduction_cuped_and_stratification.py).
The outcome has standard deviation 3, the true effect is $\tau = 0.1$, and the pre-period covariate has correlation $\rho$ with the outcome.

### Example 1: the variance falls by $\rho^2$

1,000 simulated experiments with 5,000 users per arm, for four values of $\rho$:

| $\rho$ | Simulated variance ratio, CUPED over raw | Theory $1 - \rho^2$ |
| :--- | :--- | :--- |
| 0.3 | 0.921 | 0.910 |
| 0.5 | 0.748 | 0.750 |
| 0.7 | 0.529 | 0.510 |
| 0.9 | 0.195 | 0.190 |

The CUPED estimates average to the true 0.1 at every $\rho$ (for example 0.0997 at $\rho = 0.7$): the reduction costs no bias.
With 1,000 experiments, a single variance estimate has a relative sampling error of $\sqrt{2/999} \approx 4.5$ percent.
The CUPED difference is the raw difference minus its covariate-explained part, so across experiments the two are correlated ($\sqrt{1 - \rho^2}$); the delta method gives the ratio a relative error of about $2\rho/\sqrt{999}$, from 1.9 percent at $\rho = 0.3$ to 5.7 percent at $\rho = 0.9$.
So the ratio is less noisy than a single variance estimate only when $\rho < 1/\sqrt 2 \approx 0.707$, and noisier above that.
Every gap to theory is within one such standard error.

### Example 2: the power gain

At $\rho = 0.7$, 5,000 users per arm and $\tau = 0.1$:

- Without CUPED the test has 38.5 percent power in theory and rejects in 36.8 percent of 2,000 simulated experiments.
- With CUPED the power rises to 64.6 percent in theory and 66.0 percent in simulation.
- Equivalently, CUPED reaches the raw test's power with 49 percent fewer users, or about half the duration.

### Example 3: CUPED equals regression adjustment

In one simulated experiment ($\rho = 0.7$), the raw difference is 0.107 with robust standard error about 0.0603.
CUPED gives 0.069 and OLS on the treatment and the centered covariate gives about 0.069, with standard error about 0.0428; Lin's interacted regression also gives about 0.069.
The standard error ratio $0.0428/0.0603 \approx 0.71$ is $\sqrt{1 - 0.7^2}$.
The point estimate moved because this sample happened to put slightly heavier users in treatment; CUPED corrects for that chance imbalance, which is exactly where its precision comes from.

### Example 4: post-stratification by platform

Three platforms take 50, 30 and 20 percent of users, with mean outcomes 5, 10 and 20 and within-platform standard deviation 4; the true effect is 0.3.

- The platform means explain 66.8 percent of the outcome variance, so theory predicts a variance ratio of 0.332.
- Over 2,000 experiments with 3,000 users per arm, the post-stratified estimator has 0.334 times the variance of the raw difference.
- Both estimators are unbiased: means 0.301 (raw) and 0.299 (post-stratified).

### Example 5: adjusting for a post-treatment covariate

The treatment raises engagement by 0.5, and engagement drives the outcome one-for-one, so the total effect on the outcome is 0.5.
Over 1,000 experiments:

- Adjusting for a pre-period covariate recovers about 0.498.
- Adjusting for in-experiment engagement gives about $-0.001$: the covariate absorbs the entire effect, and the experiment concludes the change did nothing.

## Pitfalls

- **Adjusting for in-experiment variables.**
  Only use covariates fixed before assignment; check timestamps, not column names.
- **Estimating $\theta$ separately in each arm without thought.**
  Separate slopes are the Lin estimator and are fine with robust errors; ad hoc versions that use different $\theta$ without the interaction term can be biased under unequal allocation.
- **Using a pre-period much shorter than the test.**
  Correlation, and therefore the reduction, is strongest when the pre-period matches the metric and window of the test.
- **Dropping users without pre-period data.**
  That changes the population; fill $X = 0$ with a missingness indicator instead.
- **Reporting the CUPED standard error with the raw point estimate.**
  Use the adjusted estimate with its adjusted standard error, and say which you report.
- **Expecting large gains on new-user metrics.**
  New users have no history; post-stratification on acquisition channel or country may be all you get.

## Flashcards

#flashcards/ds/exp

Write the CUPED-adjusted treatment effect.
?
$\hat\Delta^{cv} = (\bar Y_T - \bar Y_C) - \theta(\bar X_T - \bar X_C)$ with $\theta = \operatorname{Cov}(Y, X)/\operatorname{Var}(X)$ estimated on pooled data.

By how much does CUPED reduce variance?
?
By the factor $1 - \rho^2$, where $\rho$ is the correlation between the covariate and the outcome.

Why is CUPED unbiased?
?
The covariate is measured before assignment, so randomization makes $E[\bar X_T - \bar X_C] = 0$ and the adjustment term has mean zero.

At $\rho = 0.7$, how much shorter can a CUPED experiment be?
?
About half as long: the variance factor is $1 - 0.49 = 0.51$, so the same power needs 51 percent of the sample.

How does CUPED relate to linear regression?
?
It equals OLS of $Y$ on the treatment indicator and the centered covariate; Lin's version adds the treatment-by-covariate interaction with HC2 standard errors.

What is Freedman's critique of regression adjustment, and Lin's answer?
?
Freedman: adjustment can be biased in small samples and can hurt precision with unequal arms and heterogeneous effects.
Lin: include the interaction and use robust standard errors; then adjustment never hurts asymptotically.

What does post-stratification remove?
?
The share of the outcome variance explained by differences between strata means.

Why is adjusting for a post-treatment variable dangerous?
?
The treatment may move the variable, so adjusting removes part of the effect itself; in the simulation it erased a true effect of 0.5 entirely.

What covariate usually gives the largest CUPED gain?
?
The same metric measured over a pre-period of the same length before the experiment.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Power, Sample Size and MDE](02-Power-Sample-Size-and-MDE.md).
- Next: [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md); the same adjust-for-pre-treatment-covariates logic powers [Matching and Weighting](09-Matching-Propensity-Scores-and-Weighting.md) in observational data.
- Applied: [Case Study: A/B Test Analysis](../19-Projects-and-Case-Studies/03-Case-Study-AB-Test-Analysis.md) and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- In The-Quant-Prep: [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for Frisch-Waugh-Lovell and partialling out, and [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) for HC standard errors.
- Labs: [Experimental Design simulation exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design).

## Further reading

- Deng, Xu, Kohavi and Walker, "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data", WSDM (2013): the CUPED paper.
- Lin, "Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique", *Annals of Applied Statistics* 7 (2013).
- Freedman, "On regression adjustments to experimental data", *Advances in Applied Mathematics* 40 (2008).
- Miratrix, Sekhon and Yu, "Adjusting treatment effect estimates by post-stratification in randomized experiments", *Journal of the Royal Statistical Society B* 75 (2013).
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020), chapter 18 on variance estimation and improved sensitivity.
