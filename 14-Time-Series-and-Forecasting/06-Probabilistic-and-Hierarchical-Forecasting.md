---
type: concept
level: advanced
track: [ml, analyst]
status: solid
prereqs: [forecast-evaluation-and-backtesting, decomposition-and-exponential-smoothing]
est_hours: 4
sources: [Gneiting and Raftery - Strictly proper scoring rules prediction and estimation - JASA 2007, Koenker and Bassett - Regression quantiles - Econometrica 1978, Vovk Gammerman and Shafer - Algorithmic Learning in a Random World - Springer 2005, Romano Patterson and Candes - Conformalized quantile regression - NeurIPS 2019, Gibbs and Candes - Adaptive conformal inference under distribution shift - NeurIPS 2021, Wickramasuriya Athanasopoulos and Hyndman - Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization - JASA 2019, Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 5 and 11]
---

# Probabilistic and Hierarchical Forecasting

Decisions need more than a point forecast: inventory needs a quantile, capacity needs a worst case, and finance needs totals that add up.
This note covers forecasting uncertainty (intervals, quantiles, conformal prediction) and forecasting many series that must sum consistently (hierarchical reconciliation).

## TL;DR

- A prediction interval should cover the stated share of future values; check this with **empirical coverage** in a backtest, and look at coverage per segment, not only overall.
- **Quantile forecasts** are scored with the pinball loss, which is minimized by the true quantile; at $\tau = 0.5$ it is half the absolute error.
- Gaussian intervals from a residual standard deviation fail with heteroskedastic or heavy-tailed errors; **split conformal** prediction gives finite-sample marginal coverage with any model, and **conformalized quantile regression** makes the width adapt to the input.
- Conformal guarantees assume exchangeability; under drift, recalibrate on a **rolling window** (or use adaptive conformal), or coverage collapses.
- Forecasts of a hierarchy (total, regions, stores) made independently do not add up; **reconciliation** projects them onto coherent forecasts: bottom-up, top-down, OLS or MinT, with MinT weighting each node by its forecast error variance.

## Learning objectives

- Evaluate prediction intervals by coverage and width, and quantile forecasts by pinball loss.
- Build split-conformal and conformalized-quantile-regression intervals and explain their guarantee.
- Recognize when conformal coverage breaks under distribution shift and repair it.
- Reconcile hierarchical forecasts with bottom-up, OLS and MinT, and explain the trade-offs.

## Core concepts

### Prediction intervals and coverage

A $(1-\alpha)$ prediction interval $[\hat\ell_t, \hat u_t]$ claims $P(y_t \in [\hat\ell_t, \hat u_t]) = 1-\alpha$.
Evaluate it on a backtest by:

- **Coverage**: the fraction of actuals inside; should be close to $1-\alpha$.
- **Width**: narrower is better at the same coverage.
- **Conditional coverage**: coverage within segments (small versus large stores, short versus long horizons); an interval can be right on average and wrong everywhere.

Model-based intervals (ETS, ARIMA) assume the model and its error distribution are right and usually ignore parameter uncertainty, so they tend to be too narrow in practice (Hyndman and Athanasopoulos, section 5.5).

### Quantile forecasts and the pinball loss

The $\tau$-quantile forecast $q$ is scored by

$$
L_\tau(y, q) = \begin{cases} \tau\,(y - q) & y \ge q \\ (1-\tau)\,(q - y) & y < q, \end{cases}
$$

which is minimized in expectation by the true $\tau$-quantile (Koenker and Bassett 1978).
Under-forecasting by 10 at $\tau = 0.9$ costs 9; over-forecasting by 10 costs 1, because a 90th-percentile forecast should be exceeded only 10 percent of the time.
The continuous ranked probability score (CRPS), a proper scoring rule for whole predictive distributions, equals $2\int_0^1 L_\tau\,d\tau$ (Gneiting and Raftery 2007), so averaging pinball losses over an evenly spaced grid of $\tau$ approximates half the CRPS.

Ways to produce quantiles: fit a model with a quantile loss (LightGBM `objective="quantile"`, scikit-learn `HistGradientBoostingRegressor(loss="quantile")`, linear quantile regression); simulate from a fitted model; or use a model that outputs a distribution (DeepAR-style, [Deep Learning for Forecasting](07-Deep-Learning-and-Foundation-Models-for-Forecasting.md)).

> [!tip] Intuition
> The newsvendor answer is a quantile: if a stock-out costs 9 times as much as an unsold unit, stock the $9/(9+1) = 0.9$ quantile of demand.
> The pinball loss is exactly that newsvendor cost, which is why it is the right metric for service-level forecasts.

### Split conformal prediction

Conformal prediction (Vovk, Gammerman and Shafer 2005) turns any point model into an interval with a finite-sample guarantee:

1. Fit the model on a training set.
2. On a separate calibration set of size $n$, compute scores $s_i = |y_i - \hat y_i|$.
3. Let $\hat q$ be the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score, the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile without interpolation.
4. The interval for a new point is $\hat y \pm \hat q$.

If calibration and test points are exchangeable, $P(y \in \hat y \pm \hat q) \ge 1-\alpha$, with no assumption about the model or the error distribution.
The guarantee is **marginal**: on average over inputs, not for every input.
With a constant width, the interval over-covers where noise is small and under-covers where it is large.

**Conformalized quantile regression** (CQR, Romano, Patterson and Candes 2019) fixes the width problem: fit lower and upper quantile models, compute the score $s_i = \max(\hat q_{lo}(x_i) - y_i,\ y_i - \hat q_{hi}(x_i))$ on the calibration set, and widen both quantiles by its conformal quantile.
The interval keeps the marginal guarantee and inherits the adaptive width of the quantile models.

### Conformal prediction for time series

Time series are not exchangeable: volatility changes, regimes shift, and errors are autocorrelated.
Two practical fixes:

- **Rolling calibration**: compute the score quantile over the most recent $w$ residuals only, so the interval tracks the current error level.
- **Adaptive conformal inference** (Gibbs and Candes 2021): adjust the target miscoverage level online, $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, which guarantees long-run coverage even under arbitrary shift.

Both trade the formal finite-sample guarantee for robustness to drift.

### Hierarchical forecasting and reconciliation

Many forecasts form a hierarchy: total sales = sum of regions = sum of stores; or a grouped structure (region by product category).
Write the $m$ bottom-level series as $b_t$ and all $n$ nodes as $y_t = S b_t$, where the summing matrix $S$ ($n \times m$) has a row per node.
Independent base forecasts $\hat y$ at every node are generally **incoherent**: the forecast of the total is not the sum of the forecasts of its parts.

Reconciliation maps base forecasts to coherent ones, $\tilde y = S G \hat y$:

| Method | $G$ | Pros | Cons |
| :--- | :--- | :--- | :--- |
| Bottom-up | Selects the bottom-level forecasts | Simple, no information lost at the bottom | Noisy bottom series make poor totals |
| Top-down | Splits the total by historical proportions | Smooth totals | Loses bottom-level dynamics |
| OLS | $(S^\top S)^{-1} S^\top$ | Uses all levels | Treats all errors as equally large |
| WLS / MinT | $(S^\top W^{-1} S)^{-1} S^\top W^{-1}$ | Weights reliable nodes more; MinT minimizes total error variance | Needs an estimate of the error covariance $W$ |

MinT (Wickramasuriya, Athanasopoulos and Hyndman 2019) uses $W$ = the covariance of base forecast errors; in practice a diagonal (WLS) or shrinkage estimate.
The reconciled forecasts are unbiased if the base forecasts are, and MinT gives the minimum-variance unbiased coherent forecasts.

```mermaid
flowchart TD
    A[Base forecasts for every node] --> B{Coherent?}
    B -- no --> C[Estimate base error variances per node]
    C --> D[MinT or WLS: project onto coherent space]
    D --> E[Coherent forecasts: parts sum to totals]
    A --> F[Bottom-up shortcut: sum the bottom forecasts]
    F --> E
```

## Worked examples

All numbers below are computed in [code/probabilistic_and_hierarchical_forecasting.py](code/probabilistic_and_hierarchical_forecasting.py).

### Example 1: the pinball loss

- At $\tau = 0.9$ with an actual of 100: a forecast of 90 costs 9.0, a forecast of 110 costs 1.0.
- For 100,000 gamma-distributed demands, the constant forecast that minimizes the 0.9 pinball loss is 195.0, matching the empirical 90th percentile 194.4 (the grid step is 2.5).

### Example 2: four ways to build a 90 percent interval

The data have noise that grows with $x$ and heavy Student-$t$ tails; 4,000 training points, 2,000 calibration points, 20,000 test points.
The models are fitted, so coverages are about the values shown (within 0.015) and widths within 2 percent.

| Method | Coverage | Coverage, $x < 2$ | Coverage, $x > 8$ | Mean width |
| :--- | ---: | ---: | ---: | ---: |
| Gaussian, $\hat y \pm 1.645\,\hat\sigma$ | 0.92 | 1.00 | 0.81 | 14.5 |
| Split conformal | 0.90 | 0.99 | 0.78 | 13.0 |
| Quantile GBM (5th and 95th) | 0.87 | 0.86 | 0.86 | 11.2 |
| CQR | 0.90 | 0.93 | 0.88 | 12.4 |

- Split conformal hits 90 percent overall, as guaranteed, but with a constant width it covers about 99 percent of the quiet region and only about 78 percent of the noisy one.
- The quantile model adapts its width but under-covers everywhere (about 87 percent): quantile models fit on training data are overconfident.
- CQR keeps the 90 percent guarantee and brings the two regions to about 93 and 88 percent, with intervals narrower than split conformal.

![Split conformal has constant width; CQR widens where the noise is larger](assets/conformal-vs-cqr-intervals.png)

### Example 3: conformal intervals under a volatility jump

One-step forecast errors of an AR(1) whose noise standard deviation doubles halfway through 2,000 steps.

- Calibrating once on the first 500 errors and keeping that width: coverage after the jump is 62.3 percent for a nominal 90.
- Recalibrating on the last 250 errors at every step: 88.0 percent over the whole post-jump period, and 90.4 percent over its last 500 steps once the window has refilled.

### Example 4: reconciling a small hierarchy

A total splits into two regions, each into two stores (seven nodes).
The four stores share a common AR(1) factor and have their own noise and persistence; each node gets an AR(1) base forecast from 60 observations, over 3,000 simulated replications.
Reconciliation goes through matrix solves, so the MSEs are about the values shown, within 0.01.

| Method | MSE, total | MSE, regions | MSE, stores | MSE, all nodes | vs base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base (incoherent) | 39.92 | 14.65 | 5.43 | 12.99 | |
| Bottom-up | 40.60 | 13.97 | 5.43 | 12.89 | $-0.8\%$ |
| OLS | 39.73 | 14.08 | 5.45 | 12.81 | $-1.4\%$ |
| WLS (MinT, diagonal) | 39.76 | 13.93 | 5.49 | 12.80 | $-1.5\%$ |

- Base forecasts are incoherent: the total forecast differs from the sum of store forecasts by 1.51 units on average.
- Bottom-up is worst at the top, because summing four noisy forecasts accumulates their errors.
- OLS and WLS are coherent and slightly more accurate overall; here the gain is small (about 1.5 percent) because the base forecasts are already good.
  The larger practical benefit is coherence itself: plans at every level agree, and nobody has to choose which number is "right".

## Pitfalls

- **Reporting intervals without checking coverage.**
  Backtest them; model-based intervals are usually too narrow.
- **Checking only marginal coverage.**
  Break coverage down by segment and horizon; constant-width intervals fail at the extremes.
- **Using the training residuals to calibrate.**
  In-sample residuals are too small; calibrate on held-out data or out-of-fold predictions.
- **Assuming exchangeability for time series.**
  Recalibrate on a rolling window or use adaptive conformal inference.
- **Optimizing MAE or RMSE when the decision needs a quantile.**
  Train and evaluate with the pinball loss at the service level.
- **Quantile crossing.**
  Separately trained quantile models can produce a 90th percentile below the 80th; sort the predicted quantiles or fit them jointly.
- **Bottom-up by default.**
  It is coherent but often poor at aggregate levels; compare with MinT in a backtest.
- **Reconciling with a full sample covariance on short histories.**
  The estimate is unstable; use the diagonal or a shrinkage estimator.

## Flashcards

#flashcards/ds/ts

What is the pinball loss at level tau, and what minimizes it?
?
$\tau(y-q)$ when $y \ge q$ and $(1-\tau)(q-y)$ otherwise; it is minimized in expectation by the true $\tau$-quantile.

What does split conformal prediction guarantee, and under what assumption?
?
Marginal coverage of at least $1-\alpha$ in finite samples, assuming calibration and test points are exchangeable.

Why can split conformal intervals have the right overall coverage but be wrong in every region?
?
They have constant width, so they over-cover where noise is small and under-cover where it is large; the guarantee is only marginal.

How does conformalized quantile regression work?
?
Fit lower and upper quantile models, compute how far calibration points fall outside them, and widen both quantiles by the conformal quantile of those scores.

How do you keep conformal intervals valid when the error level drifts?
?
Recalibrate on a rolling window of recent residuals, or use adaptive conformal inference, which adjusts the miscoverage level online.

What does it mean for hierarchical forecasts to be coherent?
?
Forecasts of every aggregate equal the sums of the forecasts of its parts.

Write the MinT reconciliation formula.
?
$\tilde y = S(S^\top W^{-1} S)^{-1} S^\top W^{-1}\hat y$, with $W$ the covariance of base forecast errors.

Why is bottom-up reconciliation often weak at the top level?
?
Summing noisy bottom-level forecasts accumulates their errors and ignores the smoother signal available at the aggregate.

Which quantile should a newsvendor stock if a stock-out costs 9 times an unsold unit?
?
The 0.9 quantile of demand: $c_u/(c_u + c_o) = 9/(9+1)$.

## Connections

- Before this: [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md) and [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md).
- Next: [Deep Learning and Foundation Models for Forecasting](07-Deep-Learning-and-Foundation-Models-for-Forecasting.md) (distributional outputs) and [Time-Series Anomaly Detection](08-Time-Series-Anomaly-and-Change-Point-Detection.md) (intervals as alert thresholds).
- Related: [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md) for quantile loss in general regression, [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) for the classification analogue of coverage, and the [demand forecasting case study](../19-Projects-and-Case-Studies/04-Case-Study-Demand-Forecasting.md).
- In The-Quant-Prep: [Volatility Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) for time-varying error variance, the reason intervals must adapt, and [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) for simulation-based intervals.
- Labs: [Finding Best Distribution that Fits Data](../90-Archive/14-Time-Series/Time-Series-Analysis/Finding%20Best%20Distribution%20that%20Fits%20Data%20using%20Fitter) and the [retail turnover example](../90-Archive/14-Time-Series/Time-Series-Analysis/examples/retail_turnover).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., section 5.5 (prediction intervals) and chapter 11 (hierarchical and grouped series); free at [otexts.com/fpp3](https://otexts.com/fpp3/).
- Gneiting and Raftery, "Strictly proper scoring rules, prediction, and estimation", *JASA* 102 (2007).
- Romano, Patterson and Candes, "Conformalized quantile regression", NeurIPS (2019).
- Gibbs and Candes, "Adaptive conformal inference under distribution shift", NeurIPS (2021).
- Wickramasuriya, Athanasopoulos and Hyndman, "Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization", *JASA* 114 (2019).
- Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random World*, Springer (2005): the origin of conformal prediction.
- Koenker and Bassett, "Regression quantiles", *Econometrica* 46 (1978).
