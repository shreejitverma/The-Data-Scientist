---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup, descriptive-statistics-and-robust-summaries]
est_hours: 3
sources: [Hyndman and Athanasopoulos - Forecasting - Principles and Practice 3rd ed ch 5.8, Hyndman and Koehler - Another look at measures of forecast accuracy - International Journal of Forecasting 2006, Gneiting - Making and evaluating point forecasts - JASA 2011, Koenker and Bassett - Regression quantiles - Econometrica 1978, Huber - Robust estimation of a location parameter - Annals of Mathematical Statistics 1964, Kvalseth - Cautionary note about R2 - The American Statistician 1985, https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics]
---

# Regression Metrics

Every regression metric is a statement about which errors you care about.
MAE, RMSE, MAPE and pinball loss each have a different optimal forecast, so choosing a metric is choosing what the model should predict.

## TL;DR

- MAE is the average absolute error and is minimized by the conditional median; RMSE is the square root of the average squared error and is minimized by the conditional mean, and it punishes large errors much more.
- MAPE divides by the actual value, so it explodes near zero and favors under-forecasting, and sMAPE is not symmetric either.
  Prefer MAE scaled by a naive baseline (MASE) or weighted percentage errors (WAPE).
- $R^2$ compares against predicting the mean; it can be negative out of sample, and training $R^2$ always rises with more features, which adjusted $R^2$ only partly corrects.
- When under- and over-prediction cost differently, the optimal point forecast is a quantile: with costs $c_u$ and $c_o$, forecast the $c_u/(c_u + c_o)$ quantile and score with pinball loss.
- Huber loss behaves like squared error for small residuals and absolute error for large ones, giving robust fits without discarding outliers.
- Look at residuals, not just a number: plots of residuals against fitted values and features reveal bias, nonlinearity and heteroscedasticity that any summary metric hides.

## Learning objectives

- Compute MAE, MSE, RMSE, MAPE, sMAPE, $R^2$ and adjusted $R^2$ by hand and explain what each rewards.
- Match each metric to the point forecast that minimizes it (mean, median, quantile).
- Choose a metric from the business cost of under- and over-prediction.
- Train and evaluate a quantile model with pinball loss, and a robust model with Huber loss.
- Diagnose a regression model from its residuals.

## Core concepts

### The core error metrics

For actuals $y_i$, predictions $\hat y_i$ and errors $e_i = y_i - \hat y_i$:

| Metric | Formula | Units | Minimized by | Sensitive to outliers? |
| :--- | :--- | :--- | :--- | :--- |
| MAE | $\frac1n\sum \lvert e_i\rvert$ | Target units | Conditional median | Moderately |
| MSE | $\frac1n\sum e_i^2$ | Units squared | Conditional mean | Strongly |
| RMSE | $\sqrt{\text{MSE}}$ | Target units | Conditional mean | Strongly |
| MAPE | $\frac1n\sum \lvert e_i\rvert / \lvert y_i\rvert$ | Percent | A value below the median | Explodes near $y = 0$ |
| sMAPE | $\frac1n\sum \frac{2\lvert e_i\rvert}{\lvert y_i\rvert + \lvert \hat y_i\rvert}$ | Percent (0 to 2) | No clean answer | Asymmetric |
| WAPE | $\sum\lvert e_i\rvert / \sum\lvert y_i\rvert$ | Percent | Conditional median | Moderately |
| MASE | MAE divided by the in-sample MAE of a naive forecast | Unitless | Conditional median | Moderately |
| Pinball at $\tau$ | $\frac1n\sum \max(\tau e_i, (\tau - 1)e_i)$ | Target units | Conditional $\tau$-quantile | Moderately |
| Huber | Squared for $\lvert e\rvert \le \delta$, linear beyond | Mixed | Between mean and median | Bounded influence |

"Minimized by" is the key column, and it is the conditional version of the constant-model result in [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md): a model trained or selected on RMSE aims at the mean, on MAE at the median.
Gneiting (2011) calls this consistency: a scoring function and a statistical functional must match.

$\text{RMSE} \ge \text{MAE}$ always, with equality only when all absolute errors are equal; the ratio grows with the spread of the errors, so a large RMSE-to-MAE ratio signals a few large misses.

> [!tip] Intuition
> MAE is the typical miss; RMSE is the typical miss with big misses counted extra.
> If one 60-minute late delivery is worse than thirty 2-minute late ones, use RMSE; if not, MAE.

### Percentage errors and their traps

Percentage errors are popular because they are unitless and comparable across series, but:

- **Division by small actuals**: a single actual of 1 with a prediction of 5 contributes 400 percent.
  Undefined at zero, which is common in demand data.
- **Asymmetry**: an under-forecast can never cost more than 100 percent, an over-forecast can cost any amount, so a model optimized for MAPE systematically under-forecasts.
- **sMAPE does not fix it**: for an actual of 100, forecasting 50 gives sMAPE 0.667 but forecasting 150 gives 0.400, so now over-forecasting is favored.

Better choices: WAPE (total absolute error over total actuals, robust to small individual actuals) or MASE (Hyndman and Koehler, 2006), which scales by a naive baseline and is the standard for comparing forecasts across series.
Forecast-specific metrics are in [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).

### $R^2$ and adjusted $R^2$

$$
R^2 = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2}, \qquad
R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}.
$$

- $R^2$ is the fraction of variance explained relative to predicting the mean; on new data it is negative when the model is worse than the mean.
- In-sample $R^2$ never decreases when you add a feature, even pure noise.
- Adjusted $R^2$ penalizes the number of features $p$, but it is a rough in-sample correction; held-out $R^2$ is the honest number.
- $R^2$ depends on the variance of $y$ in the sample: the same model looks better on a population with more spread.
  Compare models on the same data, and report an error in target units next to it.

The statistical theory of $R^2$ and OLS diagnostics is in [The-Quant-Prep Linear Regression (OLS)](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md).

### Asymmetric costs and quantile loss

If under-predicting by one unit costs $c_u$ (a lost sale) and over-predicting costs $c_o$ (an unsold item), the expected cost of forecasting $q$ is minimized where

$$
P(Y \le q) = \frac{c_u}{c_u + c_o},
$$

the classic newsvendor result.
So the right point forecast is a quantile, and the right metric is the pinball (quantile) loss at $\tau = c_u/(c_u + c_o)$, which equals the newsvendor cost divided by $c_u + c_o$.

```mermaid
flowchart TD
    A[What does an error cost?] --> B{Symmetric?}
    B -- yes --> C{Are large errors disproportionately bad?}
    C -- yes --> D[RMSE: forecast the mean]
    C -- no --> E[MAE: forecast the median]
    B -- no --> F[Pinball loss at tau = c_u / c_u + c_o: forecast that quantile]
    A --> G{Relative errors across very different scales?}
    G -- yes --> H[WAPE or MASE, not MAPE]
    A --> I{Need an interval?}
    I -- yes --> J[Two quantile models, or conformal prediction]
```

Quantile models: `QuantileRegressor` (linear), `HistGradientBoostingRegressor(loss="quantile", quantile=tau)`, LightGBM `objective="quantile"`.
Check them by **coverage**: the share of actuals below the $\tau$ forecast should be close to $\tau$.
Probabilistic forecasting and conformal intervals are developed in [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md).

### Huber loss

$$
L_\delta(e) = \begin{cases} \tfrac12 e^2 & \lvert e\rvert \le \delta \\ \delta\left(\lvert e\rvert - \tfrac12\delta\right) & \lvert e\rvert > \delta \end{cases}
$$

Small residuals are treated as in least squares (efficient under Gaussian noise); large ones grow only linearly, so outliers cannot drag the fit far.
`HuberRegressor(epsilon=1.35)` scales $\delta$ to the residual spread, which gives 95 percent of OLS efficiency under Gaussian noise: the asymptotic efficiency $P(\lvert Z\rvert \le k)^2 / E[\psi_k(Z)^2]$ at $k = 1.35$ is 0.95.
Gradient boosting offers `loss="huber"` (scikit-learn's `GradientBoostingRegressor`) and `objective="huber"` (LightGBM).

### Residual analysis

A single metric hides the shape of the errors.
Plot residuals against:

| Plot | What a problem looks like | Fix |
| :--- | :--- | :--- |
| Fitted values | A funnel (spread grows with $\hat y$) | Log-transform $y$, weight observations, or model the variance |
| Fitted values | A curve | Missing nonlinearity: add splines or a flexible model |
| Each feature | A trend or curve | That feature's effect is misspecified |
| Time | Runs of same-sign residuals | Autocorrelation; add lags or time effects |
| Segments | Different mean residual by group | Biased for that group; add the feature or check fairness |
| Histogram or QQ plot | Heavy tails | Use MAE or Huber, check for data errors |

Residual diagnostics for inference (leverage, Cook's distance, robust standard errors) are in [The-Quant-Prep Regression Diagnostics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md) and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).

## Worked examples

All numbers below are computed in [code/regression_metrics.py](code/regression_metrics.py).

### Example 1: every metric by hand

Five deliveries with actual minutes 30, 45, 25, 60, 40 and predictions 35, 40, 25, 50, 45.
Errors are $-5, 5, 0, 10, -5$.

- MAE $= (5 + 5 + 0 + 10 + 5)/5 = 5.0$.
- MSE $= (25 + 25 + 0 + 100 + 25)/5 = 35.0$, so RMSE $= 5.916$.
- The mean actual is 40, so $\sum(y - \bar y)^2 = 100 + 25 + 225 + 400 + 0 = 750$ and $R^2 = 1 - 175/750 = 0.767$.
- MAPE $= (5/30 + 5/45 + 0 + 10/60 + 5/40)/5 = 0.114$.

All five match scikit-learn's implementations.

### Example 2: one big miss

100 deliveries each 2 minutes late give MAE = RMSE = 2.00.
Change one to 60 minutes late: MAE rises to 2.58 but RMSE to 6.32.
RMSE more than triples because of a single case; whether that is right depends on whether the late delivery really is that much worse.

### Example 3: the MAPE traps

- Actuals 100, 100, 1 with forecasts 110, 90, 5: per-case errors are 10, 10 and 400 percent, so MAPE is 140 percent, driven entirely by the tiny actual.
- For an actual of 100, forecasting 50 and forecasting 150 both have MAPE 50 percent, but sMAPE gives 0.667 and 0.400.
- On 2,000 log-normal values with median 19.55 and mean 26.90, the constant that minimizes MAPE is 10.34, about half the median.
  A forecaster rewarded on MAPE learns to under-forecast.

### Example 4: $R^2$, adjusted $R^2$ and noise features

60 training rows with one real feature, scored on 60 new rows:

| Model | Training $R^2$ | Adjusted $R^2$ | Test $R^2$ |
| :--- | :--- | :--- | :--- |
| Real feature only | 0.389 | 0.379 | 0.386 |
| Plus 20 pure-noise features | 0.699 | 0.533 | -0.076 |

Training $R^2$ jumps from 0.39 to 0.70 by adding noise, and adjusted $R^2$ still says 0.53, while on new data the bigger model is worse than predicting the mean.
A constant prediction 3 units above the training mean scores test $R^2 = -1.468$, showing that $R^2$ has no lower bound.

### Example 5: forecasting a quantile for asymmetric costs

Daily demand with right-skewed, heteroscedastic noise; a stockout costs 3 per unit and an unsold unit costs 1, so $\tau = 3/(3 + 1) = 0.75$.
Two gradient-boosting models on 3,000 training days, scored on 3,000 test days:

| Model | Newsvendor cost per day | RMSE |
| :--- | :--- | :--- |
| Squared loss (forecasts the mean) | about 13 | about 10 |
| Quantile loss at 0.75 | about 12 | about 11 |

- The quantile model has a worse RMSE but about a 9 percent lower business cost, because RMSE is the wrong yardstick for this decision.
- Its forecasts cover about 73 percent of actual demand, close to the 75 percent target.
- Its pinball loss times 4 equals its newsvendor cost exactly, as the theory says.

### Example 6: Huber against outliers

500 points on the line $y = 2x + 5$ with unit noise.
25 of them are drawn for corruption, but only those with $x > 5$ are shifted 40 to 80 units up, which gives 11 gross outliers, all at large $x$.
OLS estimates a slope of 2.281; `HuberRegressor` estimates about 2.00, essentially the truth.

### Example 7: reading residuals

A linear model fit to data whose noise grows with $x$: the correlation between $\lvert\text{residual}\rvert$ and the fitted value is 0.493, and the residual standard deviation is 0.99 in the bottom fifth of fitted values and 4.47 in the top fifth.
The point predictions are fine, but any single prediction interval would be too wide for small values and too narrow for large ones.

## Pitfalls

- **Reporting MAPE on data with zeros or tiny actuals.**
  Use WAPE or MASE, or report MAPE only over actuals above a meaningful floor.
- **Selecting a model by RMSE when the business pays MAE-like costs.**
  The selection metric should match the cost structure; otherwise you pick the model that predicts the wrong statistic.
- **Training on $\log(y)$ and reporting the exponentiated prediction as the mean.**
  It is the conditional geometric mean, which equals the median on the original scale only when the log-scale errors are symmetric (for example log-normal); apply a smearing correction if you need the mean.
- **Quoting training $R^2$.**
  Training $R^2$ rises with every feature; quote held-out $R^2$ and an error in target units.
- **Comparing $R^2$ across datasets.**
  It depends on the variance of $y$, so a model can have a higher $R^2$ on a more diverse sample with larger errors.
- **Ignoring heteroscedasticity in intervals.**
  One residual standard deviation for all predictions gives intervals that are wrong at both ends; use quantile models or model the variance.
- **Evaluating a quantile model by RMSE or MAE.**
  Score it by pinball loss and coverage at its own $\tau$.

## Flashcards

#flashcards/ds/ml

Which statistic minimizes expected squared error, and which minimizes expected absolute error?
?
Squared error is minimized by the conditional mean and absolute error by the conditional median.

When is RMSE equal to MAE?
?
Only when every absolute error is the same; otherwise RMSE exceeds MAE, and the gap grows with the spread of the errors.

Name two problems with MAPE.
?
It explodes or is undefined when actuals are near zero.
It is asymmetric, so minimizing it biases forecasts downward.

Forecast 50 or 150 for an actual of 100: what are the sMAPE values?
?
0.667 for 50 and 0.400 for 150, so sMAPE favors over-forecasting.

What is the newsvendor-optimal forecast with understock cost 3 and overstock cost 1?
?
The 0.75 quantile of demand, since $c_u/(c_u + c_o) = 3/4$; evaluate it with pinball loss at 0.75.

Can out-of-sample R squared be negative?
?
Yes, whenever the model's squared error exceeds that of predicting the mean of the evaluation targets, which is the baseline `r2_score` uses; there is no lower bound.

What does adjusted R squared correct, and why is it not enough?
?
It penalizes the number of features in the in-sample fit.
It is only a rough correction, so held-out error is still needed to judge generalization.

How does Huber loss treat small and large residuals?
?
Quadratically when the absolute residual is below delta and linearly above it, so it is efficient for small noise and robust to outliers.

A residual-versus-fitted plot shows a funnel. What does it mean and what helps?
?
Heteroscedasticity: error variance grows with the prediction.
Try log-transforming the target, weighting observations, or quantile models for intervals.

## Connections

- Before this: [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md) and [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md).
- Next: [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- Companion: [Classification Metrics](08-Classification-Metrics.md).
- In The-Quant-Prep: [Linear Regression (OLS)](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md), [Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md), and [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) for out-of-sample $R^2$ against a zero forecast in finance.
- Labs: [linear regression notebooks](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/1_linear_reg), [multivariate regression](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/2_linear_reg_multivariate) and [Supervised Learning with scikit-learn: regression](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn/Regression.py).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. (2021), section 5.8: point-forecast accuracy measures, free online.
- Hyndman and Koehler, "Another look at measures of forecast accuracy", *International Journal of Forecasting* 22(4) (2006): the case against MAPE and for MASE.
- Gneiting, "Making and evaluating point forecasts", *Journal of the American Statistical Association* 106(494) (2011): which metric elicits which statistic.
- Koenker and Bassett, "Regression quantiles", *Econometrica* 46(1) (1978).
- Huber, "Robust estimation of a location parameter", *Annals of Mathematical Statistics* 35(1) (1964).
- Kvalseth, "Cautionary note about $R^2$", *The American Statistician* 39(4) (1985).
- [scikit-learn user guide: regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics).
