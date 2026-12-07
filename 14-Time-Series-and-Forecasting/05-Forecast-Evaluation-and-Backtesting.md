---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [time-series-data-fundamentals, regression-metrics]
est_hours: 3
sources: [Hyndman and Koehler - Another look at measures of forecast accuracy - International Journal of Forecasting 2006, Tashman - Out-of-sample tests of forecasting accuracy - an analysis and review - International Journal of Forecasting 2000, Diebold and Mariano - Comparing predictive accuracy - Journal of Business and Economic Statistics 1995, Gneiting - Making and evaluating point forecasts - JASA 2011, Gilliland - The Business Forecasting Deal - Wiley 2010, Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 5]
---

# Forecast Evaluation and Backtesting

A forecast is only as credible as the backtest behind it.
Evaluate forecasts the way they will be used: from many past origins, at the horizons that matter, against a naive baseline, with a metric that rewards the right point forecast.

## TL;DR

- Use **rolling-origin evaluation**: refit (or update) at many past forecast origins, forecast the horizons you need, and average; a single train-test split gives a noisy, sometimes misleading verdict.
- Every model must beat **naive** and **seasonal naive**; MASE builds that comparison into the metric (MASE below 1 beats the in-sample seasonal naive).
- Each metric elicits a different point forecast: MAE is minimized by the median, RMSE by the mean, and MAPE by something far below the median on skewed data.
- MAPE explodes near zero and is undefined at zero; sMAPE is bounded but asymmetric; use MAE or RMSE within a series and MASE or weighted MAPE across series.
- Forecast value added (FVA) asks whether each step of the process (model, overrides, consensus meetings) reduces error relative to the step before; human overrides often make forecasts worse.

## Learning objectives

- Design a rolling-origin backtest with the right horizons, window type, refit frequency and gap.
- Compute MAE, RMSE, MAPE, sMAPE and MASE and predict how each fails.
- Choose a metric that matches the decision and the point forecast the business needs.
- Benchmark against naive and seasonal naive baselines and report forecast value added.
- Avoid leakage in time-series evaluation, including the overlapping-horizon problem.

## Core concepts

### Rolling-origin evaluation

A single split (train up to $T_0$, test after) answers "how did the model do in one particular period?".
Forecast quality varies with the period: holidays, shocks and regime changes fall in some test windows and not others.
Rolling-origin evaluation (also called time-series cross-validation or backtesting; Tashman 2000) repeats the exercise from many origins:

```mermaid
flowchart LR
    subgraph O1[Origin 1]
      A1[train: months 1..90] --> B1[forecast 91..96]
    end
    subgraph O2[Origin 2]
      A2[train: months 1..91] --> B2[forecast 92..97]
    end
    subgraph O3[Origin k]
      A3[train: months 1..89+k] --> B3[forecast 90+k..95+k]
    end
    B1 --> C[Pool errors by method and horizon]
    B2 --> C
    B3 --> C
```

Design choices:

| Choice | Options | Guidance |
| :--- | :--- | :--- |
| Window | Expanding (all history) or sliding (last $w$ points) | Expanding by default; sliding if old data are from a different regime |
| Horizons | $h = 1..H$ | Report error by horizon; the business decision usually lives at one horizon (lead time) |
| Origin step | Every period or every $k$ periods | Every period is best if refits are cheap; otherwise step and refit less often |
| Refit frequency | Refit at every origin, or fit once and update states | Match production: if production retrains monthly, so does the backtest |
| Gap | Skip $g$ periods between train end and first forecast | Use when data arrive late (a 3-day reporting lag means $h$ starts at 4) |

scikit-learn's `TimeSeriesSplit(n_splits, test_size, gap, max_train_size)` implements the index logic for machine-learning models.

> [!info] Covered in depth elsewhere
> When labels span several periods (a 6-month-ahead target, or overlapping return windows), training rows near the test window share information with it.
> Purging those rows and adding an embargo is derived in [The-Quant-Prep: Time-Series Cross-Validation, Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md).
> For direct multi-horizon forecasting, the rule is that the target at $t+h$ must not appear in any training row of an origin before $t+h$.

### Baselines

| Baseline | Forecast for $y_{T+h}$ | Hard to beat when |
| :--- | :--- | :--- |
| Mean | $\bar y$ | The series is stationary noise |
| Naive | $y_T$ | The series is a random walk (prices, many KPIs) |
| Seasonal naive | $y_{T+h-m\lceil h/m \rceil}$ | Seasonality dominates (retail, energy, traffic) |
| Drift | $y_T + h\,(y_T - y_1)/(T-1)$ | A steady trend |

A sophisticated model that does not beat seasonal naive on a rolling-origin backtest should not ship.

### Point-forecast metrics

With actuals $y_t$, forecasts $\hat y_t$ and errors $e_t = y_t - \hat y_t$ over the test points:

| Metric | Formula | Scale | Minimized by | Breaks when |
| :--- | :--- | :--- | :--- | :--- |
| MAE | $\operatorname{mean}\lvert e_t\rvert$ | Units of $y$ | The median | Comparing series of different scale |
| RMSE | $\sqrt{\operatorname{mean} e_t^2}$ | Units of $y$ | The mean | Outliers dominate |
| MAPE | $\operatorname{mean}\lvert e_t / y_t\rvert$ | Percent | A low quantile | $y_t$ near or equal to 0 |
| sMAPE | $\operatorname{mean} \frac{2\lvert e_t\rvert}{\lvert y_t\rvert + \lvert \hat y_t\rvert}$ | Percent, 0 to 200 | Not a clean functional | $y_t = 0$ gives 200 percent; asymmetric |
| WAPE (weighted MAPE) | $\sum \lvert e_t\rvert / \sum \lvert y_t\rvert$ | Percent | The median | The total is near 0 |
| MASE | $\operatorname{MAE} / \frac{1}{T-m}\sum_{t>m}\lvert y_t - y_{t-m}\rvert$ | Unit-free | The median | The training series is constant |

The MASE denominator is the in-sample MAE of the seasonal naive forecast (Hyndman and Koehler 2006), so MASE below 1 means "better than seasonal naive was in training", and averages across series of different scale are meaningful.

> [!tip] Intuition
> A metric is a contract: optimize MAE and you are asking for the median; optimize RMSE and you are asking for the mean.
> If inventory planning needs the 90th percentile, neither is right: use the pinball loss ([Probabilistic Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md)).

The deeper result is Gneiting (2011): a scoring function is consistent for a functional (mean, median, quantile) only if it is minimized in expectation by that functional, so choose the functional first, then the metric.

### Comparing models fairly

- Compare on the same origins, horizons and series.
- Aggregate across series with a scale-free metric (MASE) or a volume-weighted one (WAPE), never by averaging MAPE over series with near-zero values.
- Look at the distribution of per-origin errors, not only the mean; a model that wins on average but loses badly in December may be unacceptable.
- For a formal test of "model A is more accurate than B", the Diebold-Mariano test compares loss differentials with autocorrelation-robust standard errors (Diebold and Mariano 1995).

### Forecast value added

Forecasting in companies is a process: a statistical forecast, then planner overrides, then a consensus meeting.
Forecast value added (Gilliland 2010) measures each step's error reduction relative to the step before, starting from the naive forecast:

$$
\text{FVA}_{\text{step}} = 1 - \frac{\text{error after step}}{\text{error before step}} .
$$

Negative FVA means the step made the forecast worse; removing it saves effort and improves accuracy.

## Worked examples

All numbers below are computed in [code/forecast_evaluation_and_backtesting.py](code/forecast_evaluation_and_backtesting.py).

### Example 1: how percentage metrics fail

- **Near-zero actuals.** Actuals 1 and 100, forecasts 2 and 100: MAPE is 50 percent, entirely from a one-unit miss on a tiny value.
  With an actual of 0, MAPE is infinite.
- **Which number is the actual.** A forecast of 150 for an actual of 100 has MAPE 50.0 percent; a forecast of 100 for an actual of 150 has 33.3 percent.
  The same 50-unit miss scores differently.
- **sMAPE asymmetry.** For an actual of 100, a forecast of 150 has sMAPE 40.0 percent and a forecast of 50 has 66.7 percent: under-forecasting is punished more.
  An actual of 0 with any nonzero forecast scores the maximum 200 percent.

### Example 2: each metric asks for a different forecast

Demand is lognormal with $\mu = 3$, $\sigma = 0.8$ (200,000 draws): mean 27.68, median 20.08.
The best constant forecast under each metric, found by a numerical minimizer, so each is about the value shown:

| Metric | Best constant forecast |
| :--- | ---: |
| RMSE | 27.68 (the mean) |
| MAE | 20.08 (the median) |
| MAPE | 10.55 |

The MAPE-optimal forecast is about half the median, matching the theory value $e^{\mu - \sigma^2} = 10.59$ (MAPE weights each error by $1/y$, which tilts the target toward small values).
A team rewarded on MAPE will learn to under-forecast, and the stock-outs will not show up in the metric.

### Example 3: a rolling-origin backtest

A 120-month seasonal series is forecast from 25 origins (months 90 to 114) at horizons 1 to 6, refitting at each origin: 150 forecasts per method.
The ETS row depends on an optimizer and is about the values shown; the naive rows are exact.

| Method | MASE overall | MASE $h = 1$ | MASE $h = 6$ |
| :--- | ---: | ---: | ---: |
| Naive | 3.863 | 1.452 | 5.308 |
| Seasonal naive | 1.040 | 1.057 | 0.976 |
| Damped Holt-Winters (ETS) | about 0.65 | about 0.64 | about 0.66 |

- ETS beats seasonal naive on average at every origin, about a 37 percent lower MASE: that is its forecast value added over the baseline.
- Yet in about 25 percent of the individual forecasts seasonal naive is closer, and ETS's MASE at a single origin ranges from about 0.27 to 1.18.
  A one-split evaluation could have reported anything in that range.
- Naive is terrible at $h = 6$ because it ignores seasonality: a forecast made in a peak month is carried into the trough.

### Example 4: forecast value added of an override

A statistical forecast has MAE 48.1 against 91.7 for the naive forecast: FVA 48 percent.
Planners then raise every forecast by about 8 percent "to be safe".
MAE rises to 89.3: the override's FVA is $-86$ percent, wiping out almost all the model's gain.
Measure FVA per step before arguing about models.

## Pitfalls

- **Evaluating on one split.**
  Use many origins and report the spread as well as the mean.
- **Tuning on the backtest and reporting the same backtest.**
  Hold out the most recent period for a final check, or nest the tuning inside each origin.
- **Using data that would not have been available at the origin.**
  Revised data, late-arriving records, realized regressors (weather, prices) and features computed on the full series all leak; rebuild the dataset as of each origin.
- **Averaging MAPE across series.**
  One low-volume series dominates; use WAPE or MASE.
- **Reporting only $h = 1$.**
  The decision usually needs the lead-time horizon, where errors are larger.
- **Choosing the metric after seeing the results.**
  Decide the functional (mean, median, quantile) and metric from the decision before the backtest.
- **Ignoring the baseline.**
  "MAPE 12 percent" is meaningless until you know seasonal naive scores 11 percent.
- **Shuffled k-fold on time series.**
  Neighboring rows leak; see [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md) for the measured effect.

## Flashcards

#flashcards/ds/ts

What is rolling-origin evaluation?
?
Refit or update the model at many past forecast origins, forecast the needed horizons from each, and pool the errors, instead of using one train-test split.

Which point forecast minimizes expected MAE, and which minimizes expected squared error?
?
MAE: the median.
Squared error (RMSE): the mean.

Why does optimizing MAPE bias forecasts downward?
?
MAPE divides each error by the actual, so misses on small actuals cost more; the optimal forecast is a low quantile (for a lognormal, $e^{\mu-\sigma^2}$, below the median).

Define MASE and say what MASE = 1 means.
?
MAE of the forecast divided by the in-sample MAE of the (seasonal) naive forecast.
MASE = 1 means as accurate as seasonal naive was in training.

What does sMAPE score when the actual is 0 and the forecast is not?
?
200 percent, its maximum, regardless of the size of the forecast.

What two baselines must every forecasting model beat?
?
Naive (last value) and seasonal naive (last value from the same season).

What is forecast value added?
?
The error reduction of a process step relative to the step before it, starting from the naive forecast; negative FVA means the step makes forecasts worse.

Why should backtests rebuild the data as of each origin?
?
Revisions, late-arriving records and features computed on the full series contain information that was not available at the origin, which inflates backtest accuracy.

Across many series of different scale, which metrics can you average?
?
Scale-free or volume-weighted metrics: MASE or WAPE, not MAE (scale-dependent) or MAPE (dominated by small series).

## Connections

- Before this: [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md) and [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- Next: [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) for interval and quantile scoring.
- Applied in: [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md), [ARIMA and SARIMA](03-ARIMA-and-SARIMA-in-Practice.md), [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md) and the [demand forecasting case study](../19-Projects-and-Case-Studies/04-Case-Study-Demand-Forecasting.md).
- Related: [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) for the general validation design.
- In The-Quant-Prep: [Time-Series Cross-Validation, Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) for overlapping labels, and [Volatility Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) for evaluating variance forecasts with noisy proxies (MSE and QLIKE).
- Labs: [Model Selection](../90-Archive/14-Time-Series/Time-Series-Analysis/Model%20Selection.ipynb) and the [grocery and retail forecasting examples](../90-Archive/14-Time-Series/Time-Series-Analysis/examples).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., chapter 5 (the forecaster's toolbox: baselines, accuracy, time-series cross-validation); free at [otexts.com/fpp3](https://otexts.com/fpp3/).
- Hyndman and Koehler, "Another look at measures of forecast accuracy", *International Journal of Forecasting* 22 (2006): MASE and the failure modes of percentage errors.
- Gneiting, "Making and evaluating point forecasts", *JASA* 106 (2011): consistent scoring functions.
- Tashman, "Out-of-sample tests of forecasting accuracy: an analysis and review", *International Journal of Forecasting* 16 (2000): rolling-origin design.
- Diebold and Mariano, "Comparing predictive accuracy", *Journal of Business and Economic Statistics* 13 (1995).
- Gilliland, *The Business Forecasting Deal*, Wiley (2010): forecast value added.
