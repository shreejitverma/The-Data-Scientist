---
type: case-study
level: core
track: [analyst, ml]
status: solid
prereqs: [decomposition-and-exponential-smoothing, forecasting-with-machine-learning, forecast-evaluation-and-backtesting]
est_hours: 4
sources: [Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed, Hyndman and Koehler - Another look at measures of forecast accuracy - International Journal of Forecasting 2006, Makridakis Spiliotis and Assimakopoulos - M5 accuracy competition - International Journal of Forecasting 2022, Tashman - Out-of-sample tests of forecasting accuracy - International Journal of Forecasting 2000, https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html]
---

# Case Study: Demand Forecasting

Store demand forecasts drive orders, staffing and markdowns, so a forecast is judged by how much error it removes against the simple rule the planners would otherwise use.
This case study forecasts 28 days of daily demand for ten simulated store items, compares baselines, exponential smoothing and a global gradient-boosting model by rolling-origin evaluation, and shows the leakage bug that flatters a backtest.

## TL;DR

- Evaluate with rolling origins (here 6 origins of 28 days), never a single split, and always against naive and seasonal-naive baselines.
- Exponential smoothing removes about 15.5 percent of the seasonal-naive error (WAPE about 0.318 against 0.376); it cannot see the promotion calendar.
- A global LightGBM model with calendar, promotion and horizon-safe lag features removes about 44.0 percent (WAPE about 0.211, MASE about 0.633).
- Every lag feature must be at least as old as the forecast horizon; a rolling mean computed without a shift silently uses the target day and improves the backtest from about 0.219 to about 0.196 WAPE for a model that cannot run in production.
- MAPE is undefined whenever a slow-moving item has a zero-demand day; use WAPE and MASE.

## Problem

A retailer orders stock weekly for delivery within four weeks and wants a daily forecast per item for the next 28 days.
The planners currently use "same weekday last week" (seasonal naive) and adjust by hand for promotions.

| Element | Choice | Why |
| :--- | :--- | :--- |
| Target | Daily units sold per item | What the order quantity covers |
| Horizon | 1 to 28 days ahead, issued once per 28-day cycle | Matches the ordering lead time |
| Known future inputs | Promotion calendar, calendar dates | Promotions are planned weeks ahead |
| Primary metric | WAPE, total absolute error over total units | Scale-free, robust to zeros, read as "percent of volume mis-forecast" |
| Secondary metrics | MASE, RMSE, bias | Comparison with the naive scale, large-error sensitivity, systematic over- or under-forecasting |
| Baseline to beat | Seasonal naive | The current process |

$$
\text{WAPE} = \frac{\sum_t |y_t - \hat y_t|}{\sum_t y_t}, \qquad
\text{MASE} = \frac{\frac{1}{h}\sum_t |y_t - \hat y_t|}{\frac{1}{n-7}\sum_{t=8}^{n} |y_t - y_{t-7}|}, \qquad
\text{bias} = \frac{\sum_t (\hat y_t - y_t)}{\sum_t y_t}.
$$

MASE divides by the in-sample error of the seasonal-naive forecast, so a value below 1 beats that in-sample benchmark; the metrics are defined in [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).

## Data

The data are simulated so the truth is known and the code runs offline; the same pipeline applies to a real export such as the grocery-sales example in the archive labs.
[code/case_study_demand_forecasting.py](code/case_study_demand_forecasting.py) builds 10,960 rows: 10 items over 1,096 days (2023-01-01 to 2025-12-31).

Each item's expected demand multiplies:

- a level (15 to 40 units a day for 8 fast movers, under 2 for 2 slow movers),
- a slow trend between -20 and +40 percent a year,
- a weekly pattern with Friday and Saturday 20 to 60 percent higher,
- a yearly cycle of 10 to 30 percent amplitude with an item-specific phase,
- a persistent local shock, an AR(1) process on the log scale with coefficient 0.95,
- a promotion multiplier of 1.8 on planned promotion days (about ten blocks of 3 to 7 days a year; 12.9 percent of item-days).

Units are drawn from a negative binomial around that mean, so day-to-day noise exceeds Poisson noise as in real retail.
Fast movers average 37.3 units a day over the test windows; slow movers average 3.76 and have zero sales on 4 percent of days.

> [!tip] Intuition
> Most of the forecastable signal is in three places: the weekly shape, the level, and the promotion calendar.
> A method that ignores any one of them leaves that error on the table.

## Approach

### Rolling-origin evaluation

```mermaid
flowchart LR
    subgraph O1[Origin 1: 2025-07-17]
        T1[Train: all data before origin] --> F1[Forecast 28 days]
    end
    subgraph O2[Origin 2: 2025-08-14]
        T2[Train: all data before origin] --> F2[Forecast 28 days]
    end
    subgraph O6[Origin 6: 2025-12-04]
        T6[Train: all data before origin] --> F6[Forecast 28 days]
    end
    O1 --> O2 --> D[...] --> O6
```

Six forecast origins 28 days apart cover the last 168 days of 2025.
At each origin every method sees only data before the origin, forecasts the next 28 days for every item, and the errors are pooled over 6 origins, 10 items and 28 days (1,680 item-days).
This mimics production, where the model is refit each cycle; see [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md) and, for purging and embargo when labels overlap, [the Quant-Prep note on time-series cross-validation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md).

### Methods

1. **Naive:** repeat the last observed day.
2. **Seasonal naive:** repeat the last observed week (the planners' current rule).
3. **28-day mean:** the average of the last 28 days, flat.
4. **ETS:** Holt-Winters with additive damped trend and additive weekly seasonality, fit per item on the last 365 days with statsmodels ([Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md)).
5. **LightGBM, global:** one model across all items with a Poisson objective ([Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md)).
   Features: item id (categorical), day of week, day-of-year sine and cosine, the promotion flag for the target day, lags of 28, 35 and 364 days, the 28-day mean ending 28 days back, the same-weekday mean of four weeks ending 28 days back, and the recent promotion rate.
6. **Average of ETS and LightGBM**, a common hedge.

> [!warning] Horizon-safe features
> The model forecasts up to 28 days ahead in one shot, so at forecast time the most recent known demand is 28 days before the last target day.
> Every lag and rolling feature is therefore built from data at least 28 days old.
> A lag of 1 or a rolling mean without a shift is available in the backtest table but not on the day you issue the forecast.

## Results

### Accuracy over 6 origins, 10 items, 28 days

| Method | WAPE | RMSE | MASE | Bias |
| :--- | :--- | :--- | :--- | :--- |
| Naive (last day) | 0.420 | 20.03 | 1.155 | -0.077 |
| Seasonal naive (last week) | 0.376 | 18.58 | 1.065 | +0.011 |
| 28-day mean | 0.313 | 14.97 | 0.869 | +0.022 |
| ETS (damped trend, weekly) | about 0.318 | about 15.42 | about 0.875 | about +0.013 |
| LightGBM, global | about **0.211** | about **9.61** | about **0.633** | about -0.006 |
| Average of ETS and LightGBM | about 0.236 | about 10.98 | about 0.690 | about +0.004 |

- **Forecast value added** against the planners' seasonal naive: ETS removes about 15.5 percent of the error, LightGBM about 44.0 percent.
- The flat 28-day mean already beats both naive rules: copying one noisy week copies its noise, while averaging four weeks cancels most of it.
- ETS does no better than the 28-day mean, because the error it cannot remove comes from promotions it does not know about, and a promotion inside its training window distorts its level and seasonal estimates.
- LightGBM wins because the promotion calendar is a known future input; pooling items into one global model also lets it learn the promotion effect from many more events than any single item has.
- Averaging with ETS hurts here (about 0.236 against about 0.211): combination helps when the members make different errors of similar size, not when one member is blind to the main driver.
- All methods have bias within 8 percent; LightGBM (about -0.6 percent) and its average with ETS (about +0.4 percent) are the closest to zero.

### The leakage trap, measured

At the final origin, the honest LightGBM scores WAPE about 0.219.
Adding one feature, a 7-day rolling mean computed with `rolling(7).mean()` and no shift, lowers it to about 0.196.
That feature includes the target day's own demand: the improvement is real in the backtest and impossible in production.
A backtest that improves when you add "recent demand" features should be checked by recomputing every feature as of the forecast origin; see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

### MAPE fails on slow movers

The two slow movers have zero-demand days, so $|y_t - \hat y_t| / y_t$ divides by zero on those days and MAPE is undefined for every method.
Dropping the zero days instead makes MAPE ignore exactly the days where over-forecasting is most costly.
WAPE and MASE stay defined and comparable across fast and slow items.

## Lessons

- **Beat the baseline the business uses.** The win is measured as error removed against seasonal naive, here about 44 percent, which planners can translate into safety stock.
- **Use rolling origins.** One holdout window is one sample; six origins pool 1,680 item-days and cover different seasons.
- **Known future inputs beat clever extrapolation.** A promotion calendar is worth more than any smoothing method that cannot see it.
- **Every feature must exist at forecast time.** Build lags at least one horizon old, or forecast recursively and accept the compounding error.
- **Pick metrics that survive zeros and scale.** WAPE for the business headline, MASE for comparisons against naive, bias for systematic drift.
- **Ensembles are not free.** Averaging with a model that ignores the main driver made the forecast worse.
- **Next steps in a real project:** prediction intervals for safety stock ([Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md)), hierarchy reconciliation across stores, and monitoring for drift after launch.

> [!question]- Check yourself
> The planners ask for a 7-day horizon instead of 28: which features become available, and what must change in the evaluation?
> Lags from 7 days old onward (lag 7, the last week's mean) become legal and should improve accuracy; the rolling origins should move to a 7-day cadence so the evaluation still matches how the forecast is issued.

## Flashcards

#flashcards/ds/proj

What is rolling-origin evaluation?
?
Refitting and forecasting from several successive origins, each using only data before it, and pooling the errors; it mimics repeated production forecasting and avoids judging on one window.

Define WAPE and say why it suits retail demand.
?
Total absolute error divided by total actual units.
It is scale-free, reads as the share of volume mis-forecast, and stays defined when some days have zero sales.

Why is MAPE unusable for slow-moving items?
?
Any zero-demand day makes the percentage error infinite, and dropping those days hides costly over-forecasts.

What does a MASE below 1 mean?
?
The forecast's mean absolute error is smaller than the in-sample mean absolute error of the seasonal-naive forecast.

What is a horizon-safe lag feature?
?
A lag or rolling statistic built only from data at least one forecast horizon old, so it is available for every target day when the forecast is issued.

Why did a rolling mean without a shift improve the backtest?
?
`rolling(7).mean()` includes the target day's own value, which is unknown at forecast time: target leakage.

Why did LightGBM beat ETS by so much in this case?
?
It used the promotion calendar, a known future input that drives large demand swings, and learned the promotion effect across all items at once.

When does averaging two forecasts fail to help?
?
When one member is much worse because it misses the main driver; combinations help when members have similar accuracy and different errors.

## Connections

- Before this: [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md), [Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md) and [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- Related: [Time Series Data Fundamentals](../14-Time-Series-and-Forecasting/01-Time-Series-Data-Fundamentals.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md).
- Next: [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md) and [Deep Learning and Foundation Models for Forecasting](../14-Time-Series-and-Forecasting/07-Deep-Learning-and-Foundation-Models-for-Forecasting.md).
- In The-Quant-Prep: [Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md) for the theory behind autoregressive structure such as the AR(1) shock here.
- Labs: [grocery-sales forecasting example](../90-Archive/14-Time-Series/Time-Series-Analysis/examples/grocery_sales), [forecasting with XGBoost](../90-Archive/14-Time-Series/Time-Series-Analysis/time-series-forecasting-with-xgboost-pt2.ipynb), [STL decomposition](../90-Archive/14-Time-Series/Time-Series-Analysis/STL%20Decomposition.ipynb) and [hourly energy consumption data](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition (2021): ETS, evaluation on rolling origins, and forecast accuracy measures.
- Hyndman and Koehler, "Another look at measures of forecast accuracy", *International Journal of Forecasting* (2006): the case against MAPE and the definition of MASE.
- Makridakis, Spiliotis and Assimakopoulos, "M5 accuracy competition: Results, findings, and conclusions", *International Journal of Forecasting* (2022): global LightGBM models dominated a large retail forecasting competition.
- Tashman, "Out-of-sample tests of forecasting accuracy: An analysis and review", *International Journal of Forecasting* (2000): rolling-origin evaluation.
- [statsmodels ExponentialSmoothing documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html).
