---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [dates-times-and-time-zones, pandas-groupby-aggregation-and-window-operations]
est_hours: 3
sources: [Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 2 and 9, Box Jenkins Reinsel and Ljung - Time Series Analysis Forecasting and Control 5th ed ch 2, Dickey and Fuller - Distribution of the estimators for autoregressive time series with a unit root - JASA 1979, Kwiatkowski Phillips Schmidt and Shin - Testing the null hypothesis of stationarity - Journal of Econometrics 1992, https://pandas.pydata.org/docs/user_guide/timeseries.html, https://www.statsmodels.org/stable/tsa.html]
---

# Time-Series Data Fundamentals

A time series is a table whose rows are not exchangeable: order carries information, and neighbors are related.
Almost every forecasting bug comes from forgetting one of those two facts.

## TL;DR

- Decide first whether the data are **events** (irregular timestamps) or **measurements of a level** (a regular grid); events are aggregated with `resample().sum()` or `count()`, levels with `last()` or `mean()`, and the two treat empty bins differently (0 versus missing).
- Every feature at time $t$ may use only data available at $t$: a rolling mean that includes today leaks today's target, and on pure noise it already correlates 0.38 with the target.
- The ACF measures linear dependence at each lag; the PACF removes the shorter lags first, so an AR($p$) shows a PACF that cuts off after lag $p$ and seasonality shows ACF spikes at multiples of the period.
- Stationarity means the mean, variance and autocorrelation do not drift; trends and seasonality break it, and differencing (plain or seasonal) usually restores it.
- ADF has a unit-root null and KPSS a stationarity null; run both, with the right deterministic terms (`"c"` or `"ct"`), and remember that one year of daily data often cannot tell a slow mean-reverter from a random walk.

## Learning objectives

- Classify a dataset as event-based or level-based and resample it correctly, including the bin labeling and closing rules.
- Build lag and rolling features that use only past information, and spot the one-row leak in a rolling window.
- Read ACF and PACF plots to recognize persistence, autoregressive order and seasonality.
- Run ADF and KPSS in statsmodels, choose the deterministic terms, and interpret the four possible outcomes.
- Explain why a non-rejection from a unit-root test is weak evidence.

## Core concepts

### Regular and irregular series

| Kind | Example | Natural aggregation | Empty bin means |
| :--- | :--- | :--- | :--- |
| Events (irregular) | Orders, clicks, trades, sensor alerts | `sum`, `count`, `nunique` | Zero activity |
| Level (state) sampled irregularly | Account balance, inventory, price quotes | `last`, `ffill` then sample | No new information; carry the last value |
| Level sampled regularly | Daily temperature, hourly load | `mean`, `max`, `min` | A genuinely missing measurement |
| Flow measured over intervals | Revenue per day, rainfall per hour | `sum` (it is additive) | Usually zero, but check for an outage |

The distinction matters because pandas cannot know it.
`orders.resample("D").sum()` returns 0 for a day with no orders, which is right for events, while `resample("D").mean()` returns `NaN` for the same day, which is right for an average order value (undefined, not zero).
A daily inventory level should be forward-filled, never summed.

> [!tip] Intuition
> Ask "if no rows arrived in this bin, what is the true value?"
> If the answer is zero, you have a flow or event series; if the answer is "whatever it was before", you have a level.

### Resampling mechanics in pandas

- **Downsampling** (daily to weekly) aggregates: `s.resample("W-SUN").sum()`.
- **Upsampling** (daily to hourly) creates empty slots you must fill: `s.resample("h").ffill()` or `.interpolate()`.
- `asfreq` picks the value at each new timestamp without aggregating; `resample().last()` takes the last value inside each bin.
- Bin edges follow `closed` and `label`: for `"W-SUN"`, `"ME"`, `"QE"` and `"YE"` pandas closes and labels bins on the **right**, so a weekly bin labeled Sunday 1 March contains the days up to and including that Sunday.
  Partial bins at the start and end are the result; drop or flag them before comparing weeks.
- Time zones and DST are covered in [Dates, Times and Time Zones](../04-Data-Acquisition-and-Wrangling/07-Dates-Times-and-Time-Zones.md); resample in local time if the business day is local, and expect 23-hour and 25-hour days.

### Lags, differences and rolling windows

For a series $y_t$:

- Lag $k$: $y_{t-k}$, in pandas `y.shift(k)`.
- Difference: $\nabla y_t = y_t - y_{t-1}$ (`y.diff()`); seasonal difference $\nabla_m y_t = y_t - y_{t-m}$ (`y.diff(m)`).
- Percent change and log return: $y_t/y_{t-1} - 1$ and $\ln y_t - \ln y_{t-1}$.
- Rolling statistic over the last $w$ points: `y.rolling(w).mean()`, whose window **ends at and includes** row $t$.
- Exponentially weighted mean: `y.ewm(alpha=a, adjust=False).mean()` is the recursion $s_t = a y_t + (1-a) s_{t-1}$, with weight $a(1-a)^k$ on $y_{t-k}$; the default `adjust=True` instead divides the weights $(1-a)^k$ by their sum over the points seen so far, which differs only early in the series.

The default rolling window includes the current row.
That is correct for a descriptive chart and wrong for a feature that predicts $y_t$: the feature then contains its own target.
The fix is `y.shift(1).rolling(w).mean()`, and more generally "shift by the forecast horizon, then roll".

```mermaid
flowchart LR
    A[Raw rows with timestamps] --> B{Events or level?}
    B -- events --> C[resample sum or count, empty bin = 0]
    B -- level --> D[resample last or mean, ffill if appropriate]
    C --> E[Regular grid with explicit frequency]
    D --> E
    E --> F[shift by horizon h]
    F --> G[rolling, ewm, calendar features]
    G --> H[Feature row at t uses data up to t minus h only]
```

### Autocorrelation: ACF and PACF

The sample autocorrelation at lag $k$ is

$$
\hat\rho_k = \frac{\sum_{t=k+1}^{T}(y_t-\bar y)(y_{t-k}-\bar y)}{\sum_{t=1}^{T}(y_t-\bar y)^2}.
$$

The partial autocorrelation at lag $k$ is the coefficient on $y_{t-k}$ in a regression of $y_t$ on $y_{t-1},\dots,y_{t-k}$: the dependence at lag $k$ left over after the shorter lags are accounted for.
Under white noise both are approximately $N(0, 1/T)$, so the shaded band in a plot is $\pm 1.96/\sqrt{T}$.

| Pattern | ACF | PACF |
| :--- | :--- | :--- |
| White noise | Inside the band at every lag | Inside the band |
| AR($p$) | Decays geometrically | Cuts off after lag $p$ |
| MA($q$) | Cuts off after lag $q$ | Decays |
| Trend or unit root | Decays very slowly from near 1 | Large spike at lag 1 |
| Seasonality with period $m$ | Spikes at $m, 2m, 3m, \dots$ | Spikes near $m$ |

> [!info] Covered in depth elsewhere
> The theory of AR, MA and ARMA processes, the Yule-Walker equations and the Ljung-Box test is derived in [The-Quant-Prep: Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md).
> Here we use ACF and PACF as diagnostic plots in a forecasting workflow.

![A daily series with a weekly cycle: the ACF spikes at lags 7, 14, 21 and 28](assets/acf-pacf-weekly-series.png)

### Stationarity and how to get it

A series is (weakly) stationary when its mean and variance are constant and its autocovariance depends only on the lag.
Most business series are not: they trend, they have weekly and yearly cycles, and their variance grows with their level.
Classical models (ARIMA) need a stationary input; machine-learning models do not formally, but trees cannot extrapolate a trend, so in practice the same transforms help.

| Problem | Symptom | Transform |
| :--- | :--- | :--- |
| Variance grows with level | Wider swings at higher values | Log or Box-Cox |
| Deterministic trend | Straight-line drift, KPSS rejects with `"c"` but not `"ct"` | Detrend, or include a trend term |
| Stochastic trend (unit root) | ACF near 1 for many lags, ADF does not reject | First difference |
| Seasonality | ACF spikes at the period | Seasonal difference, or seasonal terms |

### ADF and KPSS in practice

The augmented Dickey-Fuller test regresses $\nabla y_t$ on $y_{t-1}$ plus lagged differences; its null is a unit root.
KPSS reverses the roles: its null is (level or trend) stationarity.
Their deterministic terms must match the data: `regression="c"` allows a nonzero mean, `"ct"` also a linear trend.
A trending but otherwise stationary series looks like a unit root to an ADF that omits the trend.

| ADF | KPSS | Reading |
| :--- | :--- | :--- |
| Rejects | Does not reject | Stationary |
| Does not reject | Rejects | Unit root: difference it |
| Does not reject | Does not reject | Not enough data to tell |
| Rejects | Rejects | Possible structural break or wrong deterministic terms |

The critical values, the power problem and the link to mean-reversion half-lives are derived in [The-Quant-Prep](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md); the data-science lesson is to treat the tests as one input next to the plot, not as a verdict.

## Worked examples

All numbers below are computed in [code/time_series_data_fundamentals.py](code/time_series_data_fundamentals.py).

### Example 1: resampling irregular orders

A store logs 557 orders at irregular times over 30 days starting Sunday 1 March 2026, and is closed on two of those days.

- `resample("D").sum()` gives 30 rows; the two closed days have revenue 0.
- `resample("D").mean()` gives the same 30 rows, but the two closed days are `NaN`: average order value is undefined when there are no orders.
- `resample("W-SUN").sum()` returns 6 weekly rows holding 1, 7, 7, 7, 7 and 1 days.
  Because the bins close on Sunday and 1 March is a Sunday, the first "week" is a single day.

Comparing the first weekly bin with the others would report a phantom 84 percent drop.
Always count the days (or the expected events) in each bin and drop partial bins before comparisons.

### Example 2: the one-row leak in a rolling feature

Take 20,000 draws of pure noise, where nothing is predictable.

- The feature `y.rolling(7).mean()` correlates 0.382 with $y_t$, close to the theory value $\sqrt{1/7} = 0.378$, because one seventh of the feature is the target itself.
- The honest feature `y.shift(1).rolling(7).mean()` correlates 0.001.

A model trained on the leaky feature reports skill on data that has none; in production the current row is not yet known and the skill vanishes.

### Example 3: reading ACF and PACF

An AR(1) with $\phi = 0.7$ and $T = 1000$:

- Sample ACF at lags 1 to 3 is 0.687, 0.495 and 0.339 against theory $0.7, 0.49, 0.343$: geometric decay.
- Sample PACF is 0.687, 0.042 and $-0.030$: one spike, then inside the band $\pm 0.062$, which identifies order 1.

Two years of daily data with a weekly pattern on top of AR(1) noise:

- ACF is 0.385 at lag 1 (short-term persistence), 0.044 at lag 3, then 0.476 at lag 7 and 0.396 at lag 14: the weekly cycle.
- After a seasonal difference `y.diff(7)` the lag-7 autocorrelation becomes $-0.427$.
  The strong negative spike says the seasonal difference over-corrects a fixed pattern; a seasonal term in the model (or a seasonal MA term in [SARIMA](03-ARIMA-and-SARIMA-in-Practice.md)) is the better fix.

### Example 4: ADF and KPSS on series with known truth

Each series has $T = 500$; p-values from `adfuller(..., autolag="AIC")` and `kpss(..., nlags="auto")`.

| Series | Deterministic terms | ADF p | KPSS p | Reading |
| :--- | :--- | ---: | ---: | :--- |
| Stationary AR(1), $\phi = 0.5$ | `c` | 0.000 | 0.051 | Stationary, though KPSS is at the edge |
| Random walk | `c` | 0.383 | 0.010 | Unit root |
| Linear trend plus AR(1) noise | `c` | 0.953 | 0.010 | Looks like a unit root |
| Same series | `ct` | 0.000 | 0.100 | Trend-stationary |
| Differenced random walk | `c` | 0.000 | 0.100 | Stationary |

KPSS p-values come from a lookup table between 0.01 and 0.10, so 0.010 means "0.01 or smaller" and 0.100 means "0.10 or larger"; statsmodels warns when it clips.
The third and fourth rows are the same data: the verdict flipped because the test was told about the trend.

### Example 5: the power problem

Simulate 300 paths of a stationary AR(1) with $\phi = 0.97$ (half-life about 23 days) for 365 days.
ADF at 5 percent rejects the unit root in only 127 of them, 42 percent.
More than half the time, a perfectly stationary, mean-reverting series "passes" as a random walk.
With short samples, prefer a decision based on forecast accuracy in a backtest ([Forecast Evaluation](05-Forecast-Evaluation-and-Backtesting.md)) over a test verdict.

## Pitfalls

- **Summing a level or averaging a flow.**
  Classify every column as event, flow or level before resampling; write the rule next to the code.
- **Filling empty bins with zero for a level series (or with the last value for an event series).**
  Zero inventory and "no new inventory reading" are different facts; choose the fill from the data-generating process.
- **Comparing partial bins.**
  Right-closed weekly and monthly bins create stub periods at both ends; count days per bin and drop or prorate the stubs.
- **Rolling windows that include the target row.**
  Shift by the forecast horizon first; for a 7-day-ahead forecast, `shift(7)`, not `shift(1)`.
- **`center=True` in a feature pipeline.**
  A centered window looks into the future; use it only for plots and smoothing after the fact.
- **Resampling in UTC when the business day is local.**
  A store's Monday sales split across two UTC days; convert with `tz_convert` before `resample`.
- **Reading the ACF of a trending series as "strong autocorrelation".**
  Any trend produces a slowly decaying ACF; detrend or difference first, then look again.
- **Testing for a unit root with the wrong deterministic terms, or treating "ADF did not reject" as proof of a random walk.**
  Plot the series, run ADF and KPSS with `"c"` and `"ct"`, and remember the power problem.
- **Mixing up frequency aliases across pandas versions.**
  pandas 2.2+ uses `"ME"`, `"QE"`, `"YE"` and `"h"`; older `"M"` and `"H"` aliases are deprecated.

## Flashcards

#flashcards/ds/ts

You resample an order log to daily with `.sum()` and with `.mean()`. What does each return for a day with no orders, and which is right?
?
`.sum()` returns 0 and `.mean()` returns NaN.
Both are right for their quantity: revenue on a closed day is zero, while average order value is undefined.

What is wrong with `y.rolling(7).mean()` as a feature for predicting `y`?
?
The window ends at and includes row t, so the feature contains the target.
On white noise it correlates about $\sqrt{1/7} = 0.38$ with the target; use `y.shift(h).rolling(7).mean()` for horizon h.

Which pandas weekly alias puts 1 March 2026 (a Sunday) alone in its own bin, and why?
?
`"W-SUN"`: weekly bins are closed and labeled on the right edge (Sunday), so the bin ending on Sunday 1 March contains only that day.

How do the ACF and PACF of an AR(2) look?
?
The ACF decays gradually; the PACF has two significant spikes and then stays inside the $\pm 1.96/\sqrt{T}$ band.

What ACF pattern signals weekly seasonality in daily data?
?
Spikes at lags 7, 14, 21, and so on, standing above the neighboring lags.

State the null hypotheses of ADF and KPSS.
?
ADF: the series has a unit root.
KPSS: the series is (level or trend) stationary.

What happens when a series with a linear trend and stationary noise is tested with ADF using only a constant?
?
ADF usually fails to reject the unit root because the omitted trend looks like a stochastic trend.
Re-run with `regression="ct"`, and KPSS with `"ct"`, to recognize trend stationarity.

Why is "ADF did not reject" weak evidence of a random walk?
?
The test has low power against slow mean reversion: with one year of daily data and $\phi = 0.97$ it rejected in only 42 percent of simulated paths.

What transform fixes variance that grows with the level of a series?
?
A log or Box-Cox transform, applied before differencing.

What is the difference between `asfreq` and `resample().last()`?
?
`asfreq` takes the value exactly at each new timestamp (NaN if none); `resample().last()` takes the last observed value anywhere inside each bin.

## Connections

- Before this: [Dates, Times and Time Zones](../04-Data-Acquisition-and-Wrangling/07-Dates-Times-and-Time-Zones.md) and [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md).
- Next: [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md), [ARIMA and SARIMA in Practice](03-ARIMA-and-SARIMA-in-Practice.md) and [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md), which turns lags and rolling windows into features.
- Related: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) for the general leakage checklist.
- In The-Quant-Prep: [Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md) for unit-root theory, critical values and power, and [Volatility Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) for autocorrelation in squared values.
- Labs: [Time Series Data](../90-Archive/14-Time-Series/Time-Series-Analysis/Time%20Series%20Data.ipynb), [Time Series Data Preprocessing](../90-Archive/14-Time-Series/Time-Series-Analysis/Time%20Series%20Data%20Preprocessing.ipynb) and [Augmented Dickey-Fuller Test](../90-Archive/14-Time-Series/Time-Series-Analysis/Augmented%20Dickey-Fuller%20Test.ipynb).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., chapters 2 (time-series graphics, ACF) and 9.1 (stationarity and differencing); free at [otexts.com/fpp3](https://otexts.com/fpp3/).
- Box, Jenkins, Reinsel and Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed., chapter 2 on autocorrelation.
- Dickey and Fuller, "Distribution of the estimators for autoregressive time series with a unit root", *JASA* 74 (1979).
- Kwiatkowski, Phillips, Schmidt and Shin, "Testing the null hypothesis of stationarity against the alternative of a unit root", *Journal of Econometrics* 54 (1992).
- [pandas user guide: time series and date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html), especially the resampling section.
- [statsmodels: time series analysis (tsa)](https://www.statsmodels.org/stable/tsa.html) for `acf`, `pacf`, `adfuller` and `kpss`.
