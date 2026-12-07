---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [time-series-data-fundamentals]
est_hours: 4
sources: [Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 3 and 8, Hyndman Koehler Ord and Snyder - Forecasting with Exponential Smoothing - The State Space Approach - Springer 2008, Cleveland Cleveland McRae and Terpenning - STL - A seasonal-trend decomposition procedure based on loess - Journal of Official Statistics 1990, Gardner and McKenzie - Forecasting trends in time series - Management Science 1985, Holt - Forecasting seasonals and trends by exponentially weighted moving averages - ONR memorandum 1957 reprinted IJF 2004, Winters - Forecasting sales by exponentially weighted moving averages - Management Science 1960, https://www.statsmodels.org/stable/examples/notebooks/generated/ets.html]
---

# Decomposition and Exponential Smoothing

Most business series are a slowly moving level, a trend, a repeating seasonal shape and noise.
Decomposition separates those pieces so you can look at them; exponential smoothing forecasts them, and in practice it is the baseline every fancier model has to beat.

## TL;DR

- A series is decomposed as $y_t = T_t + S_t + R_t$ (additive) or $y_t = T_t \times S_t \times R_t$ (multiplicative); take logs to turn the second into the first when seasonal swings grow with the level.
- Classical decomposition uses a centered moving average for the trend, loses half a season at each end and is pulled around by outliers; robust STL uses loess and down-weights outliers, and is the default for exploration.
- Simple exponential smoothing updates a level, $\ell_t = \alpha y_t + (1-\alpha)\ell_{t-1}$, and forecasts it flat; Holt adds a trend, damped Holt flattens that trend, and Holt-Winters adds a seasonal component.
- ETS writes each method as a state-space model with an Error, Trend and Seasonal type, which gives a likelihood, AICc for model selection and proper prediction intervals.
- A trend method without a seasonal term, fit to seasonal data, can extrapolate one seasonal upswing into a catastrophic trend: always match the model's components to what the decomposition shows.

## Learning objectives

- Decompose a series with classical decomposition and STL, and choose additive versus multiplicative.
- Compute a simple exponential smoothing forecast by hand and explain $\alpha$ as a memory length.
- Fit SES, Holt, damped Holt and Holt-Winters in statsmodels and compare them on a holdout.
- Select an ETS model by AICc and read its prediction intervals.
- Diagnose the failure modes: wrong seasonality type, undamped trends, outliers in the seasonal estimate.

## Core concepts

### Additive or multiplicative

If the seasonal swing stays roughly constant in absolute size as the level grows, use the additive form $y_t = T_t + S_t + R_t$.
If the swing grows in proportion to the level (retail sales, web traffic, airline passengers), use the multiplicative form $y_t = T_t S_t R_t$.
Taking logs converts multiplicative to additive, $\log y_t = \log T_t + \log S_t + \log R_t$, which is why many workflows simply model $\log y$.

> [!tip] Intuition
> Additive seasonality says "December adds 500 units"; multiplicative says "December is 20 percent above trend".
> As a business grows, the second is almost always the truer statement.

### Classical decomposition

1. Estimate the trend with a centered moving average of length $m$ (for even $m$, a $2 \times m$ moving average).
2. Detrend: $y_t - \hat T_t$ (or $y_t / \hat T_t$).
3. Average the detrended values for each season (all Januaries, all Februaries) and center the averages to sum to zero (or to average one).
4. The remainder is what is left.

Its weaknesses are practical: the trend is missing for the first and last $m/2$ points (exactly the recent data you care about), the seasonal shape is forced to be identical every year, and a single outlier shifts both the trend and that season's average.

### STL

STL (Seasonal and Trend decomposition using Loess, Cleveland et al. 1990) alternates two loess smoothers: one on each cycle-subseries (all Januaries) for the seasonal part, one on the deseasonalized series for the trend.
It handles any period, lets the seasonal shape evolve slowly (`seasonal` window), estimates the trend all the way to the ends, and with `robust=True` reruns the smoothers with weights that drive outliers' influence toward zero.
The robustness weights are themselves a useful outlier detector ([Time-Series Anomaly Detection](08-Time-Series-Anomaly-and-Change-Point-Detection.md)).

A handy summary is the strength of seasonality,

$$
F_S = \max\left(0,\ 1 - \frac{\operatorname{Var}(R_t)}{\operatorname{Var}(S_t + R_t)}\right),
$$

near 1 when the seasonal pattern dominates the noise and near 0 when it does not (Hyndman and Athanasopoulos, section 4.3).

### Simple exponential smoothing

SES forecasts with a weighted average of the past whose weights decay geometrically:

$$
\hat y_{t+h\mid t} = \ell_t, \qquad \ell_t = \alpha y_t + (1-\alpha)\ell_{t-1} = \sum_{k \ge 0} \alpha(1-\alpha)^k y_{t-k} + (1-\alpha)^{t}\ell_0 .
$$

$\alpha$ near 1 means a short memory (the forecast chases the last value, the naive forecast is $\alpha = 1$); $\alpha$ near 0 means a long memory (the forecast is close to the long-run mean).
The weights halve every $\ln 0.5/\ln(1-\alpha)$ observations.
The forecast is flat for all horizons, so SES suits series with no trend and no seasonality.

> [!info] Covered in depth elsewhere
> SES is the steady-state Kalman filter of the local level (random walk plus noise) model, and equivalently the optimal forecast of an ARIMA(0,1,1).
> The derivation is in [The-Quant-Prep: State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md).

### Holt, damped Holt and Holt-Winters

Holt's linear method adds a slope $b_t$:

$$
\begin{aligned}
\ell_t &= \alpha y_t + (1-\alpha)(\ell_{t-1} + b_{t-1}) \\
b_t &= \beta^*(\ell_t - \ell_{t-1}) + (1-\beta^*) b_{t-1} \\
\hat y_{t+h\mid t} &= \ell_t + h\, b_t .
\end{aligned}
$$

A straight-line extrapolation is usually too optimistic over long horizons.
The damped trend (Gardner and McKenzie 1985) replaces $h$ by $\phi + \phi^2 + \dots + \phi^h$ with $0.8 \le \phi < 1$, so the forecast levels off at $\ell_t + b_t \phi/(1-\phi)$.
Damped trends win forecasting competitions often enough that they are a sensible default when a trend is present.

Holt-Winters (Winters 1960) adds a seasonal component $s_t$ with period $m$, additively or multiplicatively:

$$
\hat y_{t+h\mid t} = (\ell_t + h b_t) + s_{t+h-m(k+1)} \quad\text{or}\quad (\ell_t + h b_t)\, s_{t+h-m(k+1)},
$$

where $k = \lfloor (h-1)/m \rfloor$ picks the most recent estimate of that season, and $\gamma$ is the smoothing weight for the seasonal update.

### ETS: the state-space view

Every method above has an innovations state-space form with a single source of error (Hyndman et al. 2008).
For simple exponential smoothing with additive errors, ETS(A,N,N):

$$
y_t = \ell_{t-1} + \varepsilon_t, \qquad \ell_t = \ell_{t-1} + \alpha \varepsilon_t, \qquad \varepsilon_t \sim N(0, \sigma^2).
$$

The model is named by its components: **E**rror (A or M), **T**rend (N, A or Ad for damped) and **S**easonal (N, A or M).
Holt-Winters multiplicative with multiplicative errors is ETS(M,A,M).
With the same parameter values, ETS(A,\*,\*) and ETS(M,\*,\*) with the same trend and season give identical point forecasts; the error type changes the likelihood (so the fitted parameters differ) and the width of the prediction intervals, which grow with the level under multiplicative errors.

Because ETS has a likelihood, you can compare candidate models with AICc on the training data, and the model itself gives prediction intervals: in closed form for most additive-error models, and by simulating future paths from the fitted model for many multiplicative ones, including ETS(M,A,M).

```mermaid
flowchart TD
    A[Plot the series and an STL decomposition] --> B{Seasonal pattern?}
    B -- no --> C{Trend?}
    C -- no --> D[ETS A,N,N: simple exponential smoothing]
    C -- yes --> E[ETS A,Ad,N: damped Holt]
    B -- yes --> F{Swing grows with level?}
    F -- yes --> G[ETS M,A,M or M,Ad,M, or model log y]
    F -- no --> H[ETS A,A,A or A,Ad,A]
    D --> I[Compare by AICc, then on a rolling-origin backtest]
    E --> I
    G --> I
    H --> I
```

### statsmodels in one screen

```python
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

stl = STL(np.log(y), period=12, robust=True).fit()  # stl.trend, .seasonal, .resid, .weights
hw = ExponentialSmoothing(
    train, trend="add", seasonal="mul", seasonal_periods=12, initialization_method="estimated"
).fit()
ets = ETSModel(train, error="mul", trend="add", seasonal="mul", seasonal_periods=12).fit(disp=False)
ets.aicc
ets.get_prediction(start=test.index[0], end=test.index[-1]).summary_frame(alpha=0.2)
```

`ExponentialSmoothing` is the classical method interface; `ETSModel` is the state-space model with a likelihood and intervals.

## Worked examples

All numbers below are computed in [code/decomposition_and_exponential_smoothing.py](code/decomposition_and_exponential_smoothing.py).
Examples 2 to 4 use a simulated 12-year monthly series: a trend growing 0.8 percent a month, a multiplicative seasonal factor running from 0.72 to 1.14 (28 percent below to 14 percent above the trend), and 3 percent multiplicative noise.

### Example 1: SES by hand

Observations 10, 12, 11, 15, 14 with $\alpha = 0.5$ and initial level $\ell_0 = 10$.

- $\ell_1 = 0.5(10) + 0.5(10) = 10$, $\ell_2 = 0.5(12) + 0.5(10) = 11$, $\ell_3 = 11$, $\ell_4 = 13$, $\ell_5 = 0.5(14) + 0.5(13) = 13.5$.
- The forecast for every future month is 13.5, and statsmodels returns the same.
- The weights on $y_t, y_{t-1}, \dots$ are 0.5, 0.25, 0.125, 0.0625, 0.03125.

Memory length as a half-life: $\alpha = 0.3$ halves the weight every 1.94 observations, $\alpha = 0.1$ every 6.58.

### Example 2: classical decomposition versus robust STL

The series gets three injected anomalies: a promotion spike in July 2016, a stock-out in August 2016 and another spike in April 2020.
Decomposing $\log y$ and comparing the estimated seasonal component with the true one (root mean squared error, log scale):

| Method | Seasonal RMSE |
| :--- | ---: |
| Classical (moving average) | 0.0226 |
| STL, non-robust | 0.0368 |
| STL, `robust=True` | 0.0157 |

- Classical decomposition leaves the trend undefined for 12 of the 144 months (six at each end).
- Non-robust STL is the worst here because its flexible seasonal smoother bends toward the outliers in those calendar months.
- Robust STL assigns weight 0 to exactly the three injected months (its three lowest robustness weights; every other month keeps a weight above 0.02) and recovers the seasonal shape best.
- Seasonal strength $F_S = 0.81$: clearly seasonal, with the anomalies inflating the remainder variance.

![Robust STL: the three injected anomalies land in the remainder, not the seasonal component](assets/robust-stl-decomposition.png)

### Example 3: choosing the right smoothing method

Train on the first 120 months, forecast the last 24, and score with mean absolute percentage error (fine here because the series is far from zero; see [Forecast Evaluation](05-Forecast-Evaluation-and-Backtesting.md) for when it is not).
An optimizer picks each method's smoothing weights, so the fitted methods' errors are about these values, good to the nearest tenth of a percent.

| Method | Test MAPE |
| :--- | ---: |
| Seasonal naive (repeat last year) | 12.9% |
| SES | 16.4% |
| Holt | 189.4% |
| Damped Holt | 43.4% |
| Holt-Winters additive | 4.6% |
| Holt-Winters multiplicative | 2.7% |

- Holt without a seasonal term fits $\alpha$ and $\beta^*$ both above 0.9: the level and the slope both chase the last month.
  The training data end on a seasonal upswing, so Holt extrapolates that upswing as a trend and forecasts about 1,315 for a month whose actual value is 297.
  Damping limits the damage but cannot fix a missing component.
- Only the seasonal methods beat seasonal naive, and multiplicative beats additive because the seasonal swing grows with the level.
- The fitted multiplicative model has $\alpha \approx 0.17$, $\beta^* \approx 0.08$ and $\gamma \approx 0$: the seasonal shape is estimated once and never updated, which is right because the simulated shape is fixed.

### Example 4: ETS model selection and intervals

Fitting four ETS models to the same training data gives about these AICc values (the example asserts each within 0.3, except ETS(A,A,A), whose flat likelihood lets the optimizer stop anywhere in a band a few units wide depending on platform and start values):

| Model | AICc (about) |
| :--- | ---: |
| ETS(A,A,A) | between 847 and 855 |
| ETS(M,A,M) | 746 |
| ETS(M,Ad,M) | 756 |
| ETS(M,N,M) | 780 |

AICc picks ETS(M,A,M), the candidate closest to the generating process: multiplicative error and seasonality, with an additive trend standing in for the simulated geometric one, which no candidate models exactly.
Its 80 percent prediction intervals (simulated by statsmodels for multiplicative errors, so the code fixes the random generator) contain 83 percent of the 24 test months, and their relative width grows from about 7 percent of the forecast at $h = 1$ to about 14 percent at $h = 24$.
AICc can compare models with different error, trend and seasonal types on the same data; it cannot compare a model of $y$ with a model of $\log y$.

### Example 5: how much a damped trend adds

With damping $\phi$ the forecast adds $\phi + \phi^2 + \dots + \phi^h$ slope units by horizon $h$ instead of $h$:

- $\phi = 0.9$: 6.46 units by $h = 12$, and never more than $\phi/(1-\phi) = 9$.
- $\phi = 0.98$: 10.55 units by $h = 12$, limit 49.

Small changes in $\phi$ near 1 make large differences at long horizons; check the estimated $\phi$ before trusting a multi-year forecast.

## Pitfalls

- **Fitting a trend model to seasonal data.**
  Holt on monthly retail data extrapolates the last seasonal move; decompose first and include the components you see.
- **Additive seasonality on a growing series.**
  The seasonal swing is too small late in the sample and too large early; use multiplicative seasonality or model the log.
- **Trusting classical decomposition at the ends.**
  The trend is undefined for the last half season, exactly where forecasts start; use STL.
- **Letting outliers into the seasonal estimate.**
  One promotion month in a five-year sample shifts that month's seasonal factor by a fifth of the spike; use `robust=True` or clean known events first.
- **Comparing AICc across transformations or across differently sized training windows.**
  Information criteria compare likelihoods of the same data; use a holdout or a rolling-origin backtest otherwise.
- **Undamped trends over long horizons.**
  A linear trend running two years ahead is a strong claim; prefer the damped version unless you have a reason not to.
- **Multiplicative models on series with zeros or negatives.**
  Multiplicative error and seasonality need strictly positive data; use additive components or a transform such as $\log(1+y)$, and say so.
- **Reading $\gamma = 0$ as "no seasonality".**
  It means the seasonal shape is fixed after initialization, not that it is absent.

## Flashcards

#flashcards/ds/ts

When should you use multiplicative rather than additive seasonality?
?
When the seasonal swing grows in proportion to the level of the series.
Equivalently, model the log of the series with additive seasonality.

What are the two practical weaknesses of classical decomposition?
?
The trend is undefined for half a season at each end, and outliers distort both the trend and the seasonal averages.
Robust STL fixes both.

Write the simple exponential smoothing update and its forecast.
?
$\ell_t = \alpha y_t + (1-\alpha)\ell_{t-1}$, and $\hat y_{t+h} = \ell_t$ for every horizon $h$.

With $\alpha = 0.3$, after how many observations does an observation's weight halve?
?
About 1.94 observations: $\ln 0.5 / \ln 0.7$.

What does a damped trend forecast converge to?
?
$\ell_t + b_t\,\phi/(1-\phi)$: the slope's contribution is a geometric series that sums to a finite limit.

What do the three letters in ETS(M,Ad,M) mean?
?
Multiplicative errors, an additive damped trend and multiplicative seasonality.

With the same parameter values, do ETS(A,A,A) and ETS(M,A,A) give different point forecasts?
?
No: the error type changes the likelihood and the prediction intervals, not the point-forecast recursions; in practice the fitted parameters differ because the likelihoods differ.

Why did Holt's method forecast about 1,315 for a month whose actual value was 297?
?
It has no seasonal term, so it fit $\alpha$ and $\beta^*$ near 1 and extrapolated the last seasonal upswing as a permanent trend.

Which model is the steady-state Kalman filter of a local level model?
?
Simple exponential smoothing, equivalently the optimal ARIMA(0,1,1) forecast.

What does a seasonal smoothing weight of $\gamma = 0$ mean?
?
The seasonal pattern is estimated at initialization and never updated, which suits a stable seasonal shape.

## Connections

- Before this: [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md).
- Next: [ARIMA and SARIMA in Practice](03-ARIMA-and-SARIMA-in-Practice.md), the other classical family, and [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md) to compare ETS against baselines properly.
- Used in: [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) and the [demand forecasting case study](../19-Projects-and-Case-Studies/04-Case-Study-Demand-Forecasting.md).
- In The-Quant-Prep: [State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md) derives the SES-Kalman equivalence, and [Volatility Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) applies exponential weighting to variances (EWMA).
- Labs: [STL Decomposition](../90-Archive/14-Time-Series/Time-Series-Analysis/STL%20Decomposition.ipynb) and the [hourly energy consumption data](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption) for daily and weekly seasonality.

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., chapter 3 (decomposition) and chapter 8 (exponential smoothing); free at [otexts.com/fpp3](https://otexts.com/fpp3/).
- Hyndman, Koehler, Ord and Snyder, *Forecasting with Exponential Smoothing: The State Space Approach*, Springer (2008): the ETS taxonomy and likelihood.
- Cleveland, Cleveland, McRae and Terpenning, "STL: A seasonal-trend decomposition procedure based on loess", *Journal of Official Statistics* 6 (1990).
- Gardner and McKenzie, "Forecasting trends in time series", *Management Science* 31 (1985): the damped trend.
- Winters, "Forecasting sales by exponentially weighted moving averages", *Management Science* 6 (1960).
- [statsmodels ETS example notebook](https://www.statsmodels.org/stable/examples/notebooks/generated/ets.html).
