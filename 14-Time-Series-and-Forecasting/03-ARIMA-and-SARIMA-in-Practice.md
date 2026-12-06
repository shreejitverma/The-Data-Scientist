---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [time-series-data-fundamentals, decomposition-and-exponential-smoothing]
est_hours: 4
sources: [Box Jenkins Reinsel and Ljung - Time Series Analysis Forecasting and Control 5th ed ch 6 to 9, Hyndman and Athanasopoulos - Forecasting Principles and Practice 3rd ed ch 9 and 10, Hyndman and Khandakar - Automatic time series forecasting - the forecast package for R - Journal of Statistical Software 2008, Ljung and Box - On a measure of lack of fit in time series models - Biometrika 1978, https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html]
---

# ARIMA and SARIMA in Practice

ARIMA models the autocorrelation that is left after differencing; SARIMA adds the same machinery at the seasonal lag.
This note is the practitioner's workflow: how to pick the orders, add regressors, check the residuals and know when to stop.

## TL;DR

- ARIMA($p,d,q$): difference $d$ times, then fit an ARMA with $p$ autoregressive and $q$ moving-average terms; SARIMA($p,d,q$)($P,D,Q$)$_m$ repeats that at lag $m$.
- Box-Jenkins workflow: transform (log), choose $d$ and $D$ from plots and unit-root tests, choose $p, q, P, Q$ by AIC on a small grid, check residuals with Ljung-Box, then judge by out-of-sample error.
- Over-differencing is a real failure: it creates a lag-1 autocorrelation near $-(1-\phi)/2$ and an MA coefficient stuck at $-1$.
- AIC compares models only with the same $d$ and $D$ on the same data; across differencing orders use a holdout.
- Regression with ARIMA errors (`SARIMAX(exog=...)`) estimates the effect of known drivers such as promotions and holidays more efficiently than OLS, but the regressors must be known for the forecast horizon.

## Learning objectives

- Write ARIMA and SARIMA models in backshift notation and read a fitted statsmodels summary.
- Run the Box-Jenkins loop: identify the differencing, select orders by AIC, estimate, diagnose.
- Recognize over-differencing and under-fitting from the ACF and from Ljung-Box.
- Fit the airline model and explain why seasonal terms matter.
- Add exogenous regressors and state what they require at forecast time.

## Core concepts

### Notation

With the backshift operator $B y_t = y_{t-1}$, a difference is $(1-B)y_t$ and a seasonal difference is $(1-B^m)y_t$.
ARIMA($p,d,q$) is

$$
\phi(B)\,(1-B)^d\, y_t = c + \theta(B)\,\varepsilon_t, \qquad \phi(B) = 1 - \phi_1 B - \dots - \phi_p B^p, \quad \theta(B) = 1 + \theta_1 B + \dots + \theta_q B^q .
$$

SARIMA($p,d,q$)($P,D,Q$)$_m$ multiplies in seasonal polynomials in $B^m$:

$$
\phi(B)\,\Phi(B^m)\,(1-B)^d (1-B^m)^D\, y_t = c + \theta(B)\,\Theta(B^m)\,\varepsilon_t .
$$

The most famous instance is the **airline model** SARIMA(0,1,1)(0,1,1)$_{12}$ on $\log y$ (Box and Jenkins): one regular and one seasonal difference, then one regular and one seasonal MA term.
It has two parameters and is a strong default for monthly data with trend and stable seasonality.

> [!info] Covered in depth elsewhere
> Stationarity conditions, invertibility, the ACF and PACF signatures of AR and MA processes, Yule-Walker and the Ljung-Box statistic are derived in [The-Quant-Prep: Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md).
> ARIMA is also a state-space model, which is how statsmodels estimates it; see [State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md).

### What the constant does

With $d = 0$ a constant sets the mean.
With $d = 1$ a constant is a **drift**: the forecast grows linearly forever.
With $d = 2$ it is a quadratic trend, almost never what you want.
statsmodels' `ARIMA` drops the constant when $d \ge 1$ unless you pass `trend="t"`; decide deliberately, because drift dominates long-horizon forecasts.

### The Box-Jenkins workflow

```mermaid
flowchart TD
    A[Plot y; log if variance grows with level] --> B[Seasonal? choose D from seasonal plot and ACF at lag m]
    B --> C[Choose d: ADF and KPSS on the seasonally differenced series]
    C --> D[Grid over p, q, P, Q in 0..2 with fixed d and D; rank by AIC or AICc]
    D --> E[Fit the best few; read coefficients and standard errors]
    E --> F{Residuals white? Ljung-Box, ACF plot}
    F -- no --> D
    F -- yes --> G[Rolling-origin backtest against seasonal naive and ETS]
    G --> H[Pick by out-of-sample error, not by AIC alone]
```

Practical rules that save time:

- $d + D \le 2$ almost always; one seasonal difference is usually enough for monthly or weekly seasonality.
- Keep $p, q \le 3$ and $P, Q \le 1$ for a first pass; huge orders fit noise.
- AIC and AICc are comparable only among models with the same differencing on the same sample, because differencing changes the data being modeled.
- Automatic search (the Hyndman-Khandakar algorithm behind R's `auto.arima`, ported in the `pmdarima` package) is a fine starting point; it runs this same loop with stepwise search.

```python
# Not executed here: pmdarima is not installed in this repo.
import pmdarima as pm

model = pm.auto_arima(train, seasonal=True, m=12, information_criterion="aicc", stepwise=True)
```

### Over-differencing and under-fitting

Differencing a series that is already stationary does not remove information, but it adds structure the model must then undo.
For an AR(1) with coefficient $\phi$, the differenced series has lag-1 autocorrelation

$$
\rho_1(\nabla x) = -\frac{1-\phi}{2},
$$

which is $-0.5$ for white noise, and the MA polynomial acquires a root on the unit circle ($\theta = -1$, non-invertible).
A strongly negative lag-1 autocorrelation after differencing, or an estimated MA coefficient near $-1$, is the signal to difference less.

Under-fitting shows up in the residuals: significant ACF spikes and a small Ljung-Box p-value.
Use `acorr_ljungbox(resid, lags=[10], model_df=p+q)` so the degrees of freedom account for the fitted parameters; for seasonal models test up to at least $2m$ lags.

### Regression with ARIMA errors

Many series respond to known drivers: price, promotions, holidays, temperature.
`SARIMAX(y, exog=X, order=...)` fits

$$
y_t = \beta^\top x_t + \eta_t, \qquad \eta_t \sim \text{ARIMA}(p,d,q),
$$

so $\beta$ is a regression effect and the ARIMA part models the autocorrelated remainder.
This is generalized least squares: when errors are autocorrelated it gives more precise estimates of $\beta$ than OLS and honest standard errors.

> [!warning] Future regressors must be known
> To forecast $h$ steps ahead you must supply $x_{t+1},\dots,x_{t+h}$.
> Calendar and holiday dummies and planned prices are fine; weather or competitor prices must themselves be forecast, and their forecast error flows into yours.
> Feeding realized future values into a backtest is leakage.

Fourier terms ($\sin(2\pi k t/m)$, $\cos(2\pi k t/m)$ for $k = 1..K$) as exogenous regressors handle long or multiple seasonal periods (daily data with yearly seasonality, $m = 365.25$) where a seasonal ARIMA with $m = 365$ would be slow and unstable; the archive has a lab on this.

### ARIMA versus ETS

| | ETS | ARIMA |
| :--- | :--- | :--- |
| Models | Level, trend, season explicitly | Autocorrelation after differencing |
| Multiplicative seasonality | Native | Via the log transform |
| Exogenous regressors | Not in statsmodels ETS | Native (SARIMAX) |
| Long seasonal periods | Awkward | Use Fourier regressors |
| Overlap | Linear ETS models are special ARIMA models; ETS(A,N,N) is ARIMA(0,1,1) | Many ARIMA models have no ETS equivalent |

Neither family dominates; compare them on a rolling-origin backtest ([Forecast Evaluation](05-Forecast-Evaluation-and-Backtesting.md)).

## Worked examples

All numbers below are computed in [code/arima_and_sarima_in_practice.py](code/arima_and_sarima_in_practice.py).

### Example 1: the Box-Jenkins loop on a known process

Simulate 600 points of ARIMA(1,1,1) with $\phi = 0.6$, $\theta = 0.3$.

- ADF on the level: $p = 0.299$, do not reject a unit root; on the first difference $p < 0.01$: so $d = 1$.
- Grid over $p, q \in \{0,1,2\}$ with $d = 1$: AIC picks (1,1) at about 1708.5, with (2,1) next at about 1710.4; the random walk (0,0) scores about 2156.6.
- Estimates are about $\hat\phi = 0.561$ (se 0.044) and $\hat\theta = 0.317$ (se 0.055), both within two standard errors of the truth.
- Ljung-Box $Q(10)$ on the residuals with 2 fitted parameters: $p \approx 0.383$, no remaining autocorrelation.

A 2-point AIC gap between (1,1) and (2,1) is small; either would forecast almost identically.

### Example 2: over-differencing

Take a stationary AR(1) with $\phi = 0.3$ ($T = 2000$) and difference it anyway.

- Lag-1 autocorrelation goes from 0.299 to $-0.347$; the formula $-(1-\phi)/2$ gives $-0.350$.
- An ARMA(1,1) fit to the differenced series puts its MA coefficient below $-0.9$, essentially on the invertibility boundary at $-1$.
- AIC of ARIMA(1,0,0) is about 5707.9 and of ARIMA(1,1,1) is about 5711.5, but these are likelihoods of different data (levels versus differences), so do not compare them; the diagnostic is the MA coefficient.

### Example 3: the airline model

A monthly series (168 months) is simulated from the airline model on the log scale with $\theta = -0.4$ and $\Theta = -0.6$.
Hold out the last 24 months; the fitted models' errors come from an optimizer and are about these values, each within 0.1 of a percentage point:

| Model | Test MAPE |
| :--- | ---: |
| Seasonal naive | 13.6% |
| ARIMA(2,1,2), no seasonal part | 13.4% |
| SARIMA(0,1,1)(0,1,1)$_{12}$ | 4.6% |

- The non-seasonal model leaves the yearly pattern in its residuals: Ljung-Box $Q(24)$ has $p < 10^{-20}$.
  The airline model's residuals pass ($p \approx 0.27$).
- Estimates are $\hat\theta \approx -0.48$ and $\hat\Theta \approx -0.78$; seasonal parameters are estimated from only 12 seasonal cycles, so they are noisy.
  The likelihood is so flat that the optimizer stops a few ten-thousandths apart on different platforms.
- The 95 percent interval (back-transformed from logs) is about 101 wide at $h = 1$ and about 350 at $h = 24$: an integrated model's uncertainty keeps growing with the horizon.

### Example 4: a promotion effect with ARIMA errors

Daily sales are 200 plus 25 on promotion days (each day is a promotion with probability 0.15, which gives 54 of the 400 days) plus AR(1) noise with $\phi = 0.7$.

- `SARIMAX(y, exog=sm.add_constant(promo), order=(1,0,0))` estimates the effect at 24.71 with standard error 0.60 (and $\hat\phi$ about 0.7).
  The constant goes in `exog` so it is the mean of $y$; with `trend="c"` the intercept is $\mu(1-\phi)$, which couples it to $\phi$, and the default optimizer stops after 50 iterations far from the maximum, at a different point on each platform.
- OLS that ignores the autocorrelation estimates 25.13 with standard error 1.00.
- Both are unbiased here because promotions were placed at random, but the ARIMA-error model has a 41 percent smaller standard error because it uses yesterday's noise to explain today's.
- AIC drops from 3019.1 to 2411.7 when the promotion regressor is added.

If promotions were scheduled in response to weak sales, both estimates would be confounded; that is a causal question ([Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md)), not a time-series one.

### Example 5: residual diagnostics catch an under-fit

Data from an AR(2) with $\phi_1 = 0.5$, $\phi_2 = 0.3$ ($T = 800$):

- AR(1) fit: Ljung-Box $Q(10)$ $p \approx 4 \times 10^{-21}$; the residuals still carry the lag-2 dependence.
- AR(2) fit: $p \approx 0.569$.

## Pitfalls

- **Differencing by habit.**
  Check whether the series needs it; over-differencing inflates forecast variance and shows up as an MA coefficient near $-1$.
- **Comparing AIC across different $d$, $D$ or transformations.**
  The likelihoods are of different data; use a holdout.
- **Forgetting the drift.**
  With $d = 1$ the presence or absence of a constant decides whether the long-run forecast trends; choose it on purpose.
- **Chasing a perfect Ljung-Box.**
  With thousands of observations tiny autocorrelations become significant; judge by forecast error, not by p-values alone.
- **Seasonal ARIMA with a long period.**
  $m = 365$ or $m = 168$ (hourly with weekly seasonality) makes estimation slow and fragile; use Fourier regressors, STL plus ARIMA on the remainder, or a machine-learning model.
- **Using future regressor values in the backtest.**
  Use the forecast of the regressor that would have been available at the forecast origin.
- **Back-transforming a log forecast with `exp` and calling it the mean.**
  $\exp(\hat\mu)$ is the median; the mean needs the bias adjustment $\exp(\hat\mu + \hat\sigma^2/2)$.
- **Interpreting ARIMA coefficients as business effects.**
  $\phi$ and $\theta$ describe the dependence structure; only exogenous coefficients have a business reading.

## Flashcards

#flashcards/ds/ts

What is the airline model?
?
SARIMA(0,1,1)(0,1,1) with period 12 on the log of a monthly series: one regular and one seasonal difference, one regular and one seasonal MA term.

What does a constant mean in an ARIMA model with d = 1?
?
A drift: the forecast increases linearly with the horizon.

What lag-1 autocorrelation does differencing a stationary AR(1) with coefficient phi produce?
?
$-(1-\phi)/2$; for white noise, $-0.5$.

What are two symptoms of over-differencing?
?
A strongly negative lag-1 autocorrelation in the differenced series and an estimated MA coefficient near $-1$.

Can you choose between ARIMA(1,0,0) and ARIMA(1,1,1) by AIC?
?
No: they model different data (levels versus differences), so their likelihoods are not comparable; use a holdout.

How many degrees of freedom does Ljung-Box use on residuals of an ARMA(p,q)?
?
Number of lags minus $p + q$; pass `model_df=p+q` to `acorr_ljungbox`.

What does regression with ARIMA errors require at forecast time?
?
Values of the regressors over the forecast horizon, either known in advance (calendar, planned prices) or forecast themselves.

Why are seasonal ARIMA models a poor fit for daily data with yearly seasonality?
?
The seasonal period of 365 makes estimation slow and unstable; use Fourier terms as regressors instead.

Why can a regression with ARIMA errors estimate an effect more precisely than OLS?
?
It is generalized least squares: modeling the autocorrelated noise lets it explain part of today's noise from yesterday's, shrinking the residual variance.

## Connections

- Before this: [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md) and [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md).
- Next: [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md) and [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md).
- Related: [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md) for the regression side of SARIMAX.
- In The-Quant-Prep: [Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md) for the theory, [Volatility Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md) when the variance, not the mean, is autocorrelated, and [Cointegration and VAR](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/10-Cointegration-and-VAR.md) for several series that move together.
- Labs: [ARMA Model](../90-Archive/14-Time-Series/Time-Series-Analysis/ARMA%20Model.ipynb), [SARIMA Model](../90-Archive/14-Time-Series/Time-Series-Analysis/SARIMA%20Model.ipynb), [Model Selection](../90-Archive/14-Time-Series/Time-Series-Analysis/Model%20Selection.ipynb), [ARIMA with Fourier terms](../90-Archive/14-Time-Series/Time-Series-Analysis/ARIMA%20with%20Fourier%20terms) and [Weather Forecasting using SARIMAX](../90-Archive/14-Time-Series/Time-Series-Analysis/Weather%20Forecasting%20using%20SRIMAX%20Model).

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., chapter 9 (ARIMA) and chapter 10 (dynamic regression); free at [otexts.com/fpp3](https://otexts.com/fpp3/).
- Box, Jenkins, Reinsel and Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed. (2015), chapters 6 to 9: identification, estimation, diagnostic checking, seasonal models.
- Hyndman and Khandakar, "Automatic time series forecasting: the forecast package for R", *Journal of Statistical Software* 27 (2008): the stepwise order search.
- Ljung and Box, "On a measure of lack of fit in time series models", *Biometrika* 65 (1978).
- [statsmodels SARIMAX reference](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html).
