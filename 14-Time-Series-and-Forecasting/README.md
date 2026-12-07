---
type: moc
status: solid
sources: []
---

# Time Series and Forecasting

This section teaches the forecasting workflow: preparing time-indexed data, the classical models (exponential smoothing and ARIMA), machine-learning and deep-learning forecasters, honest evaluation, uncertainty and hierarchies, and anomaly detection on metrics.
Forecasts drive inventory, staffing, capacity and budgets, and most forecasting failures come from leakage, the wrong baseline or the wrong metric rather than the wrong model.
The theory of ARMA, GARCH, cointegration and state-space models lives in The-Quant-Prep; this section links to it and focuses on building, evaluating and operating forecasts.

## How to study this section

Read 01 first: every later note assumes its rules for resampling, lags and leakage.
Then read 02 and 05 together, because exponential smoothing plus a rolling-origin backtest is already a production-grade forecasting system.
Read 03 next if you need ARIMA or exogenous regressors, and 04 if you have many related series or rich covariates.
06 adds intervals, quantiles and hierarchies; 08 turns forecasts into anomaly alerts.
07 is optional on a first pass: read it once you have strong baselines to compare against.

```mermaid
flowchart TD
    N01[01 Time-series data fundamentals] --> N02[02 Decomposition and exponential smoothing]
    N01 --> N04[04 Forecasting with machine learning]
    N02 --> N03[03 ARIMA and SARIMA]
    N01 --> N05[05 Forecast evaluation and backtesting]
    N02 --> N05
    N05 --> N06[06 Probabilistic and hierarchical forecasting]
    N04 --> N07[07 Deep learning and foundation models]
    N06 --> N07
    N02 --> N08[08 Anomaly and change-point detection]
    N06 --> N08
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md) | concept | core | solid | 3 | [Dates, Times and Time Zones](../04-Data-Acquisition-and-Wrangling/07-Dates-Times-and-Time-Zones.md), [pandas GroupBy, Aggregation and Window Operations](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md) |
| 02 | [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md) | concept | core | solid | 4 | [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md) |
| 03 | [ARIMA and SARIMA in Practice](03-ARIMA-and-SARIMA-in-Practice.md) | concept | core | solid | 4 | [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md), [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md) |
| 04 | [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md) | concept | core | solid | 4 | [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md), [Gradient Boosting: XGBoost, LightGBM and CatBoost](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| 05 | [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md) | concept | core | solid | 3 | [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md), [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md) |
| 06 | [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) | concept | advanced | solid | 4 | [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md), [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md) |
| 07 | [Deep Learning and Foundation Models for Forecasting](07-Deep-Learning-and-Foundation-Models-for-Forecasting.md) | concept | advanced | solid | 4 | [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md), [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) |
| 08 | [Time-Series Anomaly and Change-Point Detection](08-Time-Series-Anomaly-and-Change-Point-Detection.md) | concept | advanced | solid | 4 | [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md), [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) |

8 notes, about 30 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [QP Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md): stationarity, AR and MA processes, unit-root tests with critical values and power, Ljung-Box.
- [QP Volatility Models: EWMA and GARCH](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/09-Volatility-Models-GARCH.md): forecasting variance, volatility clustering and evaluating variance forecasts.
- [QP Cointegration and VAR](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/10-Cointegration-and-VAR.md): spurious regression, error-correction models, VARs and Granger causality for several series.
- [QP State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md): the filter derivation, likelihood, smoothing, and why exponential smoothing is a steady-state Kalman filter.
- [QP Time-Series Cross-Validation, Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md): leakage through overlapping labels and how to purge it.
- [QP Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md): sequence models on low signal-to-noise financial data.
- [TDE Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md): platform-level monitoring around deployed forecasters.

## Labs

- [Time-Series-Analysis](../90-Archive/14-Time-Series/Time-Series-Analysis): the archive course with notebooks on time-series data, preprocessing, ADF tests, AR, MA, ARMA, SARIMA, STL, GARCH, Granger causality, anomaly detection and ML forecasting.
- [hourly-energy-consumption](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption): PJM hourly load for many regions, good for multiple seasonality and global models.
- [examples](../90-Archive/14-Time-Series/Time-Series-Analysis/examples): grocery-sales and retail-turnover forecasting walkthroughs.
- [FB-Prophet](../90-Archive/14-Time-Series/Time-Series-Analysis/FB-Prophet): Prophet notebooks, a useful comparison point for ETS and SARIMAX.
- [VAR model for forecasting](../90-Archive/14-Time-Series/Time-Series-Analysis/VAR%20model%20for%20forecasting): multivariate forecasting with vector autoregressions.
