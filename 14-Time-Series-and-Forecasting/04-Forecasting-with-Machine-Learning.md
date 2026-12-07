---
type: concept
level: core
track: [ml]
status: solid
prereqs: [time-series-data-fundamentals, gradient-boosting-xgboost-lightgbm-and-catboost, data-leakage]
est_hours: 4
sources: [Ben Taieb Bontempi Atiya and Sorjamaa - A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition - Expert Systems with Applications 2012, Montero-Manso and Hyndman - Principles and algorithms for forecasting groups of time series - Locality and globality - International Journal of Forecasting 2021, Makridakis Spiliotis and Assimakopoulos - M5 accuracy competition - Results findings and conclusions - International Journal of Forecasting 2022, Januschowski et al - Forecasting with trees - International Journal of Forecasting 2022, https://lightgbm.readthedocs.io/en/stable/, https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html]
---

# Forecasting with Machine Learning

Recast forecasting as supervised learning: each row is "what we knew at the forecast origin", the target is the value $h$ steps later, and a gradient-boosted tree or other regressor learns the map.
Done carefully, this is how most large-scale demand forecasting is now built; done carelessly, it leaks the future into every row.

## TL;DR

- Build features from lags, rolling statistics, calendar fields and known-in-advance drivers, all computed from data at least $h$ steps old for a horizon-$h$ forecast.
- Multi-step strategies: **recursive** (one one-step model, fed its own predictions), **direct** (one model per horizon), **multi-output** (one model emits the whole horizon); direct avoids compounding errors at the cost of more models.
- **Global** models trained across many related series beat per-series **local** models, most of all when each series is short; normalize each series by a scale known at forecast time so one model fits all.
- Trees cannot extrapolate a trend: a model on the raw level forecasts at or near the training maximum at best, never along the trend; predict a ratio or difference relative to a recent level instead.
- Validate with forward (rolling-origin) splits; shuffled k-fold is optimistic because neighboring rows share information.

## Learning objectives

- Turn a panel of time series into a supervised table without leakage.
- Implement recursive and direct multi-step forecasting and explain their error behavior across horizons.
- Train a global model across many series with target normalization, and argue when it beats local models.
- Diagnose and fix the tree-extrapolation problem.
- Set up forward validation for a forecasting model and recognize the leakage traps specific to time series.

## Core concepts

### Forecasting as a supervised table

For series $i$, forecast origin $t$ and horizon $h$, one training row is

$$
\big(\underbrace{y_{i,t}, y_{i,t-1}, \dots}_{\text{lags}},\ \underbrace{\bar y_{i,t-6:t}, \dots}_{\text{rolling}},\ \underbrace{\text{dow}(t+h), \text{holiday}(t+h)}_{\text{calendar}},\ \underbrace{\text{price}_{i,t+h}}_{\text{known future}},\ \underbrace{i,\ \text{store}, \text{category}}_{\text{static}}\big) \;\longmapsto\; y_{i,t+h}.
$$

As in the formula, $t$ in the table is the forecast origin and $t+h$ the target date; in a pandas frame indexed by target date, "ends at $t$" means `shift(h)`.

| Feature family | Examples | Rule |
| :--- | :--- | :--- |
| Lags | $y_{t}, y_{t-1}, \dots, y_{t-6}$, $y_{t-364}$ | At or before the origin, so at least $h$ days before the target |
| Rolling statistics | Mean, std, min, max, quantiles over 7, 28, 91 days | Window must end at $t$, i.e. `shift(h)` before `rolling` |
| Exponentially weighted | EWM means with several half-lives | Same shift rule |
| Calendar | Day of week, week of year, month, holiday flags, days to holiday, paydays | Known in advance: computed for the target date $t+h$ |
| Known future drivers | Planned price, promotion calendar, store opening hours | Only if fixed at the origin |
| Static | Series id, store, product category, region | Free |
| Target encodings | Mean sales by product and weekday | Computed only on rows before the origin |

The pandas mechanics (`groupby("series")["y"].shift(h)`, rolling after shifting) are in [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md); a wide (date by series) array makes them fast, as in the code for this note.

### Multi-step strategies

```mermaid
flowchart TD
    A[Need forecasts for h = 1..H] --> B{Strategy}
    B --> C[Recursive: one model for h = 1, feed predictions back as lags]
    B --> D[Direct: H models, model h uses lags at least h old]
    B --> E[Multi-output: one model predicts the H-vector]
    C --> C1[One model to train; errors compound; features must be rebuildable from predictions]
    D --> D1[No compounding; H models; forecasts across horizons can be incoherent]
    E --> E1[Coherent paths; needs a model that supports vector outputs, e.g. neural nets]
```

- **Recursive** uses the freshest information at $h = 1$, but from $h = 2$ on its lags contain its own errors, and any feature that cannot be recomputed from predictions (a rolling std of actual sales, for example) becomes impossible.
- **Direct** trains a separate model per horizon, each using only information available $h$ steps earlier; no error feedback, but $H$ models and no guarantee that the forecast path is smooth.
- A cheap compromise is a **single model with all lags at least $H$**: one model, no feedback, but it throws away the fresh lags at short horizons.
- **Multi-output** models (a neural network with $H$ outputs) emit the whole path from shared parameters, so the horizons are fitted jointly.
  sklearn's `MultiOutputRegressor` is not one of them: it fits one independent model per horizon, which is the direct strategy.

Ben Taieb et al. (2012) compared these on the NN5 competition data and found direct and multi-output strategies generally more accurate than recursive ones at longer horizons; the measured example below agrees.

### Global versus local models

A **local** model is fit per series; a **global** model is fit on all series at once with the series identity as a feature (or not at all).
Montero-Manso and Hyndman (2021) show that a global model can be as expressive as a set of local ones and has far more data per parameter, which is why the M5 competition (Walmart sales, 42,840 series) was dominated by global LightGBM models (Makridakis et al. 2022).

Global models need series to be comparable.
Divide each target and its lags by a per-series **scale** known at the origin (the mean of the last 28 days ending $h$ days ago, say), train on the ratio, and multiply back.
This also helps trees, which split on absolute thresholds and otherwise need separate branches for big and small stores.

### Trees do not extrapolate

A regression tree predicts an average of training targets in a leaf, so a bagged ensemble such as a random forest forecasts within the range of the training targets.
A boosted ensemble such as LightGBM adds many shrunken leaf values and can step slightly outside that range, but it has no way to continue a trend.
With a trend, the test period lies above the training range, and a tree on the raw level flattens out.
Fixes, in order of preference:

1. Predict a ratio $y_{t+h}/\text{scale}_t$ or difference $y_{t+h} - y_t$ instead of the level.
2. Detrend first (a linear or STL trend), model the remainder with the tree, add the trend back.
3. Use a linear model (or a linear-tree booster such as LightGBM's `linear_tree=True`) when extrapolation is the main job.

### Leakage traps specific to time series

> [!warning] The usual suspects
> - Rolling features without the `shift(h)`: the window contains the target ([Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md) measures this).
> - Target or mean encodings computed on the full history, including the test period.
> - Scaling or normalizing with statistics of the full series.
> - Using realized values of drivers that are only forecast in production (weather, competitor prices, traffic).
> - Shuffled k-fold: rows from neighboring days are near-duplicates, so the model is graded on interpolation instead of forecasting.
> - Data revisions: backfilled or corrected records that did not exist on the origin date.

Use rolling-origin evaluation ([Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md)) or scikit-learn's `TimeSeriesSplit` with a `gap` of at least the horizon; the general checklist is in [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

### Libraries

The code for this note uses pandas, LightGBM and scikit-learn only.
Libraries that package the same patterns (not installed here, shown for orientation only):

```python
# Not executed: mlforecast (Nixtla) builds lag features and runs recursive or direct forecasts.
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

fcst = MLForecast(
    models=[lgb.LGBMRegressor()],
    freq="D",
    lags=[7, 14],
    lag_transforms={7: [RollingMean(window_size=28)]},
    date_features=["dayofweek"],
)
fcst.fit(df_long)  # columns: unique_id, ds, y
fcst.predict(h=14)
```

skforecast, sktime and Darts offer similar wrappers.

## Worked examples

All numbers below are computed in [code/forecasting_with_machine_learning.py](code/forecasting_with_machine_learning.py).
The data are 40 simulated stores over 730 days: store-specific level and growth, a weekly pattern, promotions on 8 percent of days (+30 percent) and AR(1) noise on the log scale.
In Examples 1 to 3 every model is LightGBM with 200 trees, trained on the scale-normalized target; Example 4 uses a separate single series without scaling.

### Example 1: shuffled k-fold is optimistic

One-step-ahead models with lags 1 to 14, rolling means and calendar features:

- Shuffled 5-fold cross-validation: MAE about 21.
- Train on everything before the last 90 days, test on those 90 days: MAE about 23.5, good to about half a unit.

The forward estimate is about 12 percent worse, and it is the one that reflects deployment.
Part of the gap is genuine (the last 90 days lie further along the trend); part is that shuffled folds let the model interpolate between neighbors it has seen.
Either way, only the forward number is an honest forecast error.

### Example 2: recursive versus direct, by horizon

Forecast the last 14 days of all 40 stores from a single origin.
LightGBM results move by up to 2 percent across platforms, so the model MAEs are about these values, within 2 percent; seasonal naive is exact.

| Strategy | MAE overall | MAE at $h = 1$ | MAE at $h = 14$ |
| :--- | ---: | ---: | ---: |
| Recursive (one $h = 1$ model, fed back) | 28.1 | 15.4 | 23.3 |
| Direct (14 models) | 25.8 | 15.4 | 20.2 |
| One model with lags of at least 14 | 26.0 | 22.1 | 20.2 |
| Seasonal naive (same weekday two weeks earlier) | 46.3 | 44.7 | 32.0 |

- At $h = 1$ recursive and direct are the same model, so they tie; at $h = 14$ direct and the lag-14 model are the same model, so they tie.
- In between, the recursive model compounds its own errors and ends about 15 percent worse than direct at $h = 14$.
- The single lag-14 model is close to direct overall but gives up about 43 percent of accuracy at $h = 1$ by ignoring fresh lags.
- All three beat seasonal naive by a wide margin.

This is one origin and one dataset; rerun the comparison in a rolling-origin backtest on your own data before choosing.

### Example 3: global beats local, most when history is short

Train with 120 or 365 days of history before a cutoff and test on the 90 days after it; LightGBM's results vary slightly across platforms, so the MAEs are about these values, within 2 percent.

| History | Global MAE | Local MAE (40 separate models) |
| :--- | ---: | ---: |
| 120 days | 31.5 | 40.9 |
| 365 days | 30.4 | 33.8 |

With 120 days a local model sees 120 rows; the global model sees 40 times as many and learns the shared weekly and promotion effects once.
The gap narrows as each series gets more history, but the global model still wins.

### Example 4: the extrapolation trap

A single series rises by 0.5 a day for 400 days with a weekly cycle; after dropping the first 20 days for lags, train on 320 days and test on the last 60.

- The training maximum is 276.1; the tree on the raw level never forecasts above about 268, while the test mean is 284.3.
  MAE about 18.
- The same tree predicting the change relative to the value 14 days earlier: MAE about 2.1.
- Ridge regression on the same lags: MAE about 1.78; with a clean linear trend, a linear model is hard to beat.

## Pitfalls

- **Lags shorter than the horizon.**
  For $h = 7$, `lag_1` does not exist at prediction time; either use the direct strategy or build features with `shift(h)`.
- **Features that cannot be rebuilt recursively.**
  If a feature depends on actuals that the recursive loop only has predictions for, the train and inference distributions differ; prefer direct models.
- **Training on raw levels with trees.**
  Normalize by a recent scale or predict differences; check that forecasts can exceed the training range.
- **Mixing scales in a global model.**
  Without normalization the loss is dominated by the largest series; normalize, or weight rows deliberately (for example by revenue).
- **Shuffled cross-validation and full-history encodings.**
  Validate forward with a gap and fit every encoder inside the training window of each fold.
- **Optimizing the wrong loss.**
  LightGBM's default L2 targets the mean; for intermittent or skewed demand try `objective="tweedie"` or `"poisson"`, or quantile objectives for service levels ([Probabilistic Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md)).
- **Forgetting the baselines.**
  A tuned GBM that loses to seasonal naive on a backtest is common; always report both.

## Flashcards

#flashcards/ds/ts

For a 7-day-ahead forecast, what is the smallest lag a feature may use?
?
Lag 7: anything fresher is unknown at the forecast origin (unless you use a recursive strategy that fills it with predictions).

Contrast the recursive and direct multi-step strategies.
?
Recursive: one one-step model, its predictions fed back as lags; errors compound with the horizon.
Direct: one model per horizon using only information at least h old; no compounding but H models.

Why do global models beat local models on many short series?
?
They pool data across series, learning shared patterns (weekly shape, promotion lift) from far more rows per parameter.

Why normalize each series by a recent scale in a global tree model?
?
So one model serves series of different size, the loss is not dominated by large series, and trees need not split on absolute levels.

Why can a tree ensemble not forecast an upward trend past the training data?
?
Each leaf predicts an average of training targets, so predictions stay within or, for boosting, near the training range.
Predict differences or ratios, detrend first, or use a linear model.

Why is shuffled k-fold optimistic for forecasting models?
?
Neighboring rows share information, so the model is graded on interpolating between seen days rather than forecasting forward.

Name three time-series-specific leakage traps.
?
Rolling windows without a shift, encodings or scalers fit on the full history, and realized values of drivers that are only forecast in production.

Which competition showed global LightGBM models winning on retail sales, and how many series did it have?
?
The M5 competition (Walmart data, 42,840 series), analyzed by Makridakis, Spiliotis and Assimakopoulos (2022).

## Connections

- Before this: [Time-Series Data Fundamentals](01-Time-Series-Data-Fundamentals.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- Next: [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md), [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md) and [Deep Learning and Foundation Models for Forecasting](07-Deep-Learning-and-Foundation-Models-for-Forecasting.md).
- Related: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for calendar and aggregate features, and the [demand forecasting case study](../19-Projects-and-Case-Studies/04-Case-Study-Demand-Forecasting.md).
- In The-Quant-Prep: [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md) for the boosting mechanics, and [Time-Series Cross-Validation, Purging and Embargo](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) for leakage through overlapping labels.
- Labs: [time-series forecasting with machine learning](../90-Archive/14-Time-Series/Time-Series-Analysis/time-series-forecasting-with-machine-learning-yt.ipynb) on the [hourly energy consumption data](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption), and the [grocery sales example](../90-Archive/14-Time-Series/Time-Series-Analysis/examples/grocery_sales).

## Further reading

- Januschowski, Wang, Torkkola, Erkkila, Hasson and Gasthaus, "Forecasting with trees", *International Journal of Forecasting* 38 (2022): why tree ensembles work for forecasting and how to set them up.
- Makridakis, Spiliotis and Assimakopoulos, "M5 accuracy competition: Results, findings, and conclusions", *International Journal of Forecasting* 38 (2022).
- Montero-Manso and Hyndman, "Principles and algorithms for forecasting groups of time series: Locality and globality", *International Journal of Forecasting* 37 (2021).
- Ben Taieb, Bontempi, Atiya and Sorjamaa, "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition", *Expert Systems with Applications* 39 (2012).
- [LightGBM documentation](https://lightgbm.readthedocs.io/en/stable/), especially objectives (`tweedie`, `quantile`) and `linear_tree`.
- [scikit-learn `TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
