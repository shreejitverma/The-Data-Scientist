---
type: concept
level: advanced
track: [analyst, product, ml]
status: solid
prereqs: [decomposition-and-exponential-smoothing, probabilistic-and-hierarchical-forecasting]
est_hours: 4
sources: [Rosner - Percentage points for a generalized ESD many-outlier procedure - Technometrics 1983, Hochenbaum Vallis and Kejariwal - Automatic anomaly detection in the cloud via statistical learning - arXiv 1704.07706 2017, Page - Continuous inspection schemes - Biometrika 1954, Montgomery - Introduction to Statistical Quality Control 8th ed ch 9, Killick Fearnhead and Eckley - Optimal detection of changepoints with a linear computational cost - JASA 2012, Truong Oudre and Vayatis - Selective review of offline change point detection methods - Signal Processing 2020, Aminikhanghahi and Cook - A survey of methods for time series change point detection - Knowledge and Information Systems 2017]
---

# Time-Series Anomaly and Change-Point Detection

An anomaly is a point that does not fit the pattern; a change point is where the pattern itself changes.
Both are judged against what the series was expected to do, so the core skill is building a good expectation (trend, seasonality, noise level) and then setting thresholds whose false-alarm rate you know.

## TL;DR

- Detect anomalies on **residuals**, not raw values: remove trend and seasonality (robust STL or a forecast), then flag residuals with a robust z-score (median and MAD).
- The **generalized ESD** test flags up to $k$ outliers with a controlled false-alarm rate and no threshold to tune; applied to a seasonal decomposition's remainder it is seasonal ESD, and with the median and MAD in place of the mean and standard deviation it becomes the "seasonal hybrid ESD" recipe.
- **CUSUM** accumulates small deviations and detects a sustained 1-sigma shift in about 10 observations, where a 3-sigma Shewhart rule needs about 44, at a comparable false-alarm rate.
- **Change-point detection** segments a series by minimizing cost plus a penalty per change; binary segmentation is fast and greedy, PELT is exact with near-linear cost, and the penalty decides how many changes you find.
- Alerting is a multiple-testing problem: 1,000 metrics at $|z| > 3$ give about 2.7 false alerts a day; raise thresholds, require persistence, or alert on aggregates.

## Learning objectives

- Build a residual-based anomaly detector and choose decomposition settings that do not overfit the noise.
- Apply generalized ESD and explain what its alpha controls.
- Implement CUSUM and compare its detection delay with a Shewhart threshold using average run lengths.
- Implement PELT and binary segmentation for mean changes and choose a penalty.
- Design an alerting policy with a known false-alert budget.

## Core concepts

### Point, contextual and collective anomalies, and change points

| Kind | Example | Method |
| :--- | :--- | :--- |
| Point anomaly | One day's orders double during a bot attack | Residual z-score, generalized ESD |
| Contextual anomaly | Traffic at 3 a.m. at a level that would be typical at 3 p.m. but is far above the usual 3 a.m. level | Residuals against a seasonal expectation |
| Collective anomaly | A sensor stuck at one in-range reading for hours: no single value is unusual, the run is | Rolling-window statistics (variance, MAD) over the run |
| Level shift (persistent) | Conversion drops 5 percent after a release and stays down | CUSUM, change-point detection |
| Variance change | A sensor becomes noisy | Change-point detection on variance, rolling MAD |
| Trend change | Growth slows | Change points in slope; compare forecasts with actuals |

Cleaning-level outlier rules (IQR, winsorizing) are in [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md); multivariate ML detectors (isolation forest, LOF) are in [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md).
This note is about anomalies in time.

### Residual-based detection

```mermaid
flowchart LR
    A[Raw series] --> B[Expected value: robust STL, or a forecast from data before t]
    B --> C[Residual = actual - expected]
    C --> D[Robust scale: MAD of residuals, rolling if noise drifts]
    D --> E[Score = residual / scale]
    E --> F{Score beyond threshold?}
    F -- yes --> G[Alert with context: expected value, interval, segment]
    F -- no --> H[No alert]
```

- Use **robust** estimates: the median and $\text{MAD} \times 1.4826$ (which equals the standard deviation for Gaussian data) are not dragged by the anomalies you are looking for, while the mean and standard deviation are.
- Use **robust STL** so anomalies land in the remainder instead of bending the seasonal component ([Decomposition](02-Decomposition-and-Exponential-Smoothing.md)).
- Choose STL windows wide enough that the trend and seasonal components do not absorb noise; otherwise the remainder is artificially small and ordinary noise looks anomalous.
- For live detection, compare each new point with a **forecast made before it arrived** and its prediction interval ([Probabilistic Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md)); a decomposition of the full series uses future data.

### Generalized ESD

Rosner's (1983) generalized extreme Studentized deviate test asks "how many of the most extreme points are outliers?" for up to $k$ candidates:

1. For $i = 1..k$: compute $R_i = \max_j |x_j - \bar x| / s$ on the remaining data, record and remove that point.
2. Compare each $R_i$ with a critical value $\lambda_i$ from the $t$ distribution:

$$
\lambda_i = \frac{(n-i)\, t_{p,\, n-i-1}}{\sqrt{(n-i-1+t_{p,\, n-i-1}^2)(n-i+1)}}, \qquad p = 1 - \frac{\alpha}{2(n-i+1)} .
$$

3. The number of outliers is the largest $i$ with $R_i > \lambda_i$.

Alpha controls the probability of declaring any outlier when there are none.
Twitter's seasonal hybrid ESD (Hochenbaum, Vallis and Kejariwal 2017) runs this on the remainder of a seasonal decomposition, with the median and MAD in place of the mean and standard deviation.

### CUSUM for small, persistent shifts

A Shewhart rule ("alert if one point exceeds 3 sigma") is good at large spikes and slow at small shifts.
Page's (1954) CUSUM accumulates evidence:

$$
S_t = \max(0,\ S_{t-1} + z_t - k), \qquad \text{alert when } S_t > h,
$$

with $z_t$ the standardized residual, $k$ about half the shift you want to detect (in sigma units) and $h$ the decision threshold.
Performance is measured by the **average run length**: ARL$_0$ is the mean time to a false alarm when nothing changed, ARL$_1$ the mean delay to detect a real shift.
With $k = 0.5$ and $h = 5$, the one-sided CUSUM's ARL$_0$ is about 930 and its ARL$_1$ for a 1-sigma shift about 10.
Montgomery (chapter 9) tabulates 465 and 10.4 for the two-sided scheme: either side can raise a false alarm, so its ARL$_0$ is about half the one-sided value, while after an upward shift the lower side almost never fires, so ARL$_1$ barely changes.
Run a lower-side CUSUM ($z_t \to -z_t$) as well to catch drops.

### Change-point detection

Offline change-point detection splits $x_{1:n}$ into segments that are each homogeneous.
For changes in mean, a segment's cost is its sum of squared deviations from its mean, and the problem is

$$
\min_{m,\ \tau_1 < \dots < \tau_m} \sum_{j=0}^{m} \mathcal{C}(x_{\tau_j+1:\tau_{j+1}}) + \beta\, m ,
$$

where $\beta$ is a penalty per change point.

- **Binary segmentation**: find the single best split, keep it if the cost reduction exceeds $\beta$, recurse on both halves.
  $O(n \log n)$, greedy, can miss changes that are only visible together.
- **Optimal partitioning** solves the problem exactly by dynamic programming in $O(n^2)$; **PELT** (Killick, Fearnhead and Eckley 2012) prunes candidates that can never be optimal and runs in roughly linear time.
- The **penalty** is the main knob: BIC-type values $\beta \propto \sigma^2 \log n$ are common defaults; too small finds noise, too large misses real changes.
  The `ruptures` Python library (Truong, Oudre and Vayatis 2020) packages these algorithms; it is not installed here, so the example implements them directly.

Online (streaming) change detection uses CUSUM-like statistics or Bayesian online change-point detection; offline methods are for analysis after the fact, for example to annotate when a metric's level changed before a [root-cause analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md).

### Alert thresholds as a false-alarm budget

With $M$ independent metrics checked daily at a two-sided threshold $z^*$, expected false alerts per day are $M \cdot 2\Phi(-z^*)$.
Ways to spend the budget well:

- **Raise the threshold** to control the family-wise rate: for a 5 percent chance of any false alert per day across $M$ metrics, use $z^* = \Phi^{-1}(1 - 0.05/(2M))$.
- **Require persistence**: two consecutive breaches have probability $p^2$ under independence (autocorrelated residuals make this less effective).
- **Alert on aggregates or ranked lists**, and route minor anomalies to a daily digest instead of a page.
- **Use severity**: combine the size of the deviation with the business impact, not only the statistical surprise.

## Worked examples

All numbers below are computed in [code/time_series_anomaly_and_change_point_detection.py](code/time_series_anomaly_and_change_point_detection.py).

### Example 1: raw thresholds miss what residuals catch

A year of daily data has a trend, a strong weekend peak (up to 14 units above Monday) and noise with standard deviation 1.
Six anomalies of $\pm 6$ to $\pm 6.5$ units are injected on weekdays and weekends.

| Detector | Anomalies caught | False alarms |
| :--- | ---: | ---: |
| Raw value, $\lvert z\rvert > 3$ | 0 of 6 | 0 |
| Robust STL remainder with default windows, robust $\lvert z\rvert > 3.5$ | 6 of 6 | 21 |
| Robust STL remainder with wider windows (seasonal 35, trend 57), robust $\lvert z\rvert > 3.5$ | 6 of 6 | 1 |

- On raw values the weekly cycle dominates the spread, so a 6-unit anomaly is unremarkable.
- With STL's default seasonal window of 7, the components absorb part of the noise: the remainder's robust standard deviation is 0.56 instead of the true 1.00, so ordinary noise crosses the threshold 21 times.
- With wider windows the remainder's robust standard deviation is 1.00, and the detector finds all six anomalies with one false alarm.

![Raw series and the robust z-score of its STL remainder, with the injected anomalies](assets/stl-residual-anomalies.png)

### Example 2: generalized ESD on the remainder

Running generalized ESD with $\alpha = 0.05$ and up to 20 candidates on the same remainder flags days 40, 95, 150, 200, 260, 303 and 330: all six injected anomalies plus day 303, the same borderline point the threshold rule flagged.
No threshold was tuned; alpha set the false-alarm rate.

### Example 3: CUSUM versus Shewhart

Simulated standardized residuals, one-sided detectors:

| Detector | ARL when in control | ARL after a 1-sigma shift |
| :--- | ---: | ---: |
| CUSUM, $k = 0.5$, $h = 5$ (20,000 and 2,000 runs) | 934 | 10.5 |
| Shewhart, alert above 3 sigma (exact) | 741 | 44.0 |

CUSUM has fewer false alarms and detects a 1-sigma shift four times faster, matching the one-sided values of about 930 and 10.4 implied by Montgomery's two-sided table.
For small persistent shifts (a conversion rate dropping a few percent after a release), accumulate evidence instead of waiting for one extreme point.

### Example 4: change points by PELT and binary segmentation

A 600-point series has mean 10, then 12 (from point 150), 11 (from 250) and 14 (from 450), with unit noise.
With penalty $4\sigma^2 \ln n = 25.6$:

- PELT finds changes at 151, 245 and 450.
- Binary segmentation finds 147, 245 and 450.
- The true changes are at 150, 250 and 450; the smaller 12-to-11 change is the hardest to place.

With a penalty of 1.0, PELT finds 71 change points: almost every wiggle becomes a segment.
The penalty, not the algorithm, decides what counts as a change.

### Example 5: the false-alert budget

Checking 1,000 metrics daily at $|z| > 3$ gives $1000 \times 0.0027 = 2.7$ false alerts a day, about one every nine hours, enough to train people to ignore the channel.
Requiring two consecutive breaches cuts that to 0.0073 a day if residuals are independent.
Holding the chance of any false alert to 5 percent a day needs $|z| > 4.06$.

## Pitfalls

- **Thresholding raw values of seasonal series.**
  Detect on residuals from a seasonal expectation.
- **Non-robust scale estimates.**
  The standard deviation is inflated by the anomalies themselves; use the MAD.
- **Over-flexible decompositions.**
  Narrow STL windows absorb noise and anomalies into the components, shrinking the remainder; widen them and check the remainder's robust standard deviation against the expected noise.
- **Using full-series decompositions for live alerts.**
  They use future data; compare each new point with a forecast made before it.
- **Ignoring autocorrelation.**
  Correlated residuals cluster breaches and make persistence rules and run lengths behave differently than the independent-noise formulas say; model the autocorrelation or calibrate thresholds by backtest.
- **Alerting on every metric at 3 sigma.**
  Budget false alerts across the whole monitored set.
- **Default penalties without a sanity check.**
  Plot the segmentation and check stability across a range of penalties before trusting the change points.
- **Calling every change point a cause.**
  A detected change is a timestamp; the cause comes from the timeline and segmentation ([Root-Cause Analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md)).

## Flashcards

#flashcards/ds/ts

Why detect time-series anomalies on residuals rather than raw values?
?
Trend and seasonality dominate the raw spread, hiding anomalies and creating false alarms; residuals measure surprise relative to the expected value.

What robust scale estimate should replace the standard deviation, and what constant makes it comparable?
?
The median absolute deviation times 1.4826, which equals the standard deviation for Gaussian data.

What does alpha control in the generalized ESD test?
?
The probability of declaring at least one outlier when the data contain none.

Write the upper CUSUM recursion.
?
$S_t = \max(0, S_{t-1} + z_t - k)$, alerting when $S_t > h$; $k$ is about half the shift to detect.

What are ARL0 and ARL1?
?
Average run length in control (mean time to a false alarm) and after a shift (mean detection delay).

For a 1-sigma shift, how do one-sided CUSUM (k = 0.5, h = 5) and a 3-sigma Shewhart rule compare?
?
CUSUM detects in about 10 observations with ARL0 about 930; Shewhart needs about 44 with ARL0 about 741.

What is the difference between binary segmentation and PELT?
?
Binary segmentation greedily splits at the best single point and recurses; PELT solves the penalized segmentation exactly with pruning in near-linear time.

What sets the number of change points found?
?
The penalty per change point: too small finds noise, too large misses real changes.

How many false alerts per day do 1,000 metrics at |z| > 3 produce?
?
About 2.7, since $2\Phi(-3) = 0.0027$ per metric.

Why can a narrow STL seasonal window cause false alarms?
?
The seasonal and trend components absorb part of the noise, shrinking the remainder's scale so ordinary noise exceeds the threshold.

## Connections

- Before this: [Decomposition and Exponential Smoothing](02-Decomposition-and-Exponential-Smoothing.md) and [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md).
- Related: [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md), [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md), [Root-Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md) and [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- In The-Quant-Prep: [State-Space Models and the Kalman Filter](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/11-State-Space-Models-and-Kalman-Filter.md), whose innovations are natural anomaly scores, and [Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) for thresholds on heavy-tailed data.
- In The-Distinguished-Engineer: [Performance Regression Detection in CI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/Performance-Regression-Detection-in-CI.md) and [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) for platform-level monitoring.
- Labs: [Anomaly Detection](../90-Archive/14-Time-Series/Time-Series-Analysis/Anomaly%20Detection.ipynb) and the [hourly energy consumption data](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption).

## Further reading

- Montgomery, *Introduction to Statistical Quality Control*, 8th ed., Wiley (2019), chapter 9: CUSUM and EWMA control charts and their run lengths.
- Rosner, "Percentage points for a generalized ESD many-outlier procedure", *Technometrics* 25 (1983).
- Hochenbaum, Vallis and Kejariwal, "Automatic anomaly detection in the cloud via statistical learning", arXiv:1704.07706 (2017): seasonal hybrid ESD.
- Page, "Continuous inspection schemes", *Biometrika* 41 (1954).
- Killick, Fearnhead and Eckley, "Optimal detection of changepoints with a linear computational cost", *JASA* 107 (2012): PELT.
- Truong, Oudre and Vayatis, "Selective review of offline change point detection methods", *Signal Processing* 167 (2020).
- Aminikhanghahi and Cook, "A survey of methods for time series change point detection", *Knowledge and Information Systems* 51 (2017).
