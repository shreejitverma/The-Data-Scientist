---
type: concept
level: core
track: [ml]
status: solid
prereqs: [testing-ml-systems, classification-metrics, probability-calibration]
est_hours: 4
sources: [Gama et al - A Survey on Concept Drift Adaptation - ACM Computing Surveys 2014, Lipton Wang and Smola - Detecting and Correcting for Label Shift with Black Box Predictors - ICML 2018, Rabanser Gunnemann and Lipton - Failing Loudly - NeurIPS 2019, Quinonero-Candela et al - Dataset Shift in Machine Learning - MIT Press 2009, Huyen - Designing Machine Learning Systems - O'Reilly 2022 ch 8 and 9]
---

# Monitoring, Drift and Retraining

A model is trained on a snapshot of the world and then deployed into a world that keeps moving.
Monitoring tells you when the two have drifted apart; a retraining policy decides what to do about it.

## TL;DR

- Three kinds of shift: **covariate shift** changes $P(x)$ with $P(y \mid x)$ fixed, **label shift** changes $P(y)$ with $P(x \mid y)$ fixed, and **concept drift** changes $P(y \mid x)$; only concept drift guarantees the model is wrong, and input monitors cannot see it.
- In one simulation, covariate shift raised a feature's PSI to 0.225 while AUC stayed about 0.82; concept drift left PSI at 0.001 while AUC collapsed from about 0.82 to about 0.50.
- PSI and KS thresholds must match the window size: a fixed PSI rule of 0.1 cannot see a 0.15 standard-deviation shift (PSI 0.0295 at $n = 5000$) that a threshold calibrated to the window (0.0042) catches easily.
- Performance monitoring is the only direct check, and it waits for labels: with a 30-day label delay, an accuracy monitor raised its alarm 31 days after an abrupt change instead of 1.
- Retrain on a schedule when drift is steady, on a trigger when it is episodic, and compare policies by simulation: under gradual drift, monthly retraining kept accuracy at about 0.78 against about 0.66 for a frozen model; a trigger got about 0.76 with 3 retrains instead of 10.

## Learning objectives

- Distinguish covariate shift, label shift and concept drift, and say which monitors can detect each.
- Compute PSI and the KS statistic, and set thresholds that account for window size and many features.
- Design performance monitoring when labels arrive late, including proxies and label-delay-aware alerting.
- Choose and justify a retraining policy (scheduled, triggered, continuous) and its training window.
- Lay out a monitoring dashboard with the right layers and owners.

## Core concepts

### Three kinds of shift

Write the joint distribution two ways: $P(x, y) = P(y \mid x) P(x) = P(x \mid y) P(y)$.
Each kind of shift changes one factor and holds another fixed (Quinonero-Candela et al., 2009).

| Shift | What changes | What stays | Example | Model still right? |
| :--- | :--- | :--- | :--- | :--- |
| Covariate shift | $P(x)$ | $P(y \mid x)$ | A marketing campaign brings younger customers | Yes on familiar inputs; risky where training data were thin |
| Label shift (prior shift) | $P(y)$ | $P(x \mid y)$ | Flu season raises the share of flu cases | Ranking yes; calibrated probabilities no |
| Concept drift | $P(y \mid x)$ | possibly nothing | Fraudsters change tactics; a policy change redefines churn | No |

> [!tip] Intuition
> Covariate shift moves the people; label shift moves the outcome mix; concept drift changes the rules.
> Only the last one makes yesterday's model answer the question wrongly, and only labels can reveal it.

Drift also has a time profile: **sudden** (a pricing change), **gradual** (tastes evolve), **recurring** (seasonality) and **incremental**.
Gama et al. (2014) is the standard taxonomy.

### What to monitor, in layers

```mermaid
flowchart TD
    A[Service health: latency, errors, throughput] --> B[Data quality: schema, nulls, ranges, volumes]
    B --> C[Input drift: per-feature PSI or KS]
    C --> D[Prediction drift: score distribution, positive rate]
    D --> E[Performance: metrics on labeled outcomes, with delay]
    E --> F[Business KPI: the decision's value]
```

- **Service health and data quality** are immediate and catch most incidents; they are software monitoring plus the data tests from [Testing ML Systems](04-Testing-ML-Systems.md).
- **Input drift** is cheap and immediate but noisy and indirect: many shifts do no harm.
- **Prediction drift** compresses all inputs into the dimension the model uses, so it is the best single unlabeled monitor; Rabanser, Gunnemann and Lipton (2019) found that tests on model outputs detect shift well.
- **Performance** is the ground truth and arrives late.
- **Business KPIs** tell you whether the model still pays for itself.

### PSI and KS in practice

The Population Stability Index compares binned proportions of a current window $a_i$ against a reference $e_i$, with bins from reference quantiles:

$$
\text{PSI} = \sum_{i=1}^{B} (a_i - e_i) \ln \frac{a_i}{e_i} .
$$

The two-sample Kolmogorov-Smirnov statistic is the largest gap between empirical CDFs, $D = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)|$, with no binning.

The derivations live in the sibling vaults: The-Quant-Prep's [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) shows that PSI is the symmetrized KL divergence, that its no-drift mean is about $(B-1)(1/n + 1/m)$ for independent samples of sizes $n$ and $m$, and how KS and PSI power compare; The-Distinguished-Engineer's [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) covers empty bins, sketches, multiple testing and what the cloud monitors compute.
The practical consequences for a data scientist:

| Rule | Why |
| :--- | :--- |
| Read the classic thresholds (PSI 0.1 investigate, 0.25 act) as rough guides for windows of thousands of rows | They ignore sample size: noise crosses 0.1 at small $n$, and real shifts sit far below it at large $n$ |
| Calibrate the alarm by resampling the reference at the window size | The 99th percentile of no-drift PSI is the false-alarm line for your $n$ |
| Pair a statistical threshold with an effect-size floor | With huge $n$, KS flags shifts that change nothing |
| Control the false discovery rate across features | 300 features at 1 percent each give 3 false alarms per check |
| Alert on prediction drift first, use feature drift to diagnose | Feature alarms without prediction change are rarely urgent |

### Label shift: detect and correct without labels

Under pure label shift, $P(x \mid y)$ is fixed, so the model's ranking stays valid but its probabilities are miscalibrated: the mean predicted probability no longer matches the new base rate.
Lipton, Wang and Smola (2018) estimate the new class priors from unlabeled data by inverting the model's confusion matrix, then reweight.
For a binary model whose probabilities were calibrated on the old prior $\pi$, the prior correction for a new prior $\pi'$ is a shift of the log-odds:

$$
\text{logit}\, p' = \text{logit}\, p + \ln\frac{\pi'}{1-\pi'} - \ln\frac{\pi}{1-\pi},
$$

the same adjustment used after undersampling ([Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md)).

### Performance monitoring with delayed labels

Labels arrive late: a loan defaults months after approval, churn is defined after 30 quiet days, fraud chargebacks take weeks.
Detection delay for concept drift is at least the label delay plus the window needed to see a significant change.

What to do about it:

- **Design the join first.**
  Log a stable prediction id with every score so outcomes can be joined back; without it, performance monitoring is impossible.
- **Use early proxies**: first-payment default instead of 12-month default, a 7-day return visit instead of 30-day churn, manual review outcomes for a sample.
- **Label a sample actively**: send a small random share of cases to human review for fast labels on an unbiased sample.
- **Watch prediction drift and business KPIs in the meantime**, accepting that they are indirect.
- **Beware feedback loops**: a fraud model that blocks transactions never sees their labels; keep a small random holdout that the model does not act on, or use the outcomes of overrides.

For sequential change detection on the labeled error stream (CUSUM, Page-Hinkley, ADWIN), see the CUSUM example in The-Quant-Prep's [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) and [Time-Series Anomaly and Change-Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).

### Retraining policies

| Policy | Rule | Strength | Weakness |
| :--- | :--- | :--- | :--- |
| Never (static) | Train once | Simple, stable, easy to audit | Decays under any drift |
| Scheduled | Retrain every $T$ days on the latest window | Predictable; handles steady drift | Wastes retrains when nothing changed; slow on sudden shifts if $T$ is long |
| Triggered | Retrain when a monitor crosses a threshold | Retrains only when needed | Depends on monitor quality and label delay; can flap |
| Continuous or online | Update with every batch | Tracks fast drift | Hard to validate; vulnerable to poisoning and feedback loops |

Most teams combine a schedule with a trigger: retrain monthly, and early if performance drops.
Every retrain still passes the promotion gate ([Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md)) so a bad batch cannot auto-deploy.

Choosing the **training window** is the other half: a short window adapts quickly but has more variance; a long window is stable but mixes old concepts in.
Weighting recent rows more is a middle path.
Measure, do not guess: replay history and simulate each policy, as the example below does.

```mermaid
flowchart TD
    A[Alarm fires] --> B{Data quality issue?}
    B -- yes --> C[Fix pipeline; do not retrain on bad data]
    B -- no --> D{Labels show a performance drop?}
    D -- no --> E{Prediction drift large?}
    E -- no --> F[Log and watch]
    E -- yes --> G[Investigate segments; recalibrate if label shift]
    D -- yes --> H[Retrain on recent window]
    H --> I[Promotion gate]
    I --> J[Deploy with canary]
```

## Worked examples

All numbers below are computed in [code/monitoring_drift_and_retraining.py](code/monitoring_drift_and_retraining.py).

### Example 1: what each monitor sees for each kind of shift

A logistic regression is trained on 20,000 reference rows where $x \sim N(0, I)$ and $y \sim \text{Bernoulli}(\sigma(1.5 x_1 - 1.8))$, a 21.7 percent base rate; reference AUC about 0.82.
Four windows of 5,000 rows each:

| Window | PSI($x_1$) | KS($x_1$) | AUC | Mean predicted p | Actual rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| No shift | 0.002 | 0.013 | about 0.82 | about 0.21 | 0.217 |
| Covariate shift ($x_1$ mean $+0.5$) | 0.225 | 0.192 | about 0.82 | about 0.32 | 0.319 |
| Label shift (prior to 0.35) | 0.030 | 0.076 | about 0.82 | about 0.25 | 0.350 |
| Concept drift ($x_2$ now drives $y$) | 0.001 | 0.017 | about 0.50 | about 0.21 | 0.212 |

- **Covariate shift** sets off every input alarm (KS $p < 10^{-100}$), yet the model is still right: AUC unchanged, and the predicted rate tracks the real one because $P(y \mid x)$ did not change.
- **Label shift** barely moves the inputs, keeps AUC, but breaks calibration: the model predicts about 25 percent positives against a real 35.0 percent.
  The prior correction above would fix it without retraining.
- **Concept drift** is invisible to input monitors (KS $p > 0.05$) and destroys the model: AUC about 0.50 is a coin flip.

### Example 2: PSI thresholds depend on the window size

The reference is 50,000 draws from $N(0, 1)$; windows are resampled from the reference 500 times to get the no-drift distribution.

| Window size $n$ | No-drift PSI mean | No-drift 99th percentile | PSI of a 0.15 sd shift |
| ---: | ---: | ---: | ---: |
| 200 | 0.0453 | 0.1013 | 0.0897 |
| 5,000 | 0.0018 | 0.0042 | 0.0295 |

Because the windows are drawn from the reference itself and the bins are its exact deciles, only the window carries sampling noise, so the no-drift means match $(B-1)/n$ (0.0450 and 0.0018) within 5 percent.
Against a fresh reference sample of size $m$ the noise adds up to $(B-1)(1/n + 1/m)$.
At $n = 200$ a 0.15 sd shift is indistinguishable from noise under any threshold.
At $n = 5000$ the same shift is seven times the calibrated alarm line of 0.0042, yet a third of the fixed 0.1 rule, which would never fire.

### Example 3: retraining policies under gradual concept drift

A year of data, 400 rows a day, in which the true weight vector rotates 90 degrees, so the signal moves steadily from $x_1$ to $x_2$.
Each model trains on the latest 30 days of rows whose labels have arrived.
Every policy and delay is scored on the same days, 60 to 359, so the rows differ only in which model was serving.
"Triggered" retrains when 7-day labeled accuracy falls 3 points below its level after deployment.

| Label delay | Policy | Mean daily accuracy | Retrains |
| ---: | :--- | ---: | ---: |
| 0 days | Never | about 0.66 | 0 |
| 0 days | Every 30 days | about 0.78 | 10 |
| 0 days | Triggered | about 0.76 | 3 |
| 30 days | Never | about 0.66 | 0 |
| 30 days | Every 30 days | about 0.76 | 9 |
| 30 days | Triggered | about 0.75 | 3 |

Under steady drift a schedule wins on accuracy; the trigger gives up about a point for 70 percent fewer retrains (67 percent with a 30-day delay), which is the right trade when each retrain needs a human review.
Label delay costs each retraining policy about a point, because every retrain fits data 30 days older.
The frozen model scores exactly the same with or without delay: both versions fit days 0 to 29, so delay changes nothing it learns.

### Example 4: label delay sets detection delay

The concept flips abruptly on day 100 of 200.
An alarm fires when the mean accuracy of the last 7 labeled days falls more than 3 standard errors below its pre-change mean.

- With labels the same day, the alarm fires on day 101, 1 day after the change.
- With a 30-day label delay, it fires on day 131, 31 days after the change.

Nothing about the monitor changed; the labels just arrived later.
For a month, only prediction drift, proxies and business metrics could have warned you, and in this concept-drift case the inputs and predictions did not move at all.

## Pitfalls

- **Alerting on every feature's drift.**
  Hundreds of features produce constant false alarms and the monitor gets muted; alert on prediction drift and performance, use feature drift for diagnosis, and control the false discovery rate.
- **Fixed thresholds across window sizes.**
  A PSI rule tuned for daily windows of 10,000 rows is meaningless for hourly windows of 100; calibrate by resampling at the real window size.
- **Treating drift as harm.**
  Covariate shift often leaves the model correct; check performance or at least prediction drift before retraining.
- **No prediction id.**
  Without a key that joins predictions to later outcomes, performance monitoring cannot be built; design it before launch.
- **Retraining on corrupted data.**
  An automatic trigger fired by a data-quality incident retrains on the bad data; gate retraining on data tests.
- **Ignoring feedback loops.**
  A model that blocks or recommends changes the labels it later learns from; keep a small randomized holdout.
- **Reference window rot.**
  Comparing against the original training data forever makes every seasonal swing an alarm; maintain a reference that matches the deployed model's training window and seasonality.
- **Silent monitor death.**
  A monitoring job that stopped running reports "no drift"; alert on missing monitor runs too.

## Flashcards

#flashcards/ds/ops

Define covariate shift, label shift and concept drift.
?
Covariate shift: $P(x)$ changes, $P(y \mid x)$ fixed. Label shift: $P(y)$ changes, $P(x \mid y)$ fixed. Concept drift: $P(y \mid x)$ changes.

Which kind of drift can input monitors not detect, and why?
?
Concept drift: the inputs can keep exactly the same distribution while their relation to the label changes, so only labeled performance reveals it.

What happens to a model under pure label shift?
?
Its ranking (AUC) is preserved but its probabilities are miscalibrated; correct by shifting the log-odds by the change in prior log-odds.

Why is a fixed PSI threshold of 0.1 unreliable?
?
PSI's no-drift value scales like $(B-1)(1/n + 1/m)$, or $(B-1)/n$ when windows are resampled from the reference, so small windows cross 0.1 on noise and large windows hide real shifts far below it; calibrate by resampling at the window size.

What is the best single unlabeled monitor and why?
?
Prediction drift: the score distribution compresses every input change into the dimension the model actually uses.

How does label delay affect concept drift detection?
?
Detection takes at least the label delay plus the window needed for a significant change; a 30-day delay turned a 1-day detection into 31 days.

Scheduled versus triggered retraining: when does each win?
?
Scheduled wins under steady gradual drift; triggered wins when drift is episodic and retrains are expensive, at the cost of reacting only after a detectable drop.

Why must automatic retraining pass data tests and a promotion gate?
?
Otherwise a data incident that trips the trigger retrains and deploys a model on corrupted data.

## Connections

- Before this: [Testing ML Systems](04-Testing-ML-Systems.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md).
- Next: [Fairness and Bias](06-Fairness-and-Bias-in-Machine-Learning.md), since slice monitoring doubles as fairness monitoring.
- Related: [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md) for replaying history, and [Root Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md) for investigating an alarm.
- In The-Distinguished-Engineer: [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) for platform-level monitoring (SageMaker Model Monitor, Vertex AI), sketches and capture sampling, and [SLOs and Observability](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/00-Concepts/SLOs-and-Observability.md).
- In The-Quant-Prep: [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) for PSI and KS derivations, null distributions and CUSUM on a dying signal.
- Labs: [Time-Series Analysis](../90-Archive/14-Time-Series/Time-Series-Analysis) for rolling statistics on a stream.

## Further reading

- Gama, Zliobaite, Bifet, Pechenizkiy and Bouchachia, "A Survey on Concept Drift Adaptation", *ACM Computing Surveys* 46(4), 2014.
- Quinonero-Candela, Sugiyama, Schwaighofer and Lawrence (eds.), *Dataset Shift in Machine Learning*, MIT Press, 2009.
- Lipton, Wang and Smola, "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018.
- Rabanser, Gunnemann and Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019.
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapters 8 and 9 on distribution shift and continual learning.
