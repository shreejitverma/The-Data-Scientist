---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [data-cleaning-workflow, descriptive-statistics-and-robust-summaries]
est_hours: 3
sources: [Iglewicz and Hoaglin - How to Detect and Handle Outliers - ASQC 1993, Tukey - Exploratory Data Analysis 1977, Rousseeuw and Hubert - Robust statistics for outlier detection - WIREs Data Mining and Knowledge Discovery 2011, Huber and Ronchetti - Robust Statistics 2nd ed 2009, Leys et al - Detecting outliers - do not use standard deviation around the mean, use absolute deviation around the median - JESP 2013, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html]
---

# Outliers and Anomalous Values

An outlier is a value that looks surprising next to the rest of the data.
The cleaning question is never "is it far away?" but "is it wrong?": a data-entry error must be fixed or removed, while a genuine extreme is often the most important observation you have.

## TL;DR

- Separate two questions: **detection** (which values are unusual) and **diagnosis** (error or genuine); statistics answer the first, only domain knowledge and other fields answer the second.
- The classic $|z| > 3$ rule fails exactly when it is needed: outliers inflate the mean and SD that define $z$ (**masking**), and with $n \le 10$ no point can ever exceed $|z| = 3$.
- Use robust rules: the modified z-score $0.6745\,(x - \text{median})/\text{MAD} > 3.5$, or Tukey's fences at $Q_1 - 1.5\,\text{IQR}$ and $Q_3 + 1.5\,\text{IQR}$; on clean normal data they flag about 0.05 and 0.70 percent of points.
- On skewed data (incomes, prices, durations) symmetric rules over-flag genuine values (6.2 percent of lognormal incomes); transform to the log scale first (0.70 percent).
- Prefer domain rules (impossible values, cross-field identities such as amount = quantity x price) to statistical thresholds when deciding what is an error.
- When you keep extremes, use robust summaries (median, trimmed or winsorized means, MAD) or robust models rather than deleting points.

## Learning objectives

- Compute and compare z-score, modified z-score and IQR rules, and state their false-alarm rates on clean data.
- Explain masking and the $(n-1)/\sqrt{n}$ bound on $|z|$.
- Choose a transformation before flagging skewed data.
- Diagnose flagged values as errors or genuine extremes using domain rules and other fields.
- Choose among removing, correcting, capping (winsorizing) and keeping with robust methods.

## Core concepts

### Detection versus diagnosis

```mermaid
flowchart TD
    A[Value looks unusual] --> B{Violates a hard domain rule?<br/>age < 0, end before start, negative quantity}
    B -- yes --> C[Error: fix if the mechanism is known, else set missing and flag]
    B -- no --> D{Breaks a cross-field identity?<br/>amount != qty x price, sum of parts != total}
    D -- yes --> C
    D -- no --> E{Statistically extreme on a sensible scale?<br/>robust z or IQR after transforming}
    E -- no --> F[Keep: ordinary value]
    E -- yes --> G{Plausible given context?<br/>check source, other fields, ask an owner}
    G -- yes --> H[Genuine extreme: keep; use robust methods; maybe model separately]
    G -- no / unknown --> I[Suspect: flag, run analysis with and without, report both]
```

Errors come from mechanisms: unit mix-ups (cents for dollars, pounds for kilograms), misplaced decimals, sign errors, sentinel codes (`9999`), duplicated digits, sensor saturation, and test or bot accounts.
Genuine extremes come from heavy-tailed processes: a whale customer, a viral post, a flash crash, a once-a-decade storm.
Deleting genuine extremes makes heavy-tailed data look tame and models underestimate risk; keeping errors corrupts every mean and every least-squares fit.

> [!tip] Intuition
> An outlier rule is a smoke detector, not a firefighter.
> It tells you where to look; it does not tell you whether the toast is burning or someone is just cooking.

### The z-score rule and why it fails

The z-score $z_i = (x_i - \bar x)/s$ measures distance in standard deviations.
On normal data $P(|Z| > 3) = 0.27$ percent, which makes $|z| > 3$ a popular rule.
It has two structural flaws:

1. **Masking**: the mean and standard deviation are themselves pulled by the outliers.
   A few gross errors inflate $s$ so much that none of them reaches $|z| = 3$.
2. **A hard ceiling**: for any sample of size $n$, $|z_i| \le (n - 1)/\sqrt{n}$ (Shiffler, 1988).
   For $n = 10$ the ceiling is 2.85, so the rule can never fire; for $n = 20$ it is 4.25.

Both flaws come from the mean and SD having a **breakdown point** of 0: a single arbitrarily bad value can move them arbitrarily far.

### Robust rules

The **median** and the **median absolute deviation** $\text{MAD} = \text{median}(|x_i - \text{median}(x)|)$ have a 50 percent breakdown point: up to half the data can be corrupted before they break.
For normal data, $\text{MAD} \approx 0.6745\,\sigma$, so $1.4826 \times \text{MAD}$ estimates $\sigma$ consistently (`scipy.stats.median_abs_deviation(x, scale="normal")`).

The **modified z-score** of Iglewicz and Hoaglin is

$$
M_i = \frac{0.6745\,(x_i - \tilde x)}{\text{MAD}}, \qquad \text{flag if } |M_i| > 3.5 .
$$

**Tukey's fences** use quartiles, which have a 25 percent breakdown point:

$$
\text{flag if } x < Q_1 - k\,\text{IQR} \ \text{ or } \ x > Q_3 + k\,\text{IQR}, \qquad \text{IQR} = Q_3 - Q_1,
$$

with $k = 1.5$ for "outside" and $k = 3$ for "far out" points (the box-plot whiskers use $k = 1.5$).
On a standard normal the 1.5 fences sit at $\pm 2.698$ and the 3 fences at $\pm 4.721$.

| Rule | Center and scale | Breakdown | Flags on clean normal data | Weakness |
| :--- | :--- | :--- | ---: | :--- |
| $\lvert z \rvert > 3$ | Mean, SD | 0 | 0.27% | Masking; useless for small $n$ |
| Modified z $> 3.5$ | Median, MAD | 50% | 0.047% | Assumes symmetry; MAD is 0 if over half the values tie |
| IQR, $k = 1.5$ | Quartiles | 25% | 0.70% | Over-flags large samples and skewed data |
| IQR, $k = 3$ | Quartiles | 25% | 0.0002% | Misses moderate errors |

The flag rate on clean data matters: with a million rows, even 0.70 percent is 7,000 values to review, so a rule's threshold is a budget decision as well as a statistical one.

> [!info] Covered in depth elsewhere
> Robust regression (Huber, least absolute deviations), leverage and influence diagnostics, and winsorizing in a regression context are covered in [QP Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md); the theory of heavy tails and extremes is in [QP Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md).

### Skewed data: transform first

Incomes, prices, session lengths and counts are right-skewed: their natural scale is multiplicative.
Rules built on symmetric spreads then flag a big slice of the genuine right tail and nothing on the left.
Apply the rule on a scale where the bulk is roughly symmetric: `log(x)` for positive data, `log1p(x)` for counts with zeros, or a Box-Cox or Yeo-Johnson transform (see [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md)).

### Multivariate and contextual outliers

A value can be ordinary on each axis and unusual in combination (a 190 cm person weighing 45 kg), or ordinary in general and unusual in context (a 3 a.m. login for a user who never works at night).
Univariate rules cannot see these.
The cleaning-time tools are cross-field rules and group-wise robust z-scores (compute the median and MAD within each group); the model-based detectors (Mahalanobis distance with a robust covariance, isolation forests, local outlier factor) belong to [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md), and outliers in time series to [Time-Series Anomaly and Change-Point Detection](../14-Time-Series-and-Forecasting/08-Time-Series-Anomaly-and-Change-Point-Detection.md).

### What to do with a flagged value

| Diagnosis | Action |
| :--- | :--- |
| Error with a known mechanism (cents, sign, swapped fields) | Correct it, log the rule and count |
| Error, value unrecoverable (age 999) | Set to missing, add a flag; impute later if needed |
| Genuine extreme, analysis is about typical behavior | Report robust summaries (median, trimmed mean); cap features for models |
| Genuine extreme, analysis is about totals or risk | Keep it; it may dominate, and that is the point |
| Unknown | Run the analysis with and without; report both and the difference |

**Winsorizing** replaces values beyond chosen percentiles (for example the 1st and 99th) with the percentile values.
It keeps the row and its rank while bounding influence; it biases the mean slightly toward the center and should be fitted on training data only when used as a model feature transform.
**Trimming** drops the extremes, which changes the sample; the trimmed mean (`scipy.stats.trim_mean`) is a robust location estimate, not a cleaning step.

## Worked examples

All numbers below are computed in [code/outliers_and_anomalous_values.py](code/outliers_and_anomalous_values.py).

### Example 1: false alarms on clean data

On one million standard normal draws:

| Rule | Flagged | Theory |
| :--- | ---: | ---: |
| $\lvert z \rvert > 3$ | 0.271% | 0.270% |
| Modified z $> 3.5$ | 0.046% | 0.047% |
| IQR, $k = 1.5$ | 0.697% | 0.698% |
| IQR, $k = 3$ | 0.0001% | 0.0002% (2.3 per million) |

The theory column follows from the normal tail: because $\text{MAD} \approx 0.6745\,\sigma$, the modified z-score is approximately $(x - \tilde x)/\sigma$, so its threshold of 3.5 sits at $3.5\sigma$, and the 1.5-IQR fences sit at $\pm 2.698\sigma$.

### Example 2: masking in a sample of 20

Seventeen measurements near 50 and three entry errors of 500, 510 and 520:

- Mean 119.5, SD 168.4, median 51.8.
- The errors' z-scores are only 2.26, 2.32 and 2.38: the $|z| > 3$ rule flags nothing.
- Their modified z-scores are above 150: the robust rule flags exactly the three errors.
- The IQR rule flags the three errors plus one genuine low reading: in small samples the fences are noisy.

The ceiling $(n-1)/\sqrt n$ is 1.79 for $n = 5$, 2.85 for $n = 10$, 3.02 for $n = 11$ and 4.25 for $n = 20$: below 11 observations, $|z| > 3$ is impossible.

### Example 3: genuine extremes in skewed data

For 100,000 lognormal incomes, the 1.5-IQR rule flags 6.24 percent of values, every one of them in the right tail and every one genuine.
On log incomes it flags 0.70 percent, the normal-theory rate.

### Example 4: robust summaries under 1 percent gross errors

990 values from a normal with mean 100 and SD 15, plus 10 errors between 5,000 and 10,000 (think cents recorded as dollars):

| Statistic | Clean data | With errors |
| :--- | ---: | ---: |
| Mean | 100.57 | 173.67 |
| Median | 100.51 | 100.64 |
| 10% trimmed mean | 100.66 | 100.91 |
| 1% winsorized mean | 100.57 | 101.14 |
| SD | 15.00 | 737.28 |
| MAD x 1.4826 | 15.28 | 15.40 |

One percent of bad values moved the mean by 73 percent and multiplied the SD by 49; the median, trimmed mean and MAD barely moved.

### Example 5: error or genuine?

2,000 orders with `qty`, `price` and `amount`; 10 totals were entered in cents, 5 have a flipped sign, and 15 are genuine bulk orders of 150 to 300 units.

| True kind | Robust z on log amount | `amount < 0` | `amount != qty x price` | `amount == 100 x qty x price` |
| :--- | ---: | ---: | ---: | ---: |
| Bulk (genuine, 15) | 15 | 0 | 0 | 0 |
| Cents (error, 10) | 10 | 0 | 10 | 10 |
| Negative (error, 5) | 0 | 5 | 0 | 0 |
| Ordinary (1,970) | 1 | 0 | 0 | 0 |

The statistical rule flags the bulk orders and the cent errors alike: both are far from typical.
Only the cross-field identity separates them, and it also explains the error (a factor of exactly 100), which turns it into a safe correction.
The sign errors are invisible to any rule on the magnitude; a domain rule catches all 5.

## Pitfalls

- **Deleting everything beyond 3 SD.**
  It deletes genuine tail events, misses masked errors, and changes the population; diagnose before deleting.
- **Iterating "remove outliers, recompute, remove again".**
  Each pass redefines normal; after a few rounds you have trimmed a real tail.
- **Applying symmetric rules to skewed data.**
  Transform first, or use asymmetric or quantile-based limits.
- **Flagging on the pooled data when groups differ.**
  A 2 kg baby is extreme among adults and normal among newborns; compute robust z-scores within groups.
- **Winsorizing or clipping using the whole dataset before splitting.**
  The percentiles leak test information; fit the limits on training data inside the pipeline.
- **Removing outliers from the test set only, or only from the training set.**
  Apply the same documented rule everywhere, and report how many rows it touched.
- **MAD equal to zero.**
  When more than half the values are identical (zero-inflated data), the MAD is 0 and the modified z-score explodes; use the IQR, a mean absolute deviation, or rules on the non-zero part.
- **Treating outlier removal as a fix for a bad model.**
  If extremes break a least-squares fit, consider a robust loss (Huber), a transform, or a model of the tail instead.

## Flashcards

#flashcards/ds/wr

What two questions does outlier handling separate?
?
Detection (is the value unusual?), answered by statistics, and diagnosis (is it an error or a genuine extreme?), answered by domain rules, other fields and the data's source.

What is masking?
?
Outliers inflate the mean and standard deviation used to compute z-scores, so the outliers themselves end up with modest z-scores and go unflagged.

What is the largest possible |z| in a sample of n?
?
$(n - 1)/\sqrt{n}$, so with $n \le 10$ the rule $|z| > 3$ can never fire.

Define the modified z-score and its usual threshold.
?
$M_i = 0.6745\,(x_i - \text{median})/\text{MAD}$; flag $|M_i| > 3.5$ (Iglewicz and Hoaglin).

Why multiply the MAD by 1.4826?
?
For normal data the MAD equals $0.6745\sigma$, so $1.4826 \times \text{MAD}$ is a consistent estimate of $\sigma$.

What fraction of clean normal data falls outside Tukey's 1.5-IQR fences?
?
About 0.70 percent; the fences sit at $\pm 2.698\sigma$.

Why transform skewed data before flagging outliers?
?
Symmetric rules on a right-skewed variable flag many genuine values in the long tail (6.2 percent of lognormal incomes versus 0.7 percent after a log).

What does winsorizing do, and what is its leakage risk?
?
It replaces values beyond chosen percentiles with those percentiles, bounding influence while keeping rows.
Fitting the percentiles on all data before splitting leaks test information.

What breakdown points do the mean, the IQR-based rule and the median have?
?
0, 25 and 50 percent respectively.

## Connections

- Before this: [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) and [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md).
- Next: [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md) for model-based detectors, [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md) for box plots and transforms, and [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md) for clipping and transforms as features.
- Related: [Missing Data](05-Missing-Data-Mechanisms-and-Imputation.md), because an unrecoverable error becomes a missing value.
- In The-Quant-Prep: [robust regression and winsorisation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md), [heavy tails](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) and [order statistics and extremes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/08-Order-Statistics-and-Extremes.md).
- Labs: [outliers with percentiles](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering/1_outliers), [outliers with z-scores](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering/2_outliers_z_score) and [outliers with the IQR](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering/3_outlier_IQR).

## Further reading

- Iglewicz and Hoaglin, *How to Detect and Handle Outliers* (ASQC, 1993): the modified z-score and a practical catalog of rules.
- Leys et al., "Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median", *Journal of Experimental Social Psychology* 49 (2013).
- Rousseeuw and Hubert, "Robust statistics for outlier detection", *WIREs Data Mining and Knowledge Discovery* 1 (2011): robust location, scale and covariance.
- Tukey, *Exploratory Data Analysis* (Addison-Wesley, 1977): the box plot and fences.
- Huber and Ronchetti, *Robust Statistics*, 2nd edition (Wiley, 2009): breakdown points and M-estimators.
- [scipy.stats.median_abs_deviation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html).
