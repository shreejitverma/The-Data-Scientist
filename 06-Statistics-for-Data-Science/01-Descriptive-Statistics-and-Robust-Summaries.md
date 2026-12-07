---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [data-types-measurement-and-data-quality]
est_hours: 3
sources: [Huber and Ronchetti - Robust Statistics 2nd ed 2009, Wilcox - Introduction to Robust Estimation and Hypothesis Testing 4th ed 2017, Hyndman and Fan - Sample quantiles in statistical packages - The American Statistician 1996, Rousseeuw and Croux - Alternatives to the median absolute deviation - JASA 1993, https://numpy.org/doc/stable/reference/generated/numpy.percentile.html]
---

# Descriptive Statistics and Robust Summaries

A summary statistic is a compression of a whole column into one number, and every compression throws something away.
The craft is knowing what each summary keeps, what it hides, and how badly it breaks when the data are dirty.

## TL;DR

- Report location, spread and shape together; a mean without a spread and a sample size is not a result.
- The mean and standard deviation have a breakdown point of 0: one bad value can move them arbitrarily far.
  The median and the MAD tolerate up to 50 percent contamination.
- Robustness has a price on clean normal data (the median is only $2/\pi \approx 64$ percent as efficient as the mean) and a large payoff on contaminated data (3.5 times more efficient with 5 percent gross errors).
  The 10 percent trimmed mean is a good compromise.
- "The 90th percentile" has at least nine definitions; numpy, pandas and Excel's `PERCENTILE.INC` use linear interpolation (type 7), and on small samples the choice changes the answer.
- Weighted statistics answer a different question from unweighted ones: the mean of per-region averages is not the average order value.
  Decide which unit the summary is about.
- Averages of ratios, rates and growth factors need the right mean: ratio of sums for rates, geometric mean for compounding, harmonic mean for rates over a fixed distance.

## Learning objectives

- Compute and interpret location, spread and shape summaries in numpy, pandas and scipy.
- Explain breakdown point and relative efficiency, and choose between mean, median, trimmed mean, standard deviation, MAD and IQR.
- Name the percentile definition a tool uses and reproduce another tool's number.
- Compute weighted means, variances and quantiles, and say which weights (frequency, reliability, sampling) they assume.
- Pick the right average for ratios, rates and growth.

## Core concepts

### Location, spread, shape

Descriptive statistics answer three questions about a column.

| Question | Classical summary | Robust summary | What the robust one ignores |
| :--- | :--- | :--- | :--- |
| Where is the center? | Mean $\bar x = \frac1n\sum x_i$ | Median, trimmed mean | The magnitude of extreme values |
| How spread out? | Standard deviation $s$ | MAD, IQR | The size of the tails beyond the quartiles |
| What shape? | Skewness, excess kurtosis | Quantile-based skew (Bowley), tail ratios | Single extreme observations |

The moments themselves (expectation, variance, covariance) are defined and manipulated in [QP Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md); this note is about computing and choosing them on real data.

The sample standard deviation divides by $n-1$:

$$
s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \bar x)^2}.
$$

numpy's `std` defaults to `ddof=0` (divide by $n$) while pandas' `.std()` defaults to `ddof=1`, so the two disagree on the same column unless you pass `ddof` explicitly.
For $n$ in the thousands the difference is negligible; for $n = 10$ the sample formula is $\sqrt{10/9} - 1 = 5.4$ percent larger.

> [!warning] numpy and pandas disagree by default
> `np.std(x)` is the population formula, `pd.Series(x).std()` is the sample formula.
> Always pass `ddof=1` to numpy when you mean the sample standard deviation.

### Breakdown point and robust estimators

The **breakdown point** of an estimator is the smallest fraction of observations you must corrupt to drive it to an arbitrary value.

- The mean has breakdown point $1/n \to 0$: one value sent to infinity takes the mean with it.
- The median has breakdown point 50 percent: you must corrupt half the data before it can be moved without bound.
- The $\alpha$-trimmed mean drops the lowest and highest $\alpha$ fraction and averages the rest; its breakdown point is $\alpha$.

Spread has the same story.
The **median absolute deviation**

$$
\text{MAD} = \operatorname{median}_i \lvert x_i - \operatorname{median}(x) \rvert
$$

has a 50 percent breakdown point.
For normal data $\text{MAD} \approx 0.6745\,\sigma$, so the normal-consistent version multiplies by $1/\Phi^{-1}(0.75) \approx 1.4826$; this is `scipy.stats.median_abs_deviation(x, scale="normal")`.
The IQR $Q_3 - Q_1$ has a 25 percent breakdown point and, for normal data, $\text{IQR} \approx 1.349\,\sigma$.

> [!tip] Intuition
> A robust estimator listens to the bulk of the data and refuses to be shouted down by a few loud values.
> That is exactly what you want when the loud values are errors, and exactly what you do not want when they are the point (fraud, whales, catastrophes).

### Efficiency: what robustness costs

Robustness is not free.
The **relative efficiency** of estimator $T$ against the mean is $\operatorname{Var}(\bar X)/\operatorname{Var}(T)$; above 1, $T$ is more precise.

- On clean normal data the sample median has asymptotic efficiency $2/\pi \approx 0.637$: you need about 57 percent more data to match the mean's precision.
- The 10 percent trimmed mean keeps about 95 percent efficiency on normal data.
- With a few gross errors the ranking flips, and the robust estimators win by a large factor.

This is the classic argument (Tukey, Huber) for the trimmed mean or a Huber M-estimator as a default when you cannot inspect every value: little loss when the data are clean, large gain when they are not.
Robust regression (Huber, winsorizing) is covered in [QP Regression Diagnostics and Robust Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/05-Regression-Diagnostics-and-Robust-Inference.md).

### Shape: skewness and kurtosis

Sample skewness $g_1 = m_3/m_2^{3/2}$ and excess kurtosis $g_2 = m_4/m_2^2 - 3$, where $m_k$ is the $k$-th central sample moment, describe asymmetry and tail weight.
`scipy.stats.kurtosis` returns excess kurtosis by default (`fisher=True`); pandas' `.kurt()` also returns excess kurtosis.

They are themselves very non-robust: the fourth moment of a skewed sample is dominated by its largest few values, so sample kurtosis jumps around from sample to sample and, for heavy-tailed data, never settles (see [QP Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md)).
Read them as rough flags ("strongly right-skewed, heavy right tail"), not as precise parameters.
For right-skewed positive data (revenue, latency, income) a log transform often removes most of the skew; then the mean of the logs is the log of the geometric mean.

### Percentiles have many definitions

With $n$ sorted values $x_{(1)} \le \dots \le x_{(n)}$, the $p$-quantile usually falls between two order statistics, and every package interpolates differently.
Hyndman and Fan (1996) catalogued nine definitions; numpy exposes all of them through `np.percentile(x, q, method=...)`.

| numpy `method` | Hyndman-Fan type | Used by |
| :--- | :--- | :--- |
| `inverted_cdf` | 1 | The empirical CDF inverse; always returns an observed value |
| `hazen` | 5 | Hydrology, some plotting positions |
| `weibull` | 6 | Excel `PERCENTILE.EXC`, Minitab, SPSS |
| `linear` | 7 | numpy, pandas, R default, Excel `PERCENTILE.INC` |
| `median_unbiased` | 8 | Recommended by Hyndman and Fan; approximately median-unbiased |

For large samples they agree; for small samples, latency SLOs (p99 of 50 requests) or an audit that must reproduce a spreadsheet, state the definition.

### Weighted statistics

A weighted mean $\bar x_w = \sum w_i x_i / \sum w_i$ answers "what is the average over the units the weights count?".
There are three kinds of weight, and they agree on the mean but not on the variance:

| Weight type | Meaning | Variance divisor |
| :--- | :--- | :--- |
| Frequency | Row $i$ stands for $w_i$ identical observations | $\sum w_i - 1$ |
| Reliability (analytic) | Row $i$ is an average with variance $\propto 1/w_i$ | $\sum w_i - \sum w_i^2/\sum w_i$ |
| Sampling (survey) | Row $i$ represents $w_i$ population units | Design-based; see [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) |

`np.average(x, weights=w)` gives the weighted mean; `statsmodels.stats.weightstats.DescrStatsW` gives weighted variance, quantiles and t-tests, treating weights as frequency weights.
A weighted quantile is the smallest value whose cumulative weight share reaches $p$.

### Which mean for ratios, rates and growth

| Quantity | Right summary | Why |
| :--- | :--- | :--- |
| A rate across units (CTR, conversion) | Ratio of sums $\sum \text{clicks}/\sum \text{views}$ | Each impression counts once; the mean of ratios lets tiny units dominate |
| Growth factors over time | Geometric mean $\left(\prod (1+r_t)\right)^{1/T} - 1$ | Growth compounds multiplicatively |
| Rates over a fixed amount (speed over equal distances, P/E across equal investments) | Harmonic mean | The denominators, not the numerators, are fixed |

The mean of per-user ratios is a legitimate metric when the user is the unit of analysis (each user counts once), but it answers a different question; experiments that use a ratio of sums need the delta method for their variance, covered in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Choosing a summary

```mermaid
flowchart TD
    A[Numeric column to summarize] --> B{Do extreme values matter for the decision?}
    B -- yes, they are the point --> C[Mean and SD, plus tail quantiles p95 p99 and the max]
    B -- no, they are likely errors or noise --> D{Can you inspect and clean them?}
    D -- yes --> E[Clean, then mean and SD; report what was removed]
    D -- no --> F[Median and MAD or trimmed mean and IQR]
    A --> G{Strictly positive and right-skewed?}
    G -- yes --> H[Also summarize log x: geometric mean and multiplicative spread]
    A --> I{Is it a ratio or a rate?}
    I -- yes --> J[Ratio of sums at the unit the decision is about]
```

## Worked examples

All numbers below are computed in [code/descriptive_statistics_and_robust_summaries.py](code/descriptive_statistics_and_robust_summaries.py).

### Example 1: one founder's salary

Ten salaries in thousands: 42, 45, 48, 50, 52, 55, 58, 60, 65 and the founder's 1,200.

| Summary | Value | Without the founder |
| :--- | :--- | :--- |
| Mean | 167.5 | 52.78 |
| Median | 53.5 | 52 |
| 10 percent trimmed mean | 54.12 | - |
| Standard deviation | 362.9 | 7.43 |
| MAD (raw) | 6.0 | - |
| MAD (normal-consistent) | 8.90 | - |
| IQR (type 7) | 11.0 | - |

One value moved the mean more than threefold and the standard deviation almost fiftyfold.
The median, trimmed mean, MAD and IQR describe the nine typical employees; the mean describes no one.
Sending the founder's salary to a billion leaves the median at 53.5 while the mean passes ten million: that is breakdown in action.

If the question is "what does a typical employee earn?", report the median and IQR.
If the question is "what is the payroll?", the mean (times $n$) is exactly right, and the outlier is the most important number.

### Example 2: efficiency on clean and contaminated data

Draw 20,000 samples of size 100 from a standard normal, and a contaminated version where each value is replaced with probability 5 percent by a draw with standard deviation 10.
The table shows $\operatorname{Var}(\bar X)/\operatorname{Var}(T)$, so larger means $T$ is more precise than the mean.

| Estimator $T$ | Clean normal | 5 percent contaminated |
| :--- | :--- | :--- |
| Median | 0.65 (theory $2/\pi = 0.637$) | 3.49 |
| 10 percent trimmed mean | 0.95 | 4.76 |

On clean data the median wastes a third of the sample; with 5 percent gross errors it is three and a half times more precise than the mean, and the trimmed mean is better still.

### Example 3: five answers for one percentile

The 90th percentile of the numbers 1 to 10:

| Definition | p90 |
| :--- | :--- |
| `inverted_cdf` (type 1) | 9.0 |
| `hazen` (type 5) | 9.5 |
| `weibull` (type 6, Excel `PERCENTILE.EXC`) | 9.9 |
| `linear` (type 7, numpy, pandas, Excel `PERCENTILE.INC`) | 9.1 |
| `median_unbiased` (type 8) | 9.633 |

A 10 percent spread between definitions on ten points is the size of many effects people argue about.

### Example 4: average order value by region

| Region | Average order value | Orders |
| :--- | :--- | :--- |
| North | 80 | 900 |
| South | 40 | 90 |
| West | 120 | 10 |

- The mean of the three regional averages is 80.
- The order-weighted mean, the true average order value, is $(80 \cdot 900 + 40 \cdot 90 + 120 \cdot 10)/1000 = 76.80$.
- The weighted median is 80, because North alone holds 90 percent of the orders.
- With orders as frequency weights, `DescrStatsW` gives a weighted standard deviation of 12.24.

The unweighted average treats West's 10 orders as equal to North's 900; it answers "what is a typical region like?", which is rarely the question.

### Example 5: ratios, growth and speeds

- Three ads with 1/2, 2/10 and 90/1000 clicks per view: the mean of the per-ad CTRs is 0.2633, but the overall CTR is $93/1012 = 0.0919$. The first ad's two impressions dominate the mean of ratios.
- A metric that grows 50 percent and then shrinks 50 percent has arithmetic mean growth 0 but geometric mean growth $-13.40$ percent per period: $1.5 \times 0.5 = 0.75 = 0.866^2$.
- Driving one way at 60 km/h and back at 30 km/h averages 40 km/h (the harmonic mean), not 45.

### Example 6: shape of a lognormal sample

5,000 draws from a lognormal with log-mean 3 and log-sd 0.8 (think order values):

- Mean 27.2 is well above the median 19.6, the signature of right skew.
- Sample skewness is 3.85 against a true value of 3.69; sample excess kurtosis is 36.4.
- Ten more samples of the same size give excess kurtosis anywhere from 13.5 to 29.4: the fourth moment is too noisy to quote to any precision.
- The skewness of $\log x$ is 0.029, essentially symmetric: summarize the log scale and back-transform.

## Pitfalls

- **Reporting a mean without spread or $n$.**
  Always pair a location with a spread and a count, and add tail quantiles for skewed metrics.
- **Mixing `ddof` conventions.**
  numpy defaults to `ddof=0`, pandas to `ddof=1`; pass it explicitly and say which you used.
- **Using mean plus or minus 3 standard deviations to find outliers.**
  The outliers inflate the standard deviation and hide themselves (masking); use the median plus or minus 3 normal-consistent MADs, as in [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md).
- **Dropping extreme values because they are inconvenient.**
  Robust summaries are for errors and noise; if the extremes are real customers or real losses, they may be the most important rows.
  Report both views when in doubt.
- **Averaging averages.**
  The mean of group means equals the overall mean only when groups have equal size; weight by the unit the question is about.
- **Quoting a percentile from a small sample without its definition.**
  On 50 latency measurements, p99 is the maximum under some definitions and an interpolation between the top two values under others.
- **Treating sample kurtosis as a stable parameter.**
  It is dominated by a few points; use tail quantiles or a tail-index estimate instead.
- **Arithmetic-averaging growth rates.**
  Compounded quantities need the geometric mean; the arithmetic mean overstates long-run growth by roughly half the variance of the rates.

## Flashcards

#flashcards/ds/stat

What is the breakdown point of the mean, the median and the 10 percent trimmed mean?
?
Mean: 0 (one value can move it arbitrarily).
Median: 50 percent.
10 percent trimmed mean: 10 percent.

What is the asymptotic efficiency of the median relative to the mean for normal data?
?
$2/\pi \approx 0.64$, so the median needs about 57 percent more data for the same precision.
With heavy tails or contamination the median can be several times more efficient.

How do you turn a raw MAD into an estimate of the standard deviation for normal data?
?
Multiply by $1/\Phi^{-1}(0.75) \approx 1.4826$; in scipy, `median_abs_deviation(x, scale="normal")`.

Why do `np.std(x)` and `pd.Series(x).std()` disagree?
?
numpy defaults to `ddof=0` (divide by $n$), pandas to `ddof=1` (divide by $n-1$).

Which percentile definition do numpy, pandas and Excel PERCENTILE.INC use?
?
Linear interpolation between order statistics, Hyndman-Fan type 7; Excel PERCENTILE.EXC is type 6.

What is the right way to average click-through rates across ads to get the overall CTR?
?
Ratio of sums: total clicks over total views.
The mean of per-ad CTRs lets low-traffic ads dominate and answers a different question.

A metric grows 50 percent then falls 50 percent.
What is its average growth rate?
?
The geometric mean, $\sqrt{1.5 \times 0.5} - 1 \approx -13.4$ percent per period; the arithmetic mean of 0 is wrong for compounding.

Frequency weights versus reliability weights: what differs?
?
Both give the same weighted mean, but the variance divisor differs.
Frequency weights mean "this row is $w$ copies" (divide by $\sum w - 1$); reliability weights mean "this row is more precise" (a different correction).

Why is mean plus or minus 3 SD a poor outlier rule?
?
Outliers inflate the SD they are judged against (masking), so they hide themselves.
Use a robust center and scale: median and MAD.

## Connections

- Before this: [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md), since the level of measurement decides which summaries make sense.
- Next: [Probability Distributions in Practice](02-Probability-Distributions-in-Practice.md) for modeling the whole shape, and [Sampling and the CLT](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) for the uncertainty of a summary.
- Visual counterpart: [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md) for histograms, ECDFs and box plots of the same summaries.
- Cleaning use: [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md) applies MAD and IQR rules.
- In The-Quant-Prep: [Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md) for the population moments, and [Heavy Tails](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) for why sample kurtosis is unstable.
- Labs: [Statistical Thinking in Python, part 1](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-1) (quantitative EDA: means, medians, percentiles, variance, covariance).

## Further reading

- Wilcox, *Introduction to Robust Estimation and Hypothesis Testing*, 4th ed. (2017): practical robust estimators with code, chapters 2 and 3.
- Huber and Ronchetti, *Robust Statistics*, 2nd ed. (2009): breakdown points, influence functions and M-estimators.
- Hyndman and Fan, "Sample quantiles in statistical packages", *The American Statistician* 50(4) (1996): the nine definitions.
- Rousseeuw and Croux, "Alternatives to the median absolute deviation", *JASA* 88 (1993): the $S_n$ and $Q_n$ scale estimators.
- [numpy.percentile documentation](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html): every `method` with its formula.
- [scipy.stats summary statistics](https://docs.scipy.org/doc/scipy/reference/stats.html#summary-statistics): `trim_mean`, `median_abs_deviation`, `iqr`, `gmean`, `hmean`.
