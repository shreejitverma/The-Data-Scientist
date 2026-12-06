---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [exploratory-data-analysis-workflow]
est_hours: 3
sources: [Freedman and Diaconis - On the histogram as a density estimator L2 theory - Zeitschrift fur Wahrscheinlichkeitstheorie 1981, Silverman - Density Estimation for Statistics and Data Analysis - Chapman and Hall 1986, Scott - Multivariate Density Estimation 2nd ed - Wiley 2015, Wilke - Fundamentals of Data Visualization ch 7 and 8 - O'Reilly 2019, https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html]
---

# Univariate Analysis and Distributions

Before you relate a variable to anything else, look at it alone: its center, spread, shape, tails and oddities.
Most modeling surprises (a skewed target, a spike at zero, a heavy tail that dominates the mean) are visible in a single well-made distribution plot.

## TL;DR

- Look at a distribution through more than one lens: a histogram for shape, an ECDF for exact quantiles, a box plot for compact comparison, a QQ plot for tails.
- Bin width is a smoothing choice: the Freedman-Diaconis rule $h = 2\,\text{IQR}\,n^{-1/3}$ is robust to outliers; on skewed data, fix the skew (log scale) before choosing bins.
- A KDE's bandwidth plays the same role: too small invents bumps, too large erases real modes; Scott's and Silverman's rules assume a roughly normal shape.
- The ECDF needs no tuning and shows every quantile directly; reach for it when you need "what fraction is below $x$".
- The box plot's $1.5\times$ IQR rule flags 0.7 percent of a normal sample but almost 8 percent of a lognormal one: on skewed data, "outlier" dots are the tail, not errors.
- Right-skewed positive data (money, durations, counts of activity) usually becomes near-symmetric on a log scale; a QQ plot confirms it.

## Learning objectives

- Choose between histogram, KDE, ECDF, box, violin and QQ plots for a given question.
- Compute and justify a bin width with the Sturges and Freedman-Diaconis rules, and explain why Sturges fails for large or skewed samples.
- Explain KDE bandwidth, compute Scott's and Silverman's rules, and recognize under- and oversmoothing.
- Read quantiles and tail fractions off an ECDF.
- Diagnose skew and heavy tails, and decide when a log or power transform helps.
- Interpret a QQ plot's shape (S-curve, banana, straight line).

## Core concepts

### What to look for in one variable

| Property | Question | Tools |
| :--- | :--- | :--- |
| Center | Where is a typical value? | Median, mean, mode; ECDF at 0.5 |
| Spread | How much do values vary? | IQR, standard deviation, MAD; box plot |
| Shape | Symmetric, skewed, multimodal, bounded? | Histogram, KDE, violin |
| Tails | How extreme do values get, and how often? | QQ plot, high quantiles, log-scale histogram |
| Oddities | Spikes, gaps, rounding, sentinel codes, impossible values | Histogram with fine bins, `value_counts()` |

> [!tip] Intuition
> Summary statistics compress a distribution into a few numbers and throw the shape away.
> The plot is the cheapest way to learn which numbers are safe to report: the mean is meaningless for a bimodal variable, and the standard deviation is fragile under a heavy tail.

Robust summaries (median, MAD, trimmed means) are covered in [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md); this note is about seeing the shape.

### Histograms and the bin-width choice

A histogram with bin width $h$ estimates the density by counting.
Narrow bins have low bias but high variance (noise); wide bins have the reverse.
Minimizing the integrated squared error of the histogram gives an optimal width proportional to $n^{-1/3}$, and the classic rules differ in how they estimate the scale:

| Rule | Bin width or count | Assumes | Behavior |
| :--- | :--- | :--- | :--- |
| Sturges | $k = \lceil \log_2 n \rceil + 1$ bins | Near-normal data, small $n$ | Far too few bins for large $n$ or skewed data |
| Scott | $h = 3.49\,\hat\sigma\,n^{-1/3}$ | Normal reference | Inflated by outliers through $\hat\sigma$ |
| Freedman-Diaconis | $h = 2\,\text{IQR}\,n^{-1/3}$ | Only a scale estimate | Robust; the usual default for real data |

NumPy implements all three (`np.histogram_bin_edges(x, bins="fd")`), and its `"auto"` takes the smaller width of Sturges and Freedman-Diaconis.

On heavily skewed data no single width works on the raw scale: bins wide enough for the tail blur the bulk, and bins fine enough for the bulk leave hundreds of nearly empty bins in the tail.
Transform first (log scale), then choose bins.

![Histogram bin choice and KDE bandwidth: too coarse, rule-based and too fine](assets/histogram-bins-and-kde-bandwidth.png)

### Kernel density estimates and bandwidth

A KDE places a small kernel $K$ (usually Gaussian) of width $h$ on every point and adds them up:

$$
\hat f_h(x) = \frac{1}{nh}\sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right).
$$

The bandwidth $h$ is the analogue of the bin width, and the optimal rate is $n^{-1/5}$.
Two common normal-reference rules:

$$
h_{\text{Scott}} = \hat\sigma\, n^{-1/5}, \qquad
h_{\text{Silverman}} = 0.9\,\min\!\left(\hat\sigma, \frac{\text{IQR}}{1.34}\right) n^{-1/5}.
$$

Silverman's rule uses the robust scale and the factor 0.9, which protects against oversmoothing multimodal data.

> [!warning] Library names do not match textbook names
> `scipy.stats.gaussian_kde(bw_method="silverman")` uses the factor $(3n/4)^{-1/5}$ times the standard deviation, not the $0.9\min(\hat\sigma, \text{IQR}/1.34)$ rule above.
> seaborn's `kdeplot` uses Scott's rule and scales it with `bw_adjust`.
> Always state which rule you used, and check the plot by varying the bandwidth by a factor of two each way.

KDEs have two traps of their own: they spill probability past hard boundaries (negative durations, percentages above 100), and they smooth away spikes such as a pile of exact zeros.
Plot a histogram alongside, or use a boundary-aware method (log-transform, then KDE).

### The ECDF

The empirical cumulative distribution function is

$$
\hat F_n(x) = \frac{1}{n}\,\#\{i : x_i \le x\}.
$$

It has no tuning parameter, shows every data point, and lets you read any quantile directly: the median is where $\hat F_n$ crosses 0.5, and the 90th percentile where it crosses 0.9.
Comparing two ECDFs on one axis is also the visual form of the Kolmogorov-Smirnov test, whose statistic is the largest vertical gap.
Its weakness is that shape (modes, skew) is harder to read than in a histogram.

### Box plots and violin plots

A Tukey box plot shows the median, the quartiles $Q_1$ and $Q_3$, whiskers to the most extreme points within $1.5\,\text{IQR}$ of the box, and individual dots beyond.
It is compact, which makes it ideal for comparing many groups side by side, but it hides the shape: a bimodal and a uniform distribution can have identical boxes.

For a normal distribution, $Q_3 = 0.6745\sigma$ and $\text{IQR} = 1.349\sigma$, so the upper fence sits at $2.698\sigma$ and

$$
P(\text{flagged}) = P(|Z| > 2.698) \approx 0.0070 .
$$

On a skewed distribution the same rule flags far more points, all of them legitimate (Example 3).
A violin plot adds a mirrored KDE to show shape; it inherits the KDE's bandwidth choice and boundary spill.
With small groups, overlay the raw points (a strip or swarm plot) rather than summarizing them at all.

### Skew, heavy tails and the log transform

Money, durations, file sizes and activity counts are positive and right-skewed: most values are small, a few are huge.
For such data:

- The mean sits well above the median and is driven by the tail; for a lognormal with log-scale standard deviation $\sigma$, $P(X < E[X]) = \Phi(\sigma/2)$, so with $\sigma = 1$ about 69 percent of values fall below the mean.
- A log transform often makes the distribution near-symmetric, turns multiplicative effects into additive ones, and makes histograms and scatter plots readable.
- If there are zeros, use $\log(1 + x)$ or a signed transform, and say so in the axis label; for an automatic choice of power, see Box-Cox and Yeo-Johnson in [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).

Plotting on a log axis (`ax.set_xscale("log")`) keeps the original units on the tick labels, which is usually better for an audience than plotting $\log x$.

### QQ plots

A quantile-quantile plot puts the sorted data against the matching quantiles of a reference distribution (usually the normal).
If the data come from that family, the points fall on a straight line.

| Shape | Meaning |
| :--- | :--- |
| Straight line | Same shape as the reference (location and scale do not matter) |
| Convex curve bending up at the right | Right skew |
| S-shape, both ends steeper than the line | Heavier tails than normal |
| S-shape, both ends flatter than the line | Lighter tails than normal (for example, bounded data) |
| Steps | Discrete or rounded values |

The correlation of the QQ points is a useful one-number summary; `scipy.stats.probplot` returns it.

> [!info] Covered in depth elsewhere
> The distributions themselves (lognormal, gamma, Pareto) are derived in [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md), and heavy-tail diagnostics (QQ against the exponential, mean excess and Hill plots) in [Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md).
> Here we use them as eyes, not as models; fitting a distribution is in [Probability Distributions in Practice](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md).

### Choosing the plot

```mermaid
flowchart TD
    A[One numeric variable] --> B{What is the question?}
    B -- overall shape, modes, spikes --> C[Histogram with Freedman-Diaconis bins, plus a rug or fine-bin check]
    B -- exact quantiles or fraction below x --> D[ECDF]
    B -- compare many groups --> E{Groups larger than about 30?}
    E -- yes --> F[Box or violin plot per group]
    E -- no --> G[Strip or swarm plot of raw points]
    B -- tails or fit to a reference --> H[QQ plot]
    C --> I{Strongly right-skewed and positive?}
    I -- yes --> J[Log axis, then re-check]
```

## Worked examples

All numbers below are computed in [code/univariate_analysis_and_distributions.py](code/univariate_analysis_and_distributions.py); the two figures come from the same file run with `--figures`.

### Example 1: bin rules on skewed order values

Take 2,000 order values drawn from a lognormal with median $e^4 \approx 55$ dollars and $\sigma = 1$.
The IQR is 79.5 dollars and the range is 2,324 dollars.

- Sturges gives $\lceil \log_2 2000 \rceil + 1 = 12$ bins, each about 194 dollars wide: almost all orders land in the first bin.
- Freedman-Diaconis gives $h = 2 \times 79.5 \times 2000^{-1/3} \approx 12.6$ dollars, which over the full range is 185 bins, most of them nearly empty in the tail.
- On the log scale, Freedman-Diaconis needs only 34 bins and every one of them is informative.

Neither raw-scale choice is good, which is the signal to transform rather than to tune bins.

### Example 2: KDE bandwidth on a bimodal variable

Session lengths for 1,000 users mix 70 percent casual users (centered at 0) and 30 percent power users (centered at 3).
The sample standard deviation is 1.65.

- Scott's factor is $1000^{-1/5} = 0.251$, a bandwidth of 0.42: the KDE shows exactly two modes.
- Silverman's robust rule gives 0.37, slightly narrower; SciPy's `"silverman"` option gives 0.44, slightly wider.
- A bandwidth factor of 0.03 produces 31 local maxima, every one but two of them noise.
- A factor of 1.0 (bandwidth 1.65) produces a single hump and hides the power users entirely.

The figure above shows both failure modes next to the rule-based choice.

### Example 3: box-plot "outliers" on skewed data

With the $1.5\times$ IQR rule:

- A normal distribution has 0.70 percent of its mass beyond the fences.
- A lognormal with $\sigma = 1$ has its upper fence at $e^{0.674} + 1.5\,(e^{0.674} - e^{-0.674}) \approx 4.15$ times the median scale, so 7.76 percent of values are flagged, more than ten times the normal rate.
- In a simulated sample of 100,000 orders, 7.71 percent are flagged on the raw scale and 0.69 percent after taking logs.

Every one of those 7.7 percent is a legitimate large order.
Removing them as "outliers" would delete most of the revenue in the tail.

### Example 4: ECDF, skewness and QQ plots

Back to the 2,000 order values:

- The mean is 90 dollars and the median is 53 dollars.
- The ECDF at the mean is 0.689, matching the theoretical $\Phi(0.5) = 0.691$: about seven orders in ten are below the "average order".
- The 90th percentile, read off the ECDF, is 195 dollars.
- Sample skewness is about 6 on the raw scale and 0.04 after the log.
- The QQ correlation against the normal is 0.744 raw and 0.9997 on the log scale.

![ECDF with mean and median, and QQ plots of raw and log order values](assets/skew-ecdf-and-qq-plots.png)

The raw QQ plot bends sharply upward at the right (right skew with a long tail); the log QQ plot is a straight line, so the data are close to lognormal and the log scale is the right one for every later plot and model.

## Pitfalls

- **Trusting the default bins.**
  Default bin counts (10 in matplotlib, Sturges in older tools) hide structure in large samples; use Freedman-Diaconis and then try half and double the width.
- **Reading a KDE as data.**
  A KDE is a smoothed model; it can show density below zero or past 100 percent, and erase a spike at zero.
  Pair it with a histogram or rug, and vary the bandwidth.
- **Deleting box-plot outliers on skewed data.**
  The $1.5\times$ IQR rule assumes rough symmetry; on skewed data look on the log scale and use domain rules (see [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md)).
- **Reporting the mean of a skewed variable alone.**
  Report the median and a high quantile alongside it, and say the mean is pulled by the tail.
- **Box plots for bimodal or tiny groups.**
  The box hides modes and implies precision that five points cannot give; show the points.
- **Plotting log values with log-unit tick labels.**
  Audiences cannot read "4.6"; use a log axis so the ticks read 10, 100, 1,000.
- **Forgetting the zeros.**
  `np.log(0)` is `-inf` and silently drops out of many plots; count zeros first and decide on $\log(1+x)$ or a separate "zero" bar.

## Flashcards

#flashcards/ds/viz

What is the Freedman-Diaconis bin width and why is it preferred?
?
$h = 2\,\text{IQR}\,n^{-1/3}$.
It uses the IQR rather than the standard deviation, so outliers and heavy tails do not inflate it.

Why does Sturges' rule fail on large samples?
?
It grows like $\log_2 n$, much slower than the optimal $n^{1/3}$, so large samples get far too few bins and the shape is blurred.

What does the KDE bandwidth control, and what happens at each extreme?
?
The smoothing width of each kernel.
Too small: spurious bumps (one sample gave 31 modes); too large: real modes merge into one hump.

Write Silverman's rule-of-thumb bandwidth.
?
$h = 0.9\,\min(\hat\sigma, \text{IQR}/1.34)\,n^{-1/5}$.

What fraction of a normal sample does the 1.5 IQR box-plot rule flag?
?
About 0.7 percent: the fences sit at $\pm 2.698\sigma$.

Why does the box-plot rule flag about 8 percent of a lognormal ($\sigma = 1$) sample?
?
The upper fence is computed from symmetric quartile spacing, but the right tail is long, so many legitimate large values fall beyond it.

For a lognormal with $\sigma = 1$, what fraction of values lie below the mean?
?
About 69 percent, since $P(X < E[X]) = \Phi(\sigma/2) = \Phi(0.5)$.

What does an S-shaped QQ plot against the normal, with both ends steeper than the line, indicate?
?
Heavier tails than the normal distribution.

When is an ECDF better than a histogram?
?
When you need exact quantiles or tail fractions, or want to compare groups without choosing bins; it has no tuning parameter.

What does `scipy.stats.gaussian_kde(bw_method="silverman")` actually compute?
?
A factor $(3n/4)^{-1/5}$ times the standard deviation, not the textbook $0.9\min(\hat\sigma, \text{IQR}/1.34)$ rule, so state which rule you used.

## Connections

- Before this: [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md).
- Next: [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md), and the plotting tools in [Matplotlib](05-Matplotlib-Anatomy-and-Customization.md) and [seaborn](06-Seaborn-Statistical-Visualization.md) (`histplot`, `kdeplot`, `ecdfplot`).
- Statistics: [Descriptive Statistics and Robust Summaries](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md) and [Probability Distributions in Practice](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md).
- Transforms for models: [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md).
- In The-Quant-Prep: [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) for the distribution families and [Heavy Tails and Extreme Value Theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/13-Heavy-Tails-and-Extreme-Value-Theory.md) for formal tail diagnostics.
- In The-Distinguished-Engineer: [Statistics for Benchmarks and HDR Histograms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/Statistics-for-Benchmarks-Coordinated-Omission-and-HDR-Histograms.md) applies the same "report quantiles, not the mean" lesson to latency distributions.
- Labs: [Exploratory Data Analysis in Python, distributions chapter](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python) and [histograms and binnings notebook](../90-Archive/05-EDA-and-Visualization/MatPlotLib/04.05-Histograms-and-Binnings.ipynb).

## Further reading

- Wilke, *Fundamentals of Data Visualization* (O'Reilly 2019), chapters 7 and 8 on visualizing distributions ([clauswilke.com/dataviz](https://clauswilke.com/dataviz/)).
- Freedman and Diaconis, "On the histogram as a density estimator: L2 theory", *Zeitschrift fur Wahrscheinlichkeitstheorie und verwandte Gebiete* 57 (1981).
- Silverman, *Density Estimation for Statistics and Data Analysis*, Chapman and Hall (1986): the bandwidth rules and their derivation.
- Scott, *Multivariate Density Estimation*, 2nd ed., Wiley (2015): histogram and KDE theory.
- [NumPy `histogram_bin_edges`](https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html) and [SciPy `gaussian_kde`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html) documentation, for exactly which rule each option implements.
- Tukey, *Exploratory Data Analysis* (1977): the original box plot and the ladder of power transformations.
