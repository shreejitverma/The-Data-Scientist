---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [univariate-analysis-and-distributions]
est_hours: 4
sources: [Anscombe - Graphs in statistical analysis - The American Statistician 1973, Matejka and Fitzmaurice - Same stats different graphs - CHI 2017, Bickel Hammel and O'Connell - Sex bias in graduate admissions data from Berkeley - Science 1975, Charig et al - Comparison of treatment of renal calculi - BMJ 1986, Julious and Mullee - Confounding and Simpson's paradox - BMJ 1994, Carr et al - Scatterplot matrix techniques for large N - JASA 1987, Wilke - Fundamentals of Data Visualization ch 12 - O'Reilly 2019]
---

# Bivariate and Multivariate Analysis

Most questions worth asking are about relationships: does churn rise with support tickets, does price move with size, does a treatment work within each kind of patient.
This note is about seeing those relationships honestly, which means plotting before summarizing and conditioning before concluding.

## TL;DR

- Plot the pair before you summarize it: Anscombe's four datasets share means, variances, correlation 0.816 and the fitted line $y = 3 + 0.5x$, and look nothing alike.
- Pearson correlation measures linear association and is fragile; Spearman measures monotone association on ranks and is robust; one extreme point can create a Pearson correlation of 0.69 out of pure noise.
- Overplotting hides most of a large scatter plot; fix it with transparency, hexbin or 2-D density, sampling, or by plotting summaries.
- Simpson's paradox is real and common: in the kidney-stone study, open surgery wins for small stones and for large stones, yet loses overall because it was given the hard cases.
- Compare groups on distributions, not only means, and condition on the obvious confounder (size, segment, time) before reading an aggregate difference.
- Correlation matrices and pair plots are the multivariate first look; order heatmaps by clustering and use Spearman when variables are skewed.

## Learning objectives

- Pick the right plot for each pair of variable types (numeric-numeric, numeric-categorical, categorical-categorical).
- Explain and compute Pearson and Spearman correlations, and predict when they disagree.
- Diagnose and fix overplotting with alpha, hexbin and aggregation, and reason about how alpha saturates.
- Recognize, compute and explain Simpson's paradox, and resolve it by stratification or standardization.
- Build a correlation heatmap and pair plot for a first multivariate look, and know their limits.
- Use faceting, color and small multiples to condition on a third variable.

## Core concepts

### Plot type by variable types

| Pair | First plot | Summary | Watch out for |
| :--- | :--- | :--- | :--- |
| Numeric vs numeric | Scatter (hexbin when large) | Pearson or Spearman correlation, a smoother | Overplotting, outliers driving the correlation, nonlinearity |
| Numeric vs categorical | Box, violin or strip plot per group; overlaid ECDFs | Group medians and quantiles, effect size | Unequal group sizes, means hiding shape |
| Categorical vs categorical | Heatmap of a crosstab (row-normalized), stacked or mosaic bars | Conditional proportions, Cramer's V | Tiny cells, which margin you normalized by |
| Numeric vs time | Line plot, with a rolling summary | Trend, seasonality | Uneven sampling, aggregation level |

Association measures beyond correlation (Kendall's tau, point-biserial, Cramer's V, mutual information, partial correlation) are defined in [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md); here they are tools for looking.

### Anscombe's quartet: why we plot

Francis Anscombe built four datasets of eleven points to make one argument: summary statistics do not determine the data.
All four have mean $x = 9$, variance of $x = 11$, mean $y = 7.50$, variance of $y \approx 4.12$, correlation 0.816 and least-squares line $y = 3.00 + 0.500x$.

![Anscombe's quartet: four scatter plots with the same regression line](assets/anscombe-quartet.png)

- I is the textbook case: a noisy linear relationship.
- II is a smooth curve; a linear fit is the wrong model.
- III is a perfect line with one outlier that tilts the fit.
- IV has no relationship at all for ten points; one high-leverage point creates the whole correlation.

Matejka and Fitzmaurice's "Datasaurus Dozen" pushes the point further: thirteen datasets, including a dinosaur, with the same summary statistics to two decimal places.

### Pearson versus Spearman

Pearson's correlation is the standardized covariance:

$$
r = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\sqrt{\sum_i (y_i - \bar y)^2}} .
$$

It measures how well a straight line fits, and squared deviations make it sensitive to extreme points.
Spearman's $\rho$ is Pearson's correlation computed on the ranks, so it measures any monotone relationship and is bounded in how much one point can move it.

| Situation | Pearson | Spearman |
| :--- | :--- | :--- |
| Linear with normal noise | Right tool, most efficient | Slightly lower power |
| Monotone but curved ($y = e^x$) | Understates the association | 1.0 for any strictly increasing relationship |
| One extreme point | Can be created or destroyed by it | Barely moves |
| Skewed variables (money, counts) | Driven by the tail | Usually the better first look |
| U-shaped relationship | Near 0 | Near 0: neither sees non-monotone patterns |

> [!warning] Zero correlation is not independence
> A U-shape, a circle or a relationship that holds only in one segment can all have correlation near zero.
> The probability-theory side (zero correlation without independence, tail dependence) is in [Joint Distributions and Transformations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/05-Joint-Distributions-and-Transformations.md); the practical rule here is to plot.

### Overplotting and how to fix it

With more than a few thousand points, a scatter plot becomes a solid blob: points land on top of each other and density is invisible.
Fixes, from least to most aggregation:

1. **Smaller markers and transparency** (`alpha`).
   $k$ stacked points of opacity $\alpha$ give total opacity $1 - (1 - \alpha)^k$, so any single alpha either hides lone points (small $\alpha$) or saturates dense regions (large $\alpha$).
2. **Jitter** for discrete or rounded values, so identical points separate.
3. **Hexbin or 2-D histogram**, with a log color scale so both sparse and dense regions are readable.
4. **2-D KDE contours** for a smooth summary of the shape.
5. **Random sampling** for exploration, stratified if a small group matters.
6. **Plot summaries**: binned means or quantiles of $y$ by bins of $x$.

![The same 200,000 points as an opaque scatter, with alpha, and as a hexbin](assets/overplotting-alpha-hexbin.png)

### Simpson's paradox

An association that holds in every subgroup can reverse when the groups are combined.
It happens when a third variable (the confounder) is related both to the grouping and to the outcome, and the groups have very different mixes of it.

$$
P(\text{success} \mid A) = \sum_s P(\text{success} \mid A, s)\,P(s \mid A) .
$$

The overall rate for each treatment is a weighted average of its stratum rates, and the weights $P(s \mid A)$ differ between treatments.
If treatment A is mostly given hard cases, its average is pulled down by the weights, not by worse performance.

```mermaid
flowchart LR
    S[Stone size: confounder] --> T[Treatment chosen]
    S --> O[Success]
    T --> O
```

Resolving it needs a causal judgment about the third variable, not a statistical rule:

- If the third variable is a confounder (it affects both the grouping and the outcome, like stone size), compare within strata or standardize to a common mix.
- If it is a mediator (on the causal path from treatment to outcome), stratifying on it removes part of the real effect, and the aggregate answer is the right one.

That distinction is the subject of [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md); the probability statement is in [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md).

> [!tip] Intuition
> A hospital that takes the hardest cases has the worst raw survival rate.
> Before comparing two aggregate rates, ask "were the two groups facing the same mix of difficulty?"

### Grouped comparisons

When comparing a numeric variable across groups:

- Show the distributions, not just the means: box or violin plots for many groups, overlaid ECDFs or strip plots for a few.
- Order the groups by a meaningful statistic (median) rather than alphabetically.
- Show group sizes; a striking mean from 12 observations is not the same evidence as one from 12,000.
- Condition on the main confounder by faceting (one panel per segment) before attributing a difference to the grouping.

### Multivariate first looks

**Correlation matrix heatmap.**
Compute Spearman (or Pearson after transforming skewed variables), show it with a diverging colormap centered at zero, and reorder rows and columns by hierarchical clustering so related variables sit together.
It shows only pairwise, monotone association and says nothing about interactions.

**Pair plot (scatterplot matrix).**
Every pairwise scatter plus the marginal distributions on the diagonal; seaborn's `pairplot` with `hue` adds a grouping.
It scales to about 8 to 10 variables; beyond that, pick variables from the heatmap first.

**Conditioning with a third variable.**
Encode it with color (`hue`), facets (small multiples, `col` and `row`) or marker size.
Faceting is usually clearer than color beyond four or five levels.

**Many variables at once.**
Parallel coordinates, or a 2-D embedding (PCA, t-SNE, UMAP) colored by the target; see [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md) and [Manifold Learning](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md) for what such plots can and cannot show.

## Worked examples

All numbers below are computed in [code/bivariate_and_multivariate_analysis.py](code/bivariate_and_multivariate_analysis.py); the figures come from the same file run with `--figures`.

### Example 1: Anscombe's quartet, computed

| Set | Mean $x$ | Var $x$ | Mean $y$ | Var $y$ | Pearson $r$ | Line | Spearman $\rho$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| I | 9.0 | 11.0 | 7.50 | 4.127 | 0.816 | $3.00 + 0.500x$ | 0.818 |
| II | 9.0 | 11.0 | 7.50 | 4.128 | 0.816 | $3.00 + 0.500x$ | 0.691 |
| III | 9.0 | 11.0 | 7.50 | 4.123 | 0.816 | $3.00 + 0.500x$ | 0.991 |
| IV | 9.0 | 11.0 | 7.50 | 4.123 | 0.817 | $3.00 + 0.500x$ | 0.500 |

The Pearson summaries agree to three decimals.
Spearman already disagrees: 0.991 for set III says "almost perfectly monotone apart from one point", and 0.500 for set IV says the relationship is much weaker than Pearson suggests.
Still, only the plot tells you which of the four situations you are in.

### Example 2: when Pearson and Spearman disagree

- For 200 points with $y = e^x$, $x$ uniform on $[0, 5]$: Spearman is exactly 1.000 (perfectly monotone) and Pearson is 0.87 (not linear).
- For 50 points of pure noise: Pearson is $-0.03$ and Spearman $-0.07$, both near zero as they should be.
- Add one point at $(12, 12)$: Pearson jumps to 0.69, while Spearman is $-0.01$.

A single row created a "strong correlation" in Pearson's eyes.
On skewed business data, where a few customers or transactions are huge, this happens constantly.

### Example 3: Simpson's paradox in two real datasets

**Kidney stones** (Charig et al., 1986): success rates of open surgery versus percutaneous nephrolithotomy (PCNL).

| Stone size | Open surgery | PCNL |
| :--- | ---: | ---: |
| Small | 93.1% (81/87) | 86.7% (234/270) |
| Large | 73.0% (192/263) | 68.8% (55/80) |
| **Overall** | **78.0% (273/350)** | **82.6% (289/350)** |

Open surgery is better for small stones and for large stones, yet worse overall.
The reason is the mix: 75 percent of open-surgery patients had large stones, against 23 percent of PCNL patients.
Large stones are harder for both treatments, so open surgery's aggregate is dragged down by its case mix.
Stone size affects both the choice of treatment and the outcome, so the within-stratum comparison is the right one.

**UC Berkeley admissions, 1973, six largest departments** (Bickel, Hammel and O'Connell, 1975):

- Overall, 44.5 percent of men and 30.4 percent of women were admitted.
- Department by department, women had the higher admission rate in 4 of the 6.
- Women applied mostly to the departments with low admission rates for everyone.
- Direct standardization, applying each sex's department rates to the pooled applicant mix, gives 38.7 percent for men and 43.0 percent for women: the gap reverses once the department mix is held fixed.

### Example 4: how much a large scatter plot hides

Plot 200,000 correlated normal points on a 400 by 300 pixel canvas, treating each point as one pixel:

- Only 34,141 pixels are used, so 82.9 percent of the points are drawn on top of another point.
- The busiest pixel holds 36 points, while 27.6 percent of the used pixels hold a single point.
- At $\alpha = 0.02$ a lone point has 2 percent opacity (invisible) and even the busiest pixel reaches only 52 percent; it would take 149 points to reach 95 percent.
- At $\alpha = 0.3$ lone points show, but a pixel is 95 percent opaque after 9 points, and 62.5 percent of all points sit in such saturated pixels.

No single alpha serves both a 1-point and a 36-point pixel; that is why a hexbin with a log color scale (right panel of the figure) is the better default for large data.

## Pitfalls

- **Reporting a correlation without the scatter plot.**
  Always look; Anscombe's quartet is the standing proof.
- **Pearson on skewed or outlier-prone data.**
  Use Spearman, or transform first, and check how much the largest few points move the estimate.
- **Reading density from an overplotted scatter.**
  Use hexbin or 2-D density with a log color scale, or sample.
- **Comparing aggregate rates across groups with different mixes.**
  Stratify by the obvious confounder (size, segment, region, time) or standardize to a common mix before concluding.
- **Stratifying on a mediator.**
  Conditioning on a variable caused by the treatment removes part of the real effect; decide with a causal diagram, not with the data alone.
- **Bar charts of group means.**
  They hide the spread and the group size; show distributions and n.
- **Treating a correlation heatmap as the full story.**
  It shows only pairwise, monotone association; interactions and nonlinear effects need conditional plots or models.
- **Using a sequential colormap for correlations.**
  Correlations are signed; use a diverging colormap centered at zero with fixed limits of $-1$ and 1.

## Flashcards

#flashcards/ds/viz

What does Anscombe's quartet demonstrate?
?
Four datasets with identical means, variances, correlation (0.816) and regression line ($y = 3 + 0.5x$) that look completely different, so summaries never replace plotting.

When does Spearman's correlation equal 1 while Pearson's is below 1?
?
When the relationship is strictly increasing but not linear, for example $y = e^x$, because Spearman uses ranks.

Why is Pearson's correlation fragile under outliers?
?
It is built from products of deviations from the mean, so a single extreme point can dominate the sum; one point added to pure noise produced $r = 0.69$.

State Simpson's paradox in one sentence.
?
An association that holds within every subgroup can reverse in the aggregate when the subgroups have different mixes of a third variable related to the outcome.

Why did open surgery look worse overall in the kidney-stone data?
?
75 percent of its patients had large, harder stones, against 23 percent for PCNL, so its average was dragged down by case mix despite winning in both strata.

When should you not stratify on a third variable?
?
When it is a mediator on the causal path from treatment to outcome; stratifying then removes part of the real effect.

How does alpha blending saturate?
?
$k$ points of opacity $\alpha$ stack to $1 - (1-\alpha)^k$; small alpha hides lone points and large alpha saturates dense regions, so no single value serves both.

What are three fixes for overplotting?
?
Transparency and smaller markers, hexbin or 2-D histograms with a log color scale, and sampling or plotting binned summaries.

What colormap should a correlation heatmap use, and why reorder it?
?
A diverging colormap centered at zero with limits of $-1$ and 1; reorder by hierarchical clustering so related variables form visible blocks.

## Connections

- Before this: [Univariate Analysis and Distributions](02-Univariate-Analysis-and-Distributions.md).
- Next: [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md), and the seaborn tools for these plots in [Seaborn Statistical Visualization](06-Seaborn-Statistical-Visualization.md).
- Association measures: [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md).
- Confounding and causal structure: [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- Many dimensions: [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md) and [Manifold Learning](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md).
- In The-Quant-Prep: [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) for the law of total probability behind Simpson's paradox, and [Joint Distributions and Transformations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/05-Joint-Distributions-and-Transformations.md) for correlation versus dependence.
- Labs: [Exploratory Data Analysis in Python](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python) (relationships and multivariate thinking chapters) and [Visualizing two quantitative variables with seaborn](../90-Archive/05-EDA-and-Visualization/Data-Visualization-with-Seaborn/Visualizing-Two-Quantitative-Variables.py).

## Further reading

- Anscombe, "Graphs in statistical analysis", *The American Statistician* 27(1) (1973): the quartet and the argument for plotting.
- Matejka and Fitzmaurice, "Same stats, different graphs: generating datasets with varied appearance and identical statistics through simulated annealing", CHI (2017): the Datasaurus Dozen.
- Bickel, Hammel and O'Connell, "Sex bias in graduate admissions: data from Berkeley", *Science* 187 (1975).
- Julious and Mullee, "Confounding and Simpson's paradox", *BMJ* 309 (1994): the kidney-stone example explained.
- Wilke, *Fundamentals of Data Visualization* (2019), chapters 12 and 18 on associations and overlapping points ([clauswilke.com/dataviz](https://clauswilke.com/dataviz/)).
- Carr, Littlefield, Nicholson and Littlefield, "Scatterplot matrix techniques for large N", *JASA* 82 (1987): the origin of hexagonal binning for large scatter plots.
