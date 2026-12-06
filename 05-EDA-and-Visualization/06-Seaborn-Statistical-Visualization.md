---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [matplotlib-anatomy-and-customization, pandas-reshaping-pivot-melt-and-tidy-data]
est_hours: 3
sources: [Waskom - seaborn statistical data visualization - Journal of Open Source Software 2021, Wickham - Tidy data - Journal of Statistical Software 2014, Wickham - A layered grammar of graphics - JCGS 2010, https://seaborn.pydata.org/tutorial/function_overview.html, https://seaborn.pydata.org/tutorial/objects_interface.html]
---

# Seaborn Statistical Visualization

seaborn turns a tidy DataFrame into a statistical graphic in one call: you name the columns for x, y, color and panels, and it groups, aggregates, estimates uncertainty and draws.
That convenience hides real statistical choices (which estimator, which error bar, how densities are normalized), and this note is about making them on purpose.

## TL;DR

- seaborn wants tidy (long-form) data: one row per observation and one column per variable; then `x=`, `y=`, `hue=`, `col=` and `row=` are just column names.
- Figure-level functions (`relplot`, `displot`, `catplot`, `lmplot`) create their own figure and return a `FacetGrid` that can facet into panels; axes-level functions (`scatterplot`, `histplot`, `boxplot`, ...) draw into one Matplotlib `Axes` you pass in.
- Aggregating plots (`barplot`, `pointplot`, `lineplot`) show an estimate (the mean by default) and an error bar (a bootstrap 95 percent confidence interval by default); set `errorbar="sd"` when you want the spread of the data, not the precision of the mean.
- `histplot` and `kdeplot` with `hue` normalize all groups together by default (`common_norm=True`), so a small group looks small; set `common_norm=False` to compare shapes.
- `regplot` and `lmplot` draw the ordinary least-squares line with a bootstrap band; they visualize a fit, they do not report one.
- The `seaborn.objects` interface (`so.Plot(...).add(...)`) is a composable grammar-of-graphics API for layered and custom plots.

## Learning objectives

- Reshape data to long form and map columns to seaborn's semantic roles.
- Choose between figure-level and axes-level functions and combine seaborn with Matplotlib customization.
- Use the relational, distribution and categorical families for the questions in EDA.
- Control the estimator, error bars, normalization and bandwidth, and explain what each default shows.
- Facet with `col`, `row` and `col_wrap`, and add layers with `map_dataframe`.
- Build a layered plot with the objects interface.

## Core concepts

### Tidy data in, semantic mappings out

seaborn's API is a direct expression of the [grammar of graphics](04-Principles-of-Effective-Visualization.md): every argument maps a column to a visual role.

| Role | Argument | Meaning |
| :--- | :--- | :--- |
| Position | `x`, `y` | The two position channels |
| Color | `hue` (with `palette`, `hue_order`) | Group or magnitude encoded by color |
| Size and shape | `size`, `style` | Extra semantic channels for scatter and line plots |
| Facets | `col`, `row`, `col_wrap` | Small multiples, one panel per level |
| Statistics | `estimator`, `errorbar`, `stat`, `bw_adjust`, `common_norm` | What is computed before drawing |

The data must be long form: a column `region` with values `north` and `south`, not two columns `north_sales` and `south_sales`.
Wide data is one `melt` away (see [pandas Reshaping and Tidy Data](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md)):

```python
long = wide.melt(id_vars="month", var_name="region", value_name="sales")
sns.lineplot(data=long, x="month", y="sales", hue="region")
```

### Figure-level versus axes-level

| | Figure-level | Axes-level |
| :--- | :--- | :--- |
| Functions | `relplot`, `displot`, `catplot`, `lmplot` (plus `pairplot`, `jointplot`, `clustermap`) | `scatterplot`, `lineplot`, `histplot`, `kdeplot`, `ecdfplot`, `boxplot`, `violinplot`, `stripplot`, `barplot`, `pointplot`, `regplot`, `heatmap`, ... |
| Returns | A `FacetGrid` (or `PairGrid`, `JointGrid`, `ClusterGrid`) | The Matplotlib `Axes` it drew on |
| Faceting | Yes: `col`, `row`, `col_wrap` | No; you place it with `ax=` |
| Sizing | `height` and `aspect` per panel | The parent figure's size |
| Legend | Outside the panels by default | Inside the Axes |
| Use when | Exploring with facets, quick multi-panel views | Composing a custom Matplotlib layout |

Each figure-level function wraps a family of axes-level ones through `kind=`:

```mermaid
flowchart LR
    R[relplot] --> R1[scatterplot]
    R --> R2[lineplot]
    D[displot] --> D1[histplot]
    D --> D2[kdeplot]
    D --> D3[ecdfplot]
    C[catplot] --> C1[stripplot and swarmplot]
    C --> C2[boxplot, violinplot, boxenplot]
    C --> C3[barplot, pointplot, countplot]
    L[lmplot] --> L1[regplot]
```

Because everything ends as Matplotlib objects, all of [Matplotlib's customization](05-Matplotlib-Anatomy-and-Customization.md) still applies: `ax.set(...)` on an axes-level result, or `g.set_axis_labels(...)`, `g.set_titles("{col_name}")` and `g.figure.suptitle(...)` on a grid.

### The three families for EDA

| Question | Family | Typical call |
| :--- | :--- | :--- |
| How are two numeric variables related? Over time? | Relational | `sns.relplot(data=df, x="total_bill", y="tip", hue="time", col="day")` |
| What does one variable's distribution look like, by group? | Distribution | `sns.displot(data=df, x="tip_pct", hue="time", kind="ecdf")` |
| How does a numeric variable differ across categories? | Categorical | `sns.catplot(data=df, x="day", y="tip", kind="box")` |
| Is there a linear trend, and how certain is it? | Regression | `sns.lmplot(data=df, x="total_bill", y="tip", col="time")` |
| Every pairwise relationship at once | Matrix | `sns.pairplot(df, hue="time", corner=True)` |
| A correlation matrix | Matrix | `sns.heatmap(df.corr(method="spearman"), vmin=-1, vmax=1, cmap="vlag", annot=True)` |

### Estimators and error bars

`barplot`, `pointplot` and `lineplot` aggregate: they draw `estimator` (default the mean) of `y` for each `x` level, plus an error bar.
Since seaborn 0.12 the `errorbar` argument chooses what that bar means:

| `errorbar=` | Shows | Width shrinks with more data? | Use for |
| :--- | :--- | :--- | :--- |
| `("ci", 95)` (default) | Bootstrap 95% confidence interval of the estimator | Yes, like $1/\sqrt{n}$ | Precision of the group mean |
| `("se", 1)` | Mean plus or minus one standard error | Yes | A parametric precision summary |
| `("sd", 1)` | Mean plus or minus one standard deviation | No | Spread of the data |
| `("pi", 95)` | Central 95% of the data (percentile interval) | No | Range of typical values |
| `None` | No bar | | When the bar would mislead |

> [!warning] Common mistake
> Readers routinely read a confidence-interval bar as "where most values fall".
> On large groups the CI is many times narrower than the spread of the data, so a chart that looks like "every Saturday bill tips about \$2.37" actually says "the average Saturday tip is known to within about 12 cents".
> Say which error bar you drew, in the caption or legend.

The bootstrap resamples rows, so set `seed=` for reproducible bars, and `n_boot=` to trade speed for smoothness.

### Distributions: stat, normalization and bandwidth

- `histplot(stat=...)`: `"count"` (default), `"frequency"` (count divided by bin width), `"probability"` (bar heights sum to 1), `"density"` (areas sum to 1), `"percent"`.
- With `hue`, `common_norm=True` (the default) normalizes across all groups together, so each group's area equals its share of the data.
  Use `common_norm=False` to compare shapes regardless of group size.
- `multiple=` decides how hue groups combine: `"layer"`, `"stack"`, `"dodge"` or `"fill"`.
- `kdeplot` uses Scott's rule for bandwidth, scaled by `bw_adjust`; `cut=0` stops the curve at the data range instead of extending three bandwidths past it.
  Bandwidth choice is discussed in [Univariate Analysis](02-Univariate-Analysis-and-Distributions.md).
- `ecdfplot` needs no tuning and is the most honest way to compare groups.

![histplot with hue: common_norm=True shows group shares, common_norm=False shows each shape](assets/seaborn-common-norm.png)

### Regression plots

`regplot` and `lmplot` fit ordinary least squares of `y` on `x` and draw the line with a bootstrap confidence band.
Options: `order=2` for a polynomial, `logistic=True` for a binary `y` (fit with statsmodels), `lowess=True` for a nonparametric smoother, `robust=True` to downweight outliers, `x_bins=` to show binned means instead of every point.
They are for seeing a trend; they do not report coefficients or p-values, and the band ignores any structure (clustering, heteroskedasticity) in the data.
For inference use statsmodels (see [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md)).

### Faceting and layering

A `FacetGrid` is a grid of Axes with one panel per combination of `row` and `col` levels.
Keep axes shared (the default) so panels are comparable, use `col_wrap` for one faceting variable with many levels, and order facets meaningfully with `col_order`.
Add layers with `map_dataframe`, which calls an axes-level function on each panel's subset:

```python
g = sns.catplot(data=df, x="size", y="tip_pct", col="time", kind="box", showfliers=False)
g.map_dataframe(sns.stripplot, x="size", y="tip_pct", color="0.25", size=2, alpha=0.5)
g.set_axis_labels("party size", "tip as share of bill")
```

![catplot faceted by time, with a strip-plot layer over the boxes](assets/seaborn-faceted-catplot.png)

### The objects interface

`seaborn.objects` (introduced in 0.12) separates what to show from how to draw it, closer to ggplot2:

```python
import seaborn.objects as so

(
    so.Plot(df, x="total_bill", y="tip", color="time")
    .add(so.Dots(alpha=0.4))                  # a mark
    .add(so.Line(), so.PolyFit(order=1))      # a mark plus a stat
    .facet(col="time")
    .label(x="Total bill ($)", y="Tip ($)")
)
```

Marks (`Dot`, `Dots`, `Line`, `Bar`, `Bars`, `Area`, `Band`), stats (`Agg`, `Est`, `Hist`, `KDE`, `PolyFit`) and moves (`Dodge`, `Stack`, `Jitter`) compose freely.
It is the better tool when a plot needs several layers or an unusual combination; the classic functions remain the fastest path for standard plots.

### Theming

- `sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")` sets Matplotlib rcParams globally; `context="talk"` or `"paper"` rescales fonts for slides or print.
- `sns.color_palette("colorblind")`, `"viridis"`, `"vlag"` (diverging) or a list of hex colors; `sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))` moves legends outside.

## Worked examples

All numbers below are computed in [code/seaborn_statistical_visualization.py](code/seaborn_statistical_visualization.py), on a simulated tidy table of 600 restaurant bills (seaborn's sample datasets download from the internet, so the examples do not use them); the figures come from the same file run with `--figures`.

### Example 1: what each level returns

- `sns.relplot(..., col="day", hue="time")` returns a `FacetGrid` whose `axes` array has shape $(1, 4)$, one panel per day.
- With `col_wrap=2` the same plot has 4 Axes arranged two by two.
- `sns.scatterplot(..., ax=ax)` returns the Matplotlib `Axes` it drew on, ready for `ax.set(...)`.

### Example 2: what the bars and error bars show

`sns.barplot(data=df, x="day", y="tip")` draws bars whose heights are exactly the group means: 2.541, 2.493, 2.365 and 2.342 dollars for Thursday to Sunday, from groups of 106, 55, 236 and 203 bills.

The default error bars are bootstrap 95% confidence intervals.
Their widths (0.445, 0.463, 0.249 and 0.260) agree within 15 percent with the normal-theory widths $2 \times 1.96\, s/\sqrt{n}$ (0.457, 0.509, 0.259 and 0.256).
On Saturday the standard deviation of tips is 1.02 dollars, 8.2 times the CI half-width: the bar says the mean is well known, not that tips are consistent.
With `errorbar="sd"` the whiskers end exactly at mean minus and plus one standard deviation.

### Example 3: the common_norm trap

Sessions from 800 returning users (around 12 minutes) and 200 new users (around 6 minutes), drawn with `histplot(hue="user", stat="density")`:

- With the default `common_norm=True`, the returning-user histogram has area 0.8 and the new-user histogram 0.2, their shares of the data.
- With `common_norm=False`, each has area 1.0, so their shapes can be compared directly.

The first view answers "where do sessions come from?"; the second answers "how do new users behave differently?".
Neither is wrong, but the default silently answers the first question.

### Example 4: kdeplot is a Gaussian KDE with Scott's rule

For the 600 bill totals, Scott's factor is $600^{-1/5} = 0.278$; `bw_adjust=0.5` halves it to 0.139.
The curve seaborn draws matches `scipy.stats.gaussian_kde(x, bw_method=0.139)` evaluated on the same grid to within $3 \times 10^{-17}$, and with `cut=0` the grid runs exactly from the smallest to the largest bill.

### Example 5: regplot is ordinary least squares

The line `regplot` draws for tip on total bill has slope 0.1265, identical to `np.polyfit(total_bill, tip, 1)`, with intercept 0.256: about 12.65 cents of tip per extra dollar of bill.
The shaded band is a bootstrap confidence interval for the line, not a prediction interval for individual tips.

### Example 6: the objects interface

The layered `so.Plot` call above (dots, a fitted line per group, faceted by time) builds a figure with 2 facets.

## Pitfalls

- **Passing wide data.**
  Most errors and odd legends come from wide tables; `melt` to long form first.
- **Reading confidence-interval bars as data spread.**
  Choose `errorbar` deliberately and label it; use `"sd"` or `"pi"` to show spread, or show the points.
- **Bar charts of means for skewed or small groups.**
  Use box, violin, strip or ECDF plots; a mean with a CI hides the shape and the outliers.
- **Comparing hue groups with the default `common_norm=True`.**
  Switch it off when the question is about shape rather than share.
- **Unseeded bootstraps.**
  Error bars change on every run; pass `seed=` in reports.
- **Mixing figure-level functions into a Matplotlib layout.**
  `relplot` and friends create their own figure and ignore `ax=`; use the axes-level function inside `plt.subplots`.
- **Treating `regplot` as a model.**
  It shows a trend with a naive band; fit and diagnose the model in statsmodels or scikit-learn.
- **Too many hue levels.**
  Beyond about six colors, facet with `col` and `col_wrap` instead.

## Flashcards

#flashcards/ds/viz

What data shape does seaborn expect?
?
Tidy long-form data: one row per observation and one column per variable, so `x`, `y`, `hue`, `col` and `row` can each name a column.

What is the difference between figure-level and axes-level seaborn functions?
?
Figure-level functions (`relplot`, `displot`, `catplot`, `lmplot`) create their own figure, can facet, and return a FacetGrid; axes-level functions draw into one Matplotlib Axes and return it.

What does the default error bar in `sns.barplot` show?
?
A bootstrap 95 percent confidence interval of the mean, which shrinks with sample size; it is not the spread of the data.

How do you show the spread of the data instead of the precision of the mean?
?
`errorbar="sd"` (mean plus or minus one standard deviation) or `errorbar=("pi", 95)` (central 95 percent of the data), or plot the points.

What does `common_norm=True` do in `histplot` or `kdeplot` with `hue`?
?
It normalizes all groups jointly, so each group's area equals its share of the data; a small group looks small.
Set it to False to compare shapes.

What bandwidth rule does `kdeplot` use, and how do you change it?
?
Scott's rule; multiply it with `bw_adjust` (for example 0.5 to halve the bandwidth).

What does `regplot` fit, and what does its band represent?
?
An ordinary least-squares line; the band is a bootstrap confidence interval for the fitted line, not a prediction interval for points.

How do you add a strip plot on top of every panel of a `catplot`?
?
`g.map_dataframe(sns.stripplot, x=..., y=..., ...)` on the returned FacetGrid.

What are the three building blocks of `seaborn.objects` layers?
?
Marks (what to draw, such as `Dots` or `Line`), stats (what to compute, such as `Agg` or `PolyFit`) and moves (how to adjust positions, such as `Dodge` or `Jitter`).

## Connections

- Before this: [Matplotlib Anatomy and Customization](05-Matplotlib-Anatomy-and-Customization.md) and [pandas Reshaping and Tidy Data](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md).
- What to plot: [Univariate Analysis](02-Univariate-Analysis-and-Distributions.md), [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) and [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md).
- Next: [Interactive Visualization with Plotly and Altair](07-Interactive-Visualization-Plotly-and-Altair.md).
- Inference behind the bands: [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md) and [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md) for the bootstrap in practice.
- In The-Quant-Prep: [Bootstrap and Resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md) for the theory of the bootstrap intervals seaborn draws.
- Labs: [Introduction to Data Visualization with Seaborn](../90-Archive/05-EDA-and-Visualization/Introduction-to-Data-Visualization-with-Seaborn), [Intermediate Data Visualization with Seaborn](../90-Archive/05-EDA-and-Visualization/Intermediate-Data-Visualization-with-Seaborn) (data-aware grids, additional plot types) and the [seaborn notebooks](../90-Archive/05-EDA-and-Visualization/Data-Visualization/Seaborn).

## Further reading

- [seaborn tutorial: overview of plotting functions](https://seaborn.pydata.org/tutorial/function_overview.html): figure-level versus axes-level, with diagrams.
- [seaborn tutorial: the seaborn.objects interface](https://seaborn.pydata.org/tutorial/objects_interface.html).
- Waskom, "seaborn: statistical data visualization", *Journal of Open Source Software* 6(60) (2021): design goals and API.
- Wickham, "Tidy data", *Journal of Statistical Software* 59(10) (2014): why long-form data makes plotting and modeling simple.
- Wilke, *Fundamentals of Data Visualization* (2019), chapter 16 on visualizing uncertainty, for choosing between error-bar types ([clauswilke.com/dataviz](https://clauswilke.com/dataviz/)).
