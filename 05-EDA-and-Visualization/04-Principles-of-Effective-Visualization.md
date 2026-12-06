---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [exploratory-data-analysis-workflow, bivariate-and-multivariate-analysis]
est_hours: 4
sources: [Cleveland and McGill - Graphical perception - JASA 1984, Mackinlay - Automating the design of graphical presentations of relational information - ACM TOG 1986, Wilkinson - The Grammar of Graphics 2nd ed - Springer 2005, Wickham - A layered grammar of graphics - JCGS 2010, Tufte - The Visual Display of Quantitative Information 2nd ed - Graphics Press 2001, Healey and Enns - Attention and visual memory in visualization and computer graphics - IEEE TVCG 2012, Munzner - Visualization Analysis and Design - CRC 2014, Crameri Shephard and Heron - The misuse of colour in science communication - Nature Communications 2020, Okabe and Ito - Color Universal Design 2008, https://matplotlib.org/stable/users/explain/colors/colormaps.html]
---

# Principles of Effective Visualization

A chart is an argument made with position, length, color and shape.
These principles, most of them backed by perception experiments, decide whether the reader sees the true pattern in a second or a false one with confidence.

## TL;DR

- Think in the grammar of graphics: a chart maps data variables to visual channels (position, length, color) through scales, drawn as geometric marks, optionally faceted.
- Channels are not equal: position on a common scale is decoded most accurately, then length, then angle and area, then color intensity (Cleveland and McGill); encode the most important comparison with position.
- Pick the chart from the task (compare, rank, show distribution, show change, show composition, show relationship), not from the menu.
- Match the colormap to the data: sequential for ordered magnitudes, diverging for signed deviations from a meaningful midpoint, categorical for unordered groups; use perceptually uniform, colorblind-safe palettes such as viridis and Okabe-Ito.
- Maximize the data-ink share: remove gridlines, borders, 3-D, shading and legends that the reader does not need; label directly.
- Charts lie through scale: a bar chart whose axis starts at 49 shows a 4 percent difference as a threefold one (lie factor 50); dual axes and area encodings mislead the same way.

## Learning objectives

- Describe any chart in grammar-of-graphics terms (data, aesthetic mappings, geoms, stats, scales, coordinates, facets).
- Rank visual channels by decoding accuracy and use the ranking to choose an encoding.
- Choose a chart type for a stated analytical task, and defend it.
- Choose sequential, diverging or categorical color, and check a palette for perceptual uniformity and color-vision deficiency.
- Apply data-ink and decluttering principles to a default chart.
- Detect and compute the distortion in truncated axes, area encodings and dual-axis charts.

## Core concepts

### The grammar of graphics

Leland Wilkinson's *Grammar of Graphics*, and Hadley Wickham's layered version behind ggplot2, describe every statistical chart with a small set of independent components:

| Component | Question | Example |
| :--- | :--- | :--- |
| Data | Which tidy table? | One row per order |
| Aesthetic mappings | Which variable drives which channel? | `x = date`, `y = revenue`, `color = region` |
| Geoms (marks) | What is drawn? | Points, lines, bars, areas |
| Stats | What transformation happens first? | Binning, smoothing, counting, summarizing |
| Scales | How do data values map to channel values? | Log y axis, a viridis color scale |
| Coordinates | Which space? | Cartesian, polar, map projection |
| Facets | Small multiples by which variable? | One panel per region |
| Theme | Non-data styling | Fonts, gridlines, background |

Thinking in these terms has two payoffs.
It turns "which chart?" into "which variable goes on which channel?", a question you can reason about.
And it explains the libraries: seaborn's `relplot(x=, y=, hue=, col=)`, Altair's `encode(x=, y=, color=)` and plotly express all expose mappings and facets directly (see [Seaborn](06-Seaborn-Statistical-Visualization.md) and [Plotly and Altair](07-Interactive-Visualization-Plotly-and-Altair.md)).
A pie chart, for instance, is a stacked bar chart in polar coordinates, which is exactly why it is harder to read: it trades length for angle.

### Visual channels and the Cleveland-McGill ranking

Cleveland and McGill (1984) measured how accurately people judge quantitative values from different encodings.
From most to least accurate:

1. Position along a common scale (dot plot, bar ends, scatter).
2. Position along non-aligned scales (the same quantity in separate panels).
3. Length, direction, angle.
4. Area.
5. Volume, curvature.
6. Shading and color saturation.

Mackinlay (1986) extended the ranking to data types: for ordered data, position and density rank high; for nominal (unordered) categories, position, then hue and texture, beat length or area.

> [!tip] Intuition
> Put the comparison that matters most on a shared position axis.
> If the reader must compare two numbers, they should be two bar ends against the same baseline, or two points on the same axis, not two pie slices or two circle areas.

### Preattentive attributes

Some visual properties are processed in under about 250 milliseconds, before focused attention: hue, intensity, size, orientation, motion, enclosure.
A single red point among grey ones "pops out" instantly regardless of how many grey points there are.
Use one preattentive cue to direct attention to the point of the chart (the series that matters, the anomaly), and keep everything else muted.
Combining two cues (red and large, among red-small and grey-large distractors) is not preattentive and requires serial search, so highlight with one channel at a time.

### Choosing a chart type

| Task | Good defaults | Avoid |
| :--- | :--- | :--- |
| Compare values across categories | Sorted horizontal bar, dot plot | Pie with many slices, 3-D bars |
| Show change over time | Line chart; bars for few, discrete periods | Pie per period, area for crossing series |
| Show a distribution | Histogram, ECDF, box or violin by group | A bar of the mean alone |
| Show composition (parts of a whole) | Stacked bar (few parts), treemap (many), pie only for 2 or 3 parts | Many-slice pie, stacked area with many layers |
| Show a relationship | Scatter, hexbin, binned summary | Dual-axis line chart |
| Show a deviation from a reference | Diverging bar from the reference line | Bars from an arbitrary baseline |
| Show many series | Small multiples (facets) with shared axes | One spaghetti plot with 15 colors |

```mermaid
flowchart TD
    A[What should the reader do?] --> B{Compare categories?}
    B -- yes --> C[Sorted bar or dot plot]
    B -- no --> D{Change over time?}
    D -- yes --> E{More than 4 series?}
    E -- yes --> F[Small multiples of lines]
    E -- no --> G[Line chart, direct labels]
    D -- no --> H{Distribution?}
    H -- yes --> I[Histogram, ECDF, box or violin]
    H -- no --> J{Relationship between two numbers?}
    J -- yes --> K[Scatter or hexbin]
    J -- no --> L[Parts of a whole: stacked bar or treemap]
```

### Color

Color does three different jobs, and each needs a different kind of palette:

| Palette | Use for | Property | Examples |
| :--- | :--- | :--- | :--- |
| Sequential | Ordered magnitudes (counts, density, probability) | Lightness changes monotonically | viridis, cividis, Blues |
| Diverging | Signed deviation from a meaningful midpoint (correlation, change, residual) | Two hues meet at a neutral midpoint | RdBu, coolwarm, centered at 0 |
| Categorical (qualitative) | Unordered groups | Distinct hues of similar weight, no implied order | Okabe-Ito, tab10, Set2 |

Rules that follow from perception:

- **Lightness carries order.** A sequential palette must get steadily lighter or darker; otherwise readers see false boundaries.
  Rainbow colormaps such as jet fail this test (see Example 2) and have been documented to distort and hide features (Crameri et al., 2020).
- **Use a perceptually uniform colormap** (viridis, cividis, magma) so equal data steps look like equal color steps.
- **Design for color-vision deficiency.** About 8 percent of men and 0.5 percent of women of Northern European ancestry have a red-green deficiency.
  Avoid encoding a key contrast only as red versus green; prefer blue versus orange, and vary lightness as well as hue.
- **Keep categorical palettes small.** Beyond about 6 to 8 colors, readers cannot match colors to the legend; facet or highlight instead.
- **Center diverging palettes on the meaningful value** and make the limits symmetric (for correlations, exactly $-1$ and 1).

### Data-ink and decluttering

Tufte's data-ink ratio is the share of ink that encodes data.
Most default charts carry ink that does not: heavy gridlines, boxes, background fills, 3-D effects, redundant legends, tick marks on every unit.

A practical decluttering pass:

1. Remove the chart border and the top and right spines.
2. Lighten or remove gridlines; keep only those that help read values.
3. Replace the legend with direct labels at the end of each line or bar.
4. Sort bars by value unless the categories have a natural order.
5. Use one accent color for the point of the chart and grey for context.
6. Write a title that states the finding ("Churn doubled after the price change"), not the variables ("Churn by month").

Data-ink is a guide, not a law: a light reference line or an annotation that tells the reader what to see is worth its ink.
[Data Storytelling](09-Data-Storytelling-and-Communicating-Results.md) builds on this with titles, annotation and narrative.

### How charts lie

Tufte's lie factor quantifies distortion:

$$
\text{lie factor} = \frac{\text{size of effect shown in the graphic}}{\text{size of effect in the data}},
\qquad \text{effect} = \frac{\text{second} - \text{first}}{\text{first}} .
$$

A faithful chart has a lie factor near 1.

| Technique | How it misleads | Fix |
| :--- | :--- | :--- |
| Truncated bar axis | Bar length encodes value, so a cut baseline inflates ratios | Bars always start at zero; for small differences, plot the difference itself |
| Truncated line axis | Usually fine: lines encode change, not magnitude | Zoom to the data range, but label the axis clearly |
| Dual y-axes | The two scales are arbitrary, so any crossing or overlap can be manufactured | Two aligned panels, or index both series to 100 at a common start |
| Area or volume for 1-D data | Doubling a circle's radius quadruples its area | Scale area (not radius) with value, or use bars |
| 3-D effects | Perspective distorts lengths and angles | Never for quantitative charts |
| Cherry-picked window | The trend depends on the start and end dates | Show the full history, or justify the window |
| Cumulative totals | A cumulative line always rises, hiding declines | Plot the per-period values |
| Inconsistent intervals | Uneven time gaps drawn as equal steps | Use a true time axis |

> [!warning] Common mistake
> Two trending time series on dual axes almost always look related.
> Independent random walks with drift can have a level correlation above 0.9 while their period-to-period changes are unrelated (Example 5).
> Compare changes, not levels, before suggesting a relationship.

## Worked examples

All numbers below are computed in [code/principles_of_effective_visualization.py](code/principles_of_effective_visualization.py); the figures come from the same file run with `--figures`.

### Example 1: the lie factor of a truncated axis

Control converts at 50 percent and treatment at 52 percent: a relative effect of $2/50 = 4$ percent.
Draw them as bars on an axis that starts at 49 percent:

- The bars have heights 1 and 3, so the visual effect is $(3 - 1)/1 = 200$ percent.
- The lie factor is $200\% / 4\% = 50$.
- With a zero baseline the bars are 50 and 52 units tall and the lie factor is exactly 1.

The same trap applies to area: drawing a value as a circle whose radius doubles when the value doubles quadruples the area, a lie factor of 3.

![A pie chart and a sorted bar chart of the same four shares, and a truncated-axis bar chart](assets/pie-vs-bar-and-truncated-axis.png)

### Example 2: lightness along a colormap

Converting each colormap's colors to perceived lightness (CIE $L^*$, 0 black to 100 white):

- viridis rises steadily from $L^* = 14.9$ to 90.9, so order in the data is order in lightness.
- gray rises from 0 to 100, also monotone.
- jet starts at 12.9, peaks at 95.9 around 64 percent of the way along (the yellow band), and falls back to 25.4; its lightness changes direction three times.

On jet, the middle of the data range looks brightest and therefore most important, and the bright yellow and cyan bands create edges that are not in the data.
Printed in grayscale, low and high values become indistinguishable.

![Perceived lightness along viridis, jet and gray](assets/colormap-lightness.png)

### Example 3: red versus green, blue versus orange

matplotlib's `tab:red` and `tab:green` have lightness 46.8 and 57.9, a gap of only 11 units, so the pair differs mostly in hue, which is exactly the dimension a red-green deficiency removes.
The Okabe-Ito blue and orange have lightness 46.0 and 70.6, a gap of 25 units, so they stay distinguishable in grayscale and for most color-vision deficiencies.
For a two-group contrast, blue versus orange is the safer default.

### Example 4: why pies hide small differences

Four shares of 23, 25, 27 and 25 percent become slice angles of 82.8, 90.0, 97.2 and 90.0 degrees.
Adjacent slices differ by 7.2 degrees, and they do not share a baseline, so the reader must compare angles at different orientations, a low-ranked task.
In the sorted bar chart the same differences are visible at a glance as bar ends on a common scale (figure above).

### Example 5: spurious relationships on dual axes

Two independent random walks with the same upward drift, 120 periods each:

- The correlation of their levels is 0.92.
- The correlation of their period-to-period changes is 0.13, within noise of zero for 119 changes (its standard error is about $1/\sqrt{119} \approx 0.09$).

Plotted on dual axes with free scales, they would look like one series tracking the other; the relationship is entirely the shared trend.

## Pitfalls

- **Choosing a chart type before the task.**
  Write down what the reader must compare, then pick the encoding that puts that comparison on a common position axis.
- **Bars that do not start at zero.**
  Length encodes magnitude; to emphasize a small difference, plot the difference or a dot plot instead.
- **Rainbow colormaps for ordered data.**
  Use viridis or cividis for sequential data and a centered diverging map for signed data.
- **Red-green contrasts.**
  Use blue-orange, add lightness differences, or use direct labels and shapes as redundant cues.
- **Too many colors.**
  Beyond about seven categories, highlight the few that matter in color and grey the rest, or facet.
- **Dual axes to show a relationship.**
  Use two aligned panels, index both series to a common base, or plot one against the other.
- **Default clutter.**
  Remove borders, heavy grids and legends you can replace with direct labels; give the chart a title that states the finding.
- **3-D and area encodings for one-dimensional data.**
  They distort the values; use position or length.

## Flashcards

#flashcards/ds/viz

What are the main components of the grammar of graphics?
?
Data, aesthetic mappings, geoms (marks), stats, scales, coordinates, facets and theme.

Rank position, area, angle, length and color saturation by decoding accuracy.
?
Position on a common scale, then length and angle (roughly tied), then area, then color saturation (Cleveland and McGill, 1984).

Why is a pie chart harder to read than a bar chart?
?
It is a stacked bar in polar coordinates: values are encoded as angles and areas without a common baseline, which people judge less accurately than positions or lengths.

When do you use a sequential, a diverging and a categorical palette?
?
Sequential for ordered magnitudes, diverging for signed deviations from a meaningful midpoint, categorical for unordered groups.

What is wrong with the jet colormap?
?
Its lightness is not monotone (it peaks in the middle), so it creates false boundaries, overemphasizes mid-range values and fails in grayscale and for color-vision deficiency.

Define Tufte's lie factor.
?
The size of the effect shown in the graphic divided by the size of the effect in the data; a faithful chart has a lie factor near 1.

A 50 versus 52 percent comparison is drawn as bars on an axis starting at 49.
What is the lie factor?
?
50: the bars show a 200 percent difference (heights 1 and 3) for a 4 percent difference in the data.

Why should bar charts start at zero while line charts need not?
?
Bars encode values by length, so cutting the baseline distorts ratios; lines encode change by slope and position, so zooming the axis does not distort what they encode.

Why are dual-axis charts dangerous?
?
Each axis scale is arbitrary, so any apparent crossing or co-movement can be manufactured, and shared trends make independent series look related.

What is a preattentive attribute and how should you use it?
?
A visual property (hue, size, orientation, intensity) seen before focused attention; use one to highlight the point of the chart and keep everything else muted.

## Connections

- Before this: [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md) and [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md).
- Next: implement these principles in [Matplotlib](05-Matplotlib-Anatomy-and-Customization.md) and [seaborn](06-Seaborn-Statistical-Visualization.md); apply them to [dashboards](08-Dashboards-and-Data-Apps.md) and [stories](09-Data-Storytelling-and-Communicating-Results.md).
- Tidy data behind the grammar: [pandas Reshaping and Tidy Data](../03-Python-Data-Stack/05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md).
- In The-Quant-Prep: [Time Series Stationarity and ARMA](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/08-Time-Series-Stationarity-and-ARMA.md) explains why trending series correlate spuriously, the statistics behind the dual-axis trap.
- In The-Distinguished-Engineer: [USE and RED methodologies](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/04-Measurement-Methodology/USE-RED-and-Systems-Performance-Methodologies.md) applies the same "show the signal that drives the decision" discipline to operational dashboards.
- Labs: [Data Visualization for Everyone](../90-Archive/05-EDA-and-Visualization/Data-Visualization-for-Everyone) and [colorbar customization notebook](../90-Archive/05-EDA-and-Visualization/MatPlotLib/04.07-Customizing-Colorbars.ipynb).

## Further reading

- Wilke, *Fundamentals of Data Visualization* (O'Reilly 2019): the best modern, practical treatment of every principle here ([clauswilke.com/dataviz](https://clauswilke.com/dataviz/)).
- Cleveland and McGill, "Graphical perception: theory, experimentation, and application to the development of graphical methods", *JASA* 79 (1984).
- Tufte, *The Visual Display of Quantitative Information*, 2nd ed., Graphics Press (2001): data-ink, chartjunk and the lie factor.
- Munzner, *Visualization Analysis and Design*, CRC Press (2014): the what-why-how framework and channel effectiveness.
- Wickham, "A layered grammar of graphics", *Journal of Computational and Graphical Statistics* 19(1) (2010); Wilkinson, *The Grammar of Graphics*, 2nd ed., Springer (2005).
- Healy, *Data Visualization: A Practical Introduction*, Princeton (2018), chapter 1 on why some charts work ([socviz.co](https://socviz.co/)).
- Crameri, Shephard and Heron, "The misuse of colour in science communication", *Nature Communications* 11 (2020).
- [matplotlib: choosing colormaps](https://matplotlib.org/stable/users/explain/colors/colormaps.html), including lightness plots of every built-in colormap.
