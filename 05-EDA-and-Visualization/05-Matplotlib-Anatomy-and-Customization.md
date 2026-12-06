---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [numpy-arrays-broadcasting-and-vectorization, principles-of-effective-visualization]
est_hours: 3
sources: [Hunter - Matplotlib a 2D graphics environment - Computing in Science and Engineering 2007, VanderPlas - Python Data Science Handbook ch 4 - O'Reilly 2016, Rougier Droettboom and Bourne - Ten simple rules for better figures - PLOS Computational Biology 2014, https://matplotlib.org/stable/users/explain/quick_start.html, https://matplotlib.org/stable/users/explain/axes/arranging_axes.html]
---

# Matplotlib Anatomy and Customization

Matplotlib is the drawing engine underneath most of the Python plotting stack: pandas `.plot`, seaborn and many domain libraries all hand it a Figure and some Axes.
Knowing its object model turns "how do I move that legend" from a search query into a one-line method call.

## TL;DR

- A **Figure** is the canvas; it holds one or more **Axes**, each a plotting area with its own data coordinates, two **Axis** objects with ticks, spines, a title and the drawn marks.
- Everything visible is an **Artist**; `ax.plot` returns `Line2D` objects you can keep and modify, and `ax.scatter` returns one `PathCollection` for all the points.
- Use the object-oriented interface (`fig, ax = plt.subplots()` then `ax.set(...)`) in anything you keep; `plt.*` calls act on an implicit "current" Axes and bite when there is more than one figure.
- Lay out panels with `plt.subplots`, `plt.subplot_mosaic` or `GridSpec`, and let `layout="constrained"` avoid overlapping labels.
- Size in inches times dots per inch gives pixels: the default $6.4 \times 4.8$ inches at 100 dpi is $640 \times 480$ pixels; a 3.5-inch journal column at 300 dpi is 1,050 pixels wide.
- Save vector (PDF, SVG) for print and few marks, PNG for the web and for dense plots; rasterize dense layers inside a vector file to keep it small.

## Learning objectives

- Name the parts of a Matplotlib figure and the Artist class behind each.
- Write plots with the object-oriented interface and explain the pyplot state machine's pitfalls.
- Build multi-panel layouts with shared axes, mosaics and grid specs.
- Annotate charts in data, axes and figure coordinates using transforms.
- Customize ticks, scales, formatters, colors and styles globally and locally.
- Export figures at the right size, resolution and format for print, slides and the web.

## Core concepts

### The object model

![The anatomy of a Matplotlib figure: Figure, Axes, Axis, ticks, spines, legend and annotation](assets/matplotlib-anatomy.png)

```mermaid
flowchart TD
    F[Figure: the canvas, size in inches, dpi] --> A1[Axes: a plotting area with data limits]
    F --> A2[Axes ...]
    F --> ST[suptitle, figure legend]
    A1 --> X[XAxis and YAxis: ticks, tick labels, axis labels]
    A1 --> S[Spines: the four border lines]
    A1 --> L[Line2D from plot]
    A1 --> C[PathCollection from scatter]
    A1 --> P[Rectangles from bar and hist]
    A1 --> T[Text: title, annotations]
    A1 --> LG[Legend]
```

Every box is an **Artist**, an object that knows how to draw itself.
Containers (Figure, Axes, Axis) hold other Artists; primitives (`Line2D`, `Rectangle`, `Text`, `PathCollection`, `AxesImage`) are the marks.
Plotting methods return the primitives they create, which is how you change one line later:

```python
fig, ax = plt.subplots()
(line,) = ax.plot(x, y)  # a list with one Line2D
line.set(color="0.5", lw=1)  # recolor just this line
```

> [!tip] Intuition
> "Axes" is not the plural of "axis".
> An Axes is one chart panel; it owns two Axis objects (x and y).
> Almost every customization you want is a method on the Axes (`ax.set_xlim`, `ax.legend`, `ax.annotate`) or on one of its Axis objects (`ax.xaxis.set_major_formatter`).

### Two interfaces: pyplot and object-oriented

| | pyplot (implicit) | Object-oriented (explicit) |
| :--- | :--- | :--- |
| Style | `plt.plot(x, y); plt.title("t")` | `fig, ax = plt.subplots(); ax.plot(x, y); ax.set_title("t")` |
| Target | The "current" Figure and Axes | The objects you hold |
| Good for | Quick one-off looks in a notebook | Anything with more than one panel, functions, reusable code |
| Risk | A call lands on the wrong figure | More typing |

The pyplot interface keeps hidden state: `plt.title` applies to whatever `plt.gca()` returns, which is the most recently created or activated Axes.
In a loop or a function that creates several figures, that is easy to get wrong (Example 6).

Write plotting functions that accept an Axes and return it, the convention pandas and seaborn follow:

```python
def plot_churn(df, ax=None):
    ax = ax or plt.gca()
    ax.plot(df["month"], df["churn"], color="#0072B2")
    ax.set(xlabel="month", ylabel="churn rate")
    return ax
```

### Layouts

| Need | Tool |
| :--- | :--- |
| A regular grid | `fig, axes = plt.subplots(2, 3, sharex=True, sharey="row")` |
| Panels of different sizes, by picture | `fig, axd = plt.subplot_mosaic("AAB;CCB")` returns a dict of Axes |
| Fine control of ratios and spans | `gs = fig.add_gridspec(2, 3, width_ratios=[2, 1, 1]); fig.add_subplot(gs[0, :2])` |
| An inset | `ax.inset_axes([0.6, 0.6, 0.35, 0.35])` |
| Two different y-scales | `ax.twinx()`, but see the dual-axis warning in [Principles](04-Principles-of-Effective-Visualization.md) |
| No overlapping labels | `plt.subplots(layout="constrained")`, preferred over `fig.tight_layout()` |

Shared axes (`sharex`, `sharey`) are not cosmetic: they make panels comparable, which is the point of small multiples.

### Coordinates and transforms

Matplotlib draws in display pixels but lets you place things in four coordinate systems:

| System | Transform | $(0, 0)$ is | Use for |
| :--- | :--- | :--- | :--- |
| Data | `ax.transData` | The data origin | Points, lines, annotations tied to values |
| Axes | `ax.transAxes` | Bottom-left of the Axes, $(1, 1)$ top-right | Labels that stay put when limits change |
| Figure | `fig.transFigure` | Bottom-left of the Figure | Figure-wide text, logos |
| Blended | `ax.get_xaxis_transform()` | x in data, y in axes | A label at a date, pinned to the top of the panel |

```python
ax.annotate(
    "launch",
    xy=(launch_date, 1.0),
    xycoords=ax.get_xaxis_transform(),
    xytext=(0, 4),
    textcoords="offset points",
    ha="center",
)
ax.axvspan(start, end, color="0.9", zorder=0)  # shade a period behind the data
ax.text(0.02, 0.95, "n = 4,812", transform=ax.transAxes, va="top")
```

### Scales, ticks and formatters

- Scales: `ax.set_yscale("log")` for multiplicative data; `"symlog"` when values cross zero; `"logit"` for probabilities near 0 and 1.
- Locators decide where ticks go (`MaxNLocator(5)`, `MultipleLocator(10)`); formatters decide how they read (`PercentFormatter(1.0)`, `StrMethodFormatter("{x:,.0f}")`, `FuncFormatter`).
- Dates: `matplotlib.dates.ConciseDateFormatter` with an `AutoDateLocator` gives compact, non-redundant date labels.

```python
from matplotlib.ticker import PercentFormatter

ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))  # 0.25 -> 25%
```

### Styles and global settings

Defaults live in `matplotlib.rcParams`, a dict of several hundred keys, loaded from a `matplotlibrc` file.
Change them at three scopes:

| Scope | How |
| :--- | :--- |
| One artist | Keyword arguments: `ax.plot(x, y, lw=1, color="0.4")` |
| A block of code | `with plt.style.context("seaborn-v0_8-whitegrid"):` or `with plt.rc_context({"font.size": 9}):` |
| A whole project | A style file (`project.mplstyle`) loaded with `plt.style.use("./project.mplstyle")` |

A project style file is the cleanest way to give every figure in a report the same fonts, colors and spines; this one, saved as `project.mplstyle`, loads as shown above:

```text
figure.figsize: 6, 3.5
figure.dpi: 110
axes.spines.top: False
axes.spines.right: False
axes.prop_cycle: cycler(color=["0072B2", "E69F00", "009E73", "CC79A7", "56B4E9", "D55E00"])
axes.grid: True
grid.alpha: 0.3
font.size: 10
savefig.bbox: tight
```

### Saving for print, slides and the web

Pixels equal inches times dpi.
Choose the physical size first (the space the figure will occupy), then the dpi for the medium; never scale a saved image up or down afterward, because the fonts scale with it.

| Destination | Format | Size and resolution |
| :--- | :--- | :--- |
| Journal or printed report | PDF or SVG (vector); PNG at 300 dpi if raster | Column width, often about 3.5 in single or 7 in double |
| Slides | PNG at 150 to 200 dpi, or SVG | Fill the slide area; fonts at least 14 pt at final size |
| Web page or notebook | PNG at 100 to 150 dpi (2x for high-density screens), SVG for line art | Width of the content column |
| Dense scatter (100,000+ points) | PNG, or a vector file with `rasterized=True` on the dense layer | As above |

Other export settings worth knowing:

- `bbox_inches="tight"` trims white space but changes the final size; set it in the style file so it is consistent.
- `rcParams["pdf.fonttype"] = 42` embeds TrueType fonts so text stays editable in vector editors.
- `fig.savefig(..., transparent=True)` for slides with colored backgrounds.
- Close figures you no longer need (`plt.close(fig)`); Matplotlib warns once more than 20 pyplot figures are open (`figure.max_open_warning`), and each one holds memory.

> [!example] In code
> [code/matplotlib_anatomy_and_customization.py](code/matplotlib_anatomy_and_customization.py) measures every number in the next section.

## Worked examples

All numbers below are computed in [code/matplotlib_anatomy_and_customization.py](code/matplotlib_anatomy_and_customization.py); the anatomy figure above comes from the same file run with `--figures`.

### Example 1: inches, dpi and pixels

- The default figure is $6.4 \times 4.8$ inches at 100 dpi, so it saves as a $640 \times 480$ pixel PNG.
- A figure made for one journal column, $3.5 \times 2.5$ inches, saved at 300 dpi is $1050 \times 750$ pixels.

Because fonts are specified in points (1/72 inch), a 10-point label is the same physical size in both; it is the figure size, not the dpi, that decides how big text looks relative to the chart.

### Example 2: the Artist tree

A Figure with two Axes, two lines drawn on the first and a scatter on the second:

- `fig.axes` has 2 entries; `ax.plot` with two x-y pairs returns 2 `Line2D` objects.
- The first Axes' children include `Line2D`, `Rectangle` (the background patch), `Spine`, `Text` (title and labels), `XAxis` and `YAxis`.
- The scatter adds exactly one `PathCollection` to the second Axes, however many points it draws, which is why scatter is efficient and why you style all its points at once (or pass arrays for per-point color and size).

### Example 3: transforms

On a $4 \times 3$ inch figure at 100 dpi ($400 \times 300$ pixels) the default Axes occupies the figure-fraction box starting at $(0.125, 0.11)$ with width 0.775 and height 0.77.
With limits $x \in [0, 10]$ and $y \in [0, 100]$:

- The data point $(5, 50)$, the center of the Axes, maps to display pixel $(205.0, 148.5)$.
- The inverse transform recovers $(5, 50)$ exactly.
- Axes coordinate $(0, 0)$ maps to pixel $(50, 33)$, the bottom-left corner of the plotting area.

This is what `xycoords="data"`, `"axes fraction"` and `"figure fraction"` in `annotate` select.

### Example 4: raster versus vector file size

The same scatter plot saved as PNG and SVG at 150 dpi:

| Points | PNG | SVG | SVG, scatter rasterized |
| :--- | ---: | ---: | ---: |
| 100 | 9 KB | 18 KB | 13 KB |
| 100,000 | 31 KB | about 10 MB (10,399 KB) | 31 KB |

Going from 100 to 100,000 points grows the SVG 564-fold (one vector path per point) but the PNG only 3.2-fold (the pixel grid is fixed).
`rasterized=True` on the scatter keeps text and axes as crisp vectors while storing the dense layer as an image, bringing the file back to 31 KB.

### Example 5: a mosaic layout

`plt.subplot_mosaic("AAB;CCB", layout="constrained")` returns a dict with keys `A`, `B` and `C`.
Panel A spans two of the three columns, so it is exactly 2.00 times as wide as B; panel B spans both rows, so it is 2.23 times as tall as A (more than 2 because it also absorbs the gap between the rows).

### Example 6: styles and the state machine

- Inside `with plt.style.context("ggplot"):` the Axes background is `#E5E5E5`; after the block it is back to `white`.
  Context managers keep style changes local.
- After creating `fig1` and then `fig2`, a bare `plt.title("...")` titles `fig2`, the current figure, and leaves `fig1` untouched.
  In a loop that builds several figures, that is how titles end up on the wrong chart; use `ax.set_title`.

## Pitfalls

- **Mixing pyplot and object-oriented calls.**
  Pick the explicit interface for anything you keep, and pass Axes into plotting functions.
- **Scaling images after saving.**
  Set the figure size to its final physical size and choose dpi for the medium; rescaling an image changes font sizes unpredictably.
- **Overlapping labels in multi-panel figures.**
  Use `layout="constrained"`; reach for manual `subplots_adjust` only when you need exact positions.
- **Unshared axes in small multiples.**
  Panels with independent limits invite wrong comparisons; use `sharex` and `sharey`, or say clearly that scales differ.
- **Huge vector files.**
  Rasterize dense layers or save PNG; a 10 MB SVG can freeze a browser or a slide deck.
- **Restyling every chart by hand.**
  Put fonts, colors and spines in a project style file, so every figure is consistent and one edit restyles them all.
- **Leaking figures in loops.**
  Call `plt.close(fig)` after saving; long notebooks and batch scripts otherwise accumulate memory.
- **Default color cycle for categorical data that matters.**
  Set an explicit, colorblind-safe palette (Okabe-Ito) in the style file.

## Flashcards

#flashcards/ds/viz

What is the difference between an Axes and an Axis in Matplotlib?
?
An Axes is one plotting panel with its own data coordinates; it contains two Axis objects (x and y) that manage ticks, tick labels and the axis label.

What is an Artist?
?
Any object that can draw itself on the canvas; containers (Figure, Axes, Axis) hold other Artists and primitives (Line2D, Text, Rectangle, PathCollection) are the marks.

Why prefer the object-oriented interface over pyplot calls?
?
pyplot acts on the implicit current Axes, so with several figures a call can land on the wrong one; holding `fig` and `ax` makes the target explicit.

How many pixels is a 3.5 by 2.5 inch figure saved at 300 dpi?
?
1,050 by 750 pixels, because pixels equal inches times dots per inch.

When should you save SVG or PDF rather than PNG?
?
For print and line art with few marks, where vector output stays sharp at any size; dense scatter plots should be PNG or rasterized inside the vector file.

What does `rasterized=True` do?
?
It stores that one artist as an image inside an otherwise vector file, keeping text and axes crisp while the file stays small (10 MB down to 31 KB for 100,000 points).

Name the four coordinate systems you can annotate in.
?
Data (`transData`), axes fraction (`transAxes`), figure fraction (`transFigure`), and blended systems such as x in data and y in axes.

How do you change Matplotlib styling for one block of code only?
?
`with plt.style.context(...)` or `with plt.rc_context({...})`; settings revert when the block exits.

What does `plt.subplot_mosaic("AAB;CCB")` produce?
?
A Figure and a dict of three Axes: A spanning the first two columns of row 1, C spanning the first two columns of row 2, and B spanning the third column of both rows.

## Connections

- Before this: [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md) and [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md).
- Next: [Seaborn Statistical Visualization](06-Seaborn-Statistical-Visualization.md), which builds Matplotlib figures from tidy data, and [Interactive Visualization](07-Interactive-Visualization-Plotly-and-Altair.md).
- Uses: every figure in this vault is drawn with Matplotlib; the [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) example shows the `--figures` pattern.
- In The-Distinguished-Engineer: [Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) for context managers, the object model and the language features Matplotlib's API relies on.
- Labs: [Python Data Science Handbook Matplotlib notebooks](../90-Archive/05-EDA-and-Visualization/MatPlotLib) (subplots, text and annotation, ticks, stylesheets), [Introduction to Data Visualization with Matplotlib](../90-Archive/05-EDA-and-Visualization/Introduction-to-Data-Visualization-with-Matplotlib) and [Data Visualization with Matplotlib scripts](../90-Archive/05-EDA-and-Visualization/Data-Visualization-with-Matplotlib).

## Further reading

- [Matplotlib quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html), including the "parts of a figure" diagram and the two interfaces.
- [Arranging multiple Axes in a Figure](https://matplotlib.org/stable/users/explain/axes/arranging_axes.html): subplots, mosaics, GridSpec and constrained layout.
- VanderPlas, *Python Data Science Handbook* (O'Reilly 2016), chapter 4 "Visualization with Matplotlib": the notebooks in the lab folder above.
- Rougier, Droettboom and Bourne, "Ten simple rules for better figures", *PLOS Computational Biology* 10(9) (2014): practical rules with Matplotlib code.
- Hunter, "Matplotlib: a 2D graphics environment", *Computing in Science and Engineering* 9(3) (2007): the design and history.
