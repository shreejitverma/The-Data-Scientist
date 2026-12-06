---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [seaborn-statistical-visualization, principles-of-effective-visualization]
est_hours: 3
sources: [Shneiderman - The eyes have it a task by data type taxonomy for information visualizations - IEEE Symposium on Visual Languages 1996, Satyanarayan Moritz Wongsuphasawat and Heer - Vega-Lite a grammar of interactive graphics - IEEE TVCG 2017, VanderPlas et al - Altair interactive statistical visualizations for Python - Journal of Open Source Software 2018, Heer and Shneiderman - Interactive dynamics for visual analysis - Communications of the ACM 2012, https://plotly.com/python/plotly-express/, https://altair-viz.github.io/, https://altair-viz.github.io/user_guide/large_datasets.html]
---

# Interactive Visualization with Plotly and Altair

Interactive charts let the reader ask their own follow-up questions: hover for details, zoom into a dense region, brush one view to filter another.
That power has costs (data shipped to a browser, a chart that cannot be printed, a message the reader may never find), so the skill is knowing when interaction earns its place and which tool expresses it cleanly.

## TL;DR

- Interaction pays off when the reader must explore: many points with details on demand, linked views, zooming into dense regions, or filtering many categories; a single finding for a decision is better as a static chart.
- Plotly (via `plotly.express`) gives one-line interactive charts with hover, zoom and facets, and is the engine behind Dash apps.
- Altair is a declarative grammar on top of Vega-Lite: encode columns to channels, then add selections (`selection_interval`, `selection_point`) that filter or highlight linked views.
- Browser charts ship their data as JSON: about 39 bytes per $(x, y)$ point at full precision, so a million points is about 37 MB; Altair refuses more than 5,000 inline rows by default for this reason.
- For big data, aggregate before plotting (bin, sample, or render server-side): binning a million points into a $200 \times 200$ grid shrinks the payload 283-fold.
- Shneiderman's mantra is the design rule: overview first, zoom and filter, then details on demand.

## Learning objectives

- Decide whether a given chart should be interactive, and justify the choice.
- Write a Plotly Express chart with hover, facets and a trendline, and export it as HTML.
- Write an Altair chart with typed encodings, a brush selection and a linked filtered view.
- Explain how Vega-Lite specifications work and why the grammar makes linked selections easy.
- Estimate the data payload of a browser chart and choose a strategy for large data.
- Export interactive charts to static images for reports, and keep them accessible.

## Core concepts

### When interactivity helps

Ben Shneiderman's visual information-seeking mantra, "overview first, zoom and filter, then details-on-demand", names the three things interaction adds to a static chart.

| Interaction | What it adds | Example |
| :--- | :--- | :--- |
| Details on demand (hover, tooltip) | Identify individual marks without labeling all of them | Which customer is that outlier? |
| Zoom and pan | Resolve dense regions without a second chart | A 5-year daily series with a spike in one week |
| Filter (dropdown, slider, legend click) | Focus on a subset without building one chart per subset | Show only one of 40 product lines |
| Linked brushing | Select in one view, see the selection in another | Brush a date range, see the category mix change |
| Animation | Show change over a third variable | GDP versus life expectancy over decades |

Interaction does not help when:

- The chart carries one message for a decision: the reader should not have to hover to find it.
- The output is printed, pasted into slides or emailed as a PDF.
- The audience will not interact; most readers of a report look once and move on.
- The information is only in tooltips, which keyboard, screen-reader and print users cannot reach.

```mermaid
flowchart TD
    A[Who reads this chart, and what must they do?] --> B{One finding to act on?}
    B -- yes --> C[Static chart with an action title]
    B -- no --> D{Readers will explore on their own?}
    D -- no --> C
    D -- yes --> E{More than about 100,000 marks?}
    E -- yes --> F[Aggregate or render server-side, then interactive]
    E -- no --> G{Linked views or selections needed?}
    G -- yes --> H[Altair selections, or a Dash or Panel app]
    G -- no --> I[Plotly Express with hover, zoom and facets]
```

### Plotly and Plotly Express

Plotly figures are JSON documents (data traces plus a layout) rendered by the plotly.js library in the browser.
`plotly.express` builds a whole figure from a tidy DataFrame in one call, with the same column-to-role mapping as seaborn.

The snippet below is not executed here; plotly is not installed in this vault's environment.

```python
import plotly.express as px

fig = px.scatter(
    df, x="total_bill", y="tip",
    color="time", facet_col="day",          # semantic roles, like seaborn's hue and col
    hover_data=["size", "party_id"],        # details on demand
    trendline="ols",                        # needs statsmodels
    labels={"total_bill": "Total bill ($)", "tip": "Tip ($)"},
)
fig.update_layout(title="Tips rise about 13 cents per extra dollar of bill")
fig.write_html("tips.html", include_plotlyjs="cdn")   # a small file that loads plotly.js from a CDN
fig.write_image("tips.png", scale=2)                    # static export; needs the kaleido package
```

Useful facts:

- `px` covers scatter, line, bar, histogram, box, violin, ECDF, density heatmap and contour, scatter matrix, treemap, sunburst, maps and more; `animation_frame=` adds a time slider.
- For full control, `plotly.graph_objects` builds traces one by one (`go.Figure(go.Scatter(...))`), and every `px` figure can be edited with `fig.update_traces` and `fig.update_layout`.
- Large scatter plots should use WebGL (`render_mode="webgl"` or `go.Scattergl`), which draws many more points smoothly than SVG.
- `pd.options.plotting.backend = "plotly"` makes `df.plot(...)` return Plotly figures.
- Plotly figures are the building blocks of Dash apps (see [Dashboards and Data Apps](08-Dashboards-and-Data-Apps.md)).

### Altair and the Vega-Lite grammar

Altair is a Python API that writes Vega-Lite specifications: JSON documents that declare data, a mark, encodings and parameters, which the Vega-Lite compiler turns into an interactive chart.
You describe what the chart is; the renderer decides how to draw it.
Every encoding is typed: `Q` quantitative, `O` ordinal, `N` nominal, `T` temporal, which drives the default scale, axis and legend.

The snippet below is not executed here; altair is not installed in this vault's environment.

```python
import altair as alt

brush = alt.selection_interval(encodings=["x"])          # drag to select an x range

points = (
    alt.Chart(df).mark_point()
    .encode(
        x="total_bill:Q", y="tip:Q",
        color=alt.condition(brush, "time:N", alt.value("lightgray")),
        tooltip=["day:N", "size:Q", "tip:Q"],
    )
    .add_params(brush)
)
bars = (
    alt.Chart(df).mark_bar()
    .encode(x="count():Q", y="day:N")
    .transform_filter(brush)                             # bars show only the brushed bills
)
chart = points & bars                                    # vertical concatenation
chart.save("tips.html")
```

The grammar makes interaction compositional: a selection is a parameter, and any encoding, filter or other chart can refer to it.
That is why linked brushing, which takes callbacks and state in imperative libraries, is three lines in Altair.
Compound charts use operators: `|` for side by side, `&` for stacked, `+` for layered, and `.facet()` or `.repeat()` for small multiples.

> [!warning] The 5,000-row limit
> Altair embeds the data inside the specification, so by default it raises `MaxRowsError` for more than 5,000 rows.
> Do not just call `alt.data_transformers.disable_max_rows()`: aggregate first, pass data by URL, or enable the `"vegafusion"` data transformer, which moves aggregation out of the browser.
> See the [Altair large datasets guide](https://altair-viz.github.io/user_guide/large_datasets.html).

### Choosing a library

| Library | Model | Strengths | Watch out for |
| :--- | :--- | :--- | :--- |
| Plotly Express | High-level calls producing JSON figures | Fastest path to hover, zoom, facets and maps; Dash integration | Large HTML files with embedded data; styling via many layout keys |
| Altair | Declarative grammar (Vega-Lite) | Linked selections, consistent grammar, small concise code | Row limit and in-browser aggregation; fewer chart types |
| Bokeh | Python objects plus a server | Streaming data, custom widgets, server callbacks | More code for standard charts |
| HoloViews and hvPlot | High-level API over Bokeh and Matplotlib | `df.hvplot()` one-liners; with Datashader, millions of points | Another abstraction layer |
| Matplotlib and seaborn | Static images | Print, papers, full control | Interaction limited to notebook widgets |

### Large data in the browser

An interactive chart sends its data to the reader's browser, so payload size and rendering speed matter:

- Each full-precision float in JSON takes about 19 characters, so a scatter point costs about 39 bytes.
- Rounding to the precision you can see on screen cuts that by about two-thirds; binary encodings cut it further.
- Beyond a few hundred thousand marks, both the download and the drawing get slow, even with WebGL.

Strategies, from simplest:

1. **Aggregate** server-side: 2-D bins, a density heatmap, or summary lines instead of raw points.
2. **Sample** for the overview, and fetch raw rows on zoom (details on demand).
3. **Pass data by URL** rather than inline, so the page and the data load separately and can be cached.
4. **Render server-side** with Datashader (images of millions of points) or move transforms out of the browser with VegaFusion.

The overplotting arguments of [Bivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) apply too: a million points are unreadable as individual marks anyway.

### Static exports and accessibility

- Always keep a static version (PNG or SVG) for reports, slides and print: `fig.write_image` in Plotly (needs kaleido), `chart.save("chart.png")` in Altair (needs vl-convert).
- Put the main message in the title and annotations, never only in a tooltip.
- Use colorblind-safe palettes and redundant encodings, as in [Principles](04-Principles-of-Effective-Visualization.md).
- Self-contained HTML files embed plotly.js (several MB); use the CDN option for sharing, the embedded option for offline use.

## Worked examples

All numbers below are computed in [code/interactive_visualization_plotly_and_altair.py](code/interactive_visualization_plotly_and_altair.py) with NumPy, pandas and the standard `json` module, so they do not depend on plotly or altair being installed.

### Example 1: how heavy is a browser chart?

Serializing $(x, y)$ points to compact JSON:

| Points | Full-precision JSON | Rounded to 3 decimals | Binary float32 |
| ---: | ---: | ---: | ---: |
| 1,000 | 38 KB | 13 KB | 8 KB |
| 100,000 | 3,830 KB (3.7 MB) | 1,248 KB | 781 KB |
| 1,000,000 | 38,298 KB (37.4 MB) | 12.2 MB | 7.6 MB |

Full precision costs 39.2 bytes per point.
A million-point interactive scatter means downloading tens of megabytes before anything renders, which is why tools cap inline data or switch to aggregation.

### Example 2: what an Altair chart compiles to

The Vega-Lite specification for a 5,000-row scatter with color, tooltip and a brush is an ordinary JSON object with `data`, `mark`, `encoding` (`x`, `y`, `color`, `tooltip`) and `params` (the brush).
With the 5,000 rows inline (rounded to 3 decimals) it is 170 KB; with the data referenced by URL it is 0.37 KB.
The chart is the small part; the data is what you pay for.

### Example 3: aggregate before plotting

Binning 1,000,000 points into a $200 \times 200$ grid (40,000 cells):

- Only 14,117 cells are non-empty, and all points fall inside the grid.
- Sending the non-empty cells as (row, column, count) triples takes 135 KB, against 37.4 MB for the raw points: 283 times smaller.
- The binned heatmap also shows density, which a million overlapping points cannot.

## Pitfalls

- **Interactivity as decoration.**
  If the reader must hover to find the point, the chart has failed; state the finding in the title and annotate it.
- **Shipping raw big data to the browser.**
  Aggregate, sample or pass data by URL; check the size of the saved HTML file.
- **Disabling Altair's row limit by reflex.**
  The limit is a warning about payload; aggregate or use VegaFusion instead.
- **Untyped Altair encodings.**
  Always add `:Q`, `:N`, `:O` or `:T`; a numeric code treated as quantitative (or a date as nominal) gives the wrong scale.
- **No static fallback.**
  Reports and slides need images; export them with the same code so they match the interactive version.
- **Tooltip-only information.**
  Keyboard, screen-reader and print users never see it; put essential information on the chart.
- **Huge self-contained HTML files.**
  Embedding plotly.js in every file adds several MB; use the CDN option when the reader is online.

## Flashcards

#flashcards/ds/viz

State Shneiderman's visual information-seeking mantra.
?
Overview first, zoom and filter, then details on demand.

When is an interactive chart the wrong choice?
?
When the chart carries one message for a decision, will be printed or put in slides, or the audience will not interact; then a static chart with an action title is better.

What does Altair compile a chart into?
?
A Vega-Lite JSON specification (data, mark, encodings, parameters) that the Vega-Lite compiler renders in the browser.

What do the suffixes Q, N, O and T mean in Altair encodings?
?
Quantitative, nominal, ordinal and temporal; the type drives the default scale, axis and legend.

How do you build linked brushing in Altair?
?
Create a selection with `alt.selection_interval()`, attach it with `.add_params(brush)`, and use it in another chart via `alt.condition(brush, ...)` or `.transform_filter(brush)`.

Why does Altair refuse more than 5,000 rows by default?
?
It embeds the data in the chart specification sent to the browser, so large data makes huge, slow pages; aggregate, pass data by URL or use VegaFusion.

About how many bytes does one full-precision (x, y) point cost in JSON?
?
About 39 bytes, so a million points is about 37 MB of JSON.

What are three strategies for interactive charts of millions of points?
?
Aggregate server-side (2-D bins or density), sample with details fetched on demand, or render server-side with Datashader or VegaFusion.

How do you export a Plotly figure to a static image?
?
`fig.write_image("chart.png")`, which requires the kaleido package; `fig.write_html` produces the interactive version.

## Connections

- Before this: [Seaborn Statistical Visualization](06-Seaborn-Statistical-Visualization.md) and [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md).
- Next: [Dashboards and Data Apps](08-Dashboards-and-Data-Apps.md), which builds apps from these charts, and [Data Storytelling](09-Data-Storytelling-and-Communicating-Results.md), which decides what the chart should say.
- Large data: [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md) for fast server-side aggregation before plotting, and [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) for overplotting.
- In The-Distinguished-Engineer: [API Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/20-API-Engineering) for serving aggregated chart data through an API instead of embedding it in pages.
- In The-Data-Engineer: [warehouse aggregation](https://github.com/shreejitverma/The-Data-Engineer) for pushing the binning and filtering into SQL.
- Labs: [Plotly notebooks](../90-Archive/05-EDA-and-Visualization/Data-Visualization/Plotly) (scatter, bar, color scales, sunburst, Sankey) in the Data Visualization archive.

## Further reading

- Shneiderman, "The eyes have it: a task by data type taxonomy for information visualizations", IEEE Symposium on Visual Languages (1996): the mantra and the task taxonomy.
- Heer and Shneiderman, "Interactive dynamics for visual analysis", *Communications of the ACM* 55(4) (2012): a taxonomy of interactions for analysis.
- Satyanarayan, Moritz, Wongsuphasawat and Heer, "Vega-Lite: a grammar of interactive graphics", *IEEE TVCG* 23(1) (2017): the grammar behind Altair, including selections.
- VanderPlas et al., "Altair: interactive statistical visualizations for Python", *Journal of Open Source Software* 3(32) (2018).
- [Plotly Express documentation](https://plotly.com/python/plotly-express/) and [Altair documentation](https://altair-viz.github.io/), especially the interactive charts and large datasets sections.
