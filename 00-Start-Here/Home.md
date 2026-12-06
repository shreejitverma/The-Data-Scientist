---
type: moc
status: solid
sources: []
cssclasses: [wide-page]
---

# The Data Scientist

A complete, runnable curriculum for data science: from wrangling and statistics to experimentation, machine learning, deep learning and production.
Every note teaches one topic to the depth an interviewer or a senior colleague would expect, and every number in it is computed by code that lives next to it.

> [!tip] New here?
> Read [How to Use This Vault](How-To-Use-This-Vault.md), pick a route in [Learning Paths](Learning-Paths.md), and install the plugins with [Obsidian Setup](Obsidian-Setup.md).
> Open [the visual map](Data-Science-Map.canvas) for the whole syllabus on one canvas.

## The syllabus

```mermaid
flowchart LR
    F[01 Foundations] --> P[03 Python stack] --> W[04 Wrangling] --> E[05 EDA and viz]
    M[02 Math] --> S[06 Statistics]
    E --> S --> X[07 Experimentation and causal inference]
    S --> ML[08 ML foundations] --> SUP[09 Supervised] --> DL[11 Deep learning]
    ML --> UN[10 Unsupervised]
    DL --> NLP[12 NLP]
    DL --> CV[13 Computer vision]
    SUP --> TS[14 Forecasting]
    SUP --> AD[15 Applied domains]
    X --> PA[16 Product analytics]
    SUP --> OPS[17 ML in production]
    OPS --> INT[18 Interviews]
    PA --> INT
    INT --> PR[19 Projects]
```

<!-- vault:catalog:start -->
| Section | Notes | Solid | Hours |
| :-- | --: | --: | --: |
| [01-Foundations-and-Workflow](../01-Foundations-and-Workflow/README.md) | 6 | 6 | 14 |
| [02-Math-for-Data-Science](../02-Math-for-Data-Science/README.md) | 4 | 4 | 14 |
| [03-Python-Data-Stack](../03-Python-Data-Stack/README.md) | 10 | 10 | 35 |
| [04-Data-Acquisition-and-Wrangling](../04-Data-Acquisition-and-Wrangling/README.md) | 10 | 10 | 32 |
| [05-EDA-and-Visualization](../05-EDA-and-Visualization/README.md) | 9 | 9 | 29 |
| [06-Statistics-for-Data-Science](../06-Statistics-for-Data-Science/README.md) | 13 | 13 | 57 |
| [07-Experimentation-and-Causal-Inference](../07-Experimentation-and-Causal-Inference/README.md) | 13 | 13 | 50 |
| [08-Machine-Learning-Foundations](../08-Machine-Learning-Foundations/README.md) | 14 | 14 | 51 |
| [09-Supervised-Learning](../09-Supervised-Learning/README.md) | 10 | 10 | 33 |
| [10-Unsupervised-Learning](../10-Unsupervised-Learning/README.md) | 10 | 10 | 29.5 |
| [11-Deep-Learning](../11-Deep-Learning/README.md) | 12 | 12 | 48 |
| [12-Natural-Language-Processing](../12-Natural-Language-Processing/README.md) | 8 | 8 | 27 |
| [13-Computer-Vision](../13-Computer-Vision/README.md) | 6 | 6 | 21 |
| [14-Time-Series-and-Forecasting](../14-Time-Series-and-Forecasting/README.md) | 8 | 8 | 30 |
| [15-Applied-Domains](../15-Applied-Domains/README.md) | 8 | 8 | 38 |
| [16-Product-Analytics](../16-Product-Analytics/README.md) | 4 | 4 | 13 |
| [17-ML-in-Production](../17-ML-in-Production/README.md) | 7 | 7 | 24 |
| [18-Interview-Playbook](../18-Interview-Playbook/README.md) | 7 | 7 | 32 |
| [19-Projects-and-Case-Studies](../19-Projects-and-Case-Studies/README.md) | 5 | 5 | 16 |
| [20-Resources](../20-Resources/README.md) | 7 | 7 | 0 |
<!-- vault:catalog:end -->

Supporting material: [Resources](../20-Resources/README.md), [Note Conventions](Note-Conventions.md), [Vault Map](Vault-Map.md) (what lives in the sibling vaults), and the [course archive](../90-Archive/README.md) of notebooks and datasets used as labs.

## Dashboard

The blocks below are live in Obsidian with the Dataview and Tasks plugins; on GitHub they show as code.

### Next up on your path

```tasks
not done
path includes 00-Start-Here/Learning-Paths
limit 8
short mode
```

### Progress by section

```dataview
TABLE WITHOUT ID
  link(file.folder + "/README", file.folder) AS Section,
  length(rows) AS Notes,
  length(filter(rows, (r) => r.status = "solid" OR r.status = "canonical")) AS Solid,
  sum(rows.est_hours) AS Hours
FROM "01-Foundations-and-Workflow" OR "02-Math-for-Data-Science" OR "03-Python-Data-Stack" OR "04-Data-Acquisition-and-Wrangling" OR "05-EDA-and-Visualization" OR "06-Statistics-for-Data-Science" OR "07-Experimentation-and-Causal-Inference" OR "08-Machine-Learning-Foundations" OR "09-Supervised-Learning" OR "10-Unsupervised-Learning" OR "11-Deep-Learning" OR "12-Natural-Language-Processing" OR "13-Computer-Vision" OR "14-Time-Series-and-Forecasting" OR "15-Applied-Domains" OR "16-Product-Analytics" OR "17-ML-in-Production" OR "18-Interview-Playbook" OR "19-Projects-and-Case-Studies"
WHERE type = "concept" OR type = "problem-set" OR type = "case-study"
GROUP BY file.folder
SORT file.folder ASC
```

### Foundation notes to read first

```dataview
TABLE WITHOUT ID file.link AS Note, est_hours AS Hours, track AS Tracks
WHERE level = "foundation" AND (type = "concept" OR type = "case-study")
SORT file.folder ASC, file.name ASC
```

### Study streak

Log study sessions with the daily note template (see [Obsidian Setup](Obsidian-Setup.md)); each log's `minutes` property feeds this heatmap.

```dataviewjs
const calendarData = { year: Number(moment().format("YYYY")), colors: { green: ["#c6e48b", "#7bc96f", "#49af5d", "#2e8840", "#196127"] }, entries: [] };
for (const page of dv.pages('"Study-Log"').where(p => p.minutes)) {
  calendarData.entries.push({ date: page.file.name, intensity: page.minutes, content: "", color: "green" });
}
renderHeatmapCalendar(this.container, calendarData);
```

### Recently edited

```dataview
TABLE WITHOUT ID file.link AS Note, file.folder AS Section, file.mtime AS Edited
WHERE type AND file.folder != "00-Start-Here" AND file.folder != "Templates" AND !startswith(file.folder, "90-Archive")
SORT file.mtime DESC
LIMIT 10
```

## Review

Flashcards live at the end of every topic note, in decks named `flashcards/ds/<section>`.
Run **Spaced Repetition: Review flashcards in all notes** from the command palette, or review one deck from the flashcard sidebar.
