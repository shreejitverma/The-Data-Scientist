---
type: guide
status: solid
sources: [Brown Roediger and McDaniel - Make It Stick 2014, Dunlosky et al - Improving Students Learning With Effective Learning Techniques - Psychological Science in the Public Interest 2013]
---

# How to Use This Vault

This vault is built for learning that lasts, not for skimming.
Each design choice below maps to a study technique with strong evidence behind it.

## The shape of a note

Every topic note has the same skeleton, so you always know where to look:

| Section | What it is for | How to use it |
| :--- | :--- | :--- |
| TL;DR | The few facts you must be able to say from memory | Read first; after studying, cover it and recall it |
| Learning objectives | What you will be able to do | Check yourself against them at the end |
| Core concepts | Intuition, then the formal statement, then diagrams | Read actively: predict before you read each subsection |
| Worked examples | Fully solved problems backed by runnable code | Redo them yourself before looking at the solution |
| Pitfalls | Mistakes practitioners actually make | Ask "have I done this?" for each one |
| Flashcards | Spaced-repetition cards | Review daily with the Spaced Repetition plugin |
| Connections | Prerequisites, next steps, sibling-vault bridges, labs | Follow when a prerequisite feels shaky |
| Further reading | The best sources, most useful first | Go deeper on what you will use at work |

Folded `Check yourself` callouts inside a note are retrieval practice: answer before you expand them.

## A study loop that works

1. **Preview** the TL;DR and objectives (2 minutes).
2. **Read** the core concepts with the runnable example open beside it; change a parameter and predict the result before you run it.
3. **Retrieve**: close the note and write the TL;DR from memory, then compare.
4. **Apply**: redo one worked example from scratch, then do a lab from the Connections section.
5. **Space**: review the note's flashcards over the following days; the plugin schedules them.
6. **Interleave**: mix decks from different sections in a review session instead of drilling one topic.

> [!tip] Why this works
> Retrieval practice and spaced repetition are the two learning techniques with the strongest evidence (Dunlosky et al., 2013).
> Rereading and highlighting feel productive but help little.

## Running the code

Every number quoted in a note is printed and asserted by an example in that section's `code/` folder.

```sh
uv sync                                          # create .venv with the pinned libraries
.venv/bin/python tools/run_examples.py           # run every example
.venv/bin/python tools/run_examples.py 08        # one section
cd 08-Machine-Learning-Foundations/code && ../../.venv/bin/python classification_metrics.py --figures
```

The [course archive](../90-Archive/README.md) holds hundreds of notebooks and datasets from earlier courses; each section README lists the labs that match its notes.
Obsidian's Jupyter viewer renders the notebooks in place.

## Where things live

- `00-Start-Here/`: this guide, [Learning Paths](Learning-Paths.md), [Obsidian Setup](Obsidian-Setup.md), [Note Conventions](Note-Conventions.md), [Vault Map](Vault-Map.md) and the [Home dashboard](Home.md).
- `01-` to `19-`: the syllabus, one folder per area, each with a README map of content.
- `20-Resources/`: books, courses, papers, datasets, tools and a glossary.
- `90-Archive/`: the earlier course material, used as labs; never edited.
- `Templates/`: note, study-log and study-board templates for Templater.
- `tools/`: the vault checker, the example runner and the plugin bootstrap.

## What is not here

Topics owned by a sibling vault are linked, not repeated: probability and statistics theory live in The-Quant-Prep, software engineering and LLM systems in The-Distinguished-Engineer, and SQL and pipelines in The-Data-Engineer.
[Vault Map](Vault-Map.md) has the routing table.
