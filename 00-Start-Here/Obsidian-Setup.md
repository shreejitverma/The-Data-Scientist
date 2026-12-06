---
type: guide
status: solid
sources: [https://help.obsidian.md, https://github.com/st3v3nmw/obsidian-spaced-repetition, https://blacksmithgu.github.io/obsidian-dataview/]
---

# Obsidian Setup

The repository is an Obsidian vault: open the repo folder with **Open folder as vault**.
Settings are committed; plugin code is not, so install it once with the bootstrap script.

## Install the plugins

```sh
python3 tools/obsidian/bootstrap.py           # download the 24 pinned plugins into .obsidian/plugins/
python3 tools/obsidian/bootstrap.py --check   # list plugins that are missing or out of date
```

- `tools/obsidian/plugins.lock.json` pins each plugin to a release tag and the sha256 of every release file; the script refuses any file whose hash differs.
- After installing, restart Obsidian and choose **Trust author and enable plugins** when asked.
- To upgrade a plugin, change its `version`, `tag` and hashes in the lock together, hashing the GitHub release assets (not an installed copy, which Obsidian rewrites).

## What each plugin is for

| Plugin | Role in this vault |
| :--- | :--- |
| Dataview | Live tables on [Home](Home.md): progress by section, foundation notes, recent edits |
| Spaced Repetition | Reviews the flashcards at the end of every topic note, in decks `flashcards/ds/<section>` |
| Tasks | Turns [Learning Paths](Learning-Paths.md) into a checklist and shows "next up" on Home |
| Templater | Inserts the note, study-log, weekly-review and study-board templates from `Templates/` |
| Periodic Notes and Calendar | One study log per day in `Study-Log/` (gitignored), weekly reviews in `Study-Log/Weekly/` |
| Heatmap Calendar, Tracker, Charts | The study-streak heatmap on Home and charts of time studied |
| Kanban | A study board (backlog, this week, doing, done) from `Templates/Study-Board.md` |
| Meta Bind | Inline inputs for properties such as minutes studied and confidence in the study log |
| Excalidraw | Hand-drawn diagrams when Mermaid is not enough |
| Jupyter Viewer | Renders the `.ipynb` labs in `90-Archive/` inside Obsidian |
| PDF++ | Annotates and links into the PDFs in the archive |
| Omnisearch | Full-text search that ranks well and also searches PDFs |
| Homepage | Opens [Home](Home.md) on startup |
| Linter | Keeps Markdown formatting consistent on save |
| Advanced Tables | Easier editing of the many comparison tables |
| QuickAdd and Commander | One-key capture into the study log and toolbar buttons |
| Iconize and Style Settings | Folder icons and theme tuning |
| Advanced URI | Deep links into notes from outside Obsidian |
| Git | Pull from inside Obsidian; automatic commit and push are off, so changes still go through review |

Core plugins enabled: Properties, Backlinks, Outgoing links, Outline, Graph, Canvas, Bases, Page preview, Bookmarks, Tag pane, Word count, Note composer, Command palette and File recovery.

## Settings that matter

- **Links are relative Markdown links** (`useMarkdownLinks: true`, `newLinkFormat: relative`), so every link also works on GitHub; do not switch to wikilinks.
- **Attachments** go to `assets/`.
- **`90-Archive/Legacy/` is excluded** from search and the graph; it holds the old link collection kept for history.
- **Graph view**: color groups by folder (`path:01-`, `path:08-` and so on) make the syllabus structure visible; filter out `90-Archive` to see only notes.

## Flashcards

Each topic note ends with a `## Flashcards` section that starts with a deck tag such as `#flashcards/ds/ml`.
A card is the question, a line containing only `?`, and the answer.

- Review everything: command palette, **Spaced Repetition: Review flashcards in all notes**.
- Review one area: open the flashcard sidebar and pick a deck.
- The plugin stores your schedule as `<!--SR:...-->` comments inside notes; that is your personal state, so keep it out of shared commits (`python3 tools/vault.py check` warns when it sees one).

## Study logging

1. Click today in the Calendar sidebar (or run **Periodic Notes: Open today's daily note**); the Study-Log template fills in.
2. Record minutes, notes studied and what to revisit; the heatmap on Home updates.
3. On Sunday, open the weekly note for a short review of what stuck and what did not.
4. For a board view of your plan, create a note from `Templates/Study-Board.md`.

`Study-Log/` is gitignored, so personal logs never reach the shared repository.
