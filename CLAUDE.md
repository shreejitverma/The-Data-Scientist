# The-Data-Scientist conventions

This repo is a public data-science curriculum and an Obsidian vault at once.
Everything committed here is public.

## Layout

- `00-Start-Here/` orientation: Home dashboard, learning paths, Obsidian setup, note conventions, vault map, canvas map.
- `01-` to `19-` the syllabus; each section has a `README.md` map of content, topic notes `NN-Title.md`, runnable examples in `code/` and figures in `assets/`.
- `20-Resources/` curated reference lists and the glossary.
- `90-Archive/` the pre-2026 course material regrouped by section; read-only, never indexed, linked from notes as labs.
- `Templates/` Templater templates; `tools/` the checker (`vault.py`), example runner, plugin bootstrap and tests.
- `Study-Log/` is personal and gitignored.

## Notes

- Follow `00-Start-Here/Note-Conventions.md`: flat frontmatter, required sections for `solid`, Spaced Repetition flashcards (`#flashcards/ds/<deck>`, question, lone `?`, answer).
- Note id is the file name without its `NN-` prefix, lower-cased; `prereqs` lists use ids.
- Never duplicate a sibling vault: `00-Start-Here/Vault-Map.md` says who owns what; link with absolute `https://github.com/shreejitverma/<repo>/blob/main/<path>` URLs.
- Link inside the vault with relative Markdown links, never wikilinks.
- Every number in a note must be printed and asserted by an example in the section's `code/` folder.
- Assert platform-dependent numbers (BLAS, solvers, training) within a tolerance that holds on macOS and Linux CI, and quote them with matching precision; see Note-Conventions.
- No emojis, no em dashes, one sentence per line, no `::` outside code.

## Checks

Run these before committing; `.no-mistakes.yaml` and CI run the same:

```sh
python3 tools/vault.py check          # add --strict to fail on warnings
python3 tools/vault.py index          # after adding or renaming notes
python3 -m unittest discover -s tools/tests -t .
uv run --frozen ruff check . && uv run --frozen ruff format --check .
.venv/bin/python tools/run_examples.py   # uv sync first
```

Changes reach GitHub only through the `no-mistakes` pipeline.
