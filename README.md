# The Data Scientist

A complete, runnable curriculum for data science, written as an Obsidian vault that also reads well on GitHub.

- **Complete**: 19 sections from data wrangling and statistics to experimentation, causal inference, machine learning, deep learning, NLP, computer vision, forecasting, product analytics, production and interviews.
- **Deep**: every topic note has a TL;DR, learning objectives, core concepts with derivations and diagrams, worked examples, pitfalls, flashcards, connections and further reading.
- **Verified**: every number quoted in a note is printed and asserted by an example in that section's `code/` folder, and `tools/vault.py check` validates structure, links and style.
- **Built for learning**: spaced-repetition flashcards, learning-path checklists, a progress dashboard, study logs and a canvas map of the syllabus.
- **No duplication**: topics owned by sibling vaults are linked, not repeated (see [Vault Map](00-Start-Here/Vault-Map.md)).

## Start here

| If you want to | Open |
| :--- | :--- |
| Understand how the vault works | [How to Use This Vault](00-Start-Here/How-To-Use-This-Vault.md) |
| Follow a route for your target role | [Learning Paths](00-Start-Here/Learning-Paths.md): analyst, product, ML |
| Set up Obsidian and the plugins | [Obsidian Setup](00-Start-Here/Obsidian-Setup.md) |
| See the dashboard | [Home](00-Start-Here/Home.md) |
| Prepare for interviews | [Interview Playbook](18-Interview-Playbook/README.md) |
| Write or fix a note | [Note Conventions](00-Start-Here/Note-Conventions.md) |

## Syllabus

<!-- vault:catalog:start -->
| Section | Notes | Solid | Hours |
| :-- | --: | --: | --: |
| [01-Foundations-and-Workflow](01-Foundations-and-Workflow/README.md) | 6 | 6 | 14 |
| [02-Math-for-Data-Science](02-Math-for-Data-Science/README.md) | 4 | 4 | 14 |
| [03-Python-Data-Stack](03-Python-Data-Stack/README.md) | 10 | 10 | 35 |
| [04-Data-Acquisition-and-Wrangling](04-Data-Acquisition-and-Wrangling/README.md) | 10 | 10 | 32 |
| [05-EDA-and-Visualization](05-EDA-and-Visualization/README.md) | 9 | 9 | 29 |
| [06-Statistics-for-Data-Science](06-Statistics-for-Data-Science/README.md) | 13 | 13 | 57 |
| [07-Experimentation-and-Causal-Inference](07-Experimentation-and-Causal-Inference/README.md) | 13 | 13 | 50 |
| [08-Machine-Learning-Foundations](08-Machine-Learning-Foundations/README.md) | 14 | 14 | 51 |
| [09-Supervised-Learning](09-Supervised-Learning/README.md) | 10 | 10 | 33 |
| [10-Unsupervised-Learning](10-Unsupervised-Learning/README.md) | 10 | 10 | 29.5 |
| [11-Deep-Learning](11-Deep-Learning/README.md) | 12 | 12 | 48 |
| [12-Natural-Language-Processing](12-Natural-Language-Processing/README.md) | 8 | 8 | 27 |
| [13-Computer-Vision](13-Computer-Vision/README.md) | 6 | 6 | 21 |
| [14-Time-Series-and-Forecasting](14-Time-Series-and-Forecasting/README.md) | 8 | 8 | 30 |
| [15-Applied-Domains](15-Applied-Domains/README.md) | 8 | 8 | 38 |
| [16-Product-Analytics](16-Product-Analytics/README.md) | 4 | 4 | 13 |
| [17-ML-in-Production](17-ML-in-Production/README.md) | 7 | 7 | 24 |
| [18-Interview-Playbook](18-Interview-Playbook/README.md) | 7 | 7 | 32 |
| [19-Projects-and-Case-Studies](19-Projects-and-Case-Studies/README.md) | 5 | 5 | 16 |
| [20-Resources](20-Resources/README.md) | 7 | 7 | 0 |
<!-- vault:catalog:end -->

Also: [Resources](20-Resources/README.md) (books, courses, papers, datasets, tools, glossary) and the [Course Archive](90-Archive/README.md) of notebooks and datasets used as labs.

## The four vaults

| Vault | Owns |
| :--- | :--- |
| **The-Data-Scientist** (this one) | Wrangling, EDA, applied statistics, experimentation, causal inference, machine learning, deep learning, NLP, vision, forecasting, product analytics, ML in practice |
| [The-Quant-Prep](https://github.com/shreejitverma/The-Quant-Prep) | Probability, mathematical statistics, econometrics, linear algebra and optimization theory, quantitative finance |
| [The-Distinguished-Engineer](https://github.com/shreejitverma/The-Distinguished-Engineer) | Programming languages, algorithms, system design, LLMs and agents, cloud and AI infrastructure |
| [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) | SQL, databases, pipelines, warehouses and orchestration |

## Quick start

```sh
git clone https://github.com/shreejitverma/The-Data-Scientist.git
cd The-Data-Scientist
uv sync                                    # Python 3.12 or 3.13 environment with the pinned libraries
.venv/bin/python tools/run_examples.py     # run every example
python3 tools/obsidian/bootstrap.py        # install the pinned Obsidian plugins
```

Then open the folder as a vault in Obsidian; it opens on the Home dashboard.

## Checks

```sh
python3 tools/vault.py check               # frontmatter, required sections, flashcards, links, style
python3 tools/vault.py index               # regenerate section tables and this catalog
python3 -m unittest discover -s tools/tests -t .
uv run --frozen ruff check . && uv run --frozen ruff format --check .
.venv/bin/python tools/run_examples.py
```

## License

Notes and code are MIT licensed (see [LICENSE](LICENSE)).
Third-party course material in `90-Archive/` belongs to its owners and is not covered by this license.
