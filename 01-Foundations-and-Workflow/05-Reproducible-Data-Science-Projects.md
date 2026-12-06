---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [the-data-science-lifecycle]
est_hours: 3
sources: [Sandve et al - Ten Simple Rules for Reproducible Computational Research - PLOS Computational Biology 2013, Wilson et al - Good Enough Practices in Scientific Computing - PLOS Computational Biology 2017, Pimentel et al - A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks - MSR 2019, https://cookiecutter-data-science.drivendata.org/, https://docs.astral.sh/uv/, https://dvc.org/doc]
---

# Reproducible Data Science Projects

A result you cannot reproduce is an anecdote.
Reproducibility means that someone else, or you in six months, can get the same numbers from the same inputs with one command, and can tell exactly which code, data and environment produced them.

## TL;DR

- Fix four things to reproduce a result: the **code** (a git commit), the **data** (a content hash or version), the **environment** (a lockfile) and the **randomness** (seeds passed explicitly).
- Use a standard layout (cookiecutter-data-science): raw data is immutable, every derived file is produced by code, notebooks explore and modules hold the logic.
- Lock the environment (`uv.lock` or a conda lock file), not just a list of top-level packages; a loose `requirements.txt` resolves differently next month.
- Notebooks must pass "restart kernel and run all"; pair them with scripts (jupytext) and run them as parameterized jobs (papermill) when they produce reported numbers.
- Report seed variance: on the worked example, changing only the train-test split seed moves accuracy from about 0.916 to about 0.986.

## Learning objectives

- Lay out a data-science project so that every artifact can be rebuilt from raw data and code.
- Create and use a locked environment with uv or conda.
- Apply the notebook discipline that keeps notebooks reproducible and reviewable.
- Control randomness correctly with NumPy `Generator`, `SeedSequence` and library `random_state` arguments, and measure how much results move with the seed.
- Version data with content hashes and explain how DVC-style tools track data alongside git.

## Core concepts

### The four things to pin

```mermaid
flowchart LR
    C[Code: git commit SHA] --> R[Reproducible result]
    D[Data: content hash or version tag] --> R
    E[Environment: lockfile and Python version] --> R
    S[Randomness: seeds passed explicitly] --> R
    R --> L[Log all four next to every reported number]
```

| What | Pin it with | What goes wrong without it |
| :--- | :--- | :--- |
| Code | A clean git commit; record the SHA with each result | "Which version of the notebook made this chart?" |
| Data | Immutable raw files plus a content hash; DVC or a versioned table | The source table was backfilled and the numbers changed |
| Environment | `uv.lock` or `conda-lock.yml`, plus the Python version | A minor pandas or scikit-learn release changed a default |
| Randomness | Seeds created once and passed down explicitly | A library call consumed global random state and shifted every later draw |

Reproducibility comes in grades.
**Repeatable**: same person, same machine, same result.
**Reproducible**: another person rebuilds the result from your artifacts.
**Replicable**: new data and an independent analysis reach the same conclusion.
This note is about the first two; the third is what good statistics and experiments buy you.

### Project layout

[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) gives a widely used template.
Its version 2 layout, trimmed:

```text
project/
  README.md            what the project is, how to run it end to end
  pyproject.toml       dependencies and tool configuration
  uv.lock              exact resolved versions (or environment.yml plus a conda lock file)
  Makefile             make data, make train, make report
  data/
    raw/               immutable original data, never edited by hand
    external/          third-party data
    interim/           intermediate transformed data
    processed/         final analysis-ready tables
  notebooks/           exploration, named like 1.0-initials-short-description.ipynb
  models/              trained and serialized models
  reports/figures/     generated figures for reports
  project_name/        the importable package: dataset.py, features.py, modeling/train.py
```

The principles matter more than the exact folders:

- **Raw data is immutable.** Every derived file is produced by code from raw data, so deleting `interim/` and `processed/` and rerunning rebuilds them.
- **Data and models are not in git.** They go in `.gitignore` and are versioned by a data tool or by storage paths that include a version.
- **Notebooks explore, modules hold logic.** Once a function is used twice, it moves into the package and is imported, where it can be tested (see [writing efficient and testable data code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md)).
- **One command rebuilds everything**: `make all`, a `dvc repro` pipeline or a small CLI.

### Environments and lockfiles

A dependency list says what you asked for; a lockfile says what you got, down to every transitive package and its hash.

| Tool | Declare | Lock | Recreate | Notes |
| :--- | :--- | :--- | :--- | :--- |
| uv | `pyproject.toml` | `uv lock` writes `uv.lock` | `uv sync` | Fast, cross-platform lock, manages Python versions too |
| conda or mamba | `environment.yml` | `conda-lock` writes `conda-lock.yml` | `conda-lock install` | Needed for non-Python binaries (CUDA, GDAL, R) |
| pip and venv | `requirements.in` | `pip-compile` writes pinned `requirements.txt` | `pip install -r` | Pins versions; add `--generate-hashes` for integrity |

With uv, create a project, add dependencies, lock, and reproduce elsewhere:

```bash
uv init my-analysis && cd my-analysis
uv add pandas scikit-learn matplotlib
uv lock                      # resolve and write uv.lock (commit it)
uv sync --locked             # on another machine: install exactly the locked set
uv run python -m my_analysis.train
```

Commit the lockfile, record the Python version (`.python-version` or `requires-python`), and upgrade deliberately (`uv lock --upgrade`) in a commit of its own so any number that moves can be traced to the upgrade.
How resolvers and lockfiles work internally is covered in The-Distinguished-Engineer (see Connections).

### Notebook discipline

Notebooks are the best tool for exploration and the most common source of irreproducible results, because cells can run out of order and hidden state survives deleted cells.
Pimentel et al. (2019) analyzed over a million public notebooks on GitHub and found that most of those they tried to re-execute either failed or did not reproduce their stored outputs.

The rules:

1. **Restart and run all** before trusting, sharing or committing any result.
2. **Top-down only**: imports and parameters in the first cells, no cell depends on a later one.
3. **No hard-coded absolute paths**: build paths from the project root.
4. **Strip outputs before commit** (`nbstripout`) or commit a paired script, so diffs are reviewable.
5. **Pair notebooks with scripts** using [jupytext](https://jupytext.readthedocs.io/): the `.py` percent-format file is what you diff and review.
6. **Parameterize and execute headlessly** with [papermill](https://papermill.readthedocs.io/) when a notebook produces a reported number: `papermill report.ipynb out/report-2026-12.ipynb -p month 2026-12`.
7. **Move logic out**: when a notebook grows past exploration, its functions belong in the package (see [from notebook to production code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md)).

### Randomness

Every source of randomness needs an explicit seed, and the seed must be **passed**, not set globally.

- NumPy: create one `rng = np.random.default_rng(seed)` and pass `rng` to functions; never call `np.random.seed`, because any library that draws from the global state shifts every later draw.
- Parallel work: derive independent child streams with `np.random.SeedSequence(seed).spawn(n)` instead of seeds 0, 1, 2.
- scikit-learn: pass `random_state` to every splitter and estimator that has one.
- PyTorch: `torch.manual_seed(seed)`, a seeded `generator` for each `DataLoader`, and `torch.use_deterministic_algorithms(True)` when bitwise repeatability matters.
- Python itself: string hashing is randomized per process, so iterating over a `set` of strings gives a different order each run unless `PYTHONHASHSEED` is fixed; sort instead of relying on set order.
- Floating point: parallel reductions change the order of additions, so results can differ in the last digits across thread counts; compare with tolerances, not equality.

> [!warning] A seed is not a result
> Fixing the seed makes a run repeatable; it does not make the result robust.
> Report the spread across seeds (and across folds), and never choose the seed that gives the best number.

### Data versioning

Git is built for text diffs, not gigabytes of Parquet.
Data-versioning tools such as [DVC](https://dvc.org/doc) keep the data in object storage and a small pointer file in git:

- `dvc add data/raw/orders.parquet` writes `orders.parquet.dvc`, a text file holding the content hash of the data; the data go to a cache and a remote (`dvc push`).
- Checking out an old commit and running `dvc pull` restores exactly the data that commit used.
- A `dvc.yaml` pipeline declares stages with their inputs and outputs; `dvc repro` reruns only stages whose inputs' hashes changed, and `dvc.lock` records the hashes used.

The underlying idea is **content addressing**: identify data by a hash of its contents, not by a file name or a date.
Lakehouse table formats (Delta Lake, Apache Iceberg) offer the same through time travel on table versions; their mechanics belong to [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer).

### Git for data science

- Commit small and often, with messages that say what changed in the analysis and why.
- One branch per experiment or analysis question; merge only what you will maintain.
- Never commit data, model binaries, credentials or notebook outputs with personal data; put `.env` in `.gitignore` and use a secrets manager.
- Tag the commit that produced each released model or report (`git tag model-churn-v3`), and log the SHA in the experiment tracker ([experiment tracking](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md)).

## Worked examples

All numbers below are computed in [code/reproducible_data_science_projects.py](code/reproducible_data_science_projects.py).

### Example 1: global random state leaks between functions

With the legacy global RNG, `np.random.seed(0)` followed by `np.random.rand()` gives 0.5488.
Seed again, call an unrelated helper that happens to draw one number, then draw: the result is 0.7152.
The seed was the same, but a hidden consumer of global state changed the result.
Two `default_rng(0)` generators give 0.6370 and 0.6370 regardless of what the helper does, because each owns its state.
`SeedSequence(2026).spawn(3)` gives three independent streams (first draws 0.3827, 0.6711, 0.5508) that are identical every time the root seed is reused.

### Example 2: how much does the seed matter?

A random forest (50 trees) on the scikit-learn breast cancer dataset, 569 rows, scored on a 25 percent test split:

| What varies (20 seeds) | Mean accuracy | Standard deviation | Range |
| :--- | --: | --: | :--- |
| Train-test split seed, model seed fixed | about 0.955 | 0.017 to 0.021 | about 0.916 to 0.986 (131 to 141 of 143 rows, each within one row) |
| Model seed, split fixed | about 0.970 | 0.005 to 0.009 | about 0.96 to 0.99 |

The split seed alone moves accuracy by about 7 points (about 10 of 143 test rows), roughly three times (between 2.2 and 3.6 times) the spread from the model's own randomness.
A comparison between two models that differ by 1 or 2 points on one split is noise; use cross-validation and report the spread ([cross-validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
Fixed seeds are not the whole story either: with every seed fixed, the model-seed mean differs in the fourth decimal between macOS and Linux, because the order in which floating-point sums are taken depends on the platform's compiled kernels.
That is why the example asserts the means and standard deviations within a tolerance, asserts the model-seed range within one test row and quotes it at two decimals, and asserts the split-seed extremes within one test row of 131 and 141 correct rows.

### Example 3: fingerprinting data

A 1,000-row table written to CSV and the same rows shuffled give different file hashes (`6a7855d38f62` and `fdaed3c1a999`): identical data, different bytes.
A content hash that sorts the rows and hashes the values with `pd.util.hash_pandas_object` gives the same fingerprint for both (`f74a6a42acd8`) and a different one (`d6709fdc47db`) when a single value changes by one cent.
Log a content hash of every input table next to every result, and you can always tell whether the data changed.

### Example 4: the hash seed

Printing the set `{'age', 'income', 'tenure', 'region', 'plan'}` in four Python processes with `PYTHONHASHSEED` set to 1, 2, 3 and 4 produced four different orders.
Code that builds feature columns by iterating over a set therefore builds a different column order in each run, which silently breaks a model that expects positional features.
Use `sorted(...)` wherever order matters.

## Pitfalls

- **Editing raw data by hand.**
  Fix data in code, keep the raw file immutable, and log each fix; otherwise nobody can rebuild the dataset.
- **Unpinned environments.**
  A `requirements.txt` with `pandas>=2` will resolve to a different version next month; commit a lockfile.
- **Trusting a notebook that has not been restarted.**
  Hidden state from deleted cells is the most common irreproducibility bug; restart and run all.
- **Global seeding.**
  `np.random.seed` and `random.seed` are consumed by any library; create generators and pass them.
- **Picking the lucky seed.**
  Reporting the best of several seeds is a form of overfitting; report the distribution.
- **Data in git.**
  Large binaries bloat the repository forever, even after deletion; use a data-versioning tool or versioned storage.
- **No record of what produced a number.**
  Log the commit SHA, data hash, environment lock and seed with every reported metric.

## Flashcards

#flashcards/ds/found

What four things must be pinned to reproduce a data-science result?
?
Code (git commit), data (content hash or version), environment (lockfile and Python version) and randomness (explicit seeds).

What is the difference between a dependency list and a lockfile?
?
A dependency list states the constraints you asked for; a lockfile records the exact resolved versions, and often hashes, of every direct and transitive package.

Why is `np.random.seed` a reproducibility hazard?
?
It seeds global state that any library can consume, so an unrelated call shifts every later draw; create a `Generator` with `default_rng(seed)` and pass it explicitly.

How should independent random streams for parallel workers be created?
?
With `np.random.SeedSequence(seed).spawn(n)`, which derives statistically independent child seeds from one root seed.

What does "restart and run all" protect against?
?
Hidden state from cells run out of order or deleted, which makes a notebook's displayed outputs impossible to reproduce.

What do jupytext and papermill each do?
?
Jupytext pairs a notebook with a plain-text script for diffing and review; papermill executes a notebook headlessly with injected parameters.

How does DVC version a large data file?
?
It stores the data in a cache and remote keyed by content hash, and commits a small pointer file with the hash to git, so each commit maps to exact data.

Why can the same set of strings iterate in a different order in each Python run?
?
String hashing is randomized per process unless `PYTHONHASHSEED` is fixed, and set order depends on the hashes; sort when order matters.

In the worked example, how much did the train-test split seed alone move accuracy?
?
From about 0.916 to about 0.986, a range of about 7 points, roughly three times (between 2.2 and 3.6 times) the spread caused by the model's own random seed.

## Connections

- Before this: [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md).
- Next: [Ethics, Privacy and Responsible Data Science](06-Ethics-Privacy-and-Responsible-Data-Science.md), and [Environments, Notebooks and Tooling](../03-Python-Data-Stack/01-Environments-Notebooks-and-Tooling.md) for the day-to-day tools.
- Later: [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md), [Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md) and [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md) for CI and tests.
- In The-Distinguished-Engineer: [dependency resolution, uv and lockfiles](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Dependency-Resolution-pip-uv-and-PEP-751-Lockfiles.md) for how resolvers work, [conda and pixi environments](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Conda-and-Pixi-for-Polyglot-Environments.md), and [version control](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/02-Version-Control/README.md) for git in depth.
- In The-Quant-Prep: [quant development](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/README.md) for the same discipline applied to research code.
- Labs: [Data Scientist Roadmap, toolbox](../90-Archive/18-Career/Data-Scientist-Roadmap/10_Toolbox) and [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) (try restart-and-run-all on its notebooks and note what breaks).

## Further reading

- Sandve, Nekrutenko, Taylor and Hovig, "Ten Simple Rules for Reproducible Computational Research", *PLOS Computational Biology* (2013).
- Wilson et al., "Good Enough Practices in Scientific Computing", *PLOS Computational Biology* (2017): data management, project organization and version control for working scientists.
- Pimentel, Murta, Braganholo and Freire, "A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks", MSR (2019).
- [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/): the template and its opinions on project structure.
- [uv documentation](https://docs.astral.sh/uv/) and [conda-lock](https://conda.github.io/conda-lock/).
- [DVC documentation](https://dvc.org/doc): data versioning and pipelines.
- [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html): the recommended seeding API and `SeedSequence`.
- [The Turing Way](https://the-turing-way.netlify.app/): a community handbook on reproducible research.
