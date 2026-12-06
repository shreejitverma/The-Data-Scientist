---
type: concept
level: core
track: [ml]
status: solid
prereqs: [reproducible-data-science-projects, writing-efficient-and-testable-data-code, scikit-learn-api-pipelines-and-columntransformer]
est_hours: 3
sources: [Sculley et al - Hidden Technical Debt in Machine Learning Systems - NeurIPS 2015, Huyen - Designing Machine Learning Systems - O'Reilly 2022 ch 1 and 10, Wilson et al - Good enough practices in scientific computing - PLOS Comp Bio 2017, https://packaging.python.org/en/latest/guides/writing-pyproject-toml/, https://docs.python.org/3/howto/logging.html]
---

# From Notebook to Production Code

A notebook is a lab bench: perfect for finding the answer, terrible for running it every night.
Production code is the same logic with its hidden state removed, its knobs named, and its behavior pinned.

## TL;DR

- A notebook hides three kinds of state: cell execution order, variables from deleted cells, and mutated DataFrames; production code removes all three by making every stage a function of its explicit inputs.
- Move knobs (paths, dates, hyperparameters, seeds) into one versioned config, parse it into a frozen object, and let the command line override only what changes between runs.
- Determinism is a contract: the same code, data and config must give byte-identical predictions, which you check by hashing the outputs, not by eyeballing a metric.
- Seed noise is large: the same churn model scored test AUC from about 0.73 to about 0.76 across five seeds, so an unpinned "improvement" of 0.02 can be pure noise.
- Use `logging` with levels for diagnostics and keep `print` for the program's actual output; ship a `pyproject.toml`, a `src/` package and an entry point so `pip install -e .` gives every teammate the same command.
- Code review for data science checks the data contract, the leakage boundary and the evaluation, not only the Python style.

## Learning objectives

- Refactor a notebook into a package of pure, testable functions with a single entry point.
- Design a config file plus command-line overrides, and explain why the config object should be immutable.
- Make a training run reproducible and prove it with an output fingerprint.
- Replace ad hoc prints with structured logging at sensible levels.
- Write a minimal `pyproject.toml` and project layout for an installable data-science package.
- Review a data-science pull request against a checklist that goes beyond style.

## Core concepts

### Why notebooks fail in production

Notebooks are an interactive REPL with a memory.
That memory is the problem: the state of the kernel depends on which cells ran, in which order, how many times.
A large study of public notebooks on GitHub (Pimentel et al., MSR 2019) found that most did not run cleanly from top to bottom, and only a small minority reproduced their own stored outputs.

| Notebook habit | Failure in production | Production replacement |
| :--- | :--- | :--- |
| Run cells out of order | Result depends on history, not code | Functions called from one `main` in a fixed order |
| Variables from deleted cells | Works today, breaks after restart | Explicit arguments and return values |
| `df["x"] = df["x"] / 1000` in a cell | Running it twice silently rescales again | Pure functions that return new columns |
| Hard-coded paths and dates | Cannot schedule or backfill | Config file plus CLI overrides |
| `print` everywhere | No levels, no timestamps, lost in batch logs | `logging` with a configured handler |
| `pip install` inside a cell | Undeclared, unpinned dependencies | `pyproject.toml` plus a lock file |
| Seeds set "somewhere above" | Unreproducible metrics | Seed in the config, passed to every random call |

> [!tip] Intuition
> The test for production-ready code is "restart, run all, on a fresh machine, by someone else, next month".
> Every item in the table above is a way to fail that test.

Notebooks still have a place: exploration, reports and teaching.
Tools such as `jupytext` (pair a notebook with a plain `.py` file) and `papermill` (run a parameterized notebook as a job) narrow the gap, and [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) covers them.
The rule of thumb: once logic runs on a schedule, feeds another system or is imported by a second notebook, it moves into a module.

### The refactoring path

```mermaid
flowchart LR
    A[Notebook that works] --> B[Restart and run all]
    B --> C[Extract pure functions per stage]
    C --> D[Move constants to a config file]
    D --> E[Add main with argparse]
    E --> F[Tests on each function]
    F --> G[Package with pyproject.toml]
    G --> H[Run from CI or a scheduler]
```

1. **Freeze the behavior first.**
   Restart the kernel, run all, and save the key outputs (a metric, the prediction file, row counts).
   These become the regression test that tells you the refactor changed nothing.
2. **Extract stages as functions.**
   The usual stages are load, validate, build features, split, train, evaluate and write.
   Each takes its inputs as arguments and returns its outputs; no stage reads a global DataFrame.
3. **Remove mutation across stages.**
   Under pandas 3 copy-on-write, `frame.assign(...)` and method chains already return new objects; avoid in-place edits of a caller's frame.
4. **Name the knobs.**
   Anything you would change between runs goes in the config, everything else stays a constant in code.
5. **Add one entry point.**
   `main(argv)` parses arguments, loads the config, calls the stages and returns an exit code.
6. **Test and package**, then wire it into the scheduler.

A typical layout:

```text
churn-model/
  pyproject.toml          # dependencies, entry point, ruff and pytest config
  uv.lock                 # pinned versions (or a conda lock file)
  configs/
    train.toml
  src/churn_model/
    __init__.py
    data.py               # load and validate
    features.py           # pure feature functions
    train.py              # fit and evaluate
    cli.py                # main(argv): argparse, config, logging setup
  tests/
    test_features.py
    test_train_smoke.py
  notebooks/              # exploration only; imports from churn_model
```

The `src/` layout forces you to install the package before importing it, so tests exercise the installed code rather than whatever happens to be on the current path.

### Configs and command-line overrides

Separate **what changes between runs** (dates, paths, hyperparameters, seed) from **what defines the method** (feature logic, the model class).
The first goes in a config file; the second is code under review.

- TOML is in the Python standard library since 3.11 (`tomllib`), human-editable and typed; YAML and JSON are fine too.
- Parse the config into a `@dataclass(frozen=True)` (or a pydantic model) so a typo fails at load time and nothing can mutate the run's settings halfway through.
- Allow command-line overrides for the few values that change per run, and log the final resolved config so the run record is complete.
- Hydra and similar libraries compose configs from groups and sweep them; they help once you have many configs, but a dataclass plus argparse covers most projects.

> [!warning] Config is code
> A config change can break a model as badly as a code change.
> Version it in git, review it, and record its hash with every trained model; see [Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md).

### Determinism

A run is deterministic when the same code, data, config and environment give byte-identical outputs.
Sources of nondeterminism in data-science code:

| Source | Fix |
| :--- | :--- |
| Unseeded random number generators | One seed in the config; pass `random_state` or a `np.random.Generator` everywhere |
| Data that changes under you | Read a snapshot or a versioned table, never "latest" |
| Unordered operations (set iteration, `groupby` without sort, SQL without `ORDER BY`) | Sort explicitly before anything order-sensitive |
| Parallel floating-point reductions (`n_jobs`, GPU kernels) | Fix thread counts; accept tiny float differences and compare with a tolerance |
| Library version changes | Lock files; record versions with the run |
| Wall-clock time (`today()`) | Pass the as-of date as an argument |

Prove determinism by hashing the predictions: two runs with the same config should produce the same digest.
If they do not, a regression test on outputs is impossible and every metric comparison carries hidden noise.

The seed matters more than people expect.
The same 4,000-row churn problem, refit with five different seeds (data draw, split and forest all moving), scores anywhere from about 0.73 to about 0.76 test AUC.
A spread of more than 0.03 means a single-seed comparison cannot detect a real 0.02 gain; compare models over several seeds or folds, as in [Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md).

### Logging, not printing

`print` writes to stdout with no level, no timestamp and no source.
`logging` gives you levels (DEBUG, INFO, WARNING, ERROR), a logger per module (`logging.getLogger(__name__)`), and handlers that the entry point configures once.

- Library modules only create loggers; only `main` calls `logging.basicConfig` or adds handlers.
- Log the resolved config, input row counts, class balance, timing per stage, the metric and the artifact path at INFO.
- Log data surprises (a dropped share of rows, an unseen category) at WARNING so a scheduler can alert on them.
- Use lazy formatting, `log.info("rows=%d", n)`, so disabled levels cost nothing.
- For pipelines whose logs are searched by machines, emit JSON lines with stable keys.

### Packaging basics

A minimal `pyproject.toml` declares the package, its dependencies and a console command:

```toml
[project]
name = "churn-model"
version = "0.3.0"
requires-python = ">=3.12"
dependencies = ["pandas>=3.0", "scikit-learn>=1.6"]

[project.scripts]
churn-train = "churn_model.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

`pip install -e .` (or `uv sync`) then gives everyone the `churn-train` command.
A lock file pins the full dependency tree so the scheduler runs exactly what you tested.
Python packaging internals belong to [The-Distinguished-Engineer's Python track](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) and its [Developer Toolchain](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/README.md); a data scientist needs only this much to ship.

### Code review for data science

Style review (naming, structure, ruff) is necessary but not sufficient.
A data-science reviewer also asks:

1. **Data contract**: are input columns, types and ranges validated at the boundary ([Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md))?
2. **Leakage boundary**: is every fitted transform inside the training split or the pipeline ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md))?
3. **Evaluation**: is the split right for the data (grouped, temporal), is there a baseline, are numbers compared over seeds?
4. **Reproducibility**: seed, config, data version and code SHA recorded?
5. **Silent failure**: does any `fillna`, `dropna`, `merge` or `except` hide a data problem without logging it?
6. **Tests**: does the change come with a test that would fail on the bug it fixes ([Testing ML Systems](04-Testing-ML-Systems.md))?

> [!question]- Check yourself
> A pull request changes `how="inner"` to `how="left"` in a feature join, and the AUC goes up.
> What do you ask?
> Answer: how many rows had no match, what value their features now take (NaN, then imputed how?), and whether unmatched rows differ systematically by label; a left join can turn "missing" into a leaky signal.

## Worked examples

All numbers below are computed in [code/from_notebook_to_production_code.py](code/from_notebook_to_production_code.py), which is itself structured as the target: a frozen config, one function per stage, and `main(argv)`.

### Example 1: config plus command-line override

The config is TOML text parsed with `tomllib` into a frozen dataclass:

```python
cfg = Config.from_toml(CONFIG_TOML)  # max_depth=6, seed=7
cli = apply_overrides(cfg, parse_args(["--max-depth", "4"]))
cli.max_depth, cli.seed  # (4, 7)
cfg.seed = 3  # raises FrozenInstanceError
```

Only the overridden field changed, and the original object cannot be mutated by any stage downstream.

### Example 2: determinism proved by a fingerprint

A random forest on a synthetic 4,000-row churn table (tenure, spend, tickets) is trained twice with seed 7.

- Both runs give test AUC about 0.76 and the same SHA-256 prefix of the rounded prediction vector.
- Five runs with seeds 1 to 5 give AUCs between about 0.73 and about 0.76, a spread of more than 0.03, and five different fingerprints.

The fingerprint is a far stronger check than the metric: two different models can share an AUC, but not a hash of every prediction.

### Example 3: the non-idempotent cell

A notebook cell converts spend to thousands in place:

```python
df["spend_usd"] = df["spend_usd"] / 1000
```

The mean spend is 80.19 dollars; after one run of the cell it is 0.0802, and after an accidental second run it is 0.000080, a thousand times too small, with no error.
The pure version, `frame.assign(spend_k=frame["spend_usd"] / 1000)`, returns 0.0802 however many times it runs, because it never overwrites its input.

### Example 4: logging levels

With the logger at INFO, a DEBUG call is filtered, the training stage emits one INFO line with row count, AUC and fingerprint, and a data warning emits one WARNING line: exactly two captured lines.
Pointing the same logger at a file or a JSON handler is a one-line change in `main`, not a change to every stage.

## Pitfalls

- **Refactoring without a frozen baseline.**
  Save the notebook's outputs before refactoring and assert the module reproduces them; otherwise you cannot tell a cleanup from a behavior change.
- **One giant `train.py` with globals.**
  Splitting a notebook into one file is not refactoring; each stage must be a function with explicit inputs so it can be tested alone.
- **Relying on one global seed.**
  `np.random.seed` sets only NumPy's legacy global stream: it does not touch Python's `random`, torch, or any `np.random.default_rng()` generator, and any extra library call that draws from the global stream shifts every later draw.
  Pass the seed explicitly (`random_state=`, a `Generator`) to each random component.
- **Comparing single-seed metrics.**
  A seed spread of more than 0.03 AUC swamps most feature-engineering gains; compare over seeds or folds with an interval.
- **Reading "latest" data.**
  A run that reads the current table cannot be reproduced tomorrow; pin a snapshot, partition or version.
- **Config sprawl.**
  Fifty flags with defaults spread across files make runs unreproducible in practice; keep one config file, log the resolved config, and fail on unknown keys.
- **Swallowing errors to keep the job green.**
  A bare `except: pass` around a feature turns a data outage into a silently degraded model; log and fail loudly.
- **Notebooks importing from other notebooks.**
  `%run other.ipynb` hides dependencies; move the shared code into the package and import it.

## Flashcards

#flashcards/ds/ops

Name the three kinds of hidden state that make notebooks unreliable in production.
?
Cell execution order, variables left over from deleted or edited cells, and in-place mutation of shared DataFrames.

Why parse the config into a frozen dataclass?
?
Typos and type errors fail at load time, and no stage can mutate the run's settings, so the logged config is the config that ran.

How do you prove a training run is deterministic?
?
Run it twice with the same code, data and config and compare a hash of the prediction vector; equal digests mean byte-identical outputs.

The same model scores about 0.73 to about 0.76 AUC across five seeds. What does that imply for comparing two models?
?
A single-seed difference of 0.02 is within seed noise; compare over several seeds or folds and report an interval.

What makes a notebook cell non-idempotent, and what is the fix?
?
It overwrites its own input (for example rescaling a column in place), so running it twice applies the change twice.
Write pure functions that return new columns or frames.

Where should `logging.basicConfig` be called?
?
Only in the entry point (`main`); library modules create loggers with `getLogger(__name__)` and never configure handlers.

What does the `src/` layout buy you?
?
Tests import the installed package rather than files on the current path, so packaging mistakes are caught.

Beyond style, what does a data-science code reviewer check?
?
The data contract at the boundary, the leakage boundary, the evaluation design and baseline, reproducibility records, silent failures, and a test for the fix.

What belongs in the config and what belongs in code?
?
Values that change between runs (dates, paths, hyperparameters, seeds) go in config; the method itself (feature logic, model class) stays in reviewed code.

## Connections

- Before this: [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md), [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md) and [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md).
- Next: [Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md), [Model Serialization and Serving](03-Model-Serialization-and-Serving.md) and [Testing ML Systems](04-Testing-ML-Systems.md).
- In The-Distinguished-Engineer: [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) for CI and general testing, and [MLOps Pipelines on SageMaker and Vertex AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) for what runs the packaged code on a schedule.
- In The-Quant-Prep: [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) on versioning and rollback for trading models.
- Labs: [Writing Functions in Python](../90-Archive/03-Python/Writing-Functions-in-Python) (decorators, context managers, best practices) and [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code).

## Further reading

- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015: glue code, pipeline jungles and configuration debt.
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapters 1 and 10 on the gap between research and production code.
- Wilson et al., "Good enough practices in scientific computing", *PLOS Computational Biology* (2017): a short, practical checklist.
- Pimentel, Murta, Braganholo and Freire, "A Large-scale Study about Quality and Reproducibility of Jupyter Notebooks", MSR 2019.
- [Python Packaging User Guide: writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).
- [Python logging HOWTO](https://docs.python.org/3/howto/logging.html).
