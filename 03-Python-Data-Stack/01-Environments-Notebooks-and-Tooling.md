---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: []
est_hours: 2
sources: [VanderPlas - Python Data Science Handbook 2nd ed ch 1 to 3, Pimentel Murta Braganholo and Freire - A large-scale study about quality and reproducibility of Jupyter notebooks - MSR 2019, Wilson et al - Good enough practices in scientific computing - PLOS Computational Biology 2017, https://ipython.readthedocs.io/en/stable/interactive/magics.html, https://docs.astral.sh/uv/, https://docs.jupyter.org/en/latest/]
---

# Environments, Notebooks and Tooling

A data scientist's tools decide whether a result can be trusted tomorrow.
This note covers the working environment: isolated Python environments, Jupyter and its kernels, the IPython magics that answer "how slow?" and "why broken?", and the habits that keep a notebook honest.

## TL;DR

- One project, one isolated environment, one lockfile: `uv` (or conda when you need non-Python binaries) makes "works on my machine" reproducible.
- A Jupyter kernel is a separate process bound to one Python environment; most "I installed it but cannot import it" bugs are a kernel pointing at a different environment than your shell.
- A notebook's state is the order you ran the cells, not the order they appear: always finish with restart-and-run-all.
- `%timeit` (best of many repeats), `%prun` (cProfile) and `%debug` (post-mortem pdb) answer the three daily questions: how slow, where, and why broken.
- Seed with an explicit `np.random.Generator`, not the global `np.random.seed`, so a hidden extra draw cannot change every later number.

## Learning objectives

- Create an isolated, locked environment with `uv` or conda and register it as a Jupyter kernel.
- Diagnose kernel-versus-environment mismatches.
- Use `%timeit`, `%prun`, `%debug`, `%autoreload` and `%pip` correctly, and know the standard-library tool each wraps.
- Explain how hidden notebook state arises and apply the practices that prevent it.
- Choose between JupyterLab, VS Code notebooks and plain scripts for a given task.

## Core concepts

### Why isolation matters

Every analysis depends on a specific set of library versions.
pandas 3.0 changed indexing semantics (copy-on-write) and the default string dtype; scikit-learn regularly renames parameters; NumPy 2 changed type-promotion rules.
An analysis that ran in March may silently produce different numbers in December if the environment drifted.
Isolation gives each project its own interpreter and site-packages; a lockfile pins the exact versions (and hashes) that were resolved.

> [!info] Covered in depth elsewhere
> How pip and uv resolve dependencies and what a lockfile contains is in [TDE: Dependency resolution, pip, uv and PEP 751 lockfiles](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Dependency-Resolution-pip-uv-and-PEP-751-Lockfiles.md), and conda internals are in [TDE: Conda and Pixi](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/07-Packaging-and-Release/Python/Python-Conda-and-Pixi-for-Polyglot-Environments.md).
> This note covers only what a data scientist needs to choose and use them.

### Choosing an environment manager

| Tool | What it manages | Lockfile | Choose it when |
| :--- | :--- | :--- | :--- |
| `venv` + `pip` | Python packages from PyPI | none by default (`pip freeze` is a snapshot, not a lock) | Minimal setups, teaching, CI images you control |
| `uv` | Python versions and PyPI packages, very fast | `uv.lock` (cross-platform) | Default for new Python-only projects |
| conda / mamba | Python plus non-Python binaries (CUDA, GDAL, R, compilers) | `conda-lock` or an exported `environment.yml` | Geospatial stacks, GPU stacks, mixed Python and R |
| pixi | conda packages with a project-level lockfile | `pixi.lock` | conda ecosystem with uv-style workflow |

A typical `uv` workflow for a project:

```bash
uv init churn-analysis && cd churn-analysis
uv add numpy pandas scikit-learn matplotlib   # updates pyproject.toml and uv.lock
uv add --dev ruff pytest ipykernel
uv run python -m ipykernel install --user --name churn-analysis --display-name "Python (churn-analysis)"
uv run --with jupyter jupyter lab             # or open the folder in VS Code and pick the .venv kernel
```

Anyone who clones the repository runs `uv sync` and gets the identical environment from `uv.lock`.
This vault itself is set up this way: `pyproject.toml` lists the libraries and `uv.lock` pins them.

> [!warning] `pip install` inside a notebook
> `!pip install x` runs whatever `pip` is first on the shell's `PATH`, which may belong to a different Python than the kernel.
> Use `%pip install x` (installs into the running kernel's environment) for a quick experiment, then add the package to the project with `uv add` so the lockfile records it.

### Jupyter: server, kernel and notebook

```mermaid
flowchart LR
    UI[Browser or VS Code<br/>notebook UI] -- messages over ZeroMQ --> K[Kernel process<br/>Python in one environment]
    UI -- open and save --> F[(.ipynb file<br/>JSON: cells plus outputs)]
    K -- reads and writes --> D[(Data files,<br/>databases)]
    S[Jupyter server] --- UI
    S -- starts and stops --> K
```

- The **notebook file** (`.ipynb`) is JSON holding cell sources, outputs and metadata, including the kernel name.
- The **kernel** is a separate process that executes code and keeps the namespace in memory.
  It belongs to exactly one environment; `import sys; sys.executable` in a cell tells you which.
- The **front end** (JupyterLab, classic Notebook, VS Code) only sends code and renders results.

So "I installed pandas but the notebook cannot import it" almost always means the kernel runs a different interpreter than the shell where you installed.
Fix it by registering the project environment as a kernel (`ipykernel install`, above) and selecting it.

| Front end | Strengths | Weaknesses |
| :--- | :--- | :--- |
| JupyterLab | Rich outputs, extensions, file browser, the community default | Weak refactoring and code navigation |
| VS Code notebooks | Same `.ipynb` plus a real editor: go-to-definition, debugger, git diff, `# %%` interactive scripts | Kernel selection is per notebook and easy to get wrong |
| Plain `.py` scripts | Diffable, testable, importable, run top to bottom | No inline plots or exploratory flow |

The `# %%` cell marker deserves attention: a `.py` file with these markers runs cell by cell in VS Code's interactive window (and in Jupytext-paired notebooks) while remaining a normal script that git diffs cleanly and Python imports.

### Hidden state: the main notebook failure mode

A notebook is a REPL with a memory.
Cells can be run in any order, re-run, edited after running, or deleted after their variables were created, and the kernel keeps all of it.
The execution counts `[3]`, `[7]`, `[4]` in the margin are the only trace.

> [!tip] Intuition
> A notebook shows you the program text; the kernel holds the program that actually ran.
> They agree only right after restart-and-run-all.

Pimentel and colleagues (MSR 2019) re-executed a large sample of public notebooks from GitHub and found that most did not run cleanly top to bottom and only a small fraction reproduced their stored results; out-of-order execution and missing dependencies were leading causes.

The habits that prevent it:

- **Restart and run all** before trusting, sharing or committing any result.
- **Make cells idempotent**: a cell that mutates its input (`df = df[df.x > 0]`, `prices = prices * 1.1`) gives a different answer each time it is re-run; write to a new name instead.
- **Load data at the top, define functions in modules**: move anything reused into a `.py` file and import it; use `%load_ext autoreload` and `%autoreload 2` so edits to the module are picked up without a restart.
- **Strip outputs before committing** (for example with `nbstripout`) or pair the notebook with a `.py` file via Jupytext, so diffs show code changes, not image bytes.
- **Parameterize instead of editing**: a notebook that runs for each region should take the region as a parameter (papermill) rather than be copied and edited.

Project-level structure (folders, data versioning, papermill, Jupytext) belongs to [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md); this note covers only the notebook habits.

### The magics a data scientist uses daily

IPython magics are commands prefixed with `%` (one line) or `%%` (whole cell).
Each wraps a standard-library tool you can also call from a script.

| Magic | Wraps | Use |
| :--- | :--- | :--- |
| `%timeit expr`, `%%timeit` | `timeit` | Micro-benchmark: runs many loops, repeats, reports mean and spread |
| `%time expr`, `%%time` | `time.perf_counter` | One run of something slow (a model fit) |
| `%prun stmt` | `cProfile` + `pstats` | Which functions take the time |
| `%lprun -f func stmt` | `line_profiler` (extension) | Which lines inside one function take the time |
| `%memit`, `%mprun` | `memory_profiler` (extension) | Peak memory of a statement or per line |
| `%debug` | `pdb.post_mortem` | Open a debugger at the frame that raised the last exception |
| `%pdb on` | `pdb` | Enter the debugger automatically on every exception |
| `%load_ext autoreload`, `%autoreload 2` | `importlib.reload` | Re-import edited modules before each cell |
| `%pip install x` | `pip` for the kernel's interpreter | Install into the environment the kernel actually uses |
| `%env`, `%who`, `%whos` | `os.environ`, namespace | Inspect environment variables and live variables |

`%timeit` repeats because a single timing is noise: other processes, CPU frequency scaling and caches all intrude.
Noise only ever adds time, so the minimum (or a low quantile) over repeats is the best estimate of the code's own cost, while the mean tells you what a user will typically wait.

`%debug` is the fastest way to understand a failure: after a traceback, run it, then `u`/`d` to move up and down the stack, `p df.shape` to inspect, `q` to quit.
The mechanism, remote attach and debugpy for VS Code are in [TDE: pdb, debugpy and remote attach](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-pdb-debugpy-and-Remote-Attach.md).

### Seeds and randomness

NumPy has two random APIs.
The legacy global one (`np.random.seed`, `np.random.normal`) shares a single hidden stream across your code and every library that calls it.
The modern one creates explicit `Generator` objects: `rng = np.random.default_rng(42)`.

```python
from numpy.random import SeedSequence, default_rng

split_rng, model_rng, bootstrap_rng = (
    default_rng(s) for s in SeedSequence(42).spawn(3)
)  # independent streams
```

Pass the `Generator` (or an integer `random_state`) into every function that needs randomness.
scikit-learn accepts `random_state=` on every stochastic estimator and splitter; PyTorch has its own `torch.manual_seed`.

### When to leave the notebook

```mermaid
flowchart TD
    A[New piece of work] --> B{Exploring data or<br/>communicating a result?}
    B -- yes --> N[Notebook]
    B -- no --> C{Will it run again,<br/>on a schedule or by others?}
    C -- yes --> M[Module plus script or CLI,<br/>with tests]
    C -- no --> N
    N --> D{Same code copied<br/>into a second notebook?}
    D -- yes --> M
    D -- no --> N
```

The refactoring path from notebook to production code is in [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md); testing data code is in [Writing Efficient and Testable Data Code](10-Writing-Efficient-and-Testable-Data-Code.md).

## Worked examples

All numbers below are computed in [code/environments_notebooks_and_tooling.py](code/environments_notebooks_and_tooling.py).
IPython is not part of this vault's environment, so the example calls the standard-library tools that the magics wrap.

### Example 1: hidden state changes the answer

Three cells: load prices `[100, 250, 80]`, add 10 percent tax, sum.

- Restart and run all (cells 1, 2, 3): the total is 473.00.
- While debugging, the author re-ran the tax cell once more before the sum (cells 1, 2, 2, 3): the total is 520.30, exactly 10 percent too high.

Nothing in the notebook text reveals the difference; only the execution counts do.
The fix is an idempotent cell: `prices_with_tax = [p * 1.10 for p in prices]`.

### Example 2: profile before you optimize

A pipeline calls a feature function that recomputes a running mean from scratch at every row, then a cheap range calculation.
Profiled with `cProfile` (what `%prun` runs), essentially all of the pipeline's cumulative time sits in `slow_feature`; the example asserts it is over 80 percent.
Optimizing the cheap function would be wasted effort; rewriting `slow_feature` as a cumulative sum makes it linear instead of quadratic.

### Example 3: read the best of several repeats

`timeit.repeat` (what `%timeit` runs) times `np.sort` on 200,000 floats 7 times.
The minimum is never above the mean, and on a busy laptop the gap can be large, because every source of noise only adds time.
Quote the minimum for "how fast is this code", report the spread, and never compare two single runs.

### Example 4: the global seed is fragile

With `np.random.seed(42)`, the first standard normal draw is 0.4967.
Insert one innocent `np.random.random()` call before it (a cell you added, or a library that uses the global stream) and every later draw changes: the first value becomes -1.1119.
With independent `Generator` streams spawned from one `SeedSequence`, consuming the split stream leaves the model stream byte-for-byte identical.

### Example 5: fingerprint the environment

The example records the Python version, platform and package versions, then hashes them.
Store that fingerprint (or just the lockfile hash and git commit) next to every saved result so you can tell later which environment produced it.

## Pitfalls

- **Kernel and environment mismatch.**
  Check `sys.executable` in the notebook; register each project environment as its own kernel and select it explicitly.
- **`!pip install` into the wrong Python.**
  Use `%pip`, then record the dependency with `uv add` or in `environment.yml`.
- **Unpinned environments.**
  `requirements.txt` with bare names resolves to whatever is newest on install day; commit a lockfile.
- **Trusting a notebook that was never restarted.**
  Restart and run all before any number leaves your machine.
- **Non-idempotent cells.**
  Reassigning a variable from itself (`df = df.dropna()`) makes re-runs silently change results; name each stage.
- **Benchmarking with one `%time` run.**
  Use `%timeit` or repeated timings, compare minimums, and benchmark on realistic data sizes.
- **Global seeding.**
  `np.random.seed` at the top of a notebook does not make it reproducible if cells run in a different order; pass explicit `Generator` objects.
- **Committing outputs.**
  Large embedded images and data previews bloat the repository and can leak private data; strip outputs or pair with Jupytext.

## Flashcards

#flashcards/ds/py

What is a Jupyter kernel, and why does it matter which one a notebook uses?
?
A separate process running one Python interpreter from one environment; the notebook can only import what that environment has installed.
Check with `sys.executable`.

Why use `%pip install` rather than `!pip install` in a notebook?
?
`%pip` installs into the running kernel's environment; `!pip` runs whichever pip is first on the shell PATH, possibly a different Python.

What standard-library tools do `%timeit`, `%prun` and `%debug` wrap?
?
`timeit`, `cProfile` with `pstats`, and `pdb.post_mortem`.

Why does `%timeit` report results over many repeats, and which statistic estimates the code's own cost?
?
Single timings are dominated by noise; noise only adds time, so the minimum over repeats estimates the intrinsic cost.

What is hidden state in a notebook?
?
Kernel memory created by running cells out of order, re-running them or deleting them after running, so the visible code no longer produces the visible results.

What makes a notebook cell idempotent, and why does it matter?
?
It does not overwrite its own inputs, so re-running it gives the same result; write `clean = raw.dropna()` instead of `df = df.dropna()`.

Why prefer `np.random.default_rng(seed)` over `np.random.seed(seed)`?
?
A Generator is an explicit object passed where needed, so extra draws elsewhere cannot shift its stream; the global seed is shared with every library and cell.

What does a lockfile add over a list of dependencies?
?
Exact resolved versions (and hashes) of every direct and transitive package, so every install reproduces the same environment.

When should code leave the notebook?
?
When it will run again on a schedule, be reused by others, or be copied into a second notebook: move it to a tested module.

When is conda a better choice than uv?
?
When the project needs non-Python binaries such as CUDA libraries, GDAL or R alongside Python.

## Connections

- Next: [NumPy Arrays, Broadcasting and Vectorization](02-NumPy-Arrays-Broadcasting-and-Vectorization.md), then [pandas Data Model](03-pandas-Data-Model-Indexing-and-Selection.md).
- Project structure, data versioning and notebook pipelines: [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md).
- Profiling and testing data code in depth: [Writing Efficient and Testable Data Code](10-Writing-Efficient-and-Testable-Data-Code.md); productionizing: [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md).
- In The-Distinguished-Engineer: [Python the language](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md), [cProfile and sampling profilers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-cProfile-Tachyon-and-Sampling-Profilers.md) for how the profilers measure, and [pdb and debugpy](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-pdb-debugpy-and-Remote-Attach.md).
- Labs: [shell and notebook command notebooks](../90-Archive/03-Python/Commands) and [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code).

## Further reading

- VanderPlas, *Python Data Science Handbook* (2nd ed.), chapters 1 to 3 on IPython, magics, debugging and profiling ([free online](https://jakevdp.github.io/PythonDataScienceHandbook/)).
- [IPython built-in magic commands](https://ipython.readthedocs.io/en/stable/interactive/magics.html) and the [autoreload extension](https://ipython.readthedocs.io/en/stable/config/extensions/autoreload.html).
- [uv documentation](https://docs.astral.sh/uv/): projects, `uv.lock`, `uv run`.
- [Project Jupyter documentation](https://docs.jupyter.org/en/latest/) and [VS Code Jupyter notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks).
- Pimentel, Murta, Braganholo and Freire, "A large-scale study about quality and reproducibility of Jupyter notebooks", MSR 2019.
- Wilson et al., "Good enough practices in scientific computing", *PLOS Computational Biology* (2017).
- [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html) and [Jupytext](https://jupytext.readthedocs.io/).
