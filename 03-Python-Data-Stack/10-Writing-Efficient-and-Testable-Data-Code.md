---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [environments-notebooks-and-tooling, pandas-performance-and-memory]
est_hours: 4
sources: [Breck Cai Nielsen Salib and Sculley - The ML test score - a rubric for ML production readiness and technical debt reduction - IEEE Big Data 2017, Sculley et al - Hidden technical debt in machine learning systems - NeurIPS 2015, Claessen and Hughes - QuickCheck - ICFP 2000, MacIver Hatfield-Dodds et al - Hypothesis - a new approach to property-based testing - JOSS 2019, https://pandas.pydata.org/docs/reference/testing.html, https://pandera.readthedocs.io/, https://docs.pytest.org/]
---

# Writing Efficient and Testable Data Code

Analysis code fails quietly: a join drops rows, a unit changes upstream, a filter keeps the wrong customers, and the chart still renders.
The defense is the same as in any software, adapted to data: small pure functions, explicit schemas, tests that check known answers and invariants, and profiling before optimizing.

## TL;DR

- Move logic out of notebook cells into small **pure functions** (DataFrame in, DataFrame out, no mutation, no hidden globals); the notebook then only calls and displays.
- Validate data at **boundaries** (after reading, before writing, before modeling) against a schema: columns, dtypes, nullability, ranges, uniqueness.
  A five-rule check caught all five problems in a bad batch.
- Test data code with **known-answer tests** on tiny fixtures (`pd.testing.assert_frame_equal`), **invariant tests** (idempotence, no input mutation, shares sum to 1, row counts preserved), and **golden-output** regression tests.
- **Property-based testing** generates many random inputs and checks an invariant: 500 random frames exposed a divide-by-zero bug in 264 cases and shrank it to a single row.
- **Profile, then optimize**: cProfile put essentially all of a pipeline's time in one `apply`, and replacing it with a vectorized expression made the pipeline more than 10 times faster with identical output.

## Learning objectives

- Refactor notebook code into pure, typed, composable functions.
- Write a schema for a DataFrame and validate data at pipeline boundaries.
- Write pytest tests for data transformations: fixtures, known answers, invariants and regressions.
- Explain property-based testing and design invariants worth testing for data code.
- Profile a pandas pipeline with cProfile and line-level tools, fix the hot spot and verify the fix.

## Core concepts

### Functions over cells

A notebook cell that reads globals, mutates `df` in place and prints a result cannot be tested, reused or reasoned about in isolation.
The same logic as a function can:

```python
def clean_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize country codes, drop rows without a price, remove duplicate orders."""
    return (
        raw.assign(country=lambda d: d["country"].str.strip().str.upper())
        .dropna(subset=["price"])
        .drop_duplicates(subset=["order_id"])
        .reset_index(drop=True)
    )
```

Properties that make data functions testable:

- **Pure**: output depends only on inputs; no reading files or globals inside, no in-place mutation of the argument (pandas 3 copy-on-write makes accidental mutation through views impossible, but `df["x"] = ...` on the argument still mutates the caller's object).
- **Small and named for what they compute**: `clean_orders`, `add_revenue`, `country_share`, each one step of a [method chain](03-pandas-Data-Model-Indexing-and-Selection.md).
- **I/O at the edges**: one function reads, one writes, everything in between transforms DataFrames, so tests never need real files.
- **Configuration as arguments**: thresholds and dates are parameters with defaults, not constants buried in code.

The path from here to a package with a CLI, configuration and logging is [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md).

### Type hints for DataFrames

`def f(df: pd.DataFrame) -> pd.DataFrame` tells a reader and a type checker (with `pandas-stubs`) that a frame goes in and out, but nothing about its columns.
Two ways to say more:

- Document the expected columns in the docstring and enforce them with a schema check at runtime.
- Use a schema library whose models double as types, as in pandera:

```python
import pandera.pandas as pa                        # not installed here: illustrative snippet
from pandera.typing import DataFrame, Series

class Orders(pa.DataFrameModel):
    order_id: Series[int] = pa.Field(unique=True)
    country: Series[str]
    price: Series[float] = pa.Field(ge=0)
    qty: Series[int] = pa.Field(ge=1)

@pa.check_types                                    # validates the argument and return value
def add_revenue(orders: DataFrame[Orders]) -> DataFrame[Orders]:
    return orders.assign(revenue=orders["price"] * orders["qty"])
```

Great Expectations expresses the same checks as "expectations" stored and reported separately from code; contracts between teams are the subject of [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md).

### Validating at boundaries

```mermaid
flowchart LR
    R[(Raw source)] --> V1{Validate<br/>raw schema}
    V1 -- fail --> Q[Quarantine and alert]
    V1 -- pass --> T[Pure transforms<br/>clean, join, features]
    T --> V2{Validate<br/>output schema<br/>and invariants}
    V2 -- fail --> Q
    V2 -- pass --> W[(Model, report,<br/>or table)]
```

The checks worth writing for nearly every table:

| Check | Catches |
| :--- | :--- |
| Required columns present | Upstream renames, wrong file |
| dtype per column | Integers read as floats because of a missing value, IDs as numbers |
| Not null where required | Broken joins, partial loads |
| Ranges and allowed values | Unit changes, negative prices, new category codes |
| Uniqueness of keys | Duplicate loads, many-to-many joins |
| Row count within expected bounds | Truncated or doubled loads |
| Referential integrity | Orders whose customer does not exist |

Fail loudly: a validation error should stop the pipeline or quarantine the batch, never just log a warning that nobody reads.

### Testing data code with pytest

[pytest](https://docs.pytest.org/) collects functions named `test_*` and reports failed `assert` statements with the values involved.
Test layers for data code:

| Test type | What it asserts | Example |
| :--- | :--- | :--- |
| Known answer | Exact output for a tiny hand-made input | `clean_orders` of 5 rows gives these 3 rows |
| Invariant | A property that must hold for any input | Cleaning twice equals cleaning once; input not mutated; shares sum to 1 |
| Edge case | Empty frames, all-missing columns, a single row, a zero-total group | `country_share` of an empty frame |
| Schema | Output satisfies the declared schema | `validate(out, ORDER_SCHEMA) == []` |
| Golden output | Output on a fixed realistic input matches a stored snapshot | Hash or saved Parquet of a report |
| Statistical | A model or metric lands in a tolerance band | AUC on a fixed sample within 0.01 of baseline |

Use `pd.testing.assert_frame_equal` and `assert_series_equal` rather than `df.equals` in tests: they report which column, dtype or value differs, and accept `check_dtype=False`, `rtol` and `atol` when exact equality is wrong.
Keep fixtures tiny and readable (5 rows that a reviewer can check by eye), and parametrize edge cases with `@pytest.mark.parametrize`.
General testing practice, CI and test design are in [TDE: Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md); testing models in production (invariance, directional and minimum-functionality tests, the ML test score) is [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md).

### Property-based testing

A known-answer test checks the inputs you thought of.
A **property-based test** states an invariant and lets a generator try hundreds of inputs you did not think of, then **shrinks** any failure to a minimal example (QuickCheck, Claessen and Hughes 2000; Hypothesis in Python).

```python
from hypothesis import given, strategies as st                 # not installed here: snippet
from hypothesis.extra.pandas import column, data_frames

@given(data_frames([column("g", elements=st.integers(0, 3)),
                    column("x", elements=st.floats(0, 10))]))
def test_shares_sum_to_one(df):
    if df.empty:
        return
    sums = share_within_group(df).groupby(df["g"]).sum()
    assert np.allclose(sums, 1.0)
```

Good invariants for data code:

- **Conservation**: totals before and after a reshape, join or filter relate exactly (a left join with `validate="many_to_one"` preserves the left row count and the sum of left columns).
- **Idempotence**: cleaning, deduplication and normalization applied twice equal applied once.
- **Round trips**: `melt` then `pivot`, write then read, encode then decode return the original.
- **Metamorphic relations**: shuffling input rows does not change an aggregate; scaling a feature does not change a tree model's predictions.
- **Bounds**: shares in $[0, 1]$ summing to 1, probabilities in $[0, 1]$, no negative counts.

How Hypothesis generates and shrinks, and how type checkers complement it, is in [TDE: Hypothesis and type checkers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-Hypothesis-and-Type-Checkers-as-Bug-Prevention.md); testing numerical code with tolerances and golden files is in [QP: Testing Trading and Numerical Code](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/14-Testing-Trading-and-Numerical-Code.md).

### Profiling before optimizing

| Tool | Answers | Use |
| :--- | :--- | :--- |
| `%timeit`, `timeit` | How long does this expression take? | Comparing two implementations |
| `cProfile` + `pstats` (`%prun`) | Which functions take the time? | First look at a slow pipeline |
| `line_profiler` (`%lprun`) | Which lines inside a function? | After cProfile names the function |
| py-spy, Scalene (sampling) | Where does a running process spend time, including native code? | Long jobs, production processes |
| `tracemalloc`, Memray, `%memit` | Where is memory allocated, and what is the peak? | Out-of-memory problems |

The loop: measure on realistic data, find the one hot spot, fix it (usually by vectorizing or choosing a better dtype, see [pandas Performance and Memory](07-pandas-Performance-and-Memory.md)), verify the output is unchanged with a test, and measure again.
Profiler internals and pitfalls are in [TDE: cProfile and sampling profilers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-cProfile-Tachyon-and-Sampling-Profilers.md) and [TDE: Memray and line_profiler](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/05-Profiling/Python/Python-Memory-Profiling-Memray-and-Line-Profiler.md).

> [!tip] Intuition
> Tests make optimization safe: the faster version must pass the same tests as the slow one.
> Write the test before the rewrite, not after.

## Worked examples

All numbers below are computed in [code/writing_efficient_and_testable_data_code.py](code/writing_efficient_and_testable_data_code.py).
pytest, Hypothesis, pandera and line_profiler are not installed in this vault's environment, so the tests are plain `test_*` functions (pytest would collect them unchanged), the schema check is a short hand-written equivalent of a pandera schema, and the property test uses a seeded NumPy generator.

### Example 1: five tests for a cleaning function

On a 5-row fixture (a duplicate order, a missing price, padded and lower-case country codes):

- Known answer: `clean_orders` returns orders 1, 2 and 4 with countries `US`, `DE`, `FR`, checked with `assert_frame_equal`.
- Idempotence: cleaning the cleaned frame changes nothing.
- No mutation: the raw fixture is unchanged after the call.
- Invariant: revenue shares by country sum to 1 and equal DE 0.571, FR 0.286, US 0.143.
- Schema: the output passes the order schema.

### Example 2: a schema catches a bad batch

A 3-row batch with a duplicated order id, a missing country, a negative price and a float `qty` containing 0 produces exactly five errors: 1 duplicate in `order_id`, 1 missing value in `country`, 1 value below 0 in `price`, a wrong dtype for `qty`, and 1 value below 1 in `qty`.

### Example 3: a property test finds and shrinks a bug

`share_within_group` divides each value by its group total.
The invariant "shares sum to 1 within every group" is checked on 500 random small frames.
The naive version fails in 264 of them, starting with case 1; the smallest failing input is a single row with `x = 0`, where the group total is 0 and the share is `NaN`.
A fixed version that splits a zero-total group equally passes all 500.
No hand-written fixture had a zero-total group; the generator found it immediately.

### Example 4: profile, fix, verify

A pipeline computes the number of days between two dates with `apply(axis=1)`, filters and aggregates 20,000 rows.
cProfile attributes essentially all of the pipeline's time to the feature function (the example asserts over 90 percent).
Replacing the `apply` with `(df["end"] - df["start"]).dt.days` gives an identical result and a pipeline more than 10 times faster (asserted; typically far more).

### Example 5: a golden fingerprint

The example hashes the rounded output of the full cleaning-and-share pipeline; a regression test stores the hash and fails when any refactor changes the numbers.
Store a readable snapshot (a small CSV or Parquet file) next to the hash so a failure can be diagnosed, and round floats so the test does not break on last-digit noise across platforms.

## Pitfalls

- **Testing only the happy path.**
  Empty frames, single rows, all-missing columns, zero totals and duplicate keys are where data code breaks; test them explicitly or generate them.
- **Fixtures too large to read.**
  A 10,000-row fixture hides what is being tested; use 3 to 10 rows built in the test.
- **Exact float equality.**
  Use `assert_frame_equal` with `rtol`/`atol` or `np.isclose`, with tolerances that match the problem.
- **Validation that only logs.**
  A warning in a log is invisible; fail the run or quarantine the batch.
- **Functions that read globals or files.**
  They cannot be tested without the environment; pass data in, return data out.
- **Optimizing without a test.**
  A rewrite that is 50 times faster and subtly wrong is worse than useless; pin the output first.
- **Optimizing without profiling.**
  The hot spot is usually one `apply`, one exploding merge or one object column; measure before rewriting anything.
- **Golden tests on nondeterministic output.**
  Unsorted groupby results, unseeded randomness and set iteration order make snapshots flaky; sort, seed and round before comparing.

## Flashcards

#flashcards/ds/py

What makes a data-processing function easy to test?
?
It is pure: data in, data out, no global or file reads inside, no mutation of its arguments, configuration passed as parameters.

Where should data be validated in a pipeline?
?
At boundaries: after reading raw data, before writing outputs, and before training or scoring a model.

Name five checks a DataFrame schema should usually enforce.
?
Required columns, dtypes, nullability, value ranges or allowed values, and key uniqueness (plus row-count bounds).

Why prefer `pd.testing.assert_frame_equal` over `df.equals` in tests?
?
It reports exactly which column, dtype or value differs and supports tolerances; `equals` only returns False.

What is property-based testing?
?
Stating an invariant and checking it on many generated inputs, then shrinking any failure to a minimal counterexample.

Give three invariants worth property-testing in data code.
?
Idempotence (clean twice equals clean once), conservation (totals and row counts preserved by joins and reshapes), round trips (melt then pivot returns the original).

What is a golden-output test, and how do you keep it stable?
?
A regression test comparing output on a fixed input to a stored snapshot; sort, seed and round floats so it is deterministic.

Which profiler do you use first on a slow pipeline, and which next?
?
cProfile (`%prun`) to find the slow function, then line_profiler (`%lprun`) to find the slow lines inside it.

Why write the test before optimizing?
?
So the faster version can be verified to produce the same output as the slow one.

Why is a validation warning not enough?
?
Nobody reads logs in time; bad data flows into models and reports.
Fail or quarantine instead.

## Connections

- Before this: [Environments, Notebooks and Tooling](01-Environments-Notebooks-and-Tooling.md) and [pandas Performance and Memory](07-pandas-Performance-and-Memory.md).
- Next: [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) and [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md).
- Related: [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md), [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md), and [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md).
- In The-Distinguished-Engineer: [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) for general testing and CI, [unit testing frameworks compared](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/01-Testing/unit_testing_comparison.md), [pytest fixtures and parametrize examples](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/unittesting_pytest), and [Hypothesis and type checkers](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/18-Developer-Toolchain/03-Debugging/Python/Python-Hypothesis-and-Type-Checkers-as-Bug-Prevention.md).
- In The-Quant-Prep: [Testing Trading and Numerical Code](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/14-Testing-Trading-and-Numerical-Code.md) for float tolerances, metamorphic tests and replay regression.
- Labs: [Writing Functions in Python](../90-Archive/03-Python/Writing-Functions-in-Python) (best practices, context managers, decorators), [Python Data Science Toolbox Part 1](../90-Archive/03-Python/Python-Data-Science-Toolbox-Part-1) and [Part 2](../90-Archive/03-Python/Python-Data-Science-Toolbox-Part-2), and the [MapReduce log parser with its tests](../90-Archive/17-Big-Data-and-Cloud/MapReduce).

## Further reading

- Breck, Cai, Nielsen, Salib and Sculley, "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction", IEEE Big Data 2017: data, model and infrastructure tests as a checklist.
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015: why glue code and unvalidated data dominate ML maintenance.
- [pytest documentation](https://docs.pytest.org/) and [pandas testing functions](https://pandas.pydata.org/docs/reference/testing.html).
- [pandera documentation](https://pandera.readthedocs.io/): DataFrame schemas and typed DataFrame models.
- [Hypothesis documentation](https://hypothesis.readthedocs.io/), including the [pandas and NumPy extras](https://hypothesis.readthedocs.io/en/latest/extras.html); MacIver, Hatfield-Dodds et al., "Hypothesis: A new approach to property-based testing", *Journal of Open Source Software* (2019).
- Claessen and Hughes, "QuickCheck: a lightweight tool for random testing of Haskell programs", ICFP 2000: the origin of property-based testing.
- [line_profiler](https://github.com/pyutils/line_profiler), [tracemalloc](https://docs.python.org/3/library/tracemalloc.html) and [pandas-stubs](https://github.com/pandas-dev/pandas-stubs).
