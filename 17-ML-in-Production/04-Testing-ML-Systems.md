---
type: concept
level: core
track: [ml]
status: solid
prereqs: [from-notebook-to-production-code, data-validation-and-contracts, writing-efficient-and-testable-data-code]
est_hours: 3
sources: [Breck et al - The ML Test Score - A Rubric for ML Production Readiness and Technical Debt Reduction - IEEE BigData 2017, Ribeiro Wu Guestrin and Singh - Beyond Accuracy - Behavioral Testing of NLP Models with CheckList - ACL 2020, Sculley et al - Hidden Technical Debt in Machine Learning Systems - NeurIPS 2015, Polyzotis et al - Data Validation for Machine Learning - MLSys 2019, https://docs.pytest.org/en/stable/]
---

# Testing ML Systems

In ordinary software the code is the behavior, so testing the code tests the behavior.
In ML the behavior is learned from data, so you must test the data, the learned model and the pipeline that connects them.

## TL;DR

- Test three layers: **data** (schema, ranges, uniqueness, distributions at every boundary), **model** (behavior on chosen inputs, not just one aggregate metric), and **pipeline and infrastructure** (reproducible training, integration, rollback).
- Behavioral model tests come in three kinds (Ribeiro et al., 2020): minimum functionality (obvious cases must be right), invariance (irrelevant changes must not move the prediction) and directional expectation (a known-direction change must move it the right way).
- A directional test found that an unconstrained boosting model lowered predicted default risk for about 38 percent of applicants when their credit utilization rose; a monotone-constrained model had zero violations and, here, a higher AUC (about 0.75 versus about 0.69).
- A metric regression test compares a candidate with a stored baseline using a tolerance set from sampling noise (here $2 \times$ bootstrap SE, about 0.028 AUC); it catches a broken key feature but missed a broken minor one, so it is necessary, not sufficient.
- Breck et al.'s ML Test Score has 28 tests in four sections; each scores 0.5 if done manually and 1 if automated, and the final score is the minimum section total, so the weakest area (usually monitoring) sets it.

## Learning objectives

- Write data tests for schema, ranges, uniqueness and label sanity, and say where in the pipeline they run.
- Design minimum functionality, invariance and directional tests for a tabular or text model.
- Build a metric regression test with a noise-aware tolerance.
- Explain why an aggregate metric gate misses real breakage, and what complements it.
- Score a team on the ML Test Score rubric and choose what to fix first.
- Organize ML tests in pytest so they run in CI in a sensible time.

## Core concepts

### Why ML needs different tests

A unit test asserts that `f(x) == y` for a known `y`.
A trained model has no such oracle for most inputs, and its behavior changes whenever the data does.
Sculley et al. (2015) call the result "hidden technical debt": failures appear as slightly worse numbers, not exceptions.

```mermaid
flowchart LR
    D[Raw data] -->|data tests| F[Features]
    F -->|feature unit tests| T[Training]
    T -->|model tests| M[Model artifact]
    M -->|regression and behavioral gates| R[Registry]
    R -->|integration and canary| S[Serving]
    S -->|monitoring tests| D
```

| Layer | What can break | Tests |
| :--- | :--- | :--- |
| Data | Schema changes, units, duplicates, nulls, label leakage, distribution shift | Schema and range checks, uniqueness, label sanity, distribution comparisons |
| Feature code | Off-by-one windows, timezone bugs, wrong joins | Unit tests on tiny hand-built frames, property tests |
| Model | Learned shortcuts, wrong directions, bad segments, instability | Behavioral tests, slice metrics, metric regression tests |
| Pipeline | Nondeterminism, training-serving skew, broken artifacts | Reproducibility test, end-to-end smoke test, parity test |
| Production | Drift, staleness, latency regressions | Monitors with alerts ([Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md)) |

### Data tests

Data tests are assertions about a batch, run at the boundary where data enters your system and again before training and scoring.

- **Schema**: required columns present, dtypes as expected, no unexpected columns silently used.
- **Validity**: ranges (a rate in $[0, 1]$), allowed categories, non-negative counts.
- **Uniqueness**: primary keys unique, no duplicated events.
- **Completeness**: null share per column under a threshold, row counts within an expected band.
- **Label sanity**: labels in the allowed set, base rate within a plausible range.
- **Distribution**: summary statistics or drift statistics against a reference window.

Libraries such as pandera and Great Expectations express these as declarative schemas; [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md) covers them.
The tests are cheap and catch the most common production incident in ML: the data changed and nobody told the model.

> [!tip] Intuition
> A data test is a contract with the upstream team written in code.
> When it fails, you have learned about a change before the model learned the wrong thing from it.

### Behavioral model tests

Ribeiro, Wu, Guestrin and Singh (CheckList, ACL 2020) gave the vocabulary, originally for NLP; it transfers directly to tabular models.

| Test type | Idea | Tabular example | NLP example |
| :--- | :--- | :--- | :--- |
| Minimum functionality (MFT) | Simple, obvious cases must be right | A low-utilization, high-income, long-tenure applicant scores low risk | "I love this product" is positive |
| Invariance (INV) | A label-preserving change must not move the prediction | Shuffling the customer id, or changing a name field | Swapping a person's name or a city |
| Directional expectation (DIR) | A change with known direction must move the score that way | Raising utilization must not lower risk | Adding "not good at all" must not raise positivity |

Invariance tests double as fairness probes: swap a protected attribute or a proxy and measure how much predictions move ([Fairness and Bias](06-Fairness-and-Bias-in-Machine-Learning.md)).
Directional tests encode domain knowledge; when the domain direction is certain, enforce it in the model with monotonic constraints (supported by scikit-learn's `HistGradientBoosting*`, LightGBM and XGBoost) rather than only testing it.

Report each behavioral test as a **failure rate** over a test population, not pass or fail on one row, and set a threshold per test: 0 for a hard constraint, a small rate for softer expectations.

### Slice tests

An aggregate metric averages over segments.
A model can improve overall while getting worse for new customers, a region or a device type.
Define the important slices up front (from the business, not from the data after the fact), and assert per-slice metrics against per-slice baselines.
Small slices have wide intervals, so use bootstrap intervals and avoid hair-trigger thresholds.

### Metric regression tests

Store the accepted model's test metric in the repository and fail CI when a candidate falls below it by more than noise:

$$
\text{pass} \iff \widehat{\text{AUC}}_{\text{candidate}} \ge \text{AUC}_{\text{baseline}} - k \cdot \widehat{\text{SE}}, \qquad k \approx 2 .
$$

Estimate the SE by bootstrapping the test set.
Without a tolerance the test flaps on harmless noise; with too wide a tolerance it misses real damage.
Pair it with the behavioral and slice tests: an aggregate gate is blind to breakage that touches a minor feature or a small segment.

### Pipeline and infrastructure tests

- **Reproducibility**: train twice with the same seed and data and assert identical prediction hashes ([From Notebook to Production Code](01-From-Notebook-to-Production-Code.md)).
- **Smoke test**: run the whole pipeline end to end on a 1,000-row sample in CI, in seconds.
- **Overfit a tiny batch**: a model that cannot memorize 50 rows has a bug ([Debugging and Practical Deep Learning](../11-Deep-Learning/12-Debugging-and-Practical-Deep-Learning.md)).
- **Training-serving parity**: send the same rows through the training and serving paths and assert equal outputs ([Model Serialization and Serving](03-Model-Serialization-and-Serving.md)).
- **Artifact load test**: load the saved artifact in a clean environment and score a fixture.
- **Rollback drill**: verify that moving the registry alias back actually restores the old predictions.

Organize them by cost: fast unit and data tests on every commit, smoke and behavioral tests on every pull request, full retraining and slice evaluation nightly or before promotion.
General testing practice (pytest, fixtures, CI) belongs to The-Distinguished-Engineer's [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md); [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md) covers pytest for DataFrames.

### The ML Test Score

Breck, Cai, Nielsen, Salib and Sculley (IEEE BigData 2017) distilled Google's experience into 28 tests, 7 in each of four sections:

| Section | Example tests |
| :--- | :--- |
| Data | Feature expectations are captured in a schema; all features are beneficial; no feature costs too much; data pipeline has privacy controls; all input feature code is tested |
| Model | Model specs are reviewed; offline and online metrics correlate; hyperparameters are tuned; staleness impact is known; a simpler model is not better; quality is sufficient on important slices; the model is tested for inclusion |
| ML infrastructure | Training is reproducible; model specs are unit tested; the full pipeline is integration tested; quality is validated before serving; a single example can be debugged step by step; models are canaried; serving models can be rolled back |
| Monitoring | Dependency changes notify you; data invariants hold in training and serving; training and serving features compute the same values; models are not too stale; models are numerically stable; no regressions in speed, latency, throughput or memory; no regression in prediction quality on served data |

Scoring: half a point for a test executed manually with documented results, one point for a test automated and run repeatedly.
Sum within each section, and take the **minimum** of the four section totals as the final score.
The minimum is deliberate: a team cannot compensate for no monitoring with excellent model tests.
The paper reads a final score of 0 as more of a research project than a production system, above 1 and up to 2 as a first pass at basic productionization, 3 to 5 as strong automated testing and monitoring, and above 5 as exceptional.

## Worked examples

All numbers below are computed in [code/testing_ml_systems.py](code/testing_ml_systems.py), on a synthetic credit-default table of 8,000 applicants (12.2 percent defaults in the test split) with utilization, late payments, income and account age.

### Example 1: data tests catch a units change

Seven checks (columns present, unique ids, no nulls, utilization in $[0, 1]$, non-negative integer late payments, binary label, base rate between 5 and 40 percent) all pass on the clean batch.
A second batch arrives with 100 rows of utilization in percent and 5 duplicated rows.
Exactly two checks fail: `customer_id unique` and `utilization in [0, 1]`.
Without them, the model would score those 100 applicants as having utilization of about 3 to 73, far outside anything it trained on, and return confident nonsense.

### Example 2: behavioral tests on two models

Two histogram gradient boosting models are trained on the same 70 percent split: one unconstrained, one with monotonic constraints (risk increasing in utilization and late payments, decreasing in income and account age).
Each model is a pipeline that receives the whole customer record, customer id included, and selects its own feature columns, as it would in serving.

| Test | Unconstrained | Monotone |
| :--- | ---: | ---: |
| Test AUC | about 0.69 | about 0.75 |
| DIR: share of applicants whose risk falls when utilization rises by 0.05 | about 0.38 | 0.000 |
| DIR: share whose risk falls with one more late payment | about 0.11 | 0.000 |
| INV: max change when customer id is shuffled in the record | 0 | 0 |
| MFT: safe prototype below 0.10 and risky prototype above 0.50 | pass | pass |

The invariance test has teeth because the id reaches the pipeline: a third model that also reads the customer id moves some prediction by more than 0.5 when the ids are shuffled, and fails.
The unconstrained model would tell about 38 percent of applicants that maxing out their card lowers their risk, a decision no lender could defend.
Here the constraint also helped AUC because the unconstrained model overfit noise; constraints do not always raise AUC, but they always make the model's behavior match the domain.

### Example 3: a metric regression gate and its blind spot

The accepted monotone model's test AUC, about 0.75, is stored as the baseline; a 500-resample bootstrap gives SE about 0.014, so the tolerance is twice that, about 0.028, and the gate is $\text{AUC} \ge$ about 0.72.

- A healthy retrain, the same monotone model fitted on the 70 percent training split of a fresh batch of 8,000 applicants, scores about 0.75 on the same test rows and passes.
- A candidate whose utilization feature is broken (every value frozen at the mean, as when an upstream join fails) scores about 0.71 and fails the gate.
- A candidate whose account-age feature is broken scores about 0.73 and **passes**, although a real feature has died.

The aggregate gate caught the catastrophic failure and missed the quiet one; the data test on account age (a sudden zero variance) or a per-feature drift monitor would have caught it.

### Example 4: an ML Test Score

A team self-scores each of the 28 tests at 0, 0.5 or 1:

| Section | Total |
| :--- | ---: |
| Data | 4.0 |
| Model | 5.5 |
| Infrastructure | 5.0 |
| Monitoring | 1.5 |

The final score is the minimum, 1.5: a first pass at basic productionization.
The next investment is obvious: monitoring, not another round of model tests.

## Pitfalls

- **Testing only the aggregate metric.**
  It misses directional errors, slice regressions and quiet feature breakage; add behavioral, slice and data tests.
- **Zero-tolerance metric gates.**
  A gate that fails on noise gets disabled within a week; set the tolerance from a bootstrap SE.
- **Writing slices after looking at results.**
  Slices chosen because the model does well on them prove nothing; fix the slice list in advance.
- **Randomness in tests.**
  Unseeded models make tests flaky; seed everything and limit thread counts so results are identical across machines.
- **Retraining the full model in every CI run.**
  Slow CI gets skipped; run unit, data and smoke tests on a small sample per commit, full evaluation nightly.
- **Testing a directional rule the model cannot obey.**
  If a direction is a hard requirement, enforce it with monotonic constraints and keep the test as a guard.
- **Treating data tests as someone else's job.**
  The model consumes the data, so the model owner writes the expectations that protect it.
- **Behavioral tests with one example.**
  A single prototype passing tells you little; report failure rates over a population of perturbed rows.

## Flashcards

#flashcards/ds/ops

Name the three CheckList behavioral test types.
?
Minimum functionality (obvious cases must be right), invariance (label-preserving changes must not move the prediction) and directional expectation (known-direction changes must move it the right way).

Give a directional test for a credit-risk model.
?
Raise each applicant's utilization by a small amount and assert that predicted risk never falls; report the share of rows that violate it.

How do you set the tolerance of a metric regression test?
?
Bootstrap the test set to estimate the metric's standard error and allow a drop of about two standard errors below the stored baseline.

Why is an aggregate metric gate not enough?
?
A broken minor feature or a degraded small segment can move the aggregate less than the tolerance, so the gate passes a damaged model.

How is the ML Test Score computed?
?
28 tests in four sections of 7; each test scores 0.5 if done manually and 1 if automated; sum per section and take the minimum section total.

Why does the ML Test Score take the minimum over sections?
?
Strength in one area cannot compensate for a gap in another; a system with no monitoring is unsafe however good its model tests are.

What is the cheapest test that catches the most production ML incidents?
?
A data test at the input boundary: schema, ranges, uniqueness and null rates, because most incidents start with an unannounced data change.

What should run on every commit versus nightly?
?
Every commit: unit, data and smoke tests on a small sample in seconds.
Nightly or pre-promotion: full retraining, slice evaluation and behavioral suites.

## Connections

- Before this: [From Notebook to Production Code](01-From-Notebook-to-Production-Code.md), [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md) and [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md).
- Next: [Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md), which extends tests into production, and [Fairness and Bias](06-Fairness-and-Bias-in-Machine-Learning.md), where invariance tests become fairness audits.
- Related: [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) for monotonic constraints and [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for diagnosing failed behavioral tests.
- In The-Distinguished-Engineer: [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) for general testing and CI, and [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) for offline evaluation pipelines as statistical experiments.
- Labs: [Writing Functions in Python](../90-Archive/03-Python/Writing-Functions-in-Python) and the [MapReduce job with its test file](../90-Archive/17-Big-Data-and-Cloud/MapReduce).

## Further reading

- Breck, Cai, Nielsen, Salib and Sculley, "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction", IEEE BigData 2017.
- Ribeiro, Wu, Guestrin and Singh, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020.
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015.
- Polyzotis, Zinkevich, Roy, Breck and Whang, "Data Validation for Machine Learning", MLSys 2019.
- [pytest documentation](https://docs.pytest.org/en/stable/).
