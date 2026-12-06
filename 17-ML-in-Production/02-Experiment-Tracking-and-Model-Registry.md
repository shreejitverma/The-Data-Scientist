---
type: concept
level: core
track: [ml]
status: solid
prereqs: [from-notebook-to-production-code, hyperparameter-optimization]
est_hours: 3
sources: [Zaharia et al - Accelerating the Machine Learning Lifecycle with MLflow - IEEE Data Eng Bull 2018, Sculley et al - Hidden Technical Debt in Machine Learning Systems - NeurIPS 2015, Cawley and Talbot - On over-fitting in model selection - JMLR 2010, https://mlflow.org/docs/latest/ml/model-registry/, https://dvc.org/doc]
---

# Experiment Tracking and Model Registry

An experiment you cannot reconstruct is an anecdote.
Tracking turns every training run into a record you can query, compare and reproduce; the registry turns the chosen run into a versioned, governable deployable.

## TL;DR

- Log five things per run: parameters (the resolved config), metrics (with the split they came from), artifacts (model, plots, predictions), the data version and the code version; anything missing makes the run unreproducible.
- Identify data and artifacts by content hash, not by file name: a one-cell change in the training table must change the data id.
- The best validation score of a sweep is selected, so it is biased upward in expectation; report the untouched test score of the selected run.
  On one split that bias can hide in split noise: here every run, selected or not, scored about 0.007 lower on test than on validation, and the winner's drop was within 0.002 of that average.
- A registry stores immutable model versions and movable pointers (aliases such as `champion`, or the older stages Staging and Production); promotion and rollback are pointer moves, not retraining.
- Promote a challenger only through a gate: a paired comparison on the same test rows whose confidence interval excludes zero (here a gain of about $+0.015$ AUC with a 95 percent interval whose lower end is above 0.005), plus guardrail checks.
- Lineage is the chain model version to run to data version and code version; it answers "what exactly is serving, and what trained it?".

## Learning objectives

- List what a run record must contain and explain what breaks when each item is missing.
- Fingerprint a dataset and a model artifact by content.
- Read a sweep's results without fooling yourself about the winner's score.
- Explain model versions, aliases and stages, and implement promotion and rollback as pointer moves.
- Design a promotion gate with a paired statistical comparison and guardrails.
- Map these concepts onto MLflow's tracking and registry APIs.

## Core concepts

### Why track experiments

Without tracking, the answer to "which settings produced the model in production?" lives in a notebook cell someone overwrote.
A tracker gives each run an id and stores its inputs and outputs in a queryable place.
Three needs drive it:

1. **Reproducibility**: rebuild any past model exactly.
2. **Comparison**: compare runs on the same metric, split and data, and see what changed.
3. **Governance**: show an auditor what is in production, who approved it and what it was trained on.

### What to log

| Item | Example | What breaks without it |
| :--- | :--- | :--- |
| Parameters | Resolved config: `learning_rate=0.03`, `max_leaf_nodes=31`, seed | Cannot rerun the run |
| Metrics | `val_auc`, `test_auc`, per-segment metrics, training time | Cannot compare runs; metric names drift |
| Artifacts | Model file, preprocessing pipeline, feature list, plots, out-of-fold predictions | Cannot deploy or debug the run |
| Data version | Content hash of the training table, or a snapshot id or DVC hash | A rerun silently trains on different data |
| Code version | Git commit SHA, plus a flag if the working tree was dirty | Cannot tell which feature logic produced it |
| Environment | Library versions or lock-file hash, hardware | Unpickling or numerical differences surprise you later |

> [!tip] Intuition
> A run record is a function call written down: `model = train(code, data, config, environment)`.
> Log every argument and the return value, and the call can be replayed.

Metric names need a convention, for example `<split>_<metric>` such as `val_auc` and `test_auc`, so comparisons across months stay meaningful.
Log the split definition too; a `val_auc` computed on a random split is not comparable with one computed on a time split.

### Content addressing

Identify data and artifacts by a hash of their bytes.
Two files with the same name can differ; two blobs with the same SHA-256 do not (in practice).

- **Data**: hash a canonical serialization of the training table (row hashes plus column names), or use the snapshot id of a versioned table (Delta, Iceberg) or a DVC-tracked file hash.
- **Artifacts**: store each blob under its own hash; identical models deduplicate automatically and nothing can overwrite a stored artifact.
- **Code**: the git commit SHA is already a content hash; refuse to log a run from a dirty working tree, or log the diff.

DVC (Data Version Control) applies the same idea to large files: git tracks a small pointer file holding the hash, and the bytes live in remote storage.
Lakehouse table formats give you time travel by snapshot id, which plays the same role for tables.

### Reading a sweep honestly

A hyperparameter sweep is a selection procedure.
The maximum of many noisy validation scores is biased upward, because the winner is partly the run that got lucky on the validation rows (Cawley and Talbot, 2010).

$$
E\left[\max_k \widehat{\text{score}}_k\right] \ge \max_k E\left[\widehat{\text{score}}_k\right].
$$

The fix is structural: select on validation, then report the selected run's score on a test set that played no part in selection, or use nested cross-validation ([Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
Log the number of runs too: a winner out of 200 runs deserves more skepticism than a winner out of 3.

### The model registry

A registry sits between experiments and deployment.

```mermaid
flowchart LR
    R1[Run 00] --> V1[Version 1]
    R2[Selected run] --> V2[Version 2]
    V1 -. alias champion before .-> S[Serving]
    V2 -- alias champion after promotion --> S
    V2 --> L[Lineage: selected run, data fingerprint, code hash]
```

- A **registered model** is a name, such as `churn-classifier`.
- A **version** is an immutable pointer to one run's artifact; versions are numbered 1, 2, 3 and never edited.
- An **alias** (current MLflow releases) is a movable label such as `champion` or `challenger`; serving loads `models:/churn-classifier@champion`.
- **Stages** (None, Staging, Production, Archived) are the older MLflow mechanism for the same idea; MLflow now documents them as deprecated in favor of aliases and tags.

Promotion moves the `champion` alias to a new version; rollback moves it back.
Neither retrains anything, which is why rollback can take seconds.

### Promotion gates

A promotion gate is a checklist the challenger must pass before the alias moves:

```mermaid
flowchart TD
    A[Challenger registered] --> B{Schema and artifact checks pass?}
    B -- no --> X[Reject]
    B -- yes --> C{Paired test-set gain, CI excludes 0?}
    C -- no --> X
    C -- yes --> D{Guardrails: every key segment, calibration, latency?}
    D -- no --> X
    D -- yes --> E[Shadow or canary in production]
    E --> F{Online metrics hold?}
    F -- yes --> G[Move champion alias]
    F -- no --> X
```

Use a **paired** comparison: score both models on the same test rows and bootstrap the difference.
Pairing cancels the row-level difficulty both models share, so the interval is far tighter than comparing two independent confidence intervals.
Guardrails catch a model that wins on average and loses badly on a segment; see [Testing ML Systems](04-Testing-ML-Systems.md) and [Fairness and Bias](06-Fairness-and-Bias-in-Machine-Learning.md).

### MLflow in practice

MLflow is the most common open-source tracker; Weights and Biases, Neptune and Comet offer hosted equivalents with the same concepts.
Not executed here (MLflow is not installed in this vault's environment):

```python
import mlflow
from mlflow import MlflowClient

mlflow.set_experiment("churn")
with mlflow.start_run(run_name="hgb-lr0.03-leaves31") as run:
    mlflow.log_params(cfg_dict)  # resolved config
    mlflow.set_tags({"git_sha": git_sha, "data_id": data_id})
    model.fit(X_tr, y_tr)
    mlflow.log_metric("val_auc", val_auc)
    mlflow.log_metric("test_auc", test_auc)
    mlflow.sklearn.log_model(model, name="model", registered_model_name="churn-classifier")

client = MlflowClient()
client.set_registered_model_alias("churn-classifier", "champion", version=2)
champion = mlflow.sklearn.load_model("models:/churn-classifier@champion")
```

`mlflow.autolog()` captures parameters and metrics for scikit-learn, LightGBM, XGBoost and PyTorch automatically, but it cannot know your data version or your split; log those yourself.
Platform-level registries and lineage graphs (SageMaker Model Registry, Vertex AI Model Registry, Kubeflow metadata) are covered in [MLOps Pipelines on SageMaker and Vertex AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) in The-Distinguished-Engineer, including why its step cache must key on content hashes.

## Worked examples

All numbers below are computed in [code/experiment_tracking_and_model_registry.py](code/experiment_tracking_and_model_registry.py), which builds a minimal tracker and registry from the standard library so every moving part is visible.

### Example 1: a logged sweep with lineage

A histogram gradient boosting classifier is swept over 3 learning rates and 4 leaf counts on a 6,000-row synthetic problem split 50/25/25 into train, validation and test.

- 12 runs are appended to a JSON-lines log, each with params, `val_auc`, `test_auc`, the data id, the code id and the artifact hash.
- The data id is a hash of row hashes plus column names: recomputing it gives the same value, and adding $10^{-9}$ to a single cell changes it.
- The 12 model artifacts are stored under 12 distinct content hashes.

### Example 2: the winner's score

- Several runs sit within 0.002 of the top validation AUC of about 0.94, so the top runs are within the noise of each other and which one wins can differ by platform.
- Every one of the 12 runs, including the worst, scores lower on test than on validation, by about 0.007 on average: this validation quarter is simply easier than the test quarter.
- Each near-top run drops within 0.002 of that average, and its test score is within 0.005 of the best test score of any run.
  On this split the winner's selection optimism is too small to separate from split noise, and selection still picked a genuinely strong model.
- The worst run (learning rate 0.03, 4 leaves) scores about 0.93 on validation.

Report the test score anyway.
The validation figure was used to pick the winner, so it is biased upward in expectation even when one split cannot show it, and the bias grows with the number of runs and the noise in the metric.
A drop from validation to test is evidence of selection optimism only when the winner drops more than the runs that were never selected.

### Example 3: promotion and rollback

The registry starts with run 00 (4 leaves, test AUC about 0.92) as version 1 under the alias `champion`.
The sweep winner is registered as version 2 under `challenger`.

- Paired bootstrap over the same test rows, 1,000 resamples: a mean AUC gain of about $+0.015$ (between $+0.011$ and $+0.019$), with the 95 percent interval's lower end above 0.005 and its upper end below 0.026.
- The same holds for every run within 0.002 of the top, so the promotion decision does not depend on which near-tied run the sweep selected.
- The interval excludes zero, so the gate moves `champion` to version 2; the alias history is champion to 1, challenger to 2, champion to 2.
- Rollback is a single alias move back to version 1; nothing is retrained, and version 2 still exists for the post-mortem.

## Pitfalls

- **Logging only the metric.**
  Without data and code versions a run cannot be reproduced; enforce the five items with a wrapper or template.
- **Mutable artifact paths.**
  Writing `model.pkl` to the same path every run means the registry points at whatever was written last; store by content hash or run id.
- **Reporting the best validation score.**
  It is biased upward by selection; report the selected run's test score and how many runs were tried.
- **Changing the split between runs.**
  Metrics from different splits are not comparable; log the split definition and keep it fixed across a comparison.
- **Promoting on unpaired intervals.**
  Two overlapping independent intervals can hide a clear paired gain, and a lucky resample can hide a loss; compare on the same rows.
- **Treating the registry as a file share.**
  A version is immutable; if someone can overwrite the artifact behind version 3, lineage and rollback are both fiction.
- **Autolog as a strategy.**
  Autologging captures hyperparameters but not data lineage, split, or business metrics; add them explicitly.
- **Hundreds of runs with no naming.**
  Use run names and tags (purpose, ticket, owner) so a search six months later finds the right run.

## Flashcards

#flashcards/ds/ops

What five things must every training run log?
?
Parameters (the resolved config), metrics with their split, artifacts, the data version and the code version (plus environment versions when possible).

Why identify data by content hash rather than by file name?
?
The same name can hold different bytes; a content hash changes whenever any cell changes, so a run's data id truly identifies what it trained on.

Why is the best validation score in a sweep optimistic?
?
The winner is selected partly for luck on the validation rows, so the expected maximum exceeds the maximum expected score.
Report the selected run's score on an untouched test set.

What is the difference between a model version and an alias?
?
A version is an immutable pointer to one run's artifact; an alias such as champion is a movable label that serving resolves to a version.

How is rollback done with a registry?
?
Move the serving alias back to the previous version; no retraining, and the bad version stays for the post-mortem.

Why compare champion and challenger with a paired bootstrap?
?
Both models are scored on the same rows, so shared row difficulty cancels in the difference and the interval is much tighter than for two separate scores.

What does lineage connect?
?
A deployed model version to the run that produced it, and that run to its data version, code version and config.

What does MLflow autolog not capture that you must log yourself?
?
The data version, the split definition, business or segment metrics, and the reason for the run.

## Connections

- Before this: [From Notebook to Production Code](01-From-Notebook-to-Production-Code.md) and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- Next: [Model Serialization and Serving](03-Model-Serialization-and-Serving.md) for what happens after the alias moves, and [Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md) for when a new version is needed.
- Related: [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) for DVC and environments.
- In The-Distinguished-Engineer: [MLOps Pipelines on SageMaker and Vertex AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) for platform registries, lineage metadata stores and step caching.
- In The-Quant-Prep: [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) on versioning and safe rollback for trading models.
- Labs: [Kaggle Titanic notebook](../90-Archive/08-Machine-Learning/Kaggle) is a good candidate to retrofit with a run log and registry.

## Further reading

- Zaharia et al., "Accelerating the Machine Learning Lifecycle with MLflow", *IEEE Data Engineering Bulletin* 41(4), 2018.
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015: why lineage and configuration management matter.
- Cawley and Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation", *JMLR* 11 (2010).
- [MLflow Model Registry documentation](https://mlflow.org/docs/latest/ml/model-registry/): versions, aliases and the deprecation of stages.
- [DVC documentation](https://dvc.org/doc): data versioning with git pointer files.
