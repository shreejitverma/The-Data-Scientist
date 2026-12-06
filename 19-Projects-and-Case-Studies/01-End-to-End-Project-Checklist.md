---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [the-data-science-lifecycle, problem-framing-and-success-metrics]
est_hours: 2
sources: [Chapman et al - CRISP-DM 1.0 Step-by-step data mining guide 2000, Sculley et al - Hidden technical debt in machine learning systems - NeurIPS 2015, Breck Cai Nielsen Salib and Sculley - The ML test score - IEEE Big Data 2017, Kaufman Rosset and Perlich - Leakage in data mining - KDD 2011, Gawande - The Checklist Manifesto 2009]
---

# End-to-End Project Checklist

Most failed data-science projects fail at a step nobody wrote down: the wrong question, a leaked feature, a metric that moved by luck, a handoff with no owner.
This checklist walks a project from framing to handoff, names the evidence each step must produce, and links each step to the note that teaches it.

## TL;DR

- A project is a chain of gates; each gate has a question, a piece of evidence, and an owner, and you do not pass it on a feeling.
- Before modeling, estimate the value ceiling: what a perfect model would be worth and what a realistic one keeps.
- Before trusting a model, screen for leakage: any single feature that nearly separates the classes is guilty until proven innocent.
- Before claiming an improvement, know the noise: the same model's test AUC on the archive churn data moves by about 0.06 across random splits.
- Finish with a decision, a handoff and a monitoring plan, not a notebook.

## Learning objectives

- Run a project through nine stages and name the evidence each stage must produce.
- Estimate the value ceiling of a modeling project before building anything.
- Screen a feature table for leakage with single-feature AUCs.
- Quantify split-to-split noise so you can tell a real improvement from luck.
- Write a handoff that a successor can operate without you.

## Core concepts

### Why a checklist

Checklists work in surgery and aviation for the same reason they work in data science: the failures come from skipped steps that every expert knows, not from missing expertise.
A checklist does not tell you how to do a step; it makes sure the step was done and that its evidence exists.
Keep it short enough to use, and attach each item to a concrete artifact (a number, a plot, a document), never to a feeling.

### The nine stages

```mermaid
flowchart TD
    F[1 Frame the decision] --> V{Value ceiling worth it?}
    V -- no --> X[Stop or use a rule]
    V -- yes --> D[2 Acquire and audit data]
    D --> E[3 Explore with questions]
    E --> B[4 Design validation and baselines]
    B --> M[5 Features and models]
    M --> L{Leakage screen clean?}
    L -- no --> D
    L -- yes --> R[6 Evaluate and analyze errors]
    R --> N{Better than baseline beyond noise?}
    N -- no --> M
    N -- yes --> C[7 Decide and communicate]
    C --> P[8 Productionize and hand off]
    P --> O[9 Monitor and review]
    O --> F
```

The loops are the point: a failed leakage screen sends you back to the data, and a gain inside the noise band sends you back to modeling.
This is the [data science lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md) with explicit exit criteria.

### Stage 1: frame the decision

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| What decision does the output change, and who makes it? | One sentence naming the decision and the decision maker | [Problem Framing](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| What is the unit, the label and the prediction time? | A written label definition with its time window | [ML Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md) |
| What is the current process, and how good is it? | The baseline metric of the status quo | [Problem Framing](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| What is a perfect model worth? | A value-ceiling estimate (below) | [Problem Framing](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| Offline metric and online metric | Both named, with the link between them stated | [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Regression Metrics](../08-Machine-Learning-Foundations/09-Regression-Metrics.md) |
| Ethical and privacy constraints | A note on PII, consent and who could be harmed | [Ethics and Privacy](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md) |

The **value ceiling** is the profit of a perfect model.
If even the ceiling does not justify the project, stop; a rule or a dashboard will do.
For a classification-driven intervention with $N$ eligible units, base rate $\pi$, value $V$ per successful intervention, success rate $s$ and cost $c$ per action:

$$
\text{ceiling} = N \pi (sV - c), \qquad \text{realistic} = r N \pi s V - q N c ,
$$

where a realistic model acts on a fraction $q$ of units and reaches a fraction $r$ (its recall) of the positives.

### Stage 2: acquire and audit the data

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Where each table comes from and when it is refreshed | A data-source table with owners | [Data Types and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) |
| Rows, keys, duplicates, missingness, ranges | A profiling summary | [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md) |
| Identifiers and redundant columns found | A dropped-columns list with reasons | [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md) |
| Missing-data mechanism considered | MCAR, MAR or MNAR argued per key column | [Missing Data](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md) |
| Raw data immutable, cleaning scripted | Raw folder untouched; cleaning is code | [Reproducible Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) |
| Schema checks at the boundary | Validation rules that fail loudly | [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md) |

### Stage 3: explore with questions

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Target distribution and base rate | One plot and one number | [EDA Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md) |
| Each feature against the target | Rate or mean by bin; shape noted (linear, step, U) | [Bivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) |
| Time and segment structure | Plots by time and by key segments | [EDA Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md) |
| Findings log | Dated notes: what you saw, what it implies | [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) |

### Stage 4: design validation and baselines

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Split mirrors deployment (random, grouped, temporal) | A sentence justifying the split | [Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| Test set locked away | Read once, at the end | [Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md) |
| Dummy and simple baselines scored | Majority class, mean, naive forecast, a hand rule | [ML Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md) |
| Noise band known | Metric spread across splits or seeds (below) | [Bias, Variance and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md) |

### Stage 5: features and models

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| All preprocessing inside the pipeline | One `Pipeline` object fit on training folds only | [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) |
| Every feature available at prediction time | A feature table with an "as of" timestamp per feature | [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| Leakage screen passed | Single-feature AUCs reviewed (below) | [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| Model ladder climbed | Linear model, then trees or boosting, then anything fancier | [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) |
| Hyperparameters tuned inside CV | Search results with the CV spread | [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md) |

The **single-feature leakage screen** fits nothing: for each feature, compute the AUC of the raw feature as a score, folded so that 0.3 counts as 0.7.
In the churn data no honest feature reaches 0.65 on its own (Example 2), which is typical: single behavioral features are weak predictors.
A feature far above the rest is usually recorded after the outcome (a cancellation date, a collections flag, a diagnosis code) and must be traced to its source before it stays.

### Stage 6: evaluate and analyze errors

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Primary metric beats baseline by more than the noise band | Metric with interval, baseline alongside | [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| Probabilities calibrated if used as probabilities | Reliability plot, Brier score | [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) |
| Errors sliced by segment | Metric per key segment, worst slices inspected by hand | [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) |
| Fairness checked where people are affected | Group metrics | [Fairness and Bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md) |
| Decision threshold chosen on validation data | Threshold, its cost basis, and the test metric at it | [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |

### Stage 7: decide and communicate

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| A recommendation, not a model report | One-page memo with the decision first | [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) |
| Business value with its key assumption | Value estimate plus sensitivity to the least certain input | [Problem Framing](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| Online validation planned | An A/B test or holdout design | [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) |

### Stage 8: productionize and hand off

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Notebook code refactored into tested modules | A package or script with a CLI and tests | [Notebook to Production](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) |
| Experiment, data version and code SHA logged | A tracking entry for the shipped model | [Experiment Tracking](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md) |
| Serving path matches training features | A training-serving skew test | [Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md) |
| Model and data tests | Invariance, directional and regression tests | [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md) |
| Handoff document | Owner, runbook, retraining steps, known limits | [Reproducible Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) |

### Stage 9: monitor and review

| Check | Evidence | Taught in |
| :--- | :--- | :--- |
| Input drift and prediction drift monitored | PSI or KS dashboards with thresholds | [Monitoring and Drift](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md) |
| Realized outcome tracked against the plan | Online metric versus the offline promise | [Monitoring and Drift](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md) |
| Retrospective held | What to keep, change and stop next time | [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md) |

> [!tip] Intuition
> Every stage answers "how would I know if this step went wrong?"
> If you cannot point to the artifact that would show it, the step is not done.

## Worked examples

All three examples use the archive churn table and are computed in [code/end_to_end_project_checklist.py](code/end_to_end_project_checklist.py).
The full project is the [churn case study](02-Case-Study-Churn-Prediction.md).

### Example 1: the value ceiling before any modeling

A telecom with 100,000 customers sees 14.5 percent churn, so 14,500 churners per period.
A save is worth 12 months of the average $59.45 bill, $713; an offer costs $50 and saves 30 percent of the churners who receive it.

- Ceiling (contact exactly the churners): $14{,}500 \times (0.3 \times 713.4 - 50) \approx \$2.38$ million.
- Realistic model (contact 20 percent of customers, reach 70 percent of churners): $0.7 \times 14{,}500 \times 0.3 \times 713.4 - 20{,}000 \times 50 \approx \$1.17$ million.
- The realistic model keeps 49 percent of the ceiling.

The ceiling clears any plausible project cost, so the project goes ahead; the gap between ceiling and realistic also tells you that recall and targeting precision are where the money is.

### Example 2: the single-feature leakage screen

Add a field the CRM fills in after a customer asks to cancel ("days since cancel request"), then score every feature alone by AUC:

| Feature | Single-feature AUC |
| :--- | :--- |
| days_since_cancel_request | 0.944 |
| day_mins | 0.640 |
| intl_plan | 0.609 |
| custserv_calls | 0.608 |

The injected field towers over every honest feature.
A model trained with it would look excellent offline and be useless in production, where the field is empty at scoring time for every customer who has not yet called to cancel.

### Example 3: the noise band

The same logistic regression is fit on 30 random stratified 75/25 splits:

- Majority-class accuracy is 0.855, the floor any classifier must beat.
- Test AUC averages about 0.819 with standard deviation about 0.016, ranging from about 0.784 to about 0.843.

A swing of about 0.06 comes from the split alone.
An "improvement" of 0.01 measured on a single split is noise; compare candidate models on the same folds and look at the paired differences, or report the mean and spread across repeated splits.

## Pitfalls

- **Starting with the model.**
  Fix: write the decision, the label definition and the value ceiling first; many projects end there, correctly.
- **No baseline.**
  Fix: score a dummy model and the current process before any real model, and put them in every results table.
- **Peeking at the test set.**
  Fix: tune everything, including thresholds, on validation or out-of-fold predictions, and read the test set once.
- **Trusting a feature because it is predictive.**
  Fix: a feature that is too good is a leakage suspect; trace when it is recorded relative to the label.
- **Reporting a single-split gain.**
  Fix: estimate the noise band and compare models on identical folds.
- **Ending with a notebook.**
  Fix: end with a decision memo, a handoff document and a monitoring plan; the project is done when someone else can run it.
- **Treating the checklist as bureaucracy.**
  Fix: keep it to the gates that have bitten you; drop items that never catch anything.

## Flashcards

#flashcards/ds/proj

What is the value ceiling of a modeling project, and why compute it first?
?
The profit of a perfect model, $N\pi(sV - c)$ for an intervention problem.
If even the ceiling does not justify the work, stop before building anything.

How does the single-feature leakage screen work?
?
Score each raw feature alone by AUC (folded so 0.3 counts as 0.7) and investigate any feature far above the rest; it is usually recorded after the outcome.

In the churn example, how much did test AUC vary across 30 random splits for one fixed model?
?
From about 0.784 to about 0.843, standard deviation about 0.016, so a 0.01 gain on one split is noise.

What is the right way to compare two models when the noise band is wide?
?
Evaluate both on the same folds or splits and examine the paired differences, reporting mean and spread.

Where should a decision threshold be tuned?
?
On validation or out-of-fold predictions; the test set is read once at the end.

What evidence should the framing stage produce?
?
The decision and its owner, the unit, label and prediction time, the status-quo baseline, the value ceiling, offline and online metrics, and privacy constraints.

What belongs in a handoff document?
?
The owner, a runbook, retraining steps, data sources and versions, monitoring thresholds and known limitations.

Why are the stages drawn as a loop rather than a line?
?
Failed gates send work back (leakage to data, noise-level gains to modeling), and monitoring results feed the next framing.

## Connections

- Before this: [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md) and [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md).
- Applied in: [Churn Prediction](02-Case-Study-Churn-Prediction.md), [A/B Test Analysis](03-Case-Study-AB-Test-Analysis.md) and [Demand Forecasting](04-Case-Study-Demand-Forecasting.md).
- Next: [Building a Data Science Portfolio](05-Building-a-Data-Science-Portfolio.md) and [Take-Home Assignments](../18-Interview-Playbook/06-Take-Home-Assignments-and-Presentations.md), where the same gates are what graders look for.
- In The-Distinguished-Engineer: [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) for the software side of code review, testing and CI.
- In The-Quant-Prep: [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) for why backtest gains inside the noise band are the default in finance.
- Labs: [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) walks a workflow from acquisition to a capstone, and [School Budgeting case study](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python) is a full guided project.

## Further reading

- Chapman et al., *CRISP-DM 1.0: Step-by-step data mining guide* (2000): the original stage model with deliverables per stage.
- Kaufman, Rosset and Perlich, "Leakage in data mining: Formulation, detection, and avoidance", KDD (2011): the taxonomy behind the leakage screen.
- Sculley et al., "Hidden technical debt in machine learning systems", NeurIPS (2015): why handoff and monitoring are part of the project.
- Breck, Cai, Nielsen, Salib and Sculley, "The ML test score: A rubric for ML production readiness and technical debt reduction", IEEE Big Data (2017): a production checklist with scoring.
- Gawande, *The Checklist Manifesto* (2009): why short checklists prevent expert failures.
