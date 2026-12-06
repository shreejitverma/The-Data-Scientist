---
type: moc
status: solid
sources: []
---

# ML in Production

This section is the data scientist's side of production: turning a notebook into code that runs every night, recording what was trained, shipping the model safely, testing it, watching it drift, and making sure it is fair and respects privacy.
Most model value is lost after training, through skew, silent data changes and models nobody can reproduce, and these notes are about preventing exactly that.
Platform engineering (SageMaker, Vertex AI, feature stores, monitoring infrastructure) lives in The-Distinguished-Engineer; this section links there instead of repeating it.

## How to study this section

Read 01 to 05 in order: they follow one model from notebook to monitored service.
Notes 06 and 07 stand on their own once you know [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and can be read in either order.
On a first pass, skim the MLflow, FastAPI and OpenDP snippets and focus on the runnable examples.
If you are preparing for interviews, notes 03 and 05 feed directly into [ML System Design Interviews](../18-Interview-Playbook/07-ML-System-Design-Interviews.md).

```mermaid
flowchart LR
    N01[01 Notebook to production code] --> N02[02 Experiment tracking and registry]
    N01 --> N04[04 Testing ML systems]
    N02 --> N03[03 Serialization and serving]
    N03 --> N04
    N04 --> N05[05 Monitoring, drift and retraining]
    N05 --> N06[06 Fairness and bias]
    N06 --> N07[07 Privacy-preserving data science]
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [From Notebook to Production Code](01-From-Notebook-to-Production-Code.md) | concept | core | solid | 3 | [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md), [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md), [scikit-learn API, Pipelines and ColumnTransformer](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) |
| 02 | [Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md) | concept | core | solid | 3 | [From Notebook to Production Code](01-From-Notebook-to-Production-Code.md), [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md) |
| 03 | [Model Serialization and Serving](03-Model-Serialization-and-Serving.md) | concept | core | solid | 3 | [Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md), [scikit-learn API, Pipelines and ColumnTransformer](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md) |
| 04 | [Testing ML Systems](04-Testing-ML-Systems.md) | concept | core | solid | 3 | [From Notebook to Production Code](01-From-Notebook-to-Production-Code.md), [Data Validation and Contracts](../04-Data-Acquisition-and-Wrangling/10-Data-Validation-and-Contracts.md), [Writing Efficient and Testable Data Code](../03-Python-Data-Stack/10-Writing-Efficient-and-Testable-Data-Code.md) |
| 05 | [Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md) | concept | core | solid | 4 | [Testing ML Systems](04-Testing-ML-Systems.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) |
| 06 | [Fairness and Bias in Machine Learning](06-Fairness-and-Bias-in-Machine-Learning.md) | concept | advanced | solid | 4 | [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md), [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md) |
| 07 | [Privacy-Preserving Data Science](07-Privacy-Preserving-Data-Science.md) | concept | advanced | solid | 4 | [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md), [Fairness and Bias in Machine Learning](06-Fairness-and-Bias-in-Machine-Learning.md) |

7 notes, about 24 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [MLOps Pipelines: SageMaker vs Vertex AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) - pipeline engines, step caching, lineage stores and registries as the promotion boundary.
- [Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) - offline and online stores, point-in-time joins, online latency.
- [Model Evaluation, Monitoring and Drift Detection](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_06_Model_Evaluation_Monitoring_and_Drift_Detection.md) - platform monitors, PSI null distributions, sketches, multiple testing and LLM judges.
- [AI Safety, Guardrails and Governance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_07_AI_Safety_Guardrails_and_Governance.md) - guardrails, PII redaction and audit trails.
- [LLM Serving and Inference Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_11_LLM_Serving_and_Inference_Systems_on_Cloud) - GPU serving, batching and autoscaling for large models.
- [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) - general testing and CI.
- [The-Quant-Prep: ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) - PSI and KS derivations, as-of joins and CUSUM on a dying trading signal.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) - pipelines, orchestration and pipeline-level data quality.

## Labs

- [Writing Functions in Python](../90-Archive/03-Python/Writing-Functions-in-Python) - decorators, context managers and function design, the raw material of notebook refactoring.
- [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code) - profiling and vectorization before you ship.
- [AWS notebook](../90-Archive/17-Big-Data-and-Cloud/AWS) - first steps with cloud storage and compute.
- [MapReduce](../90-Archive/17-Big-Data-and-Cloud/MapReduce) - an mrjob log parser with its own test file, a small example of tested batch code.
- [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle) - a notebook to practice refactoring into a tracked, tested package.
