---
type: guide
status: solid
sources: []
---

# Vault Map

This vault is one of four that together cover quantitative and data work.
Each topic has exactly one home; the others link to it instead of repeating it.
This page is the routing table: before writing about a topic, check who owns it.

## The four vaults

| Vault | Purpose | Owns |
| :--- | :--- | :--- |
| **The-Data-Scientist** (this vault) | Turn data into decisions and models | Data wrangling, EDA and visualization, applied statistics, experimentation and causal inference, general-purpose machine learning, deep learning, NLP, computer vision, forecasting, product analytics, ML in practice, data-science interviews |
| [The-Quant-Prep](https://github.com/shreejitverma/The-Quant-Prep) | Quant finance interviews and practice | Probability theory, mathematical statistics and econometrics, linear algebra and optimization theory, stochastic calculus, finance, ML for finance |
| [The-Distinguished-Engineer](https://github.com/shreejitverma/The-Distinguished-Engineer) | Software engineering to staff level | Programming languages (Python included), data structures and algorithms, system design, LLMs, RAG and agents, cloud and AI infrastructure, MLOps platforms |
| [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) | Data platforms and pipelines | SQL, database design, query performance, ETL and ELT pipelines, warehouses and lakehouses, orchestration |

## Routing rules

| Topic | Home | What this vault adds |
| :--- | :--- | :--- |
| Probability theory, distributions, limit theorems | [QP 01 Probability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/README.md) | Choosing and fitting distributions to real data, simulation |
| Estimation, MLE, confidence intervals, hypothesis testing theory | [QP 02 Statistics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/README.md) | Choosing the right test, effect sizes, practical significance, reporting |
| OLS theory, diagnostics, ridge and lasso theory | [QP 02 Statistics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/README.md) | Regression for inference and prediction with real tabular data, GLMs, mixed models |
| Bayesian inference theory, MCMC basics | [QP Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) | The applied Bayesian workflow: priors, diagnostics, model checking |
| ARMA, GARCH, cointegration, Kalman filter | [QP 02 Statistics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/README.md) | Forecasting workflow, ETS, ML and deep forecasting, forecast evaluation |
| Bootstrap theory, multiple comparisons theory | [QP 02 Statistics](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/README.md) | Using them in experiments and model evaluation |
| Linear algebra, SVD, PCA math, convex optimization | [QP 03 Linear Algebra](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/README.md) | Matrix calculus for ML, SGD-family optimizers, PCA and SVD in practice |
| Time-series cross-validation with purging and embargo | [QP Time-Series CV](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) | General validation design for grouped, temporal and spatial data |
| ML for trading: labeling, meta-labeling, RL for trading | [QP 10 ML for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/README.md) | General-purpose ML across domains |
| Python the language, idioms, internals | [TDE Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) | NumPy, pandas, Polars and the data stack |
| Data structures and algorithms, coding interviews | [TDE DSA](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/README.md) | Data-manipulation coding rounds |
| System design, data stores, streaming | [TDE System Design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/README.md) | ML system design framing: problem, data, metrics, model |
| Spark and Hadoop internals | [TDE Big Data](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/08-Big-Data/README.md) | Using PySpark and Dask as a data scientist |
| LLM internals, prompting, RAG, agents, LLM evals | [TDE Agentic AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/README.md) | Transformers as models, fine-tuning, LLMs as tools for data work |
| Distributed training, GPUs, LLM serving | [TDE Cloud AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/README.md) | Single-machine training practice |
| MLOps platforms, feature stores, production monitoring | [TDE Cloud AI Volume 12](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/README.md) | Notebook to production code, experiment tracking, drift statistics |
| Software testing and CI | [TDE Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) | Testing data and models |
| SQL, schema design, query tuning, pipelines, warehouses | [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) | Querying from Python, analytical SQL patterns as a bridge |
| Behavioral interviews, resumes | [TDE Interview Prep](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md) | The data-science interview loop |

## Link conventions

- Links into sibling vaults are absolute GitHub URLs to `blob/main/<path>`, so they work on GitHub, in Obsidian and offline in a local clone.
- `python3 tools/vault.py check` verifies every sibling link against the clone next to this repo (`../The-Quant-Prep`, `../The-Distinguished-Engineer`, `../The-Data-Engineer`); override with `QP_REPO`, `TDE_REPO` and `TDENG_REPO`.
- The-Data-Engineer is being reorganized into a vault; until it lands, link to its repository root rather than to paths inside it.
