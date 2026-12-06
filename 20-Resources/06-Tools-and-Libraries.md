---
type: reference
status: solid
sources: []
---

# Tools and Libraries

The data science ecosystem mapped by task: what to reach for first, what to know exists, and which note teaches it.
Links go to official documentation and were checked to resolve.
The **Here** column marks libraries installed in this vault's `.venv` (see `pyproject.toml`); runnable examples use only those, and everything else appears in notes as non-executed snippets.

> [!tip] Default stack
> NumPy, pandas, scikit-learn, Matplotlib and statsmodels cover most day-to-day work; add Polars or DuckDB when data outgrows pandas, LightGBM for tabular models, and PyTorch for deep learning.
> Learn one tool per row well before collecting alternatives.

```mermaid
flowchart LR
    A[Acquire: requests, SQL, DuckDB] --> B[Wrangle: pandas, Polars, Arrow]
    B --> C[Validate: pandera, Great Expectations]
    C --> D[Explore: Matplotlib, seaborn]
    D --> E[Model: statsmodels, scikit-learn, LightGBM, PyTorch]
    E --> F[Track: MLflow]
    F --> G[Serve: FastAPI, ONNX]
    G --> H[Monitor: Evidently]
```

## Environments, notebooks and project hygiene

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [uv](https://docs.astral.sh/uv/) | | Fast Python environments and lockfiles; this vault uses it |
| [conda](https://docs.conda.io/) and [conda-forge](https://conda-forge.org/) | | Environments with compiled non-Python dependencies |
| [Jupyter](https://jupyter.org/) and [JupyterLab](https://jupyterlab.readthedocs.io/) | | Interactive notebooks |
| [IPython](https://ipython.readthedocs.io/) | | Magics such as `%timeit`, `%prun` and `%debug` |
| [VS Code notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) | | Notebooks inside an editor with a debugger |
| [marimo](https://marimo.io/) | | Reactive notebooks stored as plain Python |
| [Jupytext](https://jupytext.readthedocs.io/) and [papermill](https://papermill.readthedocs.io/) | | Notebooks as text files; parameterized notebook runs |
| [Quarto](https://quarto.org/) | | Reproducible reports, slides and websites from notebooks |
| [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) | | A standard project layout |
| [DVC](https://dvc.org/) | | Versioning data and pipelines alongside git |
| [Ruff](https://docs.astral.sh/ruff/) and [pre-commit](https://pre-commit.com/) | | Linting, formatting and commit hooks |
| [pytest](https://docs.pytest.org/) and [Hypothesis](https://hypothesis.readthedocs.io/) | | Unit tests and property-based tests for data code |

Taught in [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) and [Environments, Notebooks and Tooling](../03-Python-Data-Stack/01-Environments-Notebooks-and-Tooling.md).

## Arrays, data frames and query engines

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [NumPy](https://numpy.org/doc/stable/) | yes | N-dimensional arrays, broadcasting, vectorized math |
| [pandas](https://pandas.pydata.org/docs/) | yes | The default data frame; version 3 is copy-on-write |
| [Polars](https://docs.pola.rs/) | yes | Fast multi-threaded data frames with a lazy query optimizer |
| [PyArrow](https://arrow.apache.org/docs/python/) | yes | Columnar memory, Parquet I/O, the interchange layer |
| [DuckDB](https://duckdb.org/docs/) | yes | In-process analytical SQL over frames and Parquet files |
| [Ibis](https://ibis-project.org/) | | One data frame API compiled to many SQL backends |
| [SQLAlchemy](https://www.sqlalchemy.org/) and [sqlite3](https://docs.python.org/3/library/sqlite3.html) | | Database connections from Python |
| [Dask](https://docs.dask.org/) | | Parallel, out-of-core pandas-like frames |
| [PySpark](https://spark.apache.org/docs/latest/api/python/) | | Cluster-scale data frames |
| [Modin](https://modin.readthedocs.io/) and [RAPIDS](https://rapids.ai/) | | Drop-in parallel pandas; GPU data frames and ML |

Taught in [03 Python Data Stack](../03-Python-Data-Stack/README.md), especially [Polars, DuckDB and Arrow](../03-Python-Data-Stack/08-Polars-DuckDB-and-Arrow.md) and [Scaling Beyond Memory](../03-Python-Data-Stack/09-Scaling-Beyond-Memory-Dask-and-PySpark.md).

## Acquisition, cleaning and validation

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [Requests](https://requests.readthedocs.io/) and [HTTPX](https://www.python-httpx.org/) | | Calling REST APIs |
| [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/), [lxml](https://lxml.de/) and [Scrapy](https://scrapy.org/) | | Parsing HTML and crawling |
| [RapidFuzz](https://rapidfuzz.github.io/RapidFuzz/) | | Fast string similarity |
| [recordlinkage](https://recordlinkage.readthedocs.io/) and [Splink](https://moj-analytical-services.github.io/splink/) | | Record linkage and probabilistic deduplication |
| [pandera](https://pandera.readthedocs.io/) | | Schema checks on data frames |
| [Great Expectations](https://docs.greatexpectations.io/) | | Data quality suites and documentation |
| [Pydantic](https://docs.pydantic.dev/) | | Validating records and configs |
| [ydata-profiling](https://docs.profiling.ydata.ai/) | | One-command data profiling reports |

Taught in [04 Data Acquisition and Wrangling](../04-Data-Acquisition-and-Wrangling/README.md).

## Visualization, dashboards and BI

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [Matplotlib](https://matplotlib.org/stable/) | yes | Full control over static figures |
| [seaborn](https://seaborn.pydata.org/) | yes | Statistical plots with faceting from tidy data |
| [Plotly](https://plotly.com/python/) | | Interactive charts |
| [Altair](https://altair-viz.github.io/) | | Declarative grammar-of-graphics charts |
| [Bokeh](https://bokeh.org/) | | Interactive plots for the browser |
| [Streamlit](https://streamlit.io/), [Dash](https://dash.plotly.com/) and [Panel](https://panel.holoviz.org/) | | Data apps in Python |
| [Apache Superset](https://superset.apache.org/) and [Metabase](https://www.metabase.com/) | | Open-source BI dashboards |
| [Power BI](https://www.microsoft.com/en-us/power-platform/products/power-bi) and Tableau | | Commercial BI tools common in analyst roles |

Taught in [05 EDA and Visualization](../05-EDA-and-Visualization/README.md).

## Statistics and Bayesian modeling

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [SciPy](https://docs.scipy.org/doc/scipy/) | yes | Distributions, tests, optimization, sparse matrices |
| [statsmodels](https://www.statsmodels.org/stable/) | yes | Regression tables, GLMs, mixed models, time series |
| [pingouin](https://pingouin-stats.org/) | | Readable statistical tests with effect sizes |
| [lifelines](https://lifelines.readthedocs.io/) | | Kaplan-Meier and Cox models |
| [PyMC](https://www.pymc.io/) and [Stan](https://mc-stan.org/) | | Probabilistic programming and MCMC |
| [Bambi](https://bambinos.github.io/bambi/) | | Formula-based Bayesian regression on PyMC |
| [ArviZ](https://python.arviz.org/) | | MCMC diagnostics and posterior plots |

Taught in [06 Statistics for Data Science](../06-Statistics-for-Data-Science/README.md).

## Experimentation and causal inference

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| statsmodels and SciPy | yes | Power analysis, proportion tests, regression adjustment |
| [DoWhy](https://www.pywhy.org/dowhy/) | | Causal graphs, identification and refutation tests |
| [EconML](https://econml.azurewebsites.net/) | | Double ML, causal forests and CATE estimators |
| [CausalML](https://causalml.readthedocs.io/) | | Uplift modeling and meta-learners |

Taught in [07 Experimentation and Causal Inference](../07-Experimentation-and-Causal-Inference/README.md).

## Machine learning

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [scikit-learn](https://scikit-learn.org/stable/) | yes | The estimator API, pipelines, model selection and classic algorithms |
| [LightGBM](https://lightgbm.readthedocs.io/) | yes | Fast gradient boosting, leaf-wise trees, native categoricals |
| [XGBoost](https://xgboost.readthedocs.io/) | yes | Regularized gradient boosting |
| [CatBoost](https://catboost.ai/) | | Boosting with ordered target statistics for categoricals |
| [imbalanced-learn](https://imbalanced-learn.org/) | | Resampling methods such as SMOTE in pipelines |
| [Optuna](https://optuna.org/) | | Hyperparameter search with pruning |
| [SHAP](https://shap.readthedocs.io/) | | Shapley-value explanations |
| [InterpretML](https://interpret.ml/) and [pyGAM](https://pygam.readthedocs.io/) | | Explainable boosting machines and GAMs |
| [UMAP](https://umap-learn.readthedocs.io/) and [hdbscan](https://hdbscan.readthedocs.io/) | | Manifold learning and density clustering |

Taught in [08 Machine Learning Foundations](../08-Machine-Learning-Foundations/README.md), [09 Supervised Learning](../09-Supervised-Learning/README.md) and [10 Unsupervised Learning](../10-Unsupervised-Learning/README.md).

## Deep learning

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [PyTorch](https://docs.pytorch.org/docs/stable/) | yes | Tensors, autograd and training loops; the vault's DL framework |
| [Lightning](https://lightning.ai/docs/pytorch/stable/) | | Structured PyTorch training |
| [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/) | | The other major framework; Keras 3 runs on several backends |
| [JAX](https://docs.jax.dev/) | | Composable transforms (grad, jit, vmap) for research code |

Taught in [11 Deep Learning](../11-Deep-Learning/README.md).

## NLP and computer vision

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [Hugging Face Transformers](https://huggingface.co/docs/transformers/), [Datasets](https://huggingface.co/docs/datasets/) and [PEFT](https://huggingface.co/docs/peft/) | | Pretrained models, data loading and LoRA fine-tuning |
| [spaCy](https://spacy.io/) | | Production NLP pipelines and NER |
| [NLTK](https://www.nltk.org/) and [Gensim](https://radimrehurek.com/gensim/) | | Classic NLP and word2vec or LDA |
| [Sentence Transformers](https://www.sbert.net/) | | Sentence embeddings for semantic search |
| [FAISS](https://github.com/facebookresearch/faiss) | | Approximate nearest-neighbor search |
| [BERTopic](https://maartengr.github.io/BERTopic/) | | Embedding-based topic modeling |
| [OpenCV](https://docs.opencv.org/) and [scikit-image](https://scikit-image.org/) | | Classical image processing |
| [Pillow](https://pillow.readthedocs.io/) | | Image I/O |
| [torchvision](https://docs.pytorch.org/vision/stable/) and [Albumentations](https://albumentations.ai/) | | Pretrained vision models and augmentation |
| [Ultralytics](https://docs.ultralytics.com/) | | YOLO detection and segmentation |

Taught in [12 Natural Language Processing](../12-Natural-Language-Processing/README.md) and [13 Computer Vision](../13-Computer-Vision/README.md).

## Time series and forecasting

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| statsmodels | yes | ETS, ARIMA, STL, stationarity tests |
| LightGBM | yes | Global ML forecasters on lag features |
| [Nixtla statsforecast and friends](https://nixtlaverse.nixtla.io/) | | Fast statistical, ML and neural forecasting at scale |
| [sktime](https://www.sktime.net/) | | A scikit-learn-style API for time series |
| [Darts](https://unit8co.github.io/darts/) | | Many forecasting models behind one interface |
| [Prophet](https://facebook.github.io/prophet/) | | Additive trend and seasonality models |
| [pmdarima](https://alkaline-ml.com/pmdarima/) | | Automatic ARIMA order selection |

Taught in [14 Time Series and Forecasting](../14-Time-Series-and-Forecasting/README.md).

## Graphs, geospatial and reinforcement learning

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [NetworkX](https://networkx.org/) | yes | Graph algorithms, centrality, communities |
| [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) and [DGL](https://www.dgl.ai/) | | Graph neural networks |
| [GeoPandas](https://geopandas.org/) and [Shapely](https://shapely.readthedocs.io/) | | Vector geodata and spatial joins |
| [H3](https://h3geo.org/) | | Hexagonal spatial indexing |
| [PySAL](https://pysal.org/) | | Spatial statistics such as Moran's I |
| [Gymnasium](https://gymnasium.farama.org/) | | RL environments |

Taught in [15 Applied Domains](../15-Applied-Domains/README.md).

## Production, tracking and monitoring

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [MLflow](https://mlflow.org/docs/latest/) | | Experiment tracking and model registry |
| [Weights and Biases](https://wandb.ai/site/) | | Hosted experiment tracking |
| [FastAPI](https://fastapi.tiangolo.com/) | | Serving models over HTTP |
| [ONNX](https://onnx.ai/) and [ONNX Runtime](https://onnxruntime.ai/) | | Portable model format and fast inference |
| [skops](https://skops.readthedocs.io/) | | Safer persistence for scikit-learn models than pickle |
| [Evidently](https://docs.evidentlyai.com/) and [NannyML](https://nannyml.readthedocs.io/) | | Drift reports and performance estimation without labels |
| [Ray](https://docs.ray.io/) | | Distributed tuning, training and batch inference |
| [Fairlearn](https://fairlearn.org/) | | Group fairness metrics and mitigation |
| [OpenDP](https://opendp.org/) | | Differential privacy primitives |

Taught in [17 ML in Production](../17-ML-in-Production/README.md).

## Pipelines and orchestration

| Tool | Here | Use it for |
| :--- | :--- | :--- |
| [dbt](https://docs.getdbt.com/) | | SQL transformations with tests and lineage |
| [Airflow](https://airflow.apache.org/), [Dagster](https://dagster.io/) and [Prefect](https://www.prefect.io/) | | Scheduling and orchestrating pipelines |

Pipelines are owned by [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer); data scientists mostly need to read and contribute to them.

## R ecosystem

- [CRAN](https://cran.r-project.org/), [Posit](https://posit.co/), the [tidyverse](https://www.tidyverse.org/) and [tidymodels](https://www.tidymodels.org/): R remains strong for statistics, visualization and reporting; many books in [Books](01-Books.md) use it.

## Covered in other vaults

- MLOps platforms, feature stores and serving infrastructure: [The-Distinguished-Engineer Cloud AI Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/README.md).
- Python the language, packaging and tooling internals: [The-Distinguished-Engineer Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md).
- Quant-specific libraries and market data tools: [The-Quant-Prep datasets and tools](https://github.com/shreejitverma/The-Quant-Prep/blob/main/15-Resources/Datasets-and-Tools.md).
