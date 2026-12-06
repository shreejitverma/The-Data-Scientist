---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup, data-leakage, pandas-data-model-indexing-and-selection]
est_hours: 4
sources: [Buitinck et al - API design for machine learning software - experiences from the scikit-learn project - ECML PKDD workshop 2013, Pedregosa et al - Scikit-learn - Machine learning in Python - JMLR 2011, Geron - Hands-On Machine Learning with Scikit-Learn Keras and TensorFlow 3rd ed ch 2, https://scikit-learn.org/stable/developers/develop.html, https://scikit-learn.org/stable/modules/compose.html, https://scikit-learn.org/stable/model_persistence.html]
---

# scikit-learn API, Pipelines and ColumnTransformer

scikit-learn's power is not any single algorithm; it is one small, consistent interface that every algorithm, preprocessor and search tool shares.
Learn the contract once and a pipeline with imputation, encoding, scaling, a model and a hyperparameter search becomes a single object that cannot leak.

## TL;DR

- Every estimator follows the same contract: hyperparameters go in `__init__`, `fit(X, y)` learns state stored in attributes ending in `_` and returns `self`, and `transform`, `predict` or `predict_proba` use that state.
- A `Pipeline` chains transformers and a final estimator into one estimator, so cross-validation and search refit every step on each training fold: leakage-proof by construction.
- A `ColumnTransformer` applies different preprocessing to different columns (numeric, categorical, text) and concatenates the results, with readable output names from `get_feature_names_out`.
- Nested parameters are addressed as `step__substep__param`, so one `GridSearchCV` can tune preprocessing and model together.
- Custom transformers need only `fit` and `transform` on a `BaseEstimator` plus `TransformerMixin`; `set_output(transform="pandas")` keeps column names; persist fitted pipelines with `joblib` or `skops`, never by re-running notebook cells.

## Learning objectives

- State the estimator, transformer and predictor contract and the rules for `__init__`, `fit` and fitted attributes.
- Build a `Pipeline` with a `ColumnTransformer` for mixed-type tabular data, including missing values and unseen categories.
- Tune preprocessing and model hyperparameters together with nested parameter names.
- Write a custom transformer that works with `clone`, `get_params`, search and pandas output.
- Cache expensive steps and persist a fitted pipeline safely.

## Core concepts

### The estimator contract

scikit-learn's design paper (Buitinck et al., 2013) names a few principles: consistency, inspection, a limited set of object types, composition and sensible defaults.
In code, they become this contract:

| Object | Methods | Example |
| :--- | :--- | :--- |
| Estimator | `fit(X, y=None)` returns `self` | Everything |
| Transformer | `transform(X)`, `fit_transform(X, y)` | `StandardScaler`, `OneHotEncoder`, `SimpleImputer` |
| Predictor | `predict(X)`, often `predict_proba`, `decision_function`, `score` | `LogisticRegression`, `RandomForestRegressor` |
| Meta-estimator | Wraps other estimators | `Pipeline`, `ColumnTransformer`, `GridSearchCV`, `CalibratedClassifierCV` |

Rules every estimator obeys:

1. `__init__` only stores its arguments, unchanged, as attributes with the same names; no validation, no computation.
   This is what lets `get_params`, `set_params` and `clone` work generically.
2. `fit` does all the learning and stores learned state in attributes ending with an underscore: `mean_`, `coef_`, `categories_`, `n_features_in_`, `feature_names_in_`.
3. `fit` returns `self`, so `model.fit(X, y).predict(X_new)` chains.
4. Calling `transform` or `predict` before `fit` raises `NotFittedError`.
5. `clone(est)` makes an unfitted copy with the same hyperparameters; search and cross-validation clone before every fit, so no state leaks between folds.

> [!tip] Intuition
> Hyperparameters are the recipe; fitted attributes are the dish.
> `clone` copies the recipe, never the dish.

### Pipelines

A `Pipeline` is a list of named steps: any number of transformers followed by one final estimator.
`pipe.fit(X, y)` calls `fit_transform` on each transformer in turn and `fit` on the last step; `pipe.predict(X)` calls `transform` on each transformer and `predict` on the last.

```mermaid
flowchart LR
    X[Raw DataFrame] --> CT[ColumnTransformer]
    CT --> N[numeric: impute median, clip, scale]
    CT --> C[categorical: impute mode, one-hot]
    N --> H[horizontal concatenation]
    C --> H
    H --> M[LogisticRegression]
    M --> P[predict_proba]
```

Why it matters:

- **No leakage**: inside `cross_val_score` or `GridSearchCV`, the whole pipeline is cloned and fit on each training fold, so imputation medians, scaler means, encoder categories and selected features never see the validation fold ([Data Leakage](04-Data-Leakage.md)).
- **One artifact**: the fitted pipeline is the model you deploy; there is no separate preprocessing script to keep in sync.
- **Searchable**: every hyperparameter of every step is reachable by name.

`make_pipeline` names steps automatically after the lower-cased class names; `Pipeline([...])` lets you choose short, stable names, which is better for production code and grids.
Indexing works like a list: `pipe[:-1]` is the preprocessing part, `pipe[-1]` the model, `pipe.named_steps["model"]` by name.

### ColumnTransformer

Real tables mix numeric, categorical, text and date columns that need different treatment.
`ColumnTransformer([(name, transformer, columns), ...])` applies each transformer to its columns and stacks the outputs side by side.

- Columns can be names, positions, boolean masks, or a callable such as `make_column_selector(dtype_include="number")`.
- `remainder="drop"` (default) or `"passthrough"` controls unlisted columns.
- Each entry can itself be a pipeline, as in the diagram.
- `get_feature_names_out()` returns names prefixed by the transformer name, such as `num__tenure_months` and `cat__plan_basic`, which makes coefficients and importances readable.

> [!warning] pandas 3 string columns
> pandas 3 stores text as the `str` dtype by default, so select categoricals with `dtype_exclude="number"` (or list them explicitly) rather than `dtype_include="object"`.
> pandas 3 still matches `str` columns to `"object"` for backward compatibility, but emits a deprecation warning saying that matching will be removed.

### Unseen categories and missing values

Production data will contain a category the training set never had.

- `OneHotEncoder(handle_unknown="ignore")` encodes an unseen category as all zeros, so the prediction falls back to the intercept and the other features.
- `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=...)` groups rare categories into one "infrequent" column, which also tames high cardinality.
- `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` is the tree-model equivalent.
- `SimpleImputer(add_indicator=True)` adds a was-missing flag, which is often predictive in itself ([Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md)).
- Histogram gradient boosting handles missing values and, with `categorical_features="from_dtype"`, pandas categoricals natively.

### Nested parameters and search

`get_params()` on a pipeline lists every hyperparameter of every step under a double-underscore path: `pre__cat__onehot__handle_unknown`, `model__C`.
Grids use the same names, and a value can even be a whole estimator or `"passthrough"` to switch a step off:

```python
grid = {
    "pre__num__clip": ["passthrough", Winsorizer(0.01, 0.99)],
    "model__C": [0.01, 0.1, 1.0],
}
search = GridSearchCV(
    pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc"
).fit(X, y)
```

Hyperparameter search strategies are in [Hyperparameter Optimization](10-Hyperparameter-Optimization.md).

### Writing a custom transformer

Subclass `TransformerMixin` (gives `fit_transform` and `set_output`) and `BaseEstimator` (gives `get_params`, `set_params`, a readable repr).
The example file defines a `Winsorizer` that clips each column to quantiles learned in `fit`:

```python
class Winsorizer(TransformerMixin, BaseEstimator):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower  # store, do not validate or transform
        self.upper = upper

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan")  # sets n_features_in_
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")
        return np.clip(X, self.lo_, self.hi_)
```

- For a stateless function, `FunctionTransformer(np.log1p)` is enough.
- Add `get_feature_names_out` so the step works with `set_output(transform="pandas")` and name propagation.
- `sklearn.utils.estimator_checks.check_estimator` runs the full compatibility test suite on a custom estimator.

### pandas output, caching and persistence

- `set_output(transform="pandas")` on a transformer, pipeline or `ColumnTransformer` makes `transform` return a DataFrame with the output names; set it globally with `sklearn.set_config(transform_output="pandas")`.
- `Pipeline(..., memory="cache_dir")` caches each fitted transformer on disk, keyed by its parameters and input, so a grid search that varies only the final model does not refit the preprocessing for every candidate.
- Persist a fitted pipeline with `joblib.dump` and load with `joblib.load`; pickles execute code on load, so load only trusted files, pin the scikit-learn version, or use `skops.io` for a safer format.
  Serving, ONNX export and versioning are in [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md).

## Worked examples

All numbers below are computed in [code/scikit_learn_api_pipelines_and_columntransformer.py](code/scikit_learn_api_pipelines_and_columntransformer.py).
The data is a synthetic churn table of 2,000 customers with three numeric columns (tenure, monthly spend, support calls), two categorical columns (plan, region), 5 percent missing spend and plan values, and a churn rate of 20.9 percent.

### Example 1: the contract in action

- `Winsorizer(lower=0.05).get_params()` returns `{"lower": 0.05, "upper": 0.99}`.
- `clone(w).set_params(upper=0.9)` changes the copy only; the original still has `upper=0.99`.
- Calling `transform` before `fit` raises `NotFittedError`.
- Fit on the values 0 to 99: it learns `lo_ = 4.95` and `hi_ = 98.01`, and transforms $[-50, 50, 500]$ into $[4.95, 50, 98.01]$.

### Example 2: a ColumnTransformer on mixed data

The preprocessing in the diagram produces 10 columns: `num__tenure_months`, `num__monthly_spend`, `num__support_calls`, three `cat__plan_*` and four `cat__region_*` columns.

- With `set_output(transform="pandas")` the result is a 2,000-by-10 DataFrame with no missing values.
- The one-hot encoder's `handle_unknown` is reachable as `pre__cat__onehot__handle_unknown`.
- Scoring a customer whose region is the unseen value "antarctica" does not crash; it returns a churn probability of 0.087, computed from the other features.

### Example 3: tuning preprocessing and model together

A grid over two clipping choices (`"passthrough"` or the `Winsorizer`) and three values of $C$ gives 6 candidates and 30 fits with 5-fold stratified CV.
All six score a cross-validated ROC AUC of about 0.75, within 0.005 of each other, so on this data the choice of clipping and $C$ is within noise; the search still reports a winner, and the simplest candidate in that band is the sensible pick.
Every one of the 30 fits refits the imputer, scaler and encoder on its own training folds, and the 15 fits with the `Winsorizer` also refit the clipper; the other 15 pass the columns through unclipped.

### Example 4: caching and persistence

With `memory=` set, fitting the pipeline writes one cached transformer output to disk (the `ColumnTransformer`, the only transformer step at the top level).
After `joblib.dump` and `joblib.load`, the loaded pipeline's predicted probabilities are identical to the original's on all 2,000 rows.

## Pitfalls

- **Logic in `__init__`.**
  Validating or transforming arguments in `__init__` breaks `clone` and `set_params`; do it in `fit`.
- **Fitting preprocessing outside the pipeline "just this once".**
  That is exactly how leakage enters; put every fitted step inside the pipeline that you cross-validate.
- **Forgetting `handle_unknown` on encoders.**
  The default for `OneHotEncoder` is to raise on unseen categories, which crashes in production on the first new value; set `"ignore"` or `"infrequent_if_exist"`.
- **Selecting columns by position.**
  Upstream column reordering silently feeds the wrong column to the wrong transformer; select by name or dtype.
- **Mismatched step names in grids.**
  A typo like `model_C` raises an error, and so does tuning a parameter of a step that is currently `"passthrough"` (an `AttributeError`, because the string has no `set_params`); print `pipe.get_params().keys()` when in doubt.
- **Loading untrusted pickles.**
  `joblib.load` runs arbitrary code; only load artifacts you produced, and pin library versions between training and serving.
- **Using `fit_transform` on test data.**
  Test data gets `transform` only; with a pipeline this is automatic because you call `predict`.

## Flashcards

#flashcards/ds/ml

What may and may not happen in an estimator's `__init__`?
?
It may only store the arguments unchanged as same-named attributes.
No validation or computation, so that `get_params`, `set_params` and `clone` work.

How are fitted attributes named, and why?
?
With a trailing underscore, such as `coef_` or `mean_`, to separate learned state from hyperparameters and let `check_is_fitted` detect fitting.

What does `clone` copy?
?
The estimator's class and hyperparameters, not its fitted state.

Why does a Pipeline prevent preprocessing leakage in cross-validation?
?
Cross-validation clones and fits the entire pipeline on each training fold, so every preprocessing step learns only from that fold.

How do you reference the C parameter of a step named model inside a pipeline?
?
`model__C`, using a double underscore; deeper nesting adds more, as in `pre__cat__onehot__handle_unknown`.

What does `OneHotEncoder(handle_unknown="ignore")` do with a new category at predict time?
?
Encodes it as all zeros in that feature's columns, so the model falls back on the other features instead of raising an error.

What does `set_output(transform="pandas")` change?
?
Transformers return DataFrames with column names from `get_feature_names_out` instead of NumPy arrays.

What is the safety concern with `joblib.load`?
?
Pickle-based loading can execute arbitrary code, so only load trusted files, and pin the library version used to save them.

What does `Pipeline(memory=...)` save during a grid search?
?
It caches fitted transformers, so candidates that differ only in later steps reuse the earlier steps instead of refitting them.

## Connections

- Before this: [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md), [Data Leakage](04-Data-Leakage.md), and [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md).
- Next: [Feature Engineering](06-Feature-Engineering.md), [Feature Selection](07-Feature-Selection.md) and [Hyperparameter Optimization](10-Hyperparameter-Optimization.md).
- Used in: [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) and [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md).
- In The-Distinguished-Engineer: [Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) for the language features (classes, mixins, duck typing) the API is built on, and [MLOps Pipelines](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) for production training pipelines.
- Labs: [Preprocessing and pipelines script](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn/Preprocessing_and_pipelines.py), [School Budgeting case study](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python) and [save model notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/4_save_model).

## Further reading

- Buitinck et al., "API design for machine learning software: experiences from the scikit-learn project", ECML PKDD Workshop on Languages for Data Mining and Machine Learning (2013): the reasoning behind the contract.
- Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12 (2011).
- Geron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*, 3rd ed. (2022), chapter 2: an end-to-end project built on pipelines.
- [scikit-learn developer guide: rolling your own estimator](https://scikit-learn.org/stable/developers/develop.html).
- [scikit-learn user guide: pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
- [scikit-learn user guide: model persistence](https://scikit-learn.org/stable/model_persistence.html).
