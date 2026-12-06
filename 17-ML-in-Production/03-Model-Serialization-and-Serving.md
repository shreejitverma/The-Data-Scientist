---
type: concept
level: core
track: [ml]
status: solid
prereqs: [experiment-tracking-and-model-registry, scikit-learn-api-pipelines-and-columntransformer]
est_hours: 3
sources: [Huyen - Designing Machine Learning Systems - O'Reilly 2022 ch 7, Dean and Barroso - The Tail at Scale - CACM 2013, Little - A Proof for the Queuing Formula L = lambda W - Operations Research 1961, Polyzotis et al - Data Validation for Machine Learning - MLSys 2019, https://docs.python.org/3/library/pickle.html, https://scikit-learn.org/stable/model_persistence.html, https://onnx.ai/sklearn-onnx/]
---

# Model Serialization and Serving

Training ends with a fitted object in memory; value starts when another process can load it and score new data correctly and on time.
This note covers how to save a model safely, the three ways to serve it, how to size the serving path, and the quietest production bug in ML: training-serving skew.

## TL;DR

- `pickle` and `joblib` files can execute arbitrary code when loaded; load them only from sources you trust, store them in a registry you control, and prefer `skops` or ONNX when a file crosses a trust boundary.
- Save the whole preprocessing-plus-model pipeline as one artifact together with the library versions and the feature list, and refuse to load under a different minor version.
- Choose batch scoring when predictions can be computed ahead of need, online scoring when they depend on fresh request data, and streaming when events must be scored as they arrive.
- Per-call overhead dominates small models: one-row calls cost more than 100 times the per-row cost of a vectorized batch (often thousands of times; timings depend on the machine), so batch whenever latency allows.
- Size online serving from a latency budget and Little's law: 2,000 requests per second at 8 ms each keeps 16 workers busy, so 23 replicas at a 70 percent utilization cap; with fan-out to 10 dependencies, a 1 percent slow rate on each makes 9.6 percent of requests slow.
- Training-serving skew (a feature computed one way in training and another in serving) shifts predictions without raising errors; the fix is one code path, shipped inside the artifact.

## Learning objectives

- Explain why unpickling is unsafe and choose a serialization format for a given trust and portability need.
- Package a model artifact with the metadata needed to load and validate it later.
- Choose between batch, online and streaming scoring for a use case.
- Write the skeleton of an online prediction service with input validation.
- Turn a latency target and traffic forecast into a replica count, and explain tail-latency amplification.
- Detect and prevent training-serving skew.

## Core concepts

### Serialization formats

| Format | What it stores | Loads code? | Portable across versions | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| `pickle` | Any Python object graph | Yes, arbitrary | No: same library versions needed | Internal, trusted, short-lived |
| `joblib` | Pickle with efficient NumPy arrays | Yes, arbitrary | No | scikit-learn models in a trusted registry |
| `skops.io` | scikit-learn objects with an allow-list of types | Only allow-listed types | Partly | Sharing scikit-learn models across a trust boundary |
| ONNX | A computation graph of standard operators | No | Yes, across languages and runtimes | Low-latency serving, non-Python runtimes |
| Native booster formats (LightGBM text, XGBoost JSON) | Trees as data | No | Yes, backward compatible within the library (newer versions load older files) | Gradient-boosted trees |
| TorchScript or `torch.export`, `state_dict` | Graph or weights | `state_dict` with `weights_only=True` loads tensors only | Partly | PyTorch models |

> [!warning] Unpickling runs code
> A pickle stream can name any importable callable and its arguments, and `pickle.load` calls it.
> The Python documentation warns: never unpickle data that could have come from an untrusted or unauthenticated source.
> A "model" downloaded from a forum is a program.

The fix is not "be careful": it is to keep pickles inside a registry with access control and integrity hashes ([Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md)), and to use a data-only format whenever the file crosses a trust boundary.
Not executed here (skops and the ONNX converters are not installed in this environment):

```python
import skops.io as sio

sio.dump(pipe, "model.skops")
untrusted = sio.get_untrusted_types(file="model.skops")  # inspect before loading
pipe = sio.load("model.skops", trusted=untrusted_ok_list)

from skl2onnx import to_onnx
import onnxruntime as ort

onx = to_onnx(pipe, X_train[:1].astype("float32"))
session = ort.InferenceSession(onx.SerializeToString())
proba = session.run(None, {"X": X_new.astype("float32")})[1]
```

### What goes into an artifact

A model file alone is not deployable.
Bundle with it:

- The **whole pipeline**: imputers, encoders, scalers and the estimator, fitted together ([scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md)).
- The **feature list and dtypes** it expects, in order.
- **Library versions** (scikit-learn, NumPy, the booster); scikit-learn does not guarantee that a pickle loads correctly under a different version.
- The **run id** and data id for lineage, and the decision threshold if the consumer applies one.

At load time, check the versions and the input schema before scoring, and fail loudly on a mismatch.

### Batch, online and streaming scoring

| Mode | When predictions are made | Latency need | Typical stack | Example |
| :--- | :--- | :--- | :--- | :--- |
| Batch | On a schedule, for all entities | Hours | Scheduler plus a warehouse or Spark job; results written to a table | Nightly churn scores for the retention team |
| Online (request-response) | When a request arrives | Milliseconds to a second | HTTP or gRPC service, feature lookups | Fraud check at checkout |
| Streaming | As each event arrives on a stream | Seconds | Kafka or Kinesis consumer, stream processor | Anomaly flags on sensor events |

```mermaid
flowchart TD
    A[Does the prediction need data that exists only at request time?] -- no --> B{Is the set of entities known in advance?}
    B -- yes --> C[Batch: precompute and look up]
    B -- no --> D[Online]
    A -- yes --> E{Is the caller waiting for the answer?}
    E -- yes --> D
    E -- no --> F[Streaming]
```

Batch is the default: it is cheaper, easier to monitor and easy to backfill.
Many "real-time" products are batch predictions looked up in real time, such as precomputed recommendations served from a key-value store.
Move to online scoring only when the features themselves are fresh (the cart contents, the transaction amount).

### An online service skeleton

The service loads the artifact once at startup, validates the input against the schema, scores, and returns the prediction with the model version.
Not executed here (FastAPI and pydantic are not installed in this environment):

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

bundle = joblib.load("artifacts/churn-v7.joblib")  # loaded once, at startup
app = FastAPI()


class Features(BaseModel):
    income: float = Field(gt=0)
    utilization: float = Field(ge=0, le=1)
    late: float | None = None  # missing is allowed, imputed by the pipeline


@app.post("/predict")
def predict(f: Features) -> dict:
    X = pd.DataFrame([f.model_dump()])[bundle["features"]]
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return {"probability": p, "model_version": bundle["version"]}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": bundle["version"]}
```

Run it with several worker processes behind a load balancer; log every request id, input hash, prediction and model version so monitoring can join predictions to labels later ([Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md)).
Model servers such as BentoML, Ray Serve, KServe, Triton and the cloud endpoints add batching, autoscaling and canary routing; their internals live in The-Distinguished-Engineer's [Cloud AI Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/README.md) track.

### Latency and throughput budgets

Start from the product requirement, for example "p99 under 100 ms at 2,000 requests per second", and split it across the path: network and gateway, feature lookups, model, and headroom.

**Little's law** (Little, 1961) says the average number of requests in the system equals arrival rate times time in system, $L = \lambda W$.
At $\lambda = 2000$ per second and a service time of 8 ms, $L = 16$ workers are busy on average.
Queueing delay explodes as utilization approaches 1, so cap utilization around 70 percent: $\lceil 16 / 0.7 \rceil = 23$ replicas (single-threaded workers).

**Tail amplification** (Dean and Barroso, 2013): if a request fans out to $k$ dependencies and each is slow with probability $p$, the request is slow with probability $1 - (1-p)^k$.
With $k = 10$ and $p = 0.01$ that is 9.6 percent, so a dependency's p99 becomes your p90.
Fewer, batched feature lookups and timeouts with fallbacks matter more than a faster model.

**Per-call overhead**: a scikit-learn pipeline spends most of a one-row call on Python overhead, input validation and DataFrame construction, not arithmetic.
Batching amortizes it; micro-batching (wait a few milliseconds and score requests together) is what model servers do to raise throughput under load.

### Training-serving skew

Skew is any difference between the features a model saw in training and the features it receives in serving.

| Cause | Example | Prevention |
| :--- | :--- | :--- |
| Two code paths | SQL feature in training, Java re-implementation in serving | Ship the transform inside the artifact; one feature library |
| Different imputation or defaults | Training imputes the mean, serving fills 0 | Imputer is part of the pipeline |
| Time travel | Training joins the latest value, serving sees the value as of the request | Point-in-time joins; see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| Data freshness | Serving reads a feature that lags by a day | Log served features and compare with training |
| Units and encodings | Cents versus dollars, new category labels | Schema and range validation at the boundary |

Skew rarely raises an error: the service returns plausible numbers that are wrong.
Detect it by logging the features actually served and replaying them through the training pipeline, then comparing predictions row by row; Google's TFX data validation work (Polyzotis et al., 2019) made this comparison a standard check.
Feature stores attack the same problem at platform level with one feature definition for offline and online use; see [Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) and The-Quant-Prep's [as-of join example](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md).

## Worked examples

All numbers below are computed in [code/model_serialization_and_serving.py](code/model_serialization_and_serving.py).

### Example 1: a pickle that runs code

An object whose `__reduce__` returns `(exec, ("import __main__; __main__.PWNED = True",))` is pickled inside an innocent-looking dictionary.
After `pickle.loads(blob)`, the flag `PWNED` is `True`: loading the bytes ran a statement chosen by whoever wrote them.
A real attack would open a shell instead of setting a flag.

### Example 2: a versioned bundle

A pipeline of mean imputer, scaler and logistic regression is dumped with joblib together with the scikit-learn version, the feature list and the training row count.

- The bundle is about 2 KB: the fitted parameters, not the data.
- The reloaded pipeline gives identical probabilities on the first five rows.
- A compatibility check comparing major and minor versions accepts the running version and rejects 1.4.2.

### Example 3: batch versus one-row calls

The same pipeline scores 300 single-row requests one at a time, then all 20,000 rows in one call, timed as the fastest of 5 calls so a single preemption cannot distort it.
The median single-row call costs more than 100 times the per-row cost of the batch call; the example asserts only that wide margin and prints the real ratio, which depends on the machine.
Absolute timings depend on hardware and load, which is why the example prints them and asserts only the ratio, with a wide margin below what a laptop measures.

### Example 4: sizing the service

| Quantity | Value |
| :--- | :--- |
| Arrival rate $\lambda$ | 2,000 per second |
| Service time $W$ | 8 ms |
| Busy workers $L = \lambda W$ | 16 |
| Replicas at 70 percent utilization | 23 |
| Fan-out $k$, slow rate per call $p$ | 10, 0.01 |
| Share of requests hitting a slow call | 0.096 |
| p99 budget (gateway, features, model, headroom) | 15 + 40 + 20 + 25 = 100 ms |

### Example 5: skew from a re-implemented serving path

A credit-risk-style model is trained on half the rows, using income, utilization and a late-payment count that is missing for 29.8 percent of the held-out half it scores; the pipeline imputes the training mean, 0.395.
A hand-written serving path reproduces the scaler and the coefficients exactly but fills missing late counts with 0.

- Rows with no missing value score identically; every row with a missing value moves, by up to about 0.08 in probability.
- Test AUC barely moves, from about 0.70 to about 0.69, so an offline ranking check would pass.
- The mean predicted default rate falls from about 0.18 to about 0.17 while the observed rate is 0.183: the skewed service predicts about 6 percent less risk than the parity pipeline, exactly the error that matters for pricing or provisioning.

The fix is to serve the fitted pipeline itself, so imputation travels with the model.

## Pitfalls

- **Loading a pickle from an untrusted source.**
  It is code execution; use skops with an explicit trusted-type list or ONNX across trust boundaries.
- **Saving the estimator without its preprocessing.**
  The serving team then re-implements the transforms, and skew follows; persist the full pipeline.
- **Ignoring library versions.**
  A model pickled under one scikit-learn version may fail to load, or load and behave differently, under another; record versions and check them at load.
- **Building an online service for a batch problem.**
  If the entities and features are known in advance, precompute; online serving adds latency, cost and failure modes.
- **Sizing on average latency.**
  Users feel the tail; size on p99 under peak load, and account for fan-out amplification.
- **Validating only types.**
  A float that should be a rate in $[0, 1]$ arriving as a percentage passes a type check; validate ranges and categories.
- **Not logging served features.**
  Without the features actually served you cannot replay, debug skew or train the next model on what production saw.
- **Trusting offline AUC to catch skew.**
  Skew can leave ranking intact and wreck calibration; compare served and replayed predictions directly.

## Flashcards

#flashcards/ds/ops

Why is unpickling an untrusted model file dangerous?
?
A pickle can name any importable callable and its arguments, and loading calls it, so the file can run arbitrary code.

Which formats avoid arbitrary code execution on load?
?
ONNX and native booster formats store data, not code; skops loads only allow-listed types; PyTorch `torch.load(weights_only=True)` loads tensors only.

What should a deployable model artifact contain besides the estimator?
?
The full fitted preprocessing pipeline, the expected feature list and dtypes, library versions, the run and data ids, and any decision threshold.

When is batch scoring the right choice?
?
When the entities and their features are known before the prediction is needed; precompute on a schedule and look up the result.

Use Little's law to size a service at 2,000 requests per second with 8 ms service time and a 70 percent utilization cap.
?
$L = \lambda W = 2000 \times 0.008 = 16$ busy workers, so $\lceil 16/0.7 \rceil = 23$ replicas.

A request fans out to 10 calls, each slow 1 percent of the time.
What share of requests is slow?
?
$1 - 0.99^{10} \approx 9.6$ percent: a dependency's p99 becomes the request's p90.

What is training-serving skew?
?
A difference between how features are computed in training and in serving, such as different imputation, units or time semantics, which shifts predictions without raising errors.

Why can offline AUC miss training-serving skew?
?
Skew may preserve ranking while shifting probabilities, so AUC barely moves while calibration and every threshold-based decision change.

## Connections

- Before this: [Experiment Tracking and Model Registry](02-Experiment-Tracking-and-Model-Registry.md) and [scikit-learn Pipelines](../08-Machine-Learning-Foundations/05-scikit-learn-API-Pipelines-and-ColumnTransformer.md).
- Next: [Testing ML Systems](04-Testing-ML-Systems.md) and [Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md).
- Related: [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md), which skew silently breaks, and [ML System Design Interviews](../18-Interview-Playbook/07-ML-System-Design-Interviews.md), where serving choices are a standard question.
- In The-Distinguished-Engineer: [Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md) for online stores and point-in-time joins, [Backpressure and Tail Latency](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/00-Concepts/Backpressure-and-Tail-Latency.md), [Capacity Estimation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/00-Concepts/Capacity-Estimation.md), and [LLM Serving and Inference Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_11_LLM_Serving_and_Inference_Systems_on_Cloud) for GPU serving.
- In The-Quant-Prep: [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) on training-serving skew for trading signals.
- Labs: [AWS notebook](../90-Archive/17-Big-Data-and-Cloud/AWS) for cloud basics.

## Further reading

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapter 7 on deployment and batch versus online prediction.
- Dean and Barroso, "The Tail at Scale", *Communications of the ACM* 56(2), 2013.
- Little, "A Proof for the Queuing Formula: L = lambda W", *Operations Research* 9(3), 1961.
- Polyzotis, Zinkevich, Roy, Breck and Whang, "Data Validation for Machine Learning", MLSys 2019: skew detection in TFX.
- [Python pickle documentation](https://docs.python.org/3/library/pickle.html), including the security warning.
- [scikit-learn model persistence guide](https://scikit-learn.org/stable/model_persistence.html): pickle, joblib, skops and ONNX compared.
- [sklearn-onnx documentation](https://onnx.ai/sklearn-onnx/).
