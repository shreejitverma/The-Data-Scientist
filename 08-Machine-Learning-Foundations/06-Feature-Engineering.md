---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [scikit-learn-api-pipelines-and-columntransformer, data-leakage, univariate-analysis-and-distributions]
est_hours: 5
sources: [Kuhn and Johnson - Feature Engineering and Selection - A Practical Approach for Predictive Models 2019, Zheng and Casari - Feature Engineering for Machine Learning 2018, Micci-Barreca - A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems - SIGKDD Explorations 2001, Box and Cox - An analysis of transformations - JRSS B 1964, Weinberger et al - Feature hashing for large scale multitask learning - ICML 2009, Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 5, https://scikit-learn.org/stable/modules/preprocessing.html]
---

# Feature Engineering

A model can only learn from what its inputs make easy to see.
Feature engineering reshapes raw columns so that the relationship you care about is simple for the model family you chose: linear for linear models, splittable for trees, smooth for neural nets.

## TL;DR

- Transform skewed positive variables (log, Box-Cox, Yeo-Johnson) when the effect is multiplicative or the model is linear; trees do not care about monotone transforms.
- Capture nonlinear numeric effects with splines rather than coarse bins: splines are smooth, need fewer parameters and extrapolate more gracefully.
- Encode categories by cardinality and model: one-hot for few levels, target encoding with cross-fitting and smoothing for many levels, hashing for huge or unbounded vocabularies, ordinal codes for tree models.
- Encode cyclical quantities (hour, weekday, month, angle) with sine and cosine so that 23:00 sits next to 00:00.
- Interactions and group aggregates add information a linear model cannot build itself; compute aggregates point-in-time, from past rows only, or they leak.
- Every fitted transformation lives in the pipeline and is learned on training folds only.

## Learning objectives

- Choose a numeric transform (log, Box-Cox, Yeo-Johnson, splines, bins, scaling) for a given model family and relationship.
- Choose and implement a categorical encoding for a given cardinality and model, and explain why naive target encoding leaks.
- Build cyclical, date-time, interaction and aggregate features correctly.
- Explain which feature engineering helps linear models and which is redundant for tree ensembles.
- Implement all of it inside a scikit-learn pipeline.

## Core concepts

### What a feature has to make easy

| Model family | Sees easily | Struggles with | Engineering that helps most |
| :--- | :--- | :--- | :--- |
| Linear and logistic regression, linear SVM | Additive, linear effects | Curvature, interactions, skew, unscaled inputs | Transforms, splines, interactions, one-hot, scaling |
| k-NN, kernel SVM, neural nets | Smooth functions of scaled inputs | Unscaled or very sparse inputs, high-cardinality IDs | Scaling, embeddings, target encoding |
| Trees and gradient boosting | Thresholds, interactions, monotone transforms for free | Smooth extrapolation, very high-cardinality IDs, ratios and differences between columns | Ratios, differences, aggregates, target or ordinal encoding |

Domain features (ratios, rates, differences, time since an event) help every model family, because they encode knowledge the data alone would need many rows to discover.

### Numeric transforms

**Log and power transforms.**
Money, counts, durations and sizes are right-skewed and often act multiplicatively: a 10 percent raise means more than a fixed dollar amount.
$\log(x)$ (or $\log(1 + x)$ with zeros) turns multiplicative effects into additive ones.
The Box-Cox family generalizes this for $x > 0$:

$$
x^{(\lambda)} = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\[4pt] \log x & \lambda = 0 \end{cases}
$$

with $\lambda$ chosen by maximum likelihood to make the result as normal as possible.
Yeo-Johnson extends it to zero and negative values.
Both are `PowerTransformer` in scikit-learn.

**Scaling.**
Standardization ($z = (x - \mu)/\sigma$) is required by penalized linear models, k-NN, SVMs, PCA and neural nets, and irrelevant for trees.
`RobustScaler` (median and IQR) resists outliers; `MinMaxScaler` is for bounded inputs such as pixel intensities.

**Splines.**
A spline is a piecewise polynomial joined smoothly at knots.
`SplineTransformer(n_knots=k, degree=3)` expands one column into $k + 2$ B-spline basis columns, and a linear model on those columns fits a smooth curve.
Use them for nonlinear effects in linear models and GAMs ([Interpretable Models: GAMs and Rule Lists](../09-Supervised-Learning/10-Interpretable-Models-GAMs-and-Rule-Lists.md)).

**Binning.**
`KBinsDiscretizer` cuts a variable into intervals and one-hot encodes them.
It is easy to explain (age bands, income brackets) but throws information away within each bin, creates jumps at bin edges and needs many bins to follow a curve.
Prefer splines unless the business needs bands.

> [!warning] Transform the target too, carefully
> Training on $\log(y)$ and exponentiating predictions gives the conditional geometric mean, which is the conditional median when log-scale errors are symmetric, and not the mean, on the original scale.
> `TransformedTargetRegressor` handles the round trip; if you need the mean, apply a smearing correction.

### Categorical encodings

| Encoding | Output | Best for | Risk |
| :--- | :--- | :--- | :--- |
| One-hot | One column per level | Few levels, linear models | Width explodes with cardinality; unseen levels need `handle_unknown` |
| Ordinal (integer codes) | One column | Trees; truly ordered categories | Implies a fake order and spacing for linear models |
| Target (impact, mean) encoding | One column per class: smoothed mean of $y$ per level | High cardinality, any model | Leaks the label unless cross-fitted; noisy for rare levels without smoothing |
| Frequency or count | One column | A popularity signal | Different levels with equal counts collide |
| Hashing | Fixed number of columns | Huge or unbounded vocabularies, streaming | Collisions; not invertible |
| Learned embeddings | Dense vectors | Neural nets with many levels | Needs enough data per level |
| Native categorical support | None needed | LightGBM, CatBoost, `HistGradientBoosting` | Can overfit rare levels; tune minimum data per category |

**Target encoding done right.**
Replace each level with the mean target of that level, but:

1. **Smooth** toward the global mean, so rare levels do not get extreme values.
   The m-estimate is
   $$
   \text{enc}(c) = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m},
   $$
   where $n_c$ is the level's count and $m$ acts like $m$ pseudo-rows at the global mean $\bar y$.
2. **Cross-fit** on the training data: encode each training row with statistics computed from the other folds, so a row never sees its own label.
3. **Fit inside the pipeline**, so validation folds are encoded with training-fold statistics only.

scikit-learn's `TargetEncoder` does all three: `smooth="auto"` picks the shrinkage by an empirical Bayes estimate, and `fit_transform` cross-fits internally.
[Data Leakage](04-Data-Leakage.md) shows what happens without it: on pure noise, naive encoding scored ROC AUC 0.837.

**Hashing.**
`FeatureHasher` maps each level to one of $d$ columns with a hash function, and scikit-learn uses the sign of the same hash to flip half the entries, so collisions partly cancel in expectation (Weinberger et al., 2009, use a separate sign hash).
It needs no vocabulary and handles new levels for free, at the cost of collisions and uninterpretable columns.

### Date and time features

From a timestamp, derive what plausibly drives behavior:

- Calendar parts: hour, weekday, day of month, week of year, month, quarter, year.
- Flags: weekend, holiday, payday, month end, business hours.
- Elapsed time: days since signup, since last purchase, until contract renewal.
- Cyclical encoding: for a period $P$, use $\sin(2\pi t/P)$ and $\cos(2\pi t/P)$ so that the ends of the cycle meet.

> [!tip] Intuition
> On a clock face 23:00 and 00:00 are neighbors, but as integers they are 23 apart.
> Sine and cosine put the hours on the clock face.

Time zones and daylight-saving shifts are in [Dates, Times and Time Zones](../04-Data-Acquisition-and-Wrangling/07-Dates-Times-and-Time-Zones.md).

### Interactions

An interaction $x_1 x_2$ lets the effect of one variable depend on another: a discount works on price-sensitive segments only.
Linear models need interactions supplied explicitly (`PolynomialFeatures(interaction_only=True)`, or hand-picked products); trees find them through successive splits.
With $p$ features there are $p(p-1)/2$ pairwise products, so add the ones that domain knowledge suggests, or regularize hard.

### Aggregations and point-in-time correctness

Group statistics add context: a customer's average past order, a merchant's fraud rate, a store's sales last week, the number of logins in the past 7 days.

```mermaid
flowchart LR
    E[Event table: one row per order] --> S[Sort by entity and time]
    S --> W[Window over strictly earlier rows]
    W --> A[Aggregate: count, mean, max, time since]
    A --> J[Join back as of each row's prediction time]
```

The window must end before the row's prediction time.
In pandas: `df.groupby("customer")["amount"].transform(lambda s: s.shift(1).expanding().mean())` for an expanding past mean, or `rolling("7D", closed="left")` on a time index for a trailing window.
The same pattern in SQL is a window function with `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
Production systems serve such features from a feature store that guarantees point-in-time joins ([The-Distinguished-Engineer: Feature Stores](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md)).

### A workflow

```mermaid
flowchart TD
    A[Baseline model on raw features] --> B[Error analysis: where is it wrong?]
    B --> C[Hypothesis: what information is missing or hard to see?]
    C --> D[Build feature inside the pipeline]
    D --> E[Compare by cross-validation against the baseline]
    E -->|improves beyond noise| F[Keep and document]
    E -->|no gain| G[Drop it]
    F --> B
    G --> B
```

Keep a log of features tried, including failures, because each comparison is a test on the same validation data ([Hyperparameter Optimization](10-Hyperparameter-Optimization.md) discusses overfitting the validation set).

## Worked examples

All numbers below are computed in [code/feature_engineering.py](code/feature_engineering.py).

### Example 1: log and Box-Cox for a multiplicative effect

3,000 incomes from a log-normal distribution, with a target of $3\log(\text{income})$ plus noise.

- Skewness of income is 2.61; of log income, 0.001.
- Cross-validated $R^2$ of a linear regression on raw income: 0.644; on log income: 0.851.
- Box-Cox chooses $\hat\lambda$ within 0.001 of 0, and $\lambda = 0$ is exactly the log transform, so the data rediscover it.

### Example 2: splines versus bins for a smooth curve

2,000 points with $y = \sin x + 0.1x + \varepsilon$ on $[0, 10]$:

| Features for a linear model | Columns | CV $R^2$ |
| :--- | :--- | :--- |
| Raw $x$ | 1 | 0.091 |
| 10 equal-width bins, one-hot | 10 | 0.778 |
| Cubic B-splines, 8 knots | 10 | 0.849 |

Same number of columns, but splines follow the curve smoothly while bins approximate it with steps.

### Example 3: encodings for a 1,000-level category

20,000 rows with a "city" column drawn from a Zipf-like distribution: 962 cities appear, 132 of them exactly once.
Each city has a true effect, and one numeric feature adds a weaker signal.
Ridge regression, 5-fold CV $R^2$:

| City encoding | CV $R^2$ |
| :--- | :--- |
| None (numeric feature only) | 0.128 |
| Ordinal integer codes | 0.128 |
| Frequency of the city | 0.145 |
| Hashing into 64 columns | 0.268 |
| Target encoding, cross-fitted (`TargetEncoder`) | 0.466 |
| One-hot (962 columns) | 0.478 |

- Ordinal codes add nothing to a linear model: the integer order of city names is meaningless.
- Frequency gains a little because the few largest cities have unique counts, so frequency partly acts as an identifier for them; it cannot separate the long tail.
- Hashing into 64 columns forces about 15 cities to share each column, and collisions destroy most of the signal.
- One-hot with ridge and target encoding nearly tie; target encoding does it with 1 column instead of 962, which matters for trees and for memory.

### Example 4: smoothing a target encoding by hand

Conversion rate is 10 percent overall; a new campaign has 3 conversions out of 5 visits (60 percent).
With $m = 20$:

$$
\text{enc} = \frac{5 \times 0.60 + 20 \times 0.10}{5 + 20} = 0.200 .
$$

The encoding trusts 5 rows only a little.
With 500 visits at the same 60 percent, it becomes $(300 + 2)/520 = 0.581$, close to the raw rate.

### Example 5: cyclical hour of day

Demand peaks at 18:00 and bottoms at 06:00; 5,000 observations.

| Hour encoding | Columns | CV $R^2$ |
| :--- | :--- | :--- |
| Integer 0 to 23 | 1 | 0.483 |
| One-hot | 24 | 0.810 |
| Sine and cosine | 2 | 0.811 |

On the sine-cosine circle, 23:00 and 00:00 are 0.261 apart while 12:00 and 00:00 are 2.000 apart (the diameter).
Two columns match 24 one-hot columns because the true pattern is a single smooth cycle.

### Example 6: an interaction a linear model cannot find

With $y = x_1 x_2 + \varepsilon$, a linear regression on $x_1, x_2$ scores CV $R^2 = -0.004$: no additive signal at all.
Adding the product column lifts it to 0.797.

### Example 7: a point-in-time aggregate

Customer A orders 10, 30, 20, 40 and customer B orders 100, 50, in time order.
The past-only mean order value for each row is: A: none, 10, 20, 20; B: none, 100.
No row includes its own amount, so the feature is available at prediction time.

## Pitfalls

- **Fitting encoders, scalers or binning on all data.**
  Put them in the pipeline; target encoding especially must be cross-fitted.
- **One-hot encoding a 10,000-level ID for a tree model.**
  It creates thousands of sparse, weak columns; use target encoding, native categorical support or drop the ID.
- **Ordinal-encoding unordered categories for a linear model.**
  The model reads the arbitrary integer order as a real gradient; use one-hot or target encoding.
- **Aggregates computed on the full table.**
  "Customer lifetime value" computed with future orders leaks the future into every row; use trailing windows as of the prediction time.
- **Feature engineering by test-set feedback.**
  Each feature tried and kept because the test score went up is a fitted decision; compare features by CV on training data.
- **Log of zero or negative values.**
  Use $\log(1 + x)$, Yeo-Johnson, or a shifted log, and document the choice.
- **Over-engineering for tree ensembles.**
  Monotone transforms and many binned versions of the same column add nothing to gradient boosting; spend effort on ratios, aggregates and domain features instead.

## Flashcards

#flashcards/ds/ml

When does a log transform help a linear model?
?
When the variable is right-skewed and its effect is multiplicative, so equal ratios matter more than equal differences.
The log turns that multiplicative effect into an additive one.

What does the Box-Cox lambda estimate when the data is log-normal?
?
Approximately zero, which is the log transform.

Why prefer splines over bins for a smooth nonlinear effect?
?
Splines fit a smooth curve with few columns.
Bins create step jumps and lose information within each bin.

What two safeguards make target encoding safe?
?
Smoothing toward the global mean for rare levels, and cross-fitting so a row is never encoded with its own label.
Both run inside the CV pipeline.

Write the m-estimate smoothed target encoding.
?
$(n_c \bar y_c + m \bar y)/(n_c + m)$: a weighted average of the level mean and the global mean, with the global mean worth $m$ pseudo-rows.

What is the trade-off of feature hashing?
?
It needs no vocabulary and handles new levels with fixed width.
In exchange, different levels collide in the same column and the features are not interpretable.

How should hour of day be encoded for a linear or distance-based model?
?
As $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$, so that 23:00 and 00:00 are close.

Why do linear models need explicit interaction features while trees do not?
?
A linear model is additive in its inputs.
Trees create interactions through successive splits on different variables.

How do you compute a leakage-free customer average-order feature in pandas?
?
Sort by customer and time, then group by customer and take `shift(1).expanding().mean()`, so each row uses only strictly earlier orders.

## Connections

- Before this: [scikit-learn API, Pipelines and ColumnTransformer](05-scikit-learn-API-Pipelines-and-ColumnTransformer.md), [Data Leakage](04-Data-Leakage.md) and [Univariate Analysis and Distributions](../05-EDA-and-Visualization/02-Univariate-Analysis-and-Distributions.md).
- Next: [Feature Selection](07-Feature-Selection.md) to prune what you built, and [Model Interpretability](13-Model-Interpretability-and-Explainability.md) to check what the model uses.
- Related: [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md), [Outliers and Anomalous Values](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md), [Bag of Words, TF-IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md) for text features, and [Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md) for lag features.
- In The-Quant-Prep: [Alternative Data and Feature Engineering](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/14-Alternative-Data-and-Feature-Engineering.md) and [Signals, Features and Alpha Decay](https://github.com/shreejitverma/The-Quant-Prep/blob/main/09-Alpha-Research-and-Portfolio/03-Signals-Features-and-Alpha-Decay.md) for the finance angle.
- In The-Distinguished-Engineer: [Feature Stores and Real-Time Data Serving](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_05_Feature_Stores_and_Real_Time_Data_Serving.md).
- Labs: [one-hot encoding notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/5_one_hot_encoding), [outlier feature-engineering notebooks](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering) and [Data Science With Python: feature scaling lesson](../90-Archive/08-Machine-Learning/Data-Science-With-Python).

## Further reading

- Kuhn and Johnson, *Feature Engineering and Selection: A Practical Approach for Predictive Models* (2019): the most thorough applied reference, free online.
- Zheng and Casari, *Feature Engineering for Machine Learning* (2018): numeric, text and categorical techniques with code.
- Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems", *SIGKDD Explorations* 3(1) (2001): the origin of smoothed target encoding.
- Box and Cox, "An analysis of transformations", *Journal of the Royal Statistical Society B* 26(2) (1964).
- Weinberger, Dasgupta, Langford, Smola and Attenberg, "Feature hashing for large scale multitask learning", ICML (2009).
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., chapter 5: basis expansions and splines.
- [scikit-learn user guide: preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html).
