---
type: concept
level: core
track: [product, ml]
status: solid
prereqs: [feature-selection, bias-variance-overfitting-and-regularization, train-validation-test-splits-and-cross-validation]
est_hours: 5
sources: [Molnar - Interpretable Machine Learning 2nd ed 2022, Breiman - Random forests - Machine Learning 2001, Friedman - Greedy function approximation - a gradient boosting machine - Annals of Statistics 2001, Goldstein Kapelner Bleich and Pitkin - Peeking inside the black box - visualizing statistical learning with plots of individual conditional expectation - JCGS 2015, Lundberg and Lee - A unified approach to interpreting model predictions - NeurIPS 2017, Lundberg et al - From local explanations to global understanding with explainable AI for trees - Nature Machine Intelligence 2020, Ribeiro Singh and Guestrin - Why should I trust you - KDD 2016, Wachter Mittelstadt and Russell - Counterfactual explanations without opening the black box - Harvard JOLT 2018, Apley and Zhu - Visualizing the effects of predictor variables in black box supervised learning models - JRSS B 2020, Hooker Mentch and Zhou - Unrestricted permutation forces extrapolation - Statistics and Computing 2021, https://scikit-learn.org/stable/modules/permutation_importance.html, https://scikit-learn.org/stable/modules/partial_dependence.html]
---

# Model Interpretability and Explainability

Interpretation answers two different questions: what does the model rely on overall, and why did it make this particular prediction?
Each method answers one of them under specific assumptions, and the most common failure is reading a method's output as a statement about the world rather than about the model.

## TL;DR

- Global methods describe the model as a whole (permutation importance, partial dependence, global SHAP summaries); local methods explain one prediction (SHAP values, LIME, counterfactuals, ICE curves).
- Permutation importance on held-out data measures how much the score drops when a feature is shuffled; impurity importance (MDI) is computed on training data and rewards high-cardinality noise.
- Partial dependence plots average the prediction over the data while varying one feature; they hide interactions, which individual conditional expectation (ICE) curves reveal.
- SHAP values are Shapley values of a prediction: they add up exactly to the prediction minus the average prediction; TreeSHAP computes them exactly and fast for tree ensembles.
- LIME fits a weighted linear surrogate around one point; counterfactuals find the smallest input change that flips the decision.
- Correlated features break most methods: permutation and marginal PDP evaluate impossible feature combinations, and credit is split or shifted between correlated inputs.
  Explanations describe the model, not causation.

## Learning objectives

- Choose a global or local interpretation method for a given question and audience.
- Compute and interpret permutation importance and explain why it beats impurity importance.
- Read PDP and ICE plots and detect interactions.
- Explain the Shapley axioms, compute SHAP values exactly for a small model, and verify additivity.
- Build a LIME-style local surrogate and a counterfactual explanation.
- Recognize when correlated features or extrapolation make an explanation misleading.

## Core concepts

### The landscape

| Question | Scope | Methods |
| :--- | :--- | :--- |
| Which features does the model rely on? | Global | Permutation importance, drop-column importance, mean $\lvert$SHAP$\rvert$ |
| How does the prediction change with a feature? | Global | Partial dependence (PDP), accumulated local effects (ALE) |
| Does that effect differ across rows? | Global to local | ICE curves, SHAP dependence plots |
| Why did this row get this score? | Local | SHAP values, LIME |
| What would change the decision? | Local | Counterfactual explanations |
| Can the model be read directly? | Global | Inherently interpretable models: linear models, small trees, GAMs ([Interpretable Models](../09-Supervised-Learning/10-Interpretable-Models-GAMs-and-Rule-Lists.md)) |

> [!tip] Intuition
> Global importance tells a product manager what the model uses; a local explanation tells a loan applicant why they were declined.
> Different audiences, different methods.

### Permutation importance

Shuffle one feature's column in held-out data, re-score, and record the drop (Breiman, 2001):

$$
\text{PI}_j = S\big(f, X_{\text{test}}\big) - \frac{1}{R}\sum_{r=1}^{R} S\big(f, X_{\text{test}}^{(\pi_r, j)}\big).
$$

- Model-agnostic and measured out of sample, so a noise feature gets about zero, whatever its cardinality.
- Shuffling breaks the feature's relation to the target and to the other features, so with correlated features the model is evaluated on unrealistic rows (Hooker et al., 2021) and each correlated feature looks less important than the shared signal.
- Drop-column importance refits without the feature; it answers "is it needed given the others?", at the cost of a refit per feature.

The finance angle and the full MDI-versus-MDA comparison, including clustered importance, are in [The-Quant-Prep Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md).

### Partial dependence and ICE

The partial dependence of the prediction on feature $j$ (Friedman, 2001) is

$$
\text{PD}_j(z) = \frac{1}{n}\sum_{i=1}^{n} f\big(z, x_{i, -j}\big),
$$

the average prediction when every row's feature $j$ is set to $z$.
An **ICE curve** (Goldstein et al., 2015) is one row's term, $z \mapsto f(z, x_{i,-j})$; the PDP is the average of the ICE curves.

- If ICE curves are parallel, the PDP is a faithful summary.
- If they cross or fan out, the feature interacts with others, and the PDP can show a flat line where every individual effect is strong.
- Both set $x_j$ to values that may be impossible given the other features; accumulated local effects (ALE, Apley and Zhu, 2020) average local differences within the data's support instead.

![PDP and ICE curves for a feature whose effect flips sign with another feature](assets/pdp-versus-ice.png)

### Shapley values and SHAP

Treat the features as players in a cooperative game whose payout is the prediction.
For a coalition $S$ of known features, let $v(S)$ be the expected prediction when only those features are known.
The Shapley value of feature $i$ is its average marginal contribution over all orders of adding features:

$$
\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\big(v(S \cup \{i\}) - v(S)\big).
$$

It is the unique attribution satisfying:

- **Efficiency**: $\sum_i \phi_i = f(x) - \mathbb{E}[f(X)]$; the explanation adds up exactly.
- **Symmetry**: features that contribute equally get equal credit.
- **Dummy**: a feature that never changes the prediction gets zero.
- **Additivity**: explanations of a sum of models are sums of explanations.

Lundberg and Lee (2017) unified several attribution methods under this framework as **SHAP**.

- **Interventional (marginal) SHAP** fills in unknown features from a background dataset independently of the known ones; it explains the model and gives zero to unused features.
  For a linear model it reduces to $\phi_i = w_i(x_i - \mathbb{E}[x_i])$.
- **Conditional SHAP** fills them in conditionally on the known features; it reflects correlations in the data and can credit features the model never uses.
- **KernelSHAP** estimates Shapley values for any model by a weighted linear regression over sampled coalitions; it is slow and approximate.
- **TreeSHAP** (Lundberg et al., 2020) computes them exactly for tree ensembles in polynomial time; XGBoost (`pred_contribs=True`), LightGBM (`pred_contrib=True`) and CatBoost expose it natively.

```python
import shap  # not executed here: the shap package is not installed in this environment

explainer = shap.TreeExplainer(model)  # exact TreeSHAP for tree ensembles
sv = explainer(X_test)  # Explanation object: values, base_values, data
shap.plots.beeswarm(sv)  # global summary: distribution of SHAP per feature
shap.plots.waterfall(sv[0])  # local: how features move row 0 from the base value
```

Shapley values by hand on a small game, and the interventional-versus-conditional debate, are in [The-Quant-Prep Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md).

### LIME

LIME (Ribeiro et al., 2016) explains one prediction by:

1. Sampling perturbed points around $x$.
2. Weighting them by proximity to $x$ with a kernel.
3. Fitting a sparse, weighted linear model to the black box's predictions on them.

The surrogate's coefficients are the local explanation.
It is fast and model-agnostic, but the answer depends on the kernel width and the sampling distribution, and explanations of neighboring points can disagree.

### Counterfactual explanations

A counterfactual answers "what is the smallest change to the input that would change the decision?" (Wachter et al., 2018):

$$
x' = \arg\min_{x'} \; d(x, x') \quad \text{subject to} \quad f(x') \text{ crosses the decision threshold}.
$$

For a linear classifier with weights $w$ and margin $m = w^\top x + b$, the closest point on the boundary in Euclidean distance is $x - \frac{m}{\lVert w\rVert^2}w$, at distance $\lvert m\rvert/\lVert w\rVert$.
Real counterfactuals need constraints: immutable features (age, past events), plausible values, and sparse changes.
They are the natural format for adverse-action notices in lending ("approved if debt-to-income were 5 points lower").

### Choosing a method

```mermaid
flowchart TD
    A[What do you need to explain?] --> B{One prediction or the whole model?}
    B -- whole model --> C{Which features matter, or how they act?}
    C -- which --> D[Permutation importance on held-out data; group correlated features]
    C -- how --> E{Strong interactions or correlated inputs?}
    E -- interactions --> F[ICE curves or SHAP dependence plots]
    E -- correlated --> G[ALE plots]
    E -- neither --> H[Partial dependence plot]
    B -- one prediction --> I{What will the person do with it?}
    I -- understand the drivers --> J[SHAP values: TreeSHAP for trees, KernelSHAP otherwise]
    I -- act to change the outcome --> K[Counterfactual explanation with feasibility constraints]
```

### What explanations are not

- **Not causal.**
  A feature can be important because it proxies for the real cause, and changing it may not change the outcome; causal questions need [Causal Inference](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- **Not a validation of the model.**
  An overfit model's explanations are confidently wrong; explain a model only after it validates.
- **Not unique.**
  Different methods, backgrounds and correlated features give different answers; agreement across methods is evidence, disagreement is information.
- **Useful for**: debugging and leakage detection (a feature that is "too important" is a leakage suspect, see [Data Leakage](04-Data-Leakage.md)), checking that the model relies on sensible inputs, fairness audits ([Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md)), and communicating with stakeholders.

## Worked examples

All numbers below are computed in [code/model_interpretability_and_explainability.py](code/model_interpretability_and_explainability.py).

### Example 1: impurity versus permutation importance

2,000 rows with $y = 2x_0 + x_1 + \varepsilon$, plus a pure-noise feature $x_2$ and a noise column `row_id` with 2,000 distinct values; a random forest of 200 trees, permutation importance on a 30 percent test split (drop in test $R^2$).

| Feature | MDI (training) | Permutation importance (test) |
| :--- | :--- | :--- |
| $x_0$ | about 0.7 | about 1.3 |
| $x_1$ | about 0.2 | about 0.3 |
| $x_2$ (noise) | 0.02 to 0.06 | about 0.00 |
| `row_id` (noise) | 0.02 to 0.06 | about 0.00 |

- MDI hands the two noise columns 6 to 10 percent of the total importance, because a deep forest finds lucky splits on any continuous column in training data.
- Permutation importance on test data gives them essentially zero.
- A permutation importance above 1 is possible: shuffling $x_0$ makes predictions worse than predicting the mean, so test $R^2$ drops below zero.

### Example 2: a flat PDP that hides two strong effects

$y = 3x_1\,\operatorname{sign}(x_2) + \varepsilon$ with $x_1, x_2, x_3$ uniform on $[-1, 1]$, fit with histogram gradient boosting.

- The partial dependence of the prediction on $x_1$ varies by less than 0.15 between its 5th and 95th percentiles, the grid scikit-learn uses by default: the PDP says $x_1$ barely matters.
- The ICE curves say the opposite: about 50 percent slope up with median slope about 2.9 (rows with $x_2 > 0$) and the rest slope down with median slope about -3.1, matching the true $\pm 3$.

The figure above shows exactly this: the two bundles of ICE curves cancel in the average.

### Example 3: exact Shapley values

A linear model on 4 features, three of them with nonzero means, explained at $x = (1, 0, 0, 3)$ against a 200-row background, by enumerating all coalitions:

- Shapley values: 1.519, 1.884, 0.495, 0.005.
- Closed form $w_i(x_i - \bar x_i)$: identical to machine precision.

For a boosted model with an interaction term, the four Shapley values sum to between 3.9 and 4.0, exactly the prediction at $x$ minus the background's average prediction: efficiency holds for any model.

### Example 4: TreeSHAP in XGBoost

An XGBoost model (200 trees of depth 3) on a fresh draw from Example 2's data-generating process, with `pred_contribs=True`:

- Contributions plus the bias term reproduce each prediction to within $10^{-5}$ (float32 rounding).
- Mean absolute SHAP: 0.72 to 0.76 for $x_1$ and 0.71 to 0.75 for $x_2$, within 0.05 of each other, against 0.02 to 0.06 for the noise feature $x_3$.

$x_2$ gets almost as much credit as $x_1$ even though, holding $x_1$ at zero, it does nothing: Shapley values split the interaction's credit between the two features that create it.

### Example 5: a LIME-style local surrogate

The model is a histogram gradient boosting fit, as in Example 2, to a fresh draw from the same process.
Around the point $(0.2, 0.6, 0.0)$, where $x_2 > 0$ so the true local slope in $x_1$ is $+3$, the surrogate is a weighted ridge regression on the model's predictions at 2,000 Gaussian perturbations with scale 0.15, weighted by a Gaussian kernel.
The surrogate's coefficients are about 3.0 for $x_1$ and below 0.1 in absolute value for $x_2$ and $x_3$, against the truth of 3, 0 and 0.
Locally the explanation is right, where the global PDP slope was near zero.

### Example 6: a counterfactual for a declined applicant

A logistic model on standardized income and debt ratio declines an applicant at $(-0.5, 0.5)$ with approval probability 0.150.
The smallest Euclidean change that reaches the decision boundary is $+0.408$ standard deviations of income and $-0.567$ of debt ratio, a distance of 0.699, equal to $\lvert m\rvert / \lVert w\rVert$; at that point the approval probability is exactly 0.500, and any further step approves.
In practice you would constrain which features may change and by how much, and report the change in original units.

## Pitfalls

- **Using impurity importance as "feature importance".**
  It is measured on training data and inflated for high-cardinality and continuous features; use permutation importance on held-out data.
- **Reading a flat PDP as "no effect".**
  Opposite effects in subgroups can cancel; always look at ICE curves or SHAP dependence plots.
- **Ignoring correlated features.**
  Permutation importance and marginal PDPs evaluate impossible rows, and credit is split; group correlated features or use ALE.
- **Explaining a model that does not validate.**
  Explanations of an overfit or leaky model describe its mistakes; validate first.
- **Treating SHAP values as causal effects.**
  They attribute the model's output; whether changing a feature changes the outcome is a causal question.
- **Choosing an unrepresentative SHAP background.**
  Interventional SHAP compares against the background's average prediction; a background from a different period or segment changes every explanation.
- **Counterfactuals that ask for the impossible.**
  Constrain immutable and causally downstream features, or the explanation tells someone to become younger.

## Flashcards

#flashcards/ds/ml

What is the difference between global and local interpretability?
?
Global methods describe what the model relies on overall, such as permutation importance or PDPs.
Local methods explain a single prediction, such as SHAP values, LIME or counterfactuals.

Why prefer permutation importance on held-out data to impurity (MDI) importance?
?
MDI is computed on training data and rewards high-cardinality and continuous features even when they are noise.
Permutation importance measures the actual score drop out of sample.

How does an ICE curve relate to a partial dependence plot?
?
An ICE curve shows one row's prediction as the feature varies; the PDP is the average of all ICE curves.
Diverging ICE curves reveal interactions the PDP hides.

State the efficiency property of SHAP values.
?
The SHAP values of a prediction sum to the prediction minus the average prediction over the background data.

What are the SHAP values of a linear model under the interventional definition?
?
$\phi_i = w_i(x_i - \mathbb{E}[x_i])$: each weight times the feature's deviation from its background mean.

What makes TreeSHAP special?
?
It computes exact SHAP values for tree ensembles in polynomial time, instead of sampling coalitions as KernelSHAP does.

How does LIME explain a prediction?
?
It samples perturbations around the point, weights them by proximity, and fits a sparse linear model to the black box's predictions there.

What is the closest counterfactual for a linear classifier?
?
Move from $x$ along $-w$ by $m/\lVert w\rVert^2$ times $w$, where $m$ is the margin, giving distance $\lvert m\rvert/\lVert w\rVert$ to the boundary.

Why do correlated features mislead permutation importance and PDPs?
?
Shuffling or setting one feature independently creates combinations that never occur in the data, so the model is evaluated off its support and credit is split between the correlated features.

## Connections

- Before this: [Feature Selection](07-Feature-Selection.md), [Bias, Variance, Overfitting and Regularization](02-Bias-Variance-Overfitting-and-Regularization.md) and [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md).
- Next: [Interpretable Models: GAMs and Rule Lists](../09-Supervised-Learning/10-Interpretable-Models-GAMs-and-Rule-Lists.md), [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md) and [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- Used in: [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), [Case Study: Churn Prediction](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md) and [Data Storytelling and Communicating Results](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md).
- In The-Quant-Prep: [Feature Importance and Interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for Shapley values by hand, MDI versus MDA in detail, clustered importance and the substitution effect.
- In The-Distinguished-Engineer: [AI Safety, Guardrails and Governance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_07_AI_Safety_Guardrails_and_Governance.md) for explainability as a governance requirement.
- Labs: [random forest notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/11_random_forest), [decision tree notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/9_decision_tree) and [tree-based models scripts](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python).

## Further reading

- Molnar, *Interpretable Machine Learning*, 2nd ed. (2022): the standard practical reference, [free online](https://christophm.github.io/interpretable-ml-book/).
- Lundberg and Lee, "A unified approach to interpreting model predictions", NeurIPS (2017): SHAP.
- Lundberg et al., "From local explanations to global understanding with explainable AI for trees", *Nature Machine Intelligence* 2 (2020): TreeSHAP.
- Ribeiro, Singh and Guestrin, "Why should I trust you? Explaining the predictions of any classifier", KDD (2016): LIME.
- Goldstein, Kapelner, Bleich and Pitkin, "Peeking inside the black box: visualizing statistical learning with plots of individual conditional expectation", *Journal of Computational and Graphical Statistics* 24(1) (2015).
- Apley and Zhu, "Visualizing the effects of predictor variables in black box supervised learning models", *Journal of the Royal Statistical Society B* 82(4) (2020): ALE plots.
- Wachter, Mittelstadt and Russell, "Counterfactual explanations without opening the black box", *Harvard Journal of Law and Technology* 31(2) (2018).
- Hooker, Mentch and Zhou, "Unrestricted permutation forces extrapolation", *Statistics and Computing* 31 (2021).
- [scikit-learn user guide: permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [partial dependence and ICE](https://scikit-learn.org/stable/modules/partial_dependence.html).
