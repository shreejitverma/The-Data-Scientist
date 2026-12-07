---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [matching-propensity-scores-and-weighting, ab-testing-fundamentals-and-design, gradient-boosting-xgboost-lightgbm-and-catboost]
est_hours: 4
sources: [Kunzel Sekhon Bickel and Yu - Metalearners for estimating heterogeneous treatment effects using machine learning - PNAS 2019, Wager and Athey - Estimation and inference of heterogeneous treatment effects using random forests - JASA 2018, Athey Tibshirani and Wager - Generalized random forests - Annals of Statistics 2019, Radcliffe - Using control groups to target on predicted lift - Direct Marketing Analytics Journal 2007, Nie and Wager - Quasi-oracle estimation of heterogeneous treatment effects - Biometrika 2021, Athey and Wager - Policy learning with observational data - Econometrica 2021]
---

# Heterogeneous Treatment Effects and Uplift Modeling

An A/B test reports one average effect, but customers respond differently: a coupon persuades some, is wasted on others who would buy anyway, and annoys a few into leaving.
Estimating how the effect varies, and acting on it, can turn a treatment that loses money on average into one that pays.

## TL;DR

- The conditional average treatment effect (CATE) $\tau(x) = E[Y(1) - Y(0) \mid X = x]$ is what a targeting decision needs; it is never observed per customer, so it must be estimated from experiments or carefully adjusted observational data.
- Meta-learners turn any supervised model into a CATE estimator: the S-learner uses one model with the treatment as a feature, the T-learner one model per arm, and the X-learner imputes individual effects and regresses them.
- Evaluate with Qini or uplift curves on held-out randomized data, never with ordinary accuracy, because the true individual effect is unobservable.
- Target on uplift, not on response: in our simulated coupon test, treating everyone lost 8,827 per 10,000 customers, targeting the 20 percent most likely to buy earned about 1,600, and targeting where the X-learner's estimated uplift exceeded the coupon's cost earned about 2,400, against 2,585 for an oracle.
- An average effect of about one point hid that 54 percent of customers were hurt by the coupon and 22 percent were worth targeting.

## Learning objectives

- Define CATE and explain why it, not the response probability, drives targeting decisions.
- Implement S-, T- and X-learners with gradient boosting and explain their trade-offs.
- Build and read a Qini curve and compute the Qini coefficient.
- Turn CATE estimates into a targeting policy that accounts for costs, and evaluate it.
- Explain what causal forests add and when to use them.

## Core concepts

### From average to conditional effects

The [potential outcomes](08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) framework defines

$$
\tau(x) = E[Y(1) - Y(0) \mid X = x],
$$

the average effect among units with features $x$.
In a randomized experiment it is identified for every $x$, because treatment is independent of the potential outcomes within each $x$; with observational data it needs the ignorability and overlap conditions of [Matching and Weighting](09-Matching-Propensity-Scores-and-Weighting.md).

Marketing calls the four response types:

| Type | Without treatment | With treatment | Effect | Target? |
| :--- | :--- | :--- | :--- | :--- |
| Persuadables | Do not buy | Buy | Positive | Yes |
| Sure things | Buy | Buy | Zero | No: wasted cost |
| Lost causes | Do not buy | Do not buy | Zero | No: wasted cost |
| Sleeping dogs | Buy | Do not buy | Negative | Never |

A response model ("who is most likely to buy if treated?") ranks sure things at the top.
An uplift model ranks persuadables at the top, which is what the decision needs.

> [!tip] Intuition
> Do not ask "who will buy?"; ask "who will buy because of the coupon?".
> The second question needs a control group, which is why uplift models are trained on experiments.

### Meta-learners

Let $\mu_t(x) = E[Y \mid T = t, X = x]$ and let $e(x)$ be the propensity score (a constant in a randomized test).

| Learner | Recipe | Strength | Weakness |
| :--- | :--- | :--- | :--- |
| S-learner | Fit $\mu(x, t)$ with $t$ as a feature; $\hat\tau(x) = \hat\mu(x, 1) - \hat\mu(x, 0)$ | Uses all data in one model; good when effects are small and smooth | Regularization can shrink or drop the treatment feature, biasing effects toward zero |
| T-learner | Fit $\hat\mu_0$ on controls and $\hat\mu_1$ on treated; $\hat\tau = \hat\mu_1 - \hat\mu_0$ | Simple; flexible per arm | The difference of two noisy models is noisy; poor with unbalanced arms |
| X-learner | Impute $D^1_i = Y_i - \hat\mu_0(X_i)$ for treated and $D^0_i = \hat\mu_1(X_i) - Y_i$ for controls, regress each on $X$, combine with weights $e(x)$ | Uses the larger arm to help the smaller; strong in practice | More models, more tuning |
| R-learner and DR-learner | Regress residualized outcomes on residualized treatment (Nie and Wager), or doubly robust pseudo-outcomes (Kennedy) | Robust to errors in the nuisance models | Need cross-fitting |

Künzel, Sekhon, Bickel and Yu (2019) introduced the X-learner and compare the first three.

### Causal forests

A causal forest (Wager and Athey 2018; generalized random forests, Athey, Tibshirani and Wager 2019) grows trees that split to maximize differences in treatment effects rather than in outcomes, and estimates $\tau(x)$ from the treated-control difference among training points that share leaves with $x$.
"Honest" trees use one half of the data to choose splits and the other to estimate effects, which yields asymptotically normal estimates with valid confidence intervals.
They are available in R `grf` and Python `econml`, neither of which is installed here.

> [!example] Not executed: a causal forest with EconML
> ```python
> from econml.dml import CausalForestDML
> from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
>
> cf = CausalForestDML(model_y=HistGradientBoostingRegressor(),
>                      model_t=HistGradientBoostingClassifier(),
>                      discrete_treatment=True, n_estimators=500)
> cf.fit(Y=y, T=t, X=x)
> tau_hat = cf.effect(x_test)
> lo, hi = cf.effect_interval(x_test, alpha=0.05)
> ```

### Evaluating uplift: Qini and uplift curves

Individual effects are never observed, so there is no per-customer error to compute on real data.
Instead, on a held-out randomized sample, rank customers by predicted uplift and ask how many incremental conversions targeting the top fraction $\phi$ would produce:

$$
Q(\phi) = Y_T(\phi) - Y_C(\phi)\,\frac{N_T(\phi)}{N_C(\phi)},
$$

where $Y_T(\phi)$ and $N_T(\phi)$ are the conversions and the count of treated customers in the top $\phi$, and likewise for control.
A random ranking gives a straight line from zero to the total incremental conversions; a good model rises steeply, peaks where the remaining customers have zero or negative effects, and then falls back.
The Qini coefficient is the area between the model's curve and the random line (Radcliffe 2007).

![Qini curves for an oracle, an X-learner and a response model](assets/qini-curves.png)

### From CATE to a targeting policy

With value $v$ per conversion and cost $c$ per treatment, treating customer $x$ is worth $v\,\tau(x) - c$.
The optimal policy treats when $\hat\tau(x) > c/v$, provided the estimate is calibrated in level, not only in ranking.
If only the ranking is trustworthy, choose the fraction to treat from the Qini curve or from a budget.
Policy learning (Athey and Wager 2021) optimizes the decision rule directly and gives regret guarantees.

```mermaid
flowchart TD
    A[Randomized experiment with features] --> B[Split: train and holdout]
    B --> C[Fit meta-learners or a causal forest on train]
    C --> D[Score holdout: predicted uplift]
    D --> E[Qini and uplift curves, calibration by uplift decile]
    E --> F{Beats random and the response model?}
    F -- no --> G[Ship the average decision: treat all or none]
    F -- yes --> H[Policy: treat if value times uplift exceeds cost]
    H --> I[Validate the policy in a new A/B test against treat-all]
```

The last step matters: a targeting policy is itself a treatment, and the clean way to measure its value is an experiment that randomizes customers between the policy and the alternative.

## Worked examples

All numbers below are computed in [code/heterogeneous_treatment_effects_and_uplift_modeling.py](code/heterogeneous_treatment_effects_and_uplift_modeling.py).
A coupon is tested on 30,000 randomized customers and evaluated on 30,000 more.
Conversion depends on five features; the coupon's effect on the log-odds rises with two of them (smoothly with one, as a step with the other) and is negative for many customers.
A conversion is worth 10 and a coupon costs 1, so a coupon pays when it raises the conversion probability by more than 0.1.

### Example 1: what the average hides

All examples use the 30,000 evaluation customers.

- The true average effect is 0.0117, about one percentage point; their randomized comparison estimates 0.0079.
- 54.2 percent of customers have a negative effect.
- 21.9 percent have an effect above 0.1, enough to pay for the coupon.

The headline "the coupon adds under one point of conversion" would kill the idea, yet a fifth of customers are profitable to target.

### Example 2: comparing learners

On the 30,000 holdout customers, compared with the true effects (the learners pass through tree fits, so their values are quoted to the precision that holds across platforms):

| Model | Root mean squared error of $\hat\tau$ (PEHE) | Correlation with true $\tau$ | Qini coefficient |
| :--- | :--- | :--- | :--- |
| S-learner | about 0.05 | about 0.94 | about 560 |
| T-learner | about 0.06 | about 0.91 | about 530 |
| X-learner | about 0.04 | about 0.96 | about 570 |
| Response model (rank by $P(Y=1 \mid T=1)$) | not an effect estimate | about 0.66 | about 370 |
| Oracle (rank by true $\tau$) | 0 | 1 | 592.4 |
| Random ranking | not an effect estimate | 0 | $-24.8$ |

The X-learner is the most accurate and comes within 5 percent of the oracle's Qini.
The T-learner is the noisiest, as expected from differencing two separately fitted models.
The response model is partly correlated with uplift here, but not because of the baseline: the true baseline $P(Y=1 \mid T=0)$ is slightly anti-correlated with the effect (-0.08).
The correlation comes from scoring $P(Y=1 \mid T=1)$, which is the baseline plus the effect, so the true treated probability correlates 0.66 with the effect.
Even so, the response model misses more than a third of the achievable Qini.
The oracle's Qini curve peaks at 875 incremental conversions when 37 percent of customers are targeted, and the X-learner's at about 850 when between 40 and 50 percent are, against 119 when everyone is treated: beyond the peak, extra coupons increasingly go to customers they hurt.

### Example 3: targeting policies

Expected profit per 10,000 customers, scored with the true effects:

| Policy | Share treated | Profit |
| :--- | :--- | :--- |
| Treat nobody | 0 | 0 |
| Treat everyone | 100 percent | $-8{,}827$ |
| Top 20 percent by response model | 20 percent | about 1,600 |
| X-learner: treat if $\hat\tau(x) > 0.1$ | about 21 percent | about 2,400 |
| Oracle: treat if $\tau(x) > 0.1$ | 21.9 percent | 2,585 |

Treating everyone is a large loss; the uplift policy captures about 95 percent of the oracle's profit, and more than half again as much as a response model treating about the same number of customers.

## Pitfalls

- **Targeting on response instead of uplift.**
  The most likely buyers are often sure things; a response model spends the budget on them.
- **Training uplift models on observational data as if it were randomized.**
  Who received past campaigns was chosen by someone; adjust for it (propensity weighting, DR-learners) or train on an experiment.
- **Evaluating with outcome accuracy.**
  A model that predicts conversion well can rank uplift badly; use Qini or uplift curves on randomized holdout data.
- **Overfitting noise in small experiments.**
  Effect heterogeneity is a second-order signal; with few conversions, CATE models mostly fit noise.
  Check that predicted-uplift deciles show increasing observed uplift on holdout data.
- **Using rankings as levels.**
  A cost threshold needs calibrated effect sizes; if only the ranking is reliable, choose the treated share from the Qini curve.
- **Fishing for subgroups.**
  Testing many segments for significant effects inflates false discoveries; pre-specify subgroups or use honest methods with held-out validation.
- **Never validating the policy.**
  Confirm the targeting policy against treat-all in a fresh experiment before rolling it out.

## Flashcards

#flashcards/ds/exp

What is the CATE?
?
$\tau(x) = E[Y(1) - Y(0) \mid X = x]$, the average treatment effect among units with features $x$.

Name the four response types in uplift modeling.
?
Persuadables (positive effect), sure things and lost causes (no effect), and sleeping dogs (negative effect).

Why is a response model the wrong tool for targeting?
?
It ranks by the probability of buying when treated, which puts sure things on top; targeting needs the difference the treatment makes.

Describe the S-, T- and X-learners in one line each.
?
S: one model with treatment as a feature.
T: one model per arm, subtract predictions.
X: impute individual effects with the other arm's model, regress them on features, and combine.

What is a known weakness of the S-learner?
?
Regularized models may ignore the treatment feature, shrinking estimated effects toward zero.

What does a Qini curve show?
?
Incremental conversions from treating the top fraction of customers ranked by predicted uplift, computed on randomized holdout data, compared with a random-targeting line.

Why can't you compute per-customer error for uplift models on real data?
?
Each customer is observed under only one treatment, so their individual effect is never known.

What is the optimal targeting rule with conversion value $v$ and treatment cost $c$?
?
Treat when $v\,\hat\tau(x) > c$, that is $\hat\tau(x) > c/v$, assuming calibrated effect estimates.

What makes a causal forest "honest"?
?
It uses separate samples to choose splits and to estimate the effects in the leaves, which allows valid confidence intervals.

How should you validate a targeting policy before rollout?
?
Run a new experiment that randomizes customers between the policy and the current alternative, such as treat-all.

## Connections

- Before this: [Matching, Propensity Scores and Weighting](09-Matching-Propensity-Scores-and-Weighting.md), [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).
- Next: [Multi-Armed Bandits](07-Multi-Armed-Bandits.md) for contextual targeting that learns online, and the [Experimentation Problem Set](13-Experimentation-Problem-Set.md).
- Applied: [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) and [Marketing Analytics](../15-Applied-Domains/08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md).
- Related: [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for the cost-based threshold logic reused here, and [Fairness and Bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md), since targeting policies treat groups differently.
- In The-Quant-Prep: [Tree Ensembles and Gradient Boosting](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/03-Tree-Ensembles-and-Gradient-Boosting.md) for the base learners, and [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for why subgroup fishing fails.
- Labs: [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) for the base models used by meta-learners.

## Further reading

- Künzel, Sekhon, Bickel and Yu, "Metalearners for estimating heterogeneous treatment effects using machine learning", *PNAS* 116 (2019).
- Wager and Athey, "Estimation and inference of heterogeneous treatment effects using random forests", *Journal of the American Statistical Association* 113 (2018).
- Athey, Tibshirani and Wager, "Generalized random forests", *Annals of Statistics* 47 (2019).
- Nie and Wager, "Quasi-oracle estimation of heterogeneous treatment effects", *Biometrika* 108 (2021): the R-learner.
- Radcliffe, "Using control groups to target on predicted lift: building and assessing uplift models", *Direct Marketing Analytics Journal* (2007): the Qini curve.
- Athey and Wager, "Policy learning with observational data", *Econometrica* 89 (2021).
- [EconML documentation](https://econml.azurewebsites.net/) and [CausalML documentation](https://causalml.readthedocs.io/): Python libraries for meta-learners, causal forests and uplift evaluation.
