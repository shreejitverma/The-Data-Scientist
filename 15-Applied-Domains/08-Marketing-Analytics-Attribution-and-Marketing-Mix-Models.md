---
type: concept
level: advanced
track: [analyst, product]
status: solid
prereqs: [ab-testing-fundamentals-and-design, causal-inference-foundations-potential-outcomes-and-dags, difference-in-differences-and-synthetic-control]
est_hours: 5
sources: [Jin Wang Sun Chan and Koehler - Bayesian methods for media mix modeling with carryover and shape effects - Google 2017, Vaver and Koehler - Measuring ad effectiveness using geo experiments - Google 2011, Blake Nosko and Tadelis - Consumer heterogeneity and paid search effectiveness - Econometrica 2015, Gordon Zettelmeyer Bhargava and Chapsky - A comparison of approaches to advertising measurement - Marketing Science 2019, https://developers.google.com/meridian]
---

# Marketing Analytics: Attribution and Marketing Mix Models

Marketing analytics asks which spending caused which sales, and where the next dollar should go.
The three tools answer at different levels: **attribution** splits credit for individual conversions across touchpoints, **incrementality experiments** measure what a channel truly causes, and **marketing mix models (MMM)** estimate channel effects from aggregate time series to set budgets.
Only experiments are causal by design; the other two need them for calibration.

## TL;DR

- **Rule-based attribution** (last touch, first touch, linear, time decay, position based) assigns credit by position in the journey; it measures correlation with conversion, not causation.
- **Shapley attribution** splits a coalition value fairly across channels, but if the value comes from observational conversion rates it inherits their confounding: channels that reach high-intent users (brand search) are overcredited.
- **Incrementality** is the causal question: how many conversions would be lost without the channel; answer it with randomized holdouts, conversion lift tests or **geo experiments**.
- **MMM** regresses sales on transformed spend: **adstock** for carryover ($a_t = x_t + \theta a_{t-1}$) and a **saturation** curve for diminishing returns, plus trend, seasonality and controls.
- **Budget allocation** from an MMM equalizes marginal return across channels; the model's errors in carryover and saturation propagate directly into the recommendation, so calibrate it with experiments.

## Learning objectives

- Compute last-touch, first-touch, linear and Shapley attribution for a set of journeys.
- Explain why observational attribution overcredits channels correlated with purchase intent.
- Design and analyze a geo experiment and compute incremental return on ad spend (iROAS) with a confidence interval.
- Write the MMM equation with adstock and saturation, fit it and interpret ROI and marginal ROI.
- Allocate a budget across channels from response curves and state what makes the answer fragile.
- Choose between attribution, experiments and MMM for a given business question.

## Core concepts

### The measurement landscape

| Method | Unit | Causal? | Speed | Covers | Main weakness |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Rule-based multi-touch attribution | User journey | No | Real time | Trackable digital touches | Arbitrary rules, ignores what would have happened anyway |
| Data-driven attribution (Shapley, Markov) | User journey | No | Daily | Trackable touches | Confounded by intent; cookie and privacy loss |
| User-level holdout or conversion lift test | User | Yes | Weeks | One platform at a time | Needs platform support; small effects need huge samples |
| Geo experiment | Region | Yes | Weeks | Any channel, offline too | Few units, so wide intervals; spillovers between regions |
| Marketing mix model | Week by channel (or geo) | Only with assumptions | Quarterly refresh | All channels, offline included | Collinear spend, weak identification, needs calibration |

```mermaid
flowchart TD
    A[Marketing question] --> B{Daily optimization within a digital channel?}
    B -- yes --> C[Platform attribution, sanity-checked by periodic lift tests]
    B -- no --> D{Does channel X cause sales, and how much?}
    D -- yes --> E[Randomized holdout or geo experiment]
    D -- no --> F{Annual or quarterly budget across all channels?}
    F -- yes --> G[MMM calibrated with experiment results]
    E -. lift estimates as priors .-> G
```

### Attribution models

For a converting journey that touched channels $c_1 \to c_2 \to \dots \to c_k$:

| Model | Credit rule |
| :--- | :--- |
| Last touch | All credit to $c_k$ |
| First touch | All credit to $c_1$ |
| Linear | $1/k$ to each touch |
| Time decay | Weight $\propto 2^{-\Delta t / h}$ for a half-life $h$ before conversion |
| Position based (U-shaped) | 40 percent first, 40 percent last, 20 percent split over the middle |

Each rule encodes a belief about how marketing works, with no data to back the belief.
Last touch rewards channels that sit at the bottom of the funnel, such as brand search and retargeting, which mostly catch people who were going to buy.

**Shapley attribution** treats channels as players in a cooperative game with value $v(S)$ for each channel set $S$:

$$
\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(n-|S|-1)!}{n!}\left[v(S \cup \{i\}) - v(S)\right].
$$

It is the unique split that is efficient (credits add up to $v(N)$), symmetric and additive; the exact-computation details are in [The-Quant-Prep interpretability note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md).
The weak point is $v(S)$: in practice it is estimated from observed conversion rates of users exposed to the channels in $S$, which are not counterfactual.
Users exposed to search ads are mostly users who were already searching for you.

**Markov-chain attribution** models journeys as transitions between channel states and credits each channel by its **removal effect**: the drop in conversion probability when that state is deleted from the chain (Anderl et al. 2016).
It has the same observational limitation.

> [!warning] Attribution answers "who touched it", not "who caused it"
> In eBay's experiment, turning off brand-keyword search ads lost almost no traffic, because users clicked the organic link instead (Blake, Nosko and Tadelis 2015).
> Naive observational estimates had suggested large returns.

### Incrementality experiments

The causal estimand is the incremental effect of a channel: conversions with the campaign minus conversions without it, for the same population and period.

- **User-level holdout**: randomly withhold ads from a share of the target audience (ghost ads, PSA ads, intent-to-treat on eligibility); analyze as an [A/B test](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).
  Across 15 large Facebook campaigns, Gordon et al. (2019) found that observational methods frequently misestimated the experimental lift, often by a large factor.
- **Geo experiment**: randomize regions (DMAs, cities, postal areas) to campaign on or off (Vaver and Koehler 2011).
  Works for TV, radio, out-of-home and any channel without user tracking.
- **Analysis**: regress post-period sales on pre-period sales and a treatment indicator, which is a [difference-in-differences](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md) style adjustment that removes most of the size variation between geos.
  With few treated regions, use [synthetic control](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md) or time-based regression.

The business metric is the **incremental return on ad spend**:

$$
\text{iROAS} = \frac{\text{incremental revenue}}{\text{spend}} .
$$

Advertising effects are small relative to sales noise, so experiments need many units or long durations (Lewis and Rao 2015); plan [power](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md) before launching.

### Marketing mix models

An MMM models weekly (or daily) sales $y_t$ as

$$
y_t = \text{base}_t + \sum_{c} \beta_c\, f_c\!\left(\text{adstock}_c(x_{c,\cdot})_t\right) + \gamma^\top z_t + \varepsilon_t,
$$

with $x_{c,t}$ the spend on channel $c$, $z_t$ controls (price, promotions, competitor activity, macro), and the base capturing trend and seasonality.

**Adstock (carryover).**
Advertising keeps working after the week it runs (Broadbent 1979).
Geometric adstock with decay $\theta \in [0, 1)$:

$$
a_t = x_t + \theta\, a_{t-1},
$$

so one unit of spend produces $1/(1-\theta)$ units of adstock in total; with $\theta = 0.7$ that is 3.3 times the first-week effect.
Delayed-peak (Weibull) adstock allows the effect to build before it decays.

**Saturation (diminishing returns).**
Doubling spend does not double sales.
A Hill curve maps adstock to effect:

$$
f(a) = \frac{a^s}{a^s + K^s},
$$

with half-saturation point $K$ (where half of the channel's maximum effect $\beta_c$ is reached) and shape $s$ ($s = 1$ gives a concave curve, $s > 1$ an S-curve).

**Fitting.**
Nonlinear least squares works for a demonstration; production MMMs are Bayesian (Jin et al. 2017), with priors on decay and saturation from domain knowledge and on ROI from experiments, because three years of weekly data cannot identify many nonlinear parameters per channel.
Open-source implementations: Google's Meridian, Meta's Robyn and PyMC-Marketing.

Not executed here: pymc_marketing is not installed in this vault's environment.

```python
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

mmm = MMM(
    date_column="week",
    channel_columns=["tv", "search", "social"],
    adstock=GeometricAdstock(l_max=8),
    saturation=LogisticSaturation(),
    control_columns=["price", "promo"],
    yearly_seasonality=2,
)
mmm.fit(X, y)
```

**ROI versus marginal ROI.**
Average ROI is total incremental sales divided by total spend; marginal ROI is the extra sales from the next unit of spend, the slope of the response curve at today's spend.
A channel can have high average ROI and low marginal ROI because it is already saturated.

### Budget allocation

With steady weekly spend $s_c$, adstock settles at $s_c/(1-\theta_c)$, so the long-run weekly response is $R_c(s_c) = \beta_c f_c\!\left(s_c/(1-\theta_c)\right)$.
Maximize $\sum_c R_c(s_c)$ subject to $\sum_c s_c = B$ and $s_c \ge 0$.
At an interior optimum, the Lagrange condition gives

$$
R_c'(s_c) = \lambda \quad \text{for every funded channel:}
$$

move money from channels with low marginal return to those with high marginal return until the marginal returns are equal.
In practice, constrain the change per channel (for example plus or minus 30 percent), because the curves are least reliable far from historical spend.

## Worked examples

All numbers below are computed in [code/marketing_analytics_attribution_and_marketing_mix_models.py](code/marketing_analytics_attribution_and_marketing_mix_models.py).

### Example 1: attribution versus the truth

200,000 simulated users are each exposed at random to display, social and email; 20 percent have latent purchase intent, and intent makes users far more likely to search (80 versus 10 percent) and to buy.
Display also prompts some extra searches.
Touches happen in funnel order: display, social, email, then search.
The true lift of each channel is known, so incremental conversions can be computed exactly by switching each channel off.

| Channel | Last touch | First touch | Linear | Shapley | True incremental share |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Display | 0.074 | 0.579 | 0.279 | 0.243 | **0.478** |
| Social | 0.103 | 0.207 | 0.207 | 0.174 | **0.187** |
| Email | 0.143 | 0.095 | 0.163 | 0.147 | **0.281** |
| Search | 0.679 | 0.119 | 0.350 | 0.436 | **0.054** |

- There are 10,144 conversions, but only 2,134 are caused by marketing; the rest come from intent and baseline demand.
- Last touch gives search 68 percent of the credit for a channel that causes 5 percent of incremental conversions; it sits last in every journey that includes it, and it reaches users who already intended to buy.
- Shapley is less extreme, but still gives search 44 percent: its coalition values compare exposed with unexposed users, and search exposure is a proxy for intent.
  By efficiency its credits add up to 6,389 conversions, three times the true incremental total.
- Display is undercredited by last touch, linear and Shapley because search exposure proxies purchase intent and takes the credit for intent-driven conversions; first touch, which ignores later touches, overcredits it.

### Example 2: a geo experiment

60 regions with very different sizes are randomized, 30 to run a campaign for the post period; the true lift is 4 percent of sales and spend is 2 percent of each treated region's baseline sales.

- Comparing average post-period sales between groups says $+57.6$ percent: randomization balanced the expected sizes, but with 30 regions per arm and log-normal sizes the realized groups differ enormously.
- Regressing $\log(\text{post})$ on $\log(\text{pre})$ and treatment gives a lift of about 0.0689 (log scale) with robust standard error about 0.0181, 95 percent CI about $[0.034, 0.104]$, which contains the truth $\log 1.04 = 0.039$.
- iROAS is estimated at about 3.47 with CI about $[1.72, 5.16]$; the truth is 2.01.

The adjusted analysis is unbiased, but 60 units give a wide interval: plan the number of regions and the test length with a power analysis, and report the interval, not just the point estimate.

### Example 3: an MMM and a budget reallocation

Three years of weekly data (156 weeks) are simulated with trend, yearly seasonality, noise with standard deviation 40 and three channels with known adstock and saturation:

| Channel | True decay $\theta$ | Fitted $\theta$ | True half-saturation $K$ | Fitted $K$ | True ROI | Fitted ROI | Naive linear coefficient |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| TV | 0.70 | about 0.70 | 150 | about 162 | 9.46 | about 9.26 | about 1.69 |
| Search | 0.10 | about 0.03 | 40 | about 19 | 6.76 | about 8.21 | about 4.41 |
| Social | 0.30 | about 0.30 | 60 | about 65 | 3.38 | about 3.26 | about 1.66 |

- Nonlinear least squares recovers TV and social well; the residual standard deviation is about 40.0, equal to the noise.
- Search is weakly identified: its spend never varied enough to pin down saturation, so the fitted curve saturates too early and overstates average ROI by about 20 percent.
  That is the case for informative priors and experiment calibration.
- A linear regression on raw spend reports TV at about 1.69 per unit against a true 9.46: it sees only the same-week effect and misses the 3.3-fold carryover.

Budget allocation keeps the weekly budget of 117.8 fixed and maximizes long-run media-driven sales under the fitted curves:

- Current mix (TV, search, social): 40.0, 35.2, 42.7; optimal: about 66.7, 32.4, 18.7.
- The model predicts about a 5.7 percent gain in media-driven sales; under the true curves the same reallocation gains about 5.5 percent.
- At the optimum the marginal return of every channel is about 3.32 per extra unit: social was overfunded relative to its saturation, TV underfunded relative to its carryover.

## Pitfalls

- **Treating attribution as ROI.**
  Credit is not causation; any channel that targets people already likely to buy (brand search, retargeting, email to loyal customers) looks great and may add little.
- **Last-touch budgeting.**
  It starves upper-funnel channels whose effect flows through later touches.
- **Unadjusted geo comparisons.**
  Regions differ in size far more than the ad effect; always adjust for pre-period sales and report a confidence interval.
- **Spillovers in geo tests.**
  People commute and media markets overlap; choose regions with little cross-traffic and buffer zones.
- **MMM on collinear spend.**
  If every channel rises at Christmas, the model cannot separate them; add experiment-based priors or deliberately vary spend.
- **Ignoring carryover.**
  Same-week regressions undervalue channels with long adstock, such as TV and brand campaigns.
- **Extrapolating response curves.**
  Recommendations that double a channel's spend rely on the part of the curve with no data; cap changes and test.
- **Omitted drivers.**
  Price changes, promotions, distribution and competitor launches move sales; leave them out and the model credits media for them.

## Flashcards

#flashcards/ds/app

Why does last-touch attribution overcredit brand search?
?
Brand search comes last in many journeys and reaches people who already intend to buy, so it gets credit for conversions that would have happened anyway.

What does Shapley attribution guarantee, and what does it not?
?
A fair split (efficient, symmetric, additive) of whatever coalition value you define; if that value comes from observational conversion rates, the split inherits their confounding and is not causal.

What is incrementality?
?
The conversions or revenue a channel causes: the outcome with the campaign minus the outcome without it for the same population and period, measured by a randomized holdout or geo experiment.

Define iROAS.
?
Incremental revenue caused by the campaign divided by its spend.

Write geometric adstock and its total multiplier.
?
$a_t = x_t + \theta a_{t-1}$; one unit of spend yields $1/(1-\theta)$ units of adstock over time.

What does the half-saturation parameter $K$ in a Hill curve mean?
?
The adstock level at which the channel reaches half its maximum effect; spend far above $K$ has low marginal return.

Average ROI versus marginal ROI: which drives budget allocation?
?
Marginal ROI: the return on the next dollar; a saturated channel can have high average and low marginal ROI.

What condition holds at the optimal budget allocation?
?
Every funded channel has the same marginal return; otherwise moving a dollar from the lower to the higher channel increases total response.

Why are production MMMs usually Bayesian?
?
A few years of weekly data cannot identify decay, saturation and effect for many channels; priors from domain knowledge and experiments regularize and calibrate the fit.

How should a geo experiment be analyzed?
?
Regress post-period outcome on pre-period outcome and a treatment indicator (or use synthetic control), with robust standard errors, and report the interval for lift and iROAS.

## Connections

- Before this: [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) and [Difference-in-Differences and Synthetic Control](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md).
- Related: [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md), [Heterogeneous Treatment Effects and Uplift](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) for targeting, [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md) for MMM priors, and [Customer Analytics](07-Customer-Analytics-Churn-CLV-and-Segmentation.md) for the CLV that caps acquisition spend.
- Spatial design of geo tests: [Geospatial Data Science](06-Geospatial-Data-Science.md).
- In The-Quant-Prep: [Shapley values and interpretability](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/07-Feature-Importance-and-Interpretability.md) for the axioms and exact computation, and [convex optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md) for the allocation conditions.
- Labs: [Python for Financial Analysis](../90-Archive/15-Finance/Python-For-Financial-Analysis) for return calculations and backtesting habits that carry over to ROI analysis.

## Further reading

- Jin, Wang, Sun, Chan and Koehler, ["Bayesian methods for media mix modeling with carryover and shape effects"](https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/), Google (2017).
- Vaver and Koehler, ["Measuring ad effectiveness using geo experiments"](https://research.google/pubs/measuring-ad-effectiveness-using-geo-experiments/), Google (2011).
- Blake, Nosko and Tadelis, "Consumer heterogeneity and paid search effectiveness: a large-scale field experiment", *Econometrica* 83 (2015).
- Gordon, Zettelmeyer, Bhargava and Chapsky, "A comparison of approaches to advertising measurement: evidence from big field experiments at Facebook", *Marketing Science* 38 (2019).
- Lewis and Rao, "The unfavorable economics of measuring the returns to advertising", *Quarterly Journal of Economics* 130 (2015).
- Dalessandro, Perlich, Stitelman and Provost, "Causally motivated attribution for online advertising", ADKDD (2012).
- Anderl, Becker, von Wangenheim and Schumann, "Mapping the customer journey: lessons learned from graph-based online attribution modeling", *International Journal of Research in Marketing* 33 (2016).
- Broadbent, "One way TV advertisements work", *Journal of the Market Research Society* 21 (1979): adstock.
- [Google Meridian](https://developers.google.com/meridian), [Meta Robyn](https://facebookexperimental.github.io/Robyn/) and [PyMC-Marketing](https://www.pymc-marketing.io/en/stable/) documentation.
