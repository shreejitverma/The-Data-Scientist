---
type: concept
level: core
track: [product, analyst]
status: solid
prereqs: [problem-framing-and-success-metrics]
est_hours: 3
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge University Press 2020 ch 6 and 7, Deng and Shi - Data-driven metric development for online controlled experiments - Seven lessons learned - KDD 2016, Bryar and Carr - Working Backwards - St Martins Press 2021, Grove - High Output Management - Random House 1983, Goodhart - Problems of monetary management - the UK experience - 1975, Strathern - Improving ratings - audit in the British University system - European Review 1997, Manheim and Garrabrant - Categorizing variants of Goodhart's law - arXiv 1803.04585 2018]
---

# Metrics Design: North Star and Metric Trees

A product team moves whatever it measures.
Designing metrics is therefore designing behavior: choose a north star that tracks the value customers get, break it into inputs teams can move, and pair every target with a counter-metric that catches gaming.

## TL;DR

- A **north star metric** summarizes the value customers get from the product and leads long-term business results; it is one number, not a dashboard.
- **Output** metrics (revenue, retention) are what you want; **input** metrics (selection, latency, onboarding completion) are what teams can directly move; a **metric tree** links them, multiplicatively or additively.
- In a multiplicative tree, log changes add exactly, so each driver's share of a change is well defined: a 15 percent traffic gain and a 10 percent conversion drop can coexist under a "healthy" revenue increase.
- Good metrics are aligned with value, sensitive enough to move in an experiment, robust to noise and bugs, timely, and hard to game; sensitivity is set by the coefficient of variation, and required sample size scales with its square.
- **Goodhart's law**: a proxy that is optimized hard decouples from the value it stood for; pair targets with counter-metrics and revisit the proxy-to-value link.

## Learning objectives

- Choose a north star for a product and defend it against plausible alternatives.
- Build a metric tree from an output metric to team-level input metrics, and decompose a change along it.
- Write a precise metric definition (numerator, denominator, unit, window, filters).
- Compare candidate metrics by sensitivity and estimate the experiment sample size each implies.
- Recognize Goodhart failure modes and design counter-metrics and guardrails.

## Core concepts

### The metric hierarchy

```mermaid
flowchart TD
    NS[North star: value delivered to customers, e.g. nights booked] --> O1[Output metrics: revenue, retention, market share]
    NS --> I1[Input metric: searches with a good result]
    NS --> I2[Input metric: listings with instant book]
    NS --> I3[Input metric: checkout completion]
    I1 --> T1[Team metric: search latency, relevance]
    I2 --> T2[Team metric: host onboarding]
    I3 --> T3[Team metric: payment success rate]
    G[Guardrails: cancellations, complaints, page load time, unsubscribes] -.constrains.-> I1
    G -.constrains.-> I2
    G -.constrains.-> I3
```

- **North star**: the single metric that best captures customer value and predicts long-term success.
  Commonly cited examples are nights booked for a lodging marketplace and time spent listening for a music service; the pattern is "a unit of value consumed", not "a unit of money collected".
- **Output metrics**: business results (revenue, profit, retention); lagging and hard to move directly.
- **Input (controllable) metrics**: the levers a team owns; Amazon's practice, described in *Working Backwards* (Bryar and Carr 2021), is to manage to inputs such as selection and delivery speed because outputs follow.
- **Guardrail (counter) metrics**: things that must not get worse while you push an input; in experiments they are the guardrails of [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

> [!tip] Intuition
> Revenue is a scoreboard: you cannot play the scoreboard, only the game.
> Input metrics are the plays; the north star is the closest thing to the score that still reflects whether customers win.

### Choosing a north star

| Criterion | Question | Failing example |
| :--- | :--- | :--- |
| Customer value | Does it rise only when customers get more value? | Page views (rise when navigation gets worse) |
| Leading | Does it move before revenue and retention? | Annual revenue |
| Actionable | Can teams influence it through their inputs? | Market share in a commodity market |
| Measurable and timely | Is it computed daily or weekly with low noise? | Net promoter score from a quarterly survey |
| Hard to game | Is there a cheap way to raise it without adding value? | Signups (buy low-quality traffic) |

### Metric trees

A metric tree writes an output as a function of inputs.
Multiplicative trees are the common form:

$$
\text{Revenue} = \text{visitors} \times \frac{\text{buyers}}{\text{visitors}} \times \frac{\text{orders}}{\text{buyers}} \times \frac{\text{revenue}}{\text{orders}} .
$$

Additive trees split by segment: revenue $= \sum_{\text{country}}$ revenue$_c$, or active users = new + retained + resurrected ([Funnels, Cohorts and Retention](02-Funnels-Cohorts-and-Retention-Analysis.md)).

For a product $M = \prod_k x_k$, logs turn the product into a sum:

$$
\ln\frac{M_1}{M_0} = \sum_k \ln\frac{x_{k,1}}{x_{k,0}},
$$

so each factor's share of the change, $\ln(x_{k,1}/x_{k,0}) / \ln(M_1/M_0)$, is exact and sums to one, with no interaction term left over.
The additive analogue (mix versus rate) is in [Root-Cause Analysis of Metric Changes](04-Root-Cause-Analysis-of-Metric-Changes.md).

### Defining a metric precisely

Two analysts computing "conversion rate" often get different numbers.
A metric definition should pin down:

| Field | Example |
| :--- | :--- |
| Numerator | Users with at least one completed order (not cancelled within 24 h) |
| Denominator | Users with at least one session, bots excluded |
| Unit of analysis | User (not session, not pageview) |
| Window | Orders within 7 days of first session in the week |
| Filters | Logged-in and logged-out, all platforms, exclude employees |
| Aggregation | Ratio of sums over the week |
| Owner and source | Growth analytics; the `fct_orders` and `fct_sessions` tables |

The aggregation line matters most for **ratio metrics**.
A ratio of sums (total clicks over total impressions) weights heavy users by their volume; a mean of per-user ratios weights every user equally.
They answer different questions, and they can differ by an order of magnitude.
The variance of a ratio metric in an experiment needs the delta method, covered in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Sensitivity and directionality

Deng and Shi (2016) name the two properties a metric needs to be useful in experiments:

- **Directionality**: when the metric moves, everyone agrees whether that is good.
- **Sensitivity**: it moves detectably when the product really changes.

Sensitivity is mostly variance.
For a two-sample test of a relative lift $\delta$ in a metric with coefficient of variation $CV = \sigma/\mu$, the users needed per arm are approximately

$$
n \approx 2\left(\frac{(z_{1-\alpha/2} + z_{1-\beta})\, CV}{\delta}\right)^2 ,
$$

so a metric with twice the CV needs four times the traffic.
Heavy-tailed metrics such as revenue per user have huge CVs; capping (winsorizing) the tail, using a binary version (purchased or not), or variance reduction ([CUPED](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md)) restore sensitivity.
The full power calculation is in [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md).

### Goodhart's law and counter-metrics

Goodhart (1975) observed that a statistical regularity collapses once it is used for control; Strathern (1997) gave the familiar wording, "when a measure becomes a target, it ceases to be a good measure".
Manheim and Garrabrant (2018) distinguish four mechanisms:

| Variant | Mechanism | Product example |
| :--- | :--- | :--- |
| Regressional | Selecting on a noisy proxy also selects the noise | Top items by predicted CTR are partly just lucky |
| Extremal | The proxy-value relation changes at extreme values | Session length beyond 3 hours signals addiction, not delight |
| Causal | Intervening on the proxy does not move the value | Forcing extra clicks in onboarding does not create engaged users |
| Adversarial | Agents game the proxy | Sellers keyword-stuff to win search ranking |

The practical defenses:

- Pair every target with a **counter-metric** that moves the other way when the target is gamed (Grove's paired indicators): clicks with dwell time or hide rate, speed with defect rate, signups with 30-day retention.
- Prefer metrics measured closer to customer value (completed bookings rather than searches).
- Re-validate the proxy-to-value correlation after major optimization pushes, not just once.

## Worked examples

All numbers below are computed in [code/metrics_design_north_star_and_metric_trees.py](code/metrics_design_north_star_and_metric_trees.py).

### Example 1: decomposing a revenue change along the tree

| Driver | Before | After | Change |
| :--- | ---: | ---: | ---: |
| Visitors | 200,000 | 230,000 | +15.0% |
| Conversion | 3.0% | 2.7% | $-10.0\%$ |
| Orders per buyer | 1.25 | 1.25 | 0.0% |
| Average order value | 48.00 | 50.00 | +4.2% |
| **Revenue** | 360,000 | 388,125 | +7.81% |

Log contributions are $+0.1398$ (visitors), $-0.1054$ (conversion) and $+0.0408$ (order value), summing to $\ln(388{,}125/360{,}000)$.
As shares of the revenue change: visitors $+186$ percent, conversion $-140$ percent, order value $+54$ percent.

Revenue up 7.8 percent looks fine; the tree shows a 10 percent conversion drop hidden by a traffic surge.
The next question is whether the new visitors are lower-intent (a mix shift, which is benign) or whether conversion fell for existing segments too (a real problem); that is the job of [Root-Cause Analysis](04-Root-Cause-Analysis-of-Metric-Changes.md).

### Example 2: which metric can an experiment actually move?

Simulated users: 5 percent convert, order values are lognormal, sessions are overdispersed counts.
Users per arm to detect a 1 percent relative lift at $\alpha = 0.05$ and 80 percent power:

| Candidate metric | CV | Users per arm |
| :--- | ---: | ---: |
| Sessions per user | 0.69 | about 76 thousand |
| Conversion rate | 4.38 | about 3.0 million |
| Revenue per user | 8.68 | about 11.8 million |
| Revenue per user, capped at the 99th percentile of buyers | 7.69 | about 9.3 million |

Revenue per user is the metric the business cares about and the one an experiment can barely detect: it needs 157 times the traffic of sessions per user.
Capping the tail cuts the sample size by a factor of 1.27; the bigger gains come from CUPED and from choosing a more sensitive input metric that is validated to lead revenue.

### Example 3: two click-through rates from the same data

One heavy user has 1,000 impressions and 10 clicks; three light users have 10 impressions and 3, 2 and 4 clicks.

- Ratio of sums: $19/1030 = 0.0184$.
- Mean of per-user CTRs: $(0.01 + 0.3 + 0.2 + 0.4)/4 = 0.2275$.

Neither is wrong; they measure different things (the average impression versus the average user).
Write the choice into the metric definition.

### Example 4: Goodhart in a ranking system

Items have a true quality that users value.
A clicks metric equals quality plus "clickbait" plus noise; clickbait raises clicks but lowers satisfaction.
Ranking 100,000 items by clicks and keeping the top 1 percent:

| Clickbait spread | corr(clicks, satisfaction) | Satisfaction of top 1% by clicks | Best achievable |
| :--- | ---: | ---: | ---: |
| 0 | 0.89 | 2.39 | 2.67 |
| 0.5 | 0.69 | 1.94 | 2.74 |
| 1.5 | $-0.06$ | $-0.18$ | 3.32 |

With no clickbait the proxy is excellent, yet even then the top items fall short of the best (regressional Goodhart: selecting on clicks also selects on noise).
As clickbait grows, optimizing clicks delivers below-average satisfaction: the proxy has decoupled from value, and only a counter-metric (hides, dwell time, satisfaction surveys) would show it.

## Pitfalls

- **A north star that measures money, not value.**
  Revenue can rise while customers get less (price increases, dark patterns); choose a consumption-of-value metric and watch revenue as an output.
- **Too many "key" metrics.**
  A dashboard of 40 KPIs is no prioritization; one north star, a handful of inputs per team and a short guardrail list.
- **Vague definitions.**
  Unspecified units, windows and filters produce dueling numbers; write the definition table and version it.
- **Picking an insensitive metric for experiments.**
  Compute the CV and required sample before committing; use validated leading inputs when the output is too noisy.
- **Ratio metrics analyzed as if users were independent of the denominator.**
  For per-impression metrics randomized by user, use the delta method or bootstrap by user.
- **No counter-metric.**
  Every target invites gaming; pair it with a metric that degrades when the target is gamed.
- **Never re-validating the tree.**
  A link from input to output that held two years ago may have broken; re-estimate it with experiments or observational checks.
- **Decomposing a product additively.**
  Percentage changes of factors do not add; use log contributions, or report the interaction term explicitly.

## Flashcards

#flashcards/ds/prod

What makes a good north star metric?
?
It measures value delivered to customers, leads long-term business results, is actionable through team inputs, is measurable often with low noise, and is hard to game.

What is the difference between input and output metrics?
?
Output metrics (revenue, retention) are the results you want but cannot move directly; input metrics (selection, latency, onboarding completion) are levers teams control and that drive the outputs.

How do you attribute a change in a product of factors to each factor exactly?
?
Use log changes: $\ln(M_1/M_0) = \sum_k \ln(x_{k,1}/x_{k,0})$, so each factor's share is its log change over the total log change.

How does required experiment sample size scale with a metric's coefficient of variation?
?
With its square: twice the CV needs four times the users for the same relative minimum detectable effect.

Ratio of sums versus mean of ratios for CTR: what does each weight?
?
Ratio of sums weights each impression equally, so heavy users dominate; mean of per-user ratios weights each user equally.

State Goodhart's law in Strathern's wording.
?
When a measure becomes a target, it ceases to be a good measure.

What is regressional Goodhart?
?
Selecting on a noisy proxy also selects on its noise, so the selected items are worse on the true goal than the proxy suggests.

What is a counter-metric, and give an example pair.
?
A metric that degrades when the target is gamed, tracked alongside it: clicks with hide rate or dwell time, or signups with 30-day retention.

What are directionality and sensitivity of a metric?
?
Directionality: everyone agrees which direction is good.
Sensitivity: the metric moves detectably when the product genuinely changes.

## Connections

- Before this: [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md).
- Next: [Funnels, Cohorts and Retention Analysis](02-Funnels-Cohorts-and-Retention-Analysis.md), [Root-Cause Analysis of Metric Changes](04-Root-Cause-Analysis-of-Metric-Changes.md) and [Product Sense and the Analytical Case Framework](03-Product-Sense-and-Analytical-Case-Framework.md).
- Experiments: [Metrics for Experiments, Guardrails and OEC](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md), [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md) and [CUPED](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md).
- Interviews: [Product and Case Interview Questions](../18-Interview-Playbook/04-Product-and-Case-Interview-Questions.md).
- In The-Distinguished-Engineer: [SLIs, SLOs and Error Budgets](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_07_Reliability_and_SRE/Chapter_01_SLIs_SLOs_and_Error_Budget_Engineering.md) for reliability metrics, the usual guardrails on product launches.
- Labs: [The Android App Market on Google Play](../90-Archive/19-Projects/DataCamp-Projects/The%20Android%20App%20Market%20on%20Google%20Play) for defining and comparing engagement metrics on real app data.

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*, Cambridge University Press (2020), chapters 6 and 7: organizational metrics and the overall evaluation criterion.
- Deng and Shi, "Data-driven metric development for online controlled experiments: Seven lessons learned", KDD (2016).
- Bryar and Carr, *Working Backwards*, St. Martin's Press (2021): controllable input metrics at Amazon.
- Grove, *High Output Management*, Random House (1983): paired indicators.
- Manheim and Garrabrant, "Categorizing variants of Goodhart's law", arXiv:1803.04585 (2018).
- Strathern, "Improving ratings: audit in the British University system", *European Review* 5 (1997).
