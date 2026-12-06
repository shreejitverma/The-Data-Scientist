---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [the-data-science-lifecycle]
est_hours: 2.5
sources: [Provost and Fawcett - Data Science for Business ch 2 7 and 11, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments 2020 ch 6 and 7, Zinkevich - Rules of Machine Learning, Huyen - Designing Machine Learning Systems 2022 ch 2, https://developers.google.com/machine-learning/guides/rules-of-ml]
---

# Problem Framing and Success Metrics

Most failed data-science projects answered the wrong question well.
Framing turns a vague business request into a decision, a target, a metric and a baseline, before anyone touches a model.

## TL;DR

- Start from the decision, not the data: who will act differently, how, and on what schedule, for each possible output?
- Write the frame in one sentence: predict or estimate *what*, for *whom*, *when*, to decide *which action*, judged by *which metric* against *which baseline*.
- Offline metrics (AUC, RMSE) are proxies; the online metric (revenue, retention, cost) is the goal, and the two can disagree.
- Value a model by expected value: for each case, benefit times probability minus cost, summed over the cases the policy acts on; compare against do-nothing, act-on-everyone and a simple rule.
- Do not use ML when a rule is good enough, the decision is rare, the data or the feedback loop do not exist, or a wrong answer cannot be tolerated without explanation.

## Learning objectives

- Translate a business request into a decision, a prediction target, a unit of analysis and a time horizon.
- Distinguish descriptive, predictive, causal and prescriptive questions and pick the method family for each.
- Choose an online success metric, offline proxy metrics and guardrails, and explain how they can diverge.
- Compute the expected value of a targeting policy and compare it with baselines.
- Argue for or against using machine learning for a given problem.

## Core concepts

### From business question to analytical question

A request arrives as a solution ("build a churn model") or a worry ("retention is down").
Framing walks it back to a decision and forward to something measurable.

| Layer | Example | Question to ask |
| :--- | :--- | :--- |
| Business goal | Grow subscription revenue | What outcome does the business care about? |
| Business question | Can we keep more customers from cancelling? | What lever do we control? |
| Decision | Whom should we send a 10-dollar retention offer to each month? | What action changes based on our answer? |
| Analytical question | What is each customer's probability of cancelling in the next 30 days, and how much would the offer change it? | What quantity, for which unit, over which horizon? |
| Success metric | Net retained revenue minus offer cost, versus the current policy | How will we know it worked? |

> [!tip] Intuition
> Ask the stakeholder: "if I told you the answer is A, what would you do? And if it is B?"
> If the action is the same either way, there is no decision, and no analysis can create value.

The one-sentence frame makes the hidden choices explicit:

> We will predict **30-day cancellation** for **each active subscriber** on **the first of each month**, to decide **who receives the retention offer**, judged by **net retained revenue in a randomized holdout** against **the current rule of targeting users whose usage dropped**.

Each bolded slot hides a decision that changes the project: the unit (subscriber or account), the horizon (30 or 90 days), the time of prediction (which fixes what data are available), the action, the metric and the baseline.

### Question types

| Type | Question | Method family | Where in this vault |
| :--- | :--- | :--- | :--- |
| Descriptive | What happened? | Aggregation, EDA, dashboards | [Section 05](../05-EDA-and-Visualization/README.md) |
| Diagnostic | Why did the metric move? | Segmentation, decomposition | [Root cause analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md) |
| Predictive | What will happen for this case? | Supervised learning, forecasting | [Section 08](../08-Machine-Learning-Foundations/README.md), [Section 14](../14-Time-Series-and-Forecasting/README.md) |
| Causal | What happens if we intervene? | Experiments, causal inference | [Section 07](../07-Experimentation-and-Causal-Inference/README.md) |
| Prescriptive | What should we do? | Expected value, optimization, uplift | This note, [uplift modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) |

> [!warning] A churn model answers the wrong question
> A churn model predicts who will leave; the decision needs who will **stay because of the offer**.
> A customer who will leave no matter what, or stay no matter what, is a wasted offer.
> The worked example below assumes the offer works equally on every churner; in practice the effect varies, and the right model is an [uplift model](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md).

### Offline and online metrics

| Kind | Examples | Measured | Role |
| :--- | :--- | :--- | :--- |
| Online (business) metric | Revenue, retention, fraud losses, time saved | In production, ideally in an experiment | The goal |
| Offline model metric | AUC, log loss, RMSE, precision at k | On held-out historical data | A fast, cheap proxy used during development |
| Guardrail metric | Latency, complaint rate, unsubscribes, fairness gaps | Both | Must not get worse |

Offline and online metrics diverge for predictable reasons:

- The offline metric scores all cases, but the decision acts only on the top of the ranking, so AUC gains in the middle of the ranking are worth nothing.
- The label is a proxy (clicks instead of satisfaction), so optimizing it drifts from the goal (Goodhart's law: a measure that becomes a target ceases to be a good measure).
- Acting on predictions changes the data (feedback loops), so historical data do not describe the post-launch world.
- Offline evaluation ignores cost: a model that flags more cases may score better and cost more.

So: pick the offline metric that is closest to the decision (see [classification metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)), and plan an [online experiment](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) to confirm the value before declaring success.

### Baselines

A result means nothing without a comparison.
Always evaluate at least these:

1. **Do nothing**: the value of not acting (often zero, sometimes not).
2. **Act on everyone**: often negative, which is why targeting exists.
3. **The current process**: the existing rule, heuristic or human judgment.
4. **A simple rule or model**: one threshold on the most predictive feature, or a logistic regression.

If the fancy model does not clearly beat the simple rule on the business metric, ship the rule.

### The value of a model: expected value framing

For one case with probability $p$ of the event, an action with benefit $b$ when the event would have happened and cost $c$ always, the expected value of acting is $p\,b - c$.
Act when it is positive, that is when

$$
p > \frac{c}{b}.
$$

For a retention offer, $b = s \cdot V$: the offer saves a churner with probability $s$, and a saved customer is worth $V$.
A policy $\pi$ that acts on the set $S_\pi$ is worth

$$
\text{Value}(\pi) = \sum_{i \in S_\pi} (p_i\, s\, V - c),
$$

and the value of the model is $\text{Value}(\text{model}) - \max(\text{Value of each baseline})$, not the value of the model alone.
This is the expected value framework of Provost and Fawcett; it also gives the cost-optimal threshold used in [classification metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

With a capacity limit (the team can call only $k$ customers), rank by expected value and take the top $k$; the threshold no longer matters, only the ranking at the top does.

### When not to use machine learning

```mermaid
flowchart TD
    A[Is there a repeated decision that the output would change?] -- no --> X1[Not a modeling problem: descriptive analysis or nothing]
    A -- yes --> B{Does a simple rule capture most of the value?}
    B -- yes --> X2[Ship the rule, monitor it, revisit later]
    B -- no --> C{Are labeled outcomes and the features available at decision time?}
    C -- no --> X3[Collect data first, or use expert judgment]
    C -- yes --> D{Is the cost of an unexplained error tolerable?}
    D -- no --> X4[Interpretable model or rules with human review]
    D -- yes --> E{Is the decision volume high enough to repay the build and upkeep?}
    E -- no --> X5[Manual process or a spreadsheet model]
    E -- yes --> F[Machine learning is a reasonable choice]
```

Zinkevich's first rule of machine learning is "don't be afraid to launch a product without machine learning": a heuristic gives you a baseline, the data pipeline and the logging you will need anyway.

## Worked examples

All numbers below are computed in [code/problem_framing_and_success_metrics.py](code/problem_framing_and_success_metrics.py).
The data are simulated from a known logistic churn model (four standardized features: tenure, support tickets, usage drop, price increase), so every policy's expected value is exact.
A retained customer is worth $V = 200$, the offer saves a churner with probability $s = 0.3$ and costs $c = 10$.

### Example 1: the break-even probability

Send the offer when $p\,s\,V > c$, that is when $p > 10/(0.3 \times 200) = 1/6 \approx 0.1667$.
The base churn rate in the scoring population is 0.166, so the average customer sits right at break-even: targeting matters.

### Example 2: comparing policies against baselines

On 20,000 held-out customers, with a logistic regression fit on the other 20,000:

| Policy | Customers targeted | Expected profit |
| :--- | --: | --: |
| Nobody | 0 | 0 |
| Everybody | 20,000 | -1,301 |
| Rule: usage drop above 1 standard deviation | 3,128 | 41,121 |
| Weak model, two features (AUC 0.732) | 7,769 | 56,230 |
| Full model, four features (AUC 0.838) | 6,783 | 84,845 |
| Oracle, true probabilities | 6,746 | 84,911 |

Reading the table:

- Sending the offer to everyone loses money, so the do-nothing baseline (0) is the one to beat, then the rule.
- The one-line rule already earns 48 percent of the full model's value; whether the remaining 43,724 is worth a production model depends on the build and maintenance cost.
- The full model captures over 99 percent of the oracle's value: past this point, a better model is worth almost nothing for this decision, and effort should go to the action (a better offer, a better $s$) instead.
- The AUC gap between the weak and full models (0.732 against 0.838) became a 28,615 difference in profit; the offline metric ranks the models correctly but says nothing about how much the gap is worth.

### Example 3: a capacity constraint

The retention team can call only 1,000 customers a month.
Taking the top 1,000 by model score earns 33,940, 40 percent of the unconstrained profit while contacting about 15 percent of the 6,783 customers the unconstrained policy would target.
The average true churn probability in the top 1,000 is 0.732, so precision at the top of the ranking, not overall AUC, is what drives the value here.

## Pitfalls

- **Accepting a solution as the problem.**
  "Build a churn model" hides the decision; ask what action follows each prediction, and you may find you need an uplift model or no model at all.
- **Predicting the event instead of the effect of the action.**
  The highest-risk customers may be lost causes; target where the intervention changes the outcome.
- **No baseline.**
  A model with 0.84 AUC sounds good until a one-line rule earns half the value; always report the rule and do-nothing values.
- **Optimizing the offline metric past the point of value.**
  Once the model captures nearly all of the oracle value, further AUC gains are worthless for this decision.
- **Choosing a time of prediction that leaks.**
  Fix the moment the decision is made and use only data available at that moment (see [data leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
- **Ignoring capacity.**
  If only $k$ cases can be acted on, evaluate precision at $k$ and value at $k$, not metrics over the whole population.
- **Proxy labels that drift from the goal.**
  Clicks, opens and short-term conversions are easy labels; check that they move the long-term metric, and add guardrails ([metrics for experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md)).

## Flashcards

#flashcards/ds/found

What is the first question to ask about any analysis request?
?
What decision will change, and how, for each possible answer?
If the action is the same either way, the analysis cannot create value.

Give the template for a one-sentence problem frame.
?
Predict or estimate what, for whom (the unit), when (time of prediction and horizon), to decide which action, judged by which metric, against which baseline.

When is acting on a case worth it, in expected value terms?
?
When $p\,b > c$: probability of the event times the benefit of acting exceeds the cost, so act when $p > c/b$.

Why is a churn model the wrong tool for targeting retention offers?
?
It predicts who leaves, but the value comes from who stays because of the offer; that is a treatment effect, estimated by uplift models.

Name four baselines every model should be compared with.
?
Do nothing, act on everyone, the current process, and a simple rule or simple model.

Why can a model's offline metric improve while the business metric does not?
?
The decision acts only on part of the ranking, the label is a proxy, acting on predictions changes the data, and offline metrics ignore costs.

What does Goodhart's law say about metrics?
?
A measure that becomes a target ceases to be a good measure, because people and models optimize the measure instead of the goal.

Under a capacity limit of k actions, which metric matters?
?
Precision or expected value at k: only the ranking at the very top matters, not the threshold or the overall AUC.

Name four situations where you should not use machine learning.
?
No repeated decision depends on it, a simple rule captures most of the value, labels or decision-time features are unavailable, or unexplained errors are intolerable.

## Connections

- Before this: [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md).
- Next: [Data Types, Measurement and Data Quality](04-Data-Types-Measurement-and-Data-Quality.md), then [The Machine Learning Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md) for the modeling side of framing.
- Deeper: [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for the cost-optimal threshold, [Metrics Design, North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md) for choosing online metrics, and [Product Sense and Analytical Case Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md) for interview-style framing.
- In The-Quant-Prep: [ML fundamentals and generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) shows the same gap between hit rate and payoff in trading.
- In The-Distinguished-Engineer: [system design](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/04-System-Design/README.md) for the serving side of a framed ML system.
- Labs: [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) (the first project notebook starts from a question) and [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path).

## Further reading

- Provost and Fawcett, *Data Science for Business* (2013): chapter 2 on business problems and data-science solutions, chapter 7 on the expected value framework, chapter 11 on decision-analytic thinking.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020), chapters 6 and 7: organizational metrics, the overall evaluation criterion and guardrails.
- Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): rules 1 to 3 on launching without ML, designing metrics first, and when to replace a heuristic with a model.
- Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapter 2: business and ML objectives, framing ML problems.
- Radcliffe and Surry, "Real-World Uplift Modelling with Significance-Based Uplift Trees", Stochastic Solutions white paper (2011): why response models mis-target interventions.
