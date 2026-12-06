---
type: concept
level: core
track: [product, analyst, ml]
status: solid
prereqs: [ab-testing-fundamentals-and-design, regression-modeling-for-inference]
est_hours: 4
sources: [Imbens and Rubin - Causal Inference for Statistics Social and Biomedical Sciences - Cambridge University Press 2015, Pearl Glymour and Jewell - Causal Inference in Statistics - A Primer - Wiley 2016, Hernan and Robins - Causal Inference - What If - Chapman and Hall 2020, Rubin - Estimating causal effects of treatments in randomized and nonrandomized studies - Journal of Educational Psychology 1974, Elwert and Winship - Endogenous selection bias - Annual Review of Sociology 2014, https://networkx.org/documentation/stable/reference/algorithms/d_separation.html]
---

# Causal Inference Foundations: Potential Outcomes and DAGs

Most data science questions are causal: what happens to churn if we cut the price, to sales if we run the promotion, to retention if users adopt the feature.
Causal inference gives a precise language for those questions and a set of rules for when observational data can answer them.

## TL;DR

- A causal effect compares potential outcomes: $Y_i(1) - Y_i(0)$ is what would happen to unit $i$ with versus without treatment; only one of the two is ever observed.
- The naive difference in means equals the effect on the treated plus selection bias, $E[Y(0) \mid T=1] - E[Y(0) \mid T=0]$; randomization sets the bias to zero.
- Without randomization, identification needs SUTVA, ignorability given covariates $X$ (no unmeasured confounding) and positivity (everyone could have been treated or not).
- A DAG encodes what causes what; a set $Z$ satisfies the backdoor criterion if it blocks every backdoor path from treatment to outcome and contains no descendant of the treatment.
- Adjust for confounders; never adjust for mediators (you lose part of the effect) or colliders (you create a fake association): in our simulation a collider turned a true effect of 0 into $-0.50$.

## Learning objectives

- Define potential outcomes, the ATE, ATT, ATC and CATE, and decompose a naive comparison into effect plus selection bias.
- State SUTVA, ignorability and positivity and recognize their violations.
- Read a DAG: chains, forks, colliders, and which paths are open given a conditioning set.
- Apply the backdoor criterion to choose an adjustment set, by hand and with `networkx`.
- Distinguish confounders, mediators and colliders and predict what adjusting for each does.

## Core concepts

### Potential outcomes

For each unit $i$ and binary treatment $T_i$, define two potential outcomes: $Y_i(1)$ if treated and $Y_i(0)$ if not (Rubin 1974; Neyman 1923).
The individual effect $\tau_i = Y_i(1) - Y_i(0)$ is never observed, because we see only $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$.
This is the fundamental problem of causal inference: it is a missing-data problem.

Averages of $\tau_i$ are estimable under assumptions:

| Estimand | Definition | Answers |
| :--- | :--- | :--- |
| ATE | $E[Y(1) - Y(0)]$ | What if we treated everyone versus no one? |
| ATT | $E[Y(1) - Y(0) \mid T = 1]$ | What did the treatment do for those who got it? |
| ATC | $E[Y(1) - Y(0) \mid T = 0]$ | What would it do for those who did not get it? |
| CATE | $E[Y(1) - Y(0) \mid X = x]$ | What does it do for units like $x$? See [Heterogeneous Treatment Effects](12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) |

The naive comparison decomposes as

$$
\underbrace{E[Y \mid T=1] - E[Y \mid T=0]}_{\text{naive}} = \underbrace{E[Y(1) - Y(0) \mid T=1]}_{\text{ATT}} + \underbrace{E[Y(0) \mid T=1] - E[Y(0) \mid T=0]}_{\text{selection bias}} .
$$

Selection bias is the difference the groups would have shown even without treatment.
Randomization makes $T$ independent of $Y(0)$, so the bias is zero and the naive difference is unbiased for the ATE, which is why [A/B tests](01-AB-Testing-Fundamentals-and-Design.md) are the gold standard.

> [!tip] Intuition
> Hospital patients are sicker than people at home, so "hospital stays are associated with worse health" says nothing about whether hospitals help.
> The comparison you want is the same patients with and without the hospital; selection bias is how different the two groups would have been anyway.

### Identification assumptions

Observational causal inference rests on three assumptions, none of which the data can fully verify:

1. **SUTVA** (stable unit treatment value): one version of the treatment, and no interference; unit $i$'s outcome does not depend on others' treatments.
   Marketplaces and social networks often violate it; see interference in [Experiment Pitfalls](05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).
2. **Ignorability** (unconfoundedness, conditional exchangeability): $(Y(0), Y(1)) \perp T \mid X$.
   Within levels of the measured covariates $X$, treatment is as good as random.
   This is the strong one: it fails whenever an unmeasured variable drives both treatment and outcome.
3. **Positivity** (overlap): $0 < P(T = 1 \mid X = x) < 1$ for all $x$.
   If some kinds of units are always or never treated, there is nobody to compare them with.

Under these, the ATE is identified by adjustment:

$$
\text{ATE} = E_X\big[E[Y \mid T=1, X] - E[Y \mid T=0, X]\big],
$$

which is what regression adjustment, matching and weighting estimate in [Matching, Propensity Scores and Weighting](09-Matching-Propensity-Scores-and-Weighting.md).
When ignorability is implausible, quasi-experimental designs replace it with other assumptions: [Difference-in-Differences](10-Difference-in-Differences-and-Synthetic-Control.md) and [Regression Discontinuity and IV](11-Regression-Discontinuity-and-Instrumental-Variables.md).

### Causal graphs

A directed acyclic graph (DAG) draws each variable as a node and each direct cause as an arrow.
It makes the assumptions behind ignorability explicit and checkable by others.
Every path between two variables is built from three junctions:

| Junction | Shape | Path open by default? | Conditioning on the middle node |
| :--- | :--- | :--- | :--- |
| Chain (mediator) | $A \to M \to B$ | Open | Blocks it |
| Fork (confounder) | $A \leftarrow C \to B$ | Open | Blocks it |
| Collider | $A \to K \leftarrow B$ | Blocked | Opens it (also conditioning on a descendant of $K$) |

A path is blocked by a conditioning set $Z$ if it contains a chain or fork whose middle node is in $Z$, or a collider such that neither it nor any of its descendants is in $Z$.
Two variables are d-separated given $Z$ when every path between them is blocked; in a correct DAG, d-separation implies conditional independence.

### The backdoor criterion

A backdoor path from $T$ to $Y$ is a path that starts with an arrow into $T$: it carries association that is not causal.
A set $Z$ satisfies the backdoor criterion (Pearl) if:

1. no node in $Z$ is a descendant of $T$, and
2. $Z$ blocks every backdoor path from $T$ to $Y$.

Then adjusting for $Z$ identifies the causal effect: $P(Y \mid do(T = t)) = \sum_z P(Y \mid T = t, Z = z)\,P(Z = z)$.

```mermaid
flowchart LR
    season[Season] --> promo[Promotion]
    season --> sales[Sales]
    budget[Brand budget] --> promo
    promo --> traffic[Store traffic]
    traffic --> sales
    promo --> sales
    competitor[Competitor price] --> sales
    promo --> press[Press coverage]
    sales --> press
```

In this graph, season is a confounder (fork), store traffic is a mediator (chain), press coverage is a collider (both promotion and sales cause it), and brand budget and competitor price affect only one side.
Adjusting for season alone suffices; adding competitor price is harmless and may reduce variance; adding traffic or press breaks the estimate.

### Confounders, mediators and colliders

| Variable | Role | Adjust? | What goes wrong if you get it wrong |
| :--- | :--- | :--- | :--- |
| Confounder | Causes both $T$ and $Y$ | Yes | Omitting it leaves selection bias |
| Mediator | On the path $T \to M \to Y$ | No, for the total effect | Adjusting removes the part of the effect that flows through it |
| Collider | Caused by both $T$ and $Y$ (or their causes) | No | Adjusting opens a non-causal path and creates bias |
| Pure cause of $Y$ | Affects only $Y$ | Optional | Nothing; adjusting improves precision |
| Pure cause of $T$ (instrument) | Affects only $T$ | Avoid | Nothing for bias, but it inflates variance, and amplifies any remaining confounding bias |

> [!warning] "Control for everything" is wrong
> Adding every available variable to a regression can introduce bias through colliders and mediators.
> Selection into a dataset is itself conditioning on a collider: analyzing only hired employees, only published studies or only users who converted can create associations that do not exist in the population (Berkson's paradox).

The connection to omitted variable bias in OLS is developed in [The-Quant-Prep: Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md); the DAG tells you which variables belong in the regression in the first place.

## Worked examples

All numbers below are computed in [code/causal_inference_foundations_potential_outcomes_and_dags.py](code/causal_inference_foundations_potential_outcomes_and_dags.py).

### Example 1: eight customers and selection bias

Imagine we knew both potential outcomes (monthly spend with and without a coupon) for eight customers:

| Customer | $Y(0)$ | $Y(1)$ | Effect | Got coupon |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 10 | 14 | 4 | yes |
| 2 | 12 | 13 | 1 | no |
| 3 | 8 | 8 | 0 | no |
| 4 | 15 | 21 | 6 | yes |
| 5 | 9 | 10 | 1 | no |
| 6 | 11 | 12 | 1 | no |
| 7 | 14 | 20 | 6 | yes |
| 8 | 7 | 7 | 0 | no |

- ATE $= 19/8 = 2.375$; ATT $= 16/3 = 5.333$; ATC $= 3/5 = 0.6$.
- The coupon went to the high spenders who respond most, so the naive comparison of observed spend is $8.933$.
- It decomposes exactly as ATT $5.333$ plus selection bias $3.600$: coupon holders would have spent 3.6 more even without it.

Three different and legitimate answers (2.4, 5.3, 0.6) to "what does the coupon do?", and a fourth, wrong one (8.9) from the naive comparison.

### Example 2: confounding by age

Older users are more likely to adopt a feature and also spend more; the true effect of adoption is 2.
In 200,000 simulated users, the naive regression of spend on adoption gives about 5.19.
Adding age as a covariate gives about 2.003.

### Example 3: collider bias

- **Berkson's paradox**: talent and looks are independent in the population (correlation about 0.004).
  Among people "hired" because talent plus looks exceeds a threshold, the correlation is about $-0.61$: conditioning on selection manufactures a trade-off.
- **In a regression**: treatment $T$ has no effect on $Y$, and both raise $C$.
  Regressing $Y$ on $T$ gives about $-0.002$; adding $C$ as a "control" gives about $-0.500$.

### Example 4: adjusting for a mediator

A randomized treatment raises engagement $M$ by 0.8, engagement raises the outcome by 1.5, and the treatment also has a direct effect of 1.0, so the total effect is $1.0 + 0.8 \times 1.5 = 2.2$.
The regression of $Y$ on $T$ gives about 2.204.
Adding $M$ gives about 0.996: the direct effect only.
If the question is "should we launch?", the answer is the total effect, and adjusting for engagement understates it by more than half.

### Example 5: the backdoor criterion in code

For the promotion DAG above, `networkx.is_d_separator` on the graph with the promotion's outgoing edges removed checks each candidate set:

| Adjustment set | Satisfies backdoor? | Why |
| :--- | :--- | :--- |
| none | No | Season confounds |
| {season} | Yes | Blocks the only backdoor path |
| {season, competitor} | Yes | Competitor price only affects sales |
| {season, traffic} | No | Traffic is a descendant of the promotion (mediator) |
| {season, press} | No | Press is a descendant and a collider |

`networkx.find_minimal_d_separator` returns {season} as a minimal adjustment set.

### Example 6: M-bias, a pre-treatment collider

Even a variable measured before treatment can be a collider.
Let unobserved $U_1$ cause treatment and $Z$, and unobserved $U_2$ cause $Z$ and the outcome; the true effect is 1.
Without adjustment the regression gives about 1.001, because no backdoor path is open.
Adjusting for the pre-treatment $Z$ opens $T \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ and gives about 0.603.
The backdoor check agrees: the empty set is valid and {Z} is not.
In practice M-bias is usually smaller than the confounding bias from omitting a real confounder, so when unsure, adjusting for pre-treatment variables remains the default; the DAG is what tells you when not to.

## Pitfalls

- **Confusing prediction with causation.**
  A feature with a large coefficient in a predictive model is not a lever; changing it may not change the outcome.
- **"Controlling for everything".**
  Mediators and colliders bias the estimate; choose the adjustment set from a DAG.
- **Adjusting for post-treatment variables.**
  Anything affected by the treatment, including "engagement during the test", is off limits for the total effect.
- **Analyzing a selected sample without noticing.**
  Only-customers, only-survivors and only-responders datasets condition on a collider.
- **Ignoring positivity.**
  If no young users ever got the treatment, no adjustment recovers its effect on young users; check overlap before trusting the estimate.
- **Treating the DAG as known truth.**
  It encodes assumptions; draw it with domain experts, test its implied independences where possible, and run sensitivity analyses for unmeasured confounding.

## Flashcards

#flashcards/ds/exp

What is the fundamental problem of causal inference?
?
For each unit we observe only one potential outcome, so the individual effect $Y_i(1) - Y_i(0)$ is never observed.

Decompose the naive difference in means.
?
Naive difference $=$ ATT $+$ selection bias, with selection bias $= E[Y(0) \mid T=1] - E[Y(0) \mid T=0]$.

Define ATE, ATT and CATE.
?
ATE $= E[Y(1) - Y(0)]$; ATT is the same average over the treated; CATE conditions on covariates, $E[Y(1) - Y(0) \mid X = x]$.

State the three identification assumptions for observational causal inference.
?
SUTVA (no interference, one version of treatment), ignorability given $X$ (no unmeasured confounding) and positivity (every $x$ has a chance of each treatment).

What does conditioning on a collider do?
?
It opens a path that was blocked and creates a non-causal association, as in Berkson's paradox.

State the backdoor criterion.
?
A set $Z$ identifies the effect of $T$ on $Y$ if it contains no descendant of $T$ and blocks every path from $T$ to $Y$ that starts with an arrow into $T$.

Why should you not adjust for a mediator when estimating the total effect?
?
It blocks the part of the effect that flows through the mediator, leaving only the direct effect.

What is M-bias?
?
Bias from adjusting for a pre-treatment variable that is a collider of two unobserved causes, one of the treatment and one of the outcome.

In which three junctions can a path pass through a node, and which is blocked by default?
?
Chain, fork and collider; only the collider is blocked by default, and conditioning on it or its descendants opens it.

Why does randomization remove selection bias?
?
It makes treatment independent of the potential outcomes, so $E[Y(0) \mid T=1] = E[Y(0) \mid T=0]$.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Regression Modeling for Inference](../06-Statistics-for-Data-Science/08-Regression-Modeling-for-Inference.md).
- Next: [Matching, Propensity Scores and Weighting](09-Matching-Propensity-Scores-and-Weighting.md) when ignorability is plausible, and [Difference-in-Differences](10-Difference-in-Differences-and-Synthetic-Control.md) and [Regression Discontinuity and IV](11-Regression-Discontinuity-and-Instrumental-Variables.md) when it is not.
- Related: [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) for selection and survivorship bias, [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for why feature attributions are not causal effects, and [Fairness and Bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md).
- In The-Quant-Prep: [Linear Regression and OLS](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/04-Linear-Regression-OLS.md) for omitted variable bias and Frisch-Waugh-Lovell, and [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) for the conditioning rules d-separation builds on.
- Labs: [Dr. Semmelweis and the Discovery of Handwashing](../90-Archive/19-Projects/DataCamp-Projects/Dr.%20Semmelweis%20and%20the%20Discovery%20of%20Handwashing), a historical causal question answered with a before-and-after comparison.

## Further reading

- Hernan and Robins, *Causal Inference: What If* (Chapman and Hall/CRC, 2020): free online, the clearest bridge between potential outcomes and graphs.
- Pearl, Glymour and Jewell, *Causal Inference in Statistics: A Primer* (Wiley, 2016): DAGs, d-separation and the backdoor criterion in 150 pages.
- Imbens and Rubin, *Causal Inference for Statistics, Social, and Biomedical Sciences* (Cambridge University Press, 2015): the potential outcomes framework in depth.
- Cunningham, *Causal Inference: The Mixtape* (Yale University Press, 2021) and Huntington-Klein, *The Effect* (CRC Press, 2021): applied, with code.
- Elwert and Winship, "Endogenous selection bias: the problem of conditioning on a collider variable", *Annual Review of Sociology* 40 (2014).
- Rubin, "Estimating causal effects of treatments in randomized and nonrandomized studies", *Journal of Educational Psychology* 66 (1974).
- [networkx: d-separation](https://networkx.org/documentation/stable/reference/algorithms/d_separation.html).
