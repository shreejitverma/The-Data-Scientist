---
type: problem-set
level: core
track: [product, analyst]
status: solid
prereqs: [product-sense-and-analytical-case-framework, metrics-design-north-star-and-metric-trees, ab-testing-fundamentals-and-design, root-cause-analysis-of-metric-changes]
est_hours: 5
sources: [Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge 2020, Croll and Yoskovitz - Lean Analytics - O'Reilly 2013, Minto - The Pyramid Principle - Pearson 2009, Angrist and Pischke - Mostly Harmless Econometrics - Princeton 2009, Singh and Huo - Ace the Data Science Interview - 2021]
---

# Product and Case Interview Questions

Product and case rounds test judgment with numbers: can you define what success means, find why a metric moved, design a test that answers the question, and make a call with imperfect data.
These 16 cases use one structure throughout, and each numeric step is computed so you can check your own arithmetic.

## TL;DR

- Use a fixed skeleton: **clarify** (goal, user, time frame, definitions), **structure** (metric tree or hypotheses), **quantify** (size each branch), **decide** (recommendation, risks, next step).
- When a metric drops, validate the data first, then split rate changes from mix changes: a conversion fall from 4.0 to 3.6 percent was entirely mix (traffic moved to mobile), with mobile's own rate slightly up.
- Every launch decision weighs a primary metric against guardrails in a common currency: +2 percent conversion against $-0.5$ percent retention still netted +1.72 percent 90-day revenue in the worked case.
- Translate effect sizes into duration: detecting a 3 percent relative drop at a 5 percent baseline needs 326,687 users per arm, which is 17 days at 20,000 per arm per day, so run 3 full weeks.
- Name the trap the interviewer planted: SRM, novelty, interference, cannibalization, Goodhart, or a discount that raises conversion and lowers profit.

## Problems

Numbers are computed in [code/product_and_case_interview_questions.py](code/product_and_case_interview_questions.py).
The answer framework is taught in [Product Sense and Analytical Case Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md):

```mermaid
flowchart LR
    A[Clarify goal, user, definitions] --> B[Structure: metric tree or hypotheses]
    B --> C[Quantify each branch with data]
    C --> D[Decide and recommend]
    D --> E[Risks, guardrails, next step]
```

### Problem 1: conversion fell 10 percent

Site conversion dropped from 4.0 to 3.6 percent week over week.
Walk through your investigation.

> [!success]- Solution
> **Validate** whether the drop is real: check tracking changes, logging outages, bot filters, and whether the definition changed.
> **Scope**: sudden or gradual, which date, all segments or some, any launches, campaigns, holidays or outages.
> **Decompose**: separate a change in segment mix from a change in segment rates.
> In this case desktop converts at 5.0 percent and mobile at 2.5 percent; the session share moved from 60/40 to 42/58 desktop/mobile, and mobile's rate rose slightly to 2.58 percent.
> The $-0.40$ point change splits into a **mix** effect of $-0.45$ points and a **rate** effect of $+0.05$ points: nothing broke, traffic shifted to mobile (perhaps a mobile campaign).
> **Recommend**: report the mix shift, check where the new mobile traffic comes from, and look for mobile conversion improvements, which now matter more.
> Taught in [Root Cause Analysis of Metric Changes](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md).

### Problem 2: metrics for a new feature

Your team launches short-video "stories" in a social app.
How do you measure success?

> [!success]- Solution
> **Goal**: more meaningful engagement and creation, not just time spent.
> **Primary (north-star aligned)**: daily active creators and viewers of stories, or sessions with a story interaction per DAU.
> **Input metrics**: stories posted per creator, views per story, completion rate, replies.
> **Guardrails**: feed engagement and posts (cannibalization), app performance (crash rate, latency), report and block rates, retention of non-users of the feature.
> **Counter-metric**: notification opt-outs if stories trigger notifications.
> Measure with an A/B test where possible; for network features, randomize by cluster or region (Problem 5).
> Taught in [Metrics Design, North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md) and [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Problem 3: primary up, guardrail down

A checkout redesign raises conversion by 2.0 percent (relative) and lowers 90-day retention by 0.5 percent.
Launch?

> [!success]- Solution
> Put both in one currency.
> Model 90-day revenue per cohort as buyers $\times$ order value $\times (1 + \text{retention} \times \text{repeat orders})$: with 1,000,000 visitors, 5 percent conversion, 60-dollar orders, 40 percent retention and 3 repeat orders for retained buyers, revenue is 6,600,000 before and 6,713,640 after, $+1.72$ percent.
> Launch, but: check that both effects are significant, check segments (are new buyers lower quality?), and keep a long-term holdout because retention effects compound beyond 90 days.
> State the assumption that drives the answer (repeat orders per retained buyer) and stress it.
> More repeat orders shrink the gain toward $1.02 \times 0.995 - 1 = +1.49$ percent but never reverse it, so the decision flips only if the retention drop is larger: about 3.6 percent at 3 repeat orders.
> Taught in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md).

### Problem 4: designing a pricing test

You want to test a 5 percent price increase.
Design the experiment.

> [!success]- Solution
> **Hypothesis**: revenue per visitor rises; conversion falls by less than the price gain.
> **Unit**: user (logged in) to keep prices consistent across sessions; avoid showing two prices to one person.
> **Metrics**: primary revenue per visitor; guardrails conversion, refund rate, support contacts, 30-day repeat purchase.
> **Size**: to detect a 3 percent relative drop in a 5 percent conversion rate at $\alpha = 0.05$ and 80 percent power needs 326,687 users per arm; at 20,000 per arm per day that is 17 days, so run 3 full weeks to cover weekly cycles.
> **Risks**: customer backlash when users compare prices, legal constraints on price discrimination; consider a geo split instead.
> Taught in [Power, Sample Size and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md) and [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).

### Problem 5: experiments in a two-sided marketplace

A ride-share company tests a new driver-dispatch algorithm.
Why is a user-level A/B test misleading, and what would you do?

> [!success]- Solution
> Treatment and control riders share the same pool of drivers, so if treatment grabs drivers faster, control gets worse service: SUTVA is violated, and the measured difference overstates the effect of a full launch.
> Designs: **switchback** tests (alternate the whole city between algorithms in time blocks, analyze by block), **geo or cluster** randomization (cities or zones as units, fewer units so less power), or a marketplace simulator for screening.
> Taught in [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).

### Problem 6: estimate daily ride-share trips in a city of 8 million

> [!success]- Solution
> State assumptions out loud and keep the arithmetic simple.
> 8 million people, 80 percent adults: 6.4 million.
> 25 percent use ride-share: 1.6 million users.
> 1.5 trips per user per week: about 343,000 trips a day.
> Sanity check from the supply side: at 2.5 trips per driver-hour over an 8-hour shift, that needs about 17,100 full-time-equivalent drivers, plausible for a large city.
> Interviewers grade the structure and the sanity check, not the exact number.
> Taught in [Product Sense and Analytical Case Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md); more drills in The-Quant-Prep's [Estimation and Fermi Problems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/04-Estimation-and-Fermi-Problems.md).

### Problem 7: DAU up 10 percent, revenue flat

> [!success]- Solution
> Decompose revenue $= \text{DAU} \times \text{payer rate} \times \text{ARPPU}$; logs make the contributions add.
> DAU rose from 1.0 to 1.1 million ($+0.095$ in log), the payer rate fell from 4.0 to 3.68 percent ($-0.083$) and ARPPU fell from 12.00 to 11.85 ($-0.013$): revenue went from 480,000 to 479,688, $-0.07$ percent.
> Hypothesis: the new users are lower-intent (a growth campaign, a free tier), diluting the payer rate.
> Check by cohort: compare payer rates of existing versus new users; if existing users are stable, it is mix, not a monetization problem.
> Taught in [Metrics Design and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md) and [Root Cause Analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md).

### Problem 8: where in the funnel to invest

An e-commerce funnel: 100,000 visits, 62,000 searches, 40,000 product views, 9,000 add-to-carts, 5,400 checkouts, 4,300 purchases.
Where would you focus?

> [!success]- Solution
> Overall conversion is 4.3 percent.
> Step rates: search 0.620, product view 0.645, add to cart 0.225, checkout 0.600, purchase 0.796.
> The largest absolute drop is into search (38,000 users), but many visitors never intend to search; the weakest step is product view to cart (0.225, 31,000 users lost).
> A 10 percent relative improvement at any single step raises purchases by 10 percent, so prioritize by how movable each step is and what it costs: the cart step's low rate suggests price, shipping cost visibility or product information problems worth testing.
> Taught in [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md).

### Problem 9: more notifications

Sending more push notifications raises daily sessions by 3 percent in a two-week test.
Ship it?

> [!success]- Solution
> Short tests see the benefit and miss the cost: notification fatigue, opt-outs and uninstalls accumulate slowly.
> Guardrails: opt-out rate, uninstall rate, and sessions per user among users who were not notified that day.
> Ask for a long-term holdout (a small group kept on the old policy for months) and look at the trend of the lift over time.
> Consider targeting: send more only to users whose engagement responds (uplift modeling).
> Taught in [Metrics for Experiments](../07-Experimentation-and-Causal-Inference/03-Metrics-for-Experiments-Guardrails-and-OEC.md) and [Heterogeneous Treatment Effects and Uplift Modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md).

### Problem 10: cannibalization

A new "Buy again" carousel gets 2 million clicks a week.
Is it a success?

> [!success]- Solution
> Clicks on the new surface are not incremental: many would have reached the same products through search or the order history.
> Measure the **total** outcome (orders and revenue per user) in an A/B test with the carousel versus without, plus where the clicks came from (traffic to search and order history should fall in treatment).
> Report incremental orders, not carousel clicks.
> Taught in [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) and [Marketing Analytics and Attribution](../15-Applied-Domains/08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md).

### Problem 11: the split is 50,600 to 49,400

A test designed as 50/50 has 50,600 users in control and 49,400 in treatment.
The treatment looks great.
What do you do?

> [!success]- Solution
> Test the sample ratio first: a chi-square test against 50/50 gives $\chi^2 = 14.40$, $p = 0.00015$: a sample ratio mismatch.
> Something removed users unevenly (a crash in treatment, a redirect, bot filtering, a logging bug), so the groups are no longer comparable and the result cannot be trusted, however good it looks.
> Find the cause (split by platform, browser, day), fix it, and rerun.
> Taught in [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).

### Problem 12: a metric for the support team

Leadership wants to reward the support team on "tickets closed per agent".
What could go wrong?

> [!success]- Solution
> Goodhart's law: a measure that becomes a target stops measuring well.
> Agents can close tickets fast without solving problems, split one issue into several tickets, or avoid hard ones.
> Pair the target with counter-metrics: reopen rate, customer satisfaction after resolution, repeat contacts within 7 days, and time to resolution for hard categories.
> Better still, target an outcome (issues resolved on first contact) and watch volume as a diagnostic.
> Taught in [Metrics Design, North Star and Metric Trees](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md).

### Problem 13: measuring impact without an A/B test

A feature launched in one market only.
Weekly orders per store went from 410 to 468 there, and from 395 to 431 in a comparable market.
What was the effect?

> [!success]- Solution
> The naive before-after change of 58 includes everything else that changed (season, marketing).
> Difference-in-differences subtracts the control market's change: $(468 - 410) - (431 - 395) = 22$ orders per store per week.
> The key assumption is parallel trends: check several pre-launch weeks to see that the markets moved together, and look for anything else that hit only the treated market.
> Synthetic control (a weighted combination of untreated markets) helps when no single market is comparable.
> Taught in [Difference-in-Differences and Synthetic Control](../07-Experimentation-and-Causal-Inference/10-Difference-in-Differences-and-Synthetic-Control.md).

### Problem 14: is retention improving?

Week-8 retention is 0.204 for the January signup cohort and 0.283 for April.
What would you check before claiming the product improved?

> [!success]- Solution
> The curves flatten at different levels, which is the sign of better long-term retention, but cohorts differ in more than product version.
> Check acquisition mix (a spring campaign may bring better-fit users), seasonality (January resolutions churn fast), definition changes (what counts as active), and whether April's curve is fully observed.
> Compare like with like: cohorts by channel, or a holdout of the product change.
> Taught in [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md) and [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md).

### Problem 15: a discount that increases conversion

A 20 percent discount raises conversion from 3.0 to 3.5 percent.
Price is 50 dollars and unit cost 30.
Good idea?

> [!success]- Solution
> Per 100,000 visitors: revenue falls from 150,000 to 140,000 and profit from 60,000 to 35,000, because the margin per unit drops from 20 to 10 dollars.
> To break even on profit the discount would need to lift conversion to 6.0 percent, double the baseline.
> Conversion is the wrong primary metric for a pricing decision; use profit per visitor, and consider long-term effects (reference-price anchoring, attracting deal-seekers).
> Taught in [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md).

### Problem 16: the lift is shrinking

A new homepage showed a 3.5 percent daily lift in its first week, but only 1.1 percent by week 4.
What is happening?

> [!success]- Solution
> A novelty effect: users explore anything new, and the effect decays to its steady state (here about 1 percent).
> The opposite, a primacy effect, starts negative while users relearn a layout and recovers.
> Look at the lift by days since first exposure, or among new users who never saw the old version.
> Estimate the long-run effect from the stable later weeks, and run tests long enough to see the curve settle.
> Taught in [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md).

## Flashcards

#flashcards/ds/int

What four steps structure any product case answer?
?
Clarify the goal and definitions, structure the problem (metric tree or hypotheses), quantify each branch, then decide with risks and next steps.

What is the first step when a metric drops?
?
Check that the drop is real: tracking or logging changes, outages, definition changes, bot filtering.

How do you separate mix shift from rate change?
?
Hold segment rates at their old values and change only the weights to get the mix effect; apply rate changes at the new weights to get the rate effect; the two sum to the total change.

Why does a user-level A/B test mislead in a two-sided marketplace?
?
Treatment and control share supply, so treatment's gain can come at control's expense; use switchback or geo randomization.

What is a sample ratio mismatch and what do you do?
?
The observed split differs significantly from the design split; the groups are not comparable, so find the cause and rerun rather than trust the result.

Why is "carousel clicks" a poor success metric?
?
Clicks on a new surface cannibalize other paths; measure incremental orders or revenue per user in a controlled test.

State Goodhart's law and its fix.
?
When a measure becomes a target it stops being a good measure; pair targets with counter-metrics and prefer outcome metrics.

What assumption does difference-in-differences need?
?
Parallel trends: without treatment, treated and control groups would have changed by the same amount.

How do you detect a novelty effect?
?
Plot the lift by days since first exposure, or analyze new users only; a decaying lift signals novelty.

## Connections

- Before this: [Product Sense and Analytical Case Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md), [Metrics Design](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md), [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) and [Root Cause Analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md).
- More practice: [Experimentation Problem Set](../07-Experimentation-and-Causal-Inference/13-Experimentation-Problem-Set.md) and [Statistics and Probability Interview Questions](02-Statistics-and-Probability-Interview-Questions.md).
- Next: [Take-Home Assignments and Presentations](06-Take-Home-Assignments-and-Presentations.md) and [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) for presenting the answer.
- In The-Quant-Prep: [Estimation and Fermi Problems](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/04-Estimation-and-Fermi-Problems.md).
- Labs: [Data Scientist Career Path: Hypothesis Testing](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing) and [DataCamp projects](../90-Archive/19-Projects/DataCamp-Projects) for small product-style analyses.

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020), especially the chapters on metrics, SRM and interference.
- Croll and Yoskovitz, *Lean Analytics* (O'Reilly, 2013): metrics by business model and stage.
- Minto, *The Pyramid Principle* (Pearson, 2009): structuring the recommendation.
- Angrist and Pischke, *Mostly Harmless Econometrics* (Princeton, 2009): difference-in-differences and natural experiments.
- Nick Singh and Kevin Huo, *Ace the Data Science Interview* (2021): a large bank of product and SQL questions.
