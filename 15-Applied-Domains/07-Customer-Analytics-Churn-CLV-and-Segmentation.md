---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [survival-analysis, classification-metrics, probability-distributions-in-practice]
est_hours: 5
sources: [Fader Hardie and Lee - Counting your customers the easy way - an alternative to the Pareto/NBD model - Marketing Science 2005, Fader and Hardie - How to project customer retention - Journal of Interactive Marketing 2007, Gupta et al - Modeling customer lifetime value - Journal of Service Research 2006, Ascarza - Retention futility - targeting high-risk customers might be ineffective - Journal of Marketing Research 2018, https://www.pymc-marketing.io/en/stable/]
---

# Customer Analytics: Churn, CLV and Segmentation

Customer analytics answers three linked questions: who are my customers (segmentation), who is about to leave (churn), and what is each one worth (customer lifetime value, CLV).
The answers drive budgets for acquisition, retention and service, so the definitions matter as much as the models.

## TL;DR

- **RFM** (recency, frequency, monetary value) is a transparent first segmentation and a strong baseline predictor of future value; recency is usually the single most predictive variable.
- In **contractual** businesses (subscriptions) churn is observed when the contract ends; in **non-contractual** ones (retail, apps) it is never observed and must be defined by an inactivity window, which mislabels some customers either way.
- Churn modeling is a classification or survival problem on features built strictly before a cutoff date; target **who can be saved by an intervention**, not just who is at risk.
- CLV is the discounted sum of expected future margin; for a constant retention rate $r$, margin $m$ per period and discount rate $d$, $\text{CLV} = m(1+d)/(1+d-r)$.
- Cohort retention rates rise over time because the least loyal leave first; a constant-rate CLV built from early retention **underestimates** value.
- Probabilistic models such as **BG/NBD** (purchase counts plus silent dropout) predict future transactions and the probability a customer is still active from just $x$, $t_x$ and $T$.

## Learning objectives

- Build an RFM table and segments in pandas and validate them against future behavior.
- Define churn for contractual and non-contractual settings and quantify the error of an inactivity window.
- Set up a leakage-free churn model with a cutoff date and evaluate it.
- Compute CLV for constant and heterogeneous retention and explain the difference.
- Explain the BG/NBD model, fit it by maximum likelihood and interpret $P(\text{alive})$.
- Turn churn scores into a retention policy with expected-value reasoning and an experiment.

## Core concepts

### The customer base: contractual or not

| Setting | Churn observed? | Purchase timing | Examples | Typical model |
| :--- | :--- | :--- | :--- | :--- |
| Contractual, discrete | Yes, at renewal | Fixed periods | Annual memberships, insurance | Shifted-beta-geometric retention, classification at renewal |
| Contractual, continuous | Yes, any time | Continuous | Phone plans, streaming subscriptions | Survival models, classification |
| Non-contractual, continuous | No | Any time | Retail, e-commerce, apps | BG/NBD or Pareto/NBD, RFM, classification on an inactivity label |
| Non-contractual, discrete | No | Fixed occasions | Event tickets, conferences | BG/BB |

This classification (Fader and Hardie) decides which models are even well posed.

### RFM segmentation

For each customer at a cutoff date:

- **Recency**: time since the last purchase (lower is better).
- **Frequency**: number of purchases (or repeat purchases) in the window.
- **Monetary**: average (or total) spend per purchase.

Score each on 1 to 5, usually by quintiles, and name segments by rules: recent frequent buyers are "champions", frequent buyers who went silent are "at risk", and so on.

> [!warning] Quintiles of a tied variable are arbitrary
> In most businesses over half of customers bought once, so "frequency quintiles" split identical customers into different scores at random.
> Score frequency on fixed bins (1, 2, 3, 4 to 5, 6 or more) and keep quintiles for continuous variables.

RFM is descriptive; validate it by checking that segments differ in **future** behavior.
For richer segmentation on many behavioral features, use clustering ([k-means](../10-Unsupervised-Learning/02-k-Means-and-Variants.md), [Gaussian mixtures](../10-Unsupervised-Learning/05-Gaussian-Mixture-Models-and-EM.md)) on standardized, log-transformed features, and judge segments by whether they are stable, sizable and actionable.

### Defining churn

In a subscription business, churn is a cancellation or non-renewal and the event time is known, which makes it a [survival analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md) problem: customers still subscribed are right-censored, and Kaplan-Meier curves or Cox models describe time to churn.

In a non-contractual business, a customer who stopped buying looks exactly like one between purchases.
The usual operational definition is "no activity in the last $w$ days".

- Short windows label many slow but loyal customers as churned (false churn).
- Long windows detect churn late, after the save opportunity has passed.
- Choose $w$ from the inter-purchase time distribution (for example, the 90th percentile of gaps for active customers) and measure how many "churned" customers come back.

### Churn modeling

```mermaid
flowchart LR
    A[Transactions and events up to cutoff T] --> B[Features: RFM, tenure, trends, support tickets, plan, usage]
    C[Events in T to T plus h] --> D[Label: churned in horizon h]
    B --> E[Model: logistic, GBDT or survival]
    D --> E
    E --> F[Score current customers at the latest cutoff]
    F --> G[Uplift or expected-value targeting]
    G --> H[Retention experiment with holdout]
```

- **Point-in-time features**: everything must be computed from data available at the cutoff; stack several cutoffs to get more training rows.
- **Metrics**: churn is usually a minority class, so use PR AUC, lift in the top decile and calibrated probabilities ([classification metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).
- **Survival framing** predicts *when*, handles censoring and gives a retention curve per customer.

> [!tip] Predicting churn is not the goal; preventing it is
> High-risk customers are often the least responsive to offers (Ascarza 2018).
> Target customers whose churn probability *drops the most* when treated, estimated with [uplift models](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) from a randomized retention campaign.

### Customer lifetime value

CLV is the present value of the future margin a customer will generate:

$$
\text{CLV} = \sum_{t=0}^{\infty} \frac{m_t\, S(t)}{(1+d)^t},
$$

with $m_t$ the margin in period $t$, $S(t)$ the probability of still being a customer and $d$ the discount rate per period.

**Constant retention.**
If $S(t) = r^t$ and margin is a constant $m$ received at the start of each period,

$$
\text{CLV} = m \sum_{t \ge 0} \left(\frac{r}{1+d}\right)^t = \frac{m(1+d)}{1+d-r}.
$$

**Heterogeneous retention.**
Real cohorts mix loyal and fickle customers.
If each customer's churn probability $\theta$ is constant but $\theta \sim \text{Beta}(a, b)$ across customers (the shifted-beta-geometric model, Fader and Hardie 2007), the cohort retention rate in period $t$ is

$$
r_t = \frac{b + t - 1}{a + b + t - 1},
$$

which rises with $t$: survivors are increasingly the loyal ones.
Fitting a constant $r$ to early periods therefore underpredicts long-run survival and CLV.

**Non-contractual CLV.**
Split into expected number of future transactions (BG/NBD or Pareto/NBD) times expected margin per transaction (the gamma-gamma spend model), discounted.

### BG/NBD in one page

The beta-geometric/negative binomial distribution model (Fader, Hardie and Lee 2005) assumes:

- While active, a customer buys as a Poisson process with rate $\lambda$; across customers $\lambda \sim \text{Gamma}(r, \alpha)$.
- After each repeat purchase the customer becomes inactive for good with probability $p$; across customers $p \sim \text{Beta}(a, b)$.

Each customer is summarized by three numbers: $x$ repeat purchases, the time $t_x$ of the last one and the age $T$, all since the first purchase.
The likelihood is closed form, so the four parameters fit by maximum likelihood in seconds, and the model yields:

$$
P(\text{alive} \mid x, t_x, T) = \left[1 + \mathbb{1}_{x>0}\,\frac{a}{b + x - 1}\left(\frac{\alpha + T}{\alpha + t_x}\right)^{r + x}\right]^{-1},
$$

and a closed-form expected number of purchases in the next $t$ periods (involving a Gauss hypergeometric function).
The key insight: a long silence means much more for a frequent buyer than for a rare one, which a fixed inactivity window ignores.
A known quirk: a customer with no repeat purchase is always "alive" in BG/NBD; the Pareto/NBD and MBG/NBD variants differ there.

Not executed here: PyMC-Marketing is not installed in this vault's environment.

```python
from pymc_marketing import clv

model = clv.BetaGeoModel(data=summary_df)  # columns customer_id, frequency, recency, T
model.fit()
p_alive = model.expected_probability_alive()
```

## Worked examples

All numbers below are computed in [code/customer_analytics_churn_clv_and_segmentation.py](code/customer_analytics_churn_clv_and_segmentation.py).
The data are 4,000 simulated customers acquired over 26 weeks who buy according to a BG/NBD process with parameters close to the published CDNOW fit ($r = 0.25$, $\alpha = 4$, $a = 0.8$, $b = 2.5$), observed for a 52-week calibration period and a 26-week holdout.
They make 11,033 transactions; 45 percent make a repeat purchase during calibration.

### Example 1: RFM segments predict future value

Recency is scored by quintile, frequency on fixed bins, and segments are assigned by rules on R and F.

| Segment | Rule | Customers | Bought in next 26 weeks | Share of next-26-week revenue |
| :--- | :--- | :--- | :--- | :--- |
| Champions | R 4 or 5, F 4 or 5 | 553 | 0.56 | 0.57 |
| Recent | R 4 or 5, F 1 to 3 | 1,047 | 0.26 | 0.24 |
| Middle | R 3 | 800 | 0.13 | 0.07 |
| Lapsed | R 1 or 2, F 1 to 3 | 1,563 | 0.11 | 0.12 |
| At risk | R 1 or 2, F 4 or 5 | 37 | 0.03 | 0.00 |

- 14 percent of customers (the champions) bring 57 percent of the next half-year's revenue.
- The "at risk" segment, frequent buyers who went silent, almost never returns (3 percent): for a frequent buyer, silence is strong evidence of dropout.
  A win-back campaign aimed at them should be tested before it is funded.

### Example 2: how an inactivity window mislabels churn

Labeling customers churned at week 52 if they have not bought for $w$ weeks, then checking the next 26 weeks:

| Window $w$ | Labeled churned | Of those, bought again within 26 weeks |
| :--- | :--- | :--- |
| 8 weeks | 0.88 | 0.16 |
| 13 weeks | 0.82 | 0.14 |
| 26 weeks | 0.70 | 0.12 |

- With slow buyers, any window labels most customers as churned, and 12 to 16 percent of them come back.
- Lengthening the window reduces false churn but delays detection; there is no window that is both early and accurate, which is the argument for probabilistic models.

### Example 3: BG/NBD versus heuristics

Maximum likelihood on the calibration summaries recovers $r$ of about 0.254 and $\alpha$ of about 4.08 (truth 0.25 and 4).
The dropout parameters come out as $a$ of about 1.217 and $b$ of about 4.18 versus 0.8 and 2.5; the mean dropout probability $a/(a+b)$, about 0.225, is close to the true 0.242, but the spread of $p$ is harder to pin down from 52 weeks of data.

| Forecast of holdout purchases | Total (actual 1,932) | Per-customer MAE |
| :--- | :--- | :--- |
| BG/NBD conditional expectation | about 1,846 | about 0.521 |
| Past purchase rate times 26 weeks | 3,421 | 0.753 |

- The naive extrapolation assumes everyone who bought is still active and overpredicts by 77 percent; BG/NBD discounts each customer by their probability of having dropped out.
- Two customers aged 42 weeks with 5 repeat purchases each: if the last was at week 40, $P(\text{alive})$ is about 0.842; if at week 12, about 0.026.
- 79 percent of customers make no purchase in the holdout (3,142 of 4,000).
  Ranking customers for that outcome on the same test half: recency alone has AUC 0.746, a logistic regression on log RFM and tenure about 0.734, and BG/NBD expected purchases about 0.763.
  The structural model beats a generic classifier here because the data were generated by its assumptions; on real data, compare both on a time-based holdout.

### Example 4: CLV with constant versus heterogeneous retention

Margin is 100 per period, received at the start of each period, discount rate 10 percent, and 75 percent of customers renew after the first period.

- Constant retention 0.75: $\text{CLV} = 100 \times 1.1 / (1.1 - 0.75) = 314.3$.
- A cohort with churn probability $\theta \sim \text{Beta}(1, 3)$ also has 75 percent first-period retention, but its retention rates climb: 0.750, 0.800, 0.833, 0.857, 0.875.
- After 10 periods 23.1 percent of that cohort remains, against 5.6 percent under the constant-rate assumption.
- Its CLV is 429.5, 37 percent higher than the constant-retention estimate built from the same first-period data.

Using the first year's retention rate forever systematically undervalues a customer base, and so underspends on acquisition.

## Pitfalls

- **Features computed after the cutoff.**
  "Number of support tickets" over the whole history includes the cancellation call; build every feature as of the cutoff date.
- **Random splits for churn models.**
  Customers and time both leak; validate on a later cutoff.
- **Targeting the highest churn risk.**
  They are often unsavable or would have stayed anyway; target by uplift and test with a holdout group.
- **One inactivity window for everyone.**
  It conflates slow buyers with lost ones; use per-customer probabilities ($P(\text{alive})$) or segment-specific windows.
- **Constant retention in CLV.**
  It ignores heterogeneity and undervalues the base; fit a heterogeneous model (sBG) or use observed cohort curves.
- **Revenue instead of margin in CLV.**
  CLV should be in contribution margin, net of cost to serve, returns and discounts.
- **Survivor bias in cohort analysis.**
  Comparing "average customer age" across cohorts mixes retention with acquisition timing; compare cohorts at equal ages.
- **Segments nobody can act on.**
  A segmentation is useful only if each segment gets a different treatment; check that segments are stable across months.

## Flashcards

#flashcards/ds/app

What are the R, F and M in RFM, and which usually predicts future purchases best?
?
Recency (time since last purchase), frequency (number of purchases) and monetary value (spend per purchase); recency is usually the strongest single predictor.

Why is churn hard to define in a non-contractual business?
?
Customers never announce leaving, so a churned customer looks like one between purchases; any inactivity window mislabels slow buyers or detects churn late.

Write CLV for constant retention $r$, margin $m$ per period paid at the start and discount rate $d$.
?
$\text{CLV} = m(1+d)/(1+d-r)$, the sum of $m\,(r/(1+d))^t$ over $t \ge 0$.

Why do cohort retention rates rise over time?
?
Customers differ in churn propensity and the least loyal leave first, so each period's survivors are more loyal on average.

What are the two processes in the BG/NBD model?
?
While active, purchases follow a Poisson process with gamma-distributed rates; after each repeat purchase the customer drops out with a beta-distributed probability.

What three numbers per customer does BG/NBD need?
?
The number of repeat purchases $x$, the time of the last purchase $t_x$ and the customer's age $T$, all measured from the first purchase.

Two customers have been silent for 30 weeks; one bought weekly before, one yearly.
Who is more likely to have churned?
?
The weekly buyer: a long silence is far less likely for a high-rate customer who is still active, so $P(\text{alive})$ is much lower.

Why should retention campaigns target uplift rather than churn risk?
?
The highest-risk customers often do not respond to offers; the value comes from customers whose churn probability falls when treated.

How do you build a leakage-free churn training set?
?
Pick cutoff dates, compute features only from data before each cutoff, label churn in a fixed horizon after it, and validate on a later cutoff.

## Connections

- Before this: [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and [Probability Distributions in Practice](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md).
- Related: [Funnels, Cohorts and Retention Analysis](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md), [Heterogeneous Treatment Effects and Uplift Modeling](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md), [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md) and [k-Means](../10-Unsupervised-Learning/02-k-Means-and-Variants.md) for behavioral segmentation.
- Next: [Marketing Analytics](08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md), where CLV sets how much acquisition is worth, and the [churn prediction case study](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md).
- In The-Quant-Prep: [Poisson processes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/13-Poisson-Processes.md) for the purchase-timing assumptions and [MLE](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) for fitting the model.
- Labs: [telecom churn prediction](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/11_chrun_prediction), [churn EDA notebook](../90-Archive/05-EDA-and-Visualization/Data-Analysis/churn.ipynb) and the [churn dataset](../90-Archive/Legacy/data/churn.csv).

## Further reading

- Fader, Hardie and Lee, "Counting your customers the easy way: an alternative to the Pareto/NBD model", *Marketing Science* 24 (2005): BG/NBD.
- Schmittlein, Morrison and Colombo, "Counting your customers: who are they and what will they do next?", *Management Science* 33 (1987): Pareto/NBD.
- Fader and Hardie, "How to project customer retention", *Journal of Interactive Marketing* 21 (2007): the shifted-beta-geometric model.
- Fader, Hardie and Lee, "RFM and CLV: using iso-value curves for customer base analysis", *Journal of Marketing Research* 42 (2005).
- Gupta et al., "Modeling customer lifetime value", *Journal of Service Research* 9 (2006): a survey of CLV approaches.
- Ascarza, "Retention futility: targeting high-risk customers might be ineffective", *Journal of Marketing Research* 55 (2018).
- Fader, *Customer Centricity* (Wharton Digital Press 2012): the business case for CLV-driven decisions.
- [PyMC-Marketing CLV documentation](https://www.pymc-marketing.io/en/stable/): BG/NBD, Pareto/NBD, sBG and gamma-gamma implementations.
