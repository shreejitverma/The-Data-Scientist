---
type: case-study
level: core
track: [analyst, product, ml]
status: solid
prereqs: [problem-framing-and-success-metrics, classification-metrics, data-leakage, gradient-boosting-xgboost-lightgbm-and-catboost]
est_hours: 4
sources: [Provost and Fawcett - Data Science for Business ch 7 and 11, Verbeke Dejaeger Martens Hur and Baesens - New insights into churn prediction in the telecommunication sector - European Journal of Operational Research 2012, Elkan - The foundations of cost-sensitive learning - IJCAI 2001, https://scikit-learn.org/stable/modules/permutation_importance.html]
---

# Case Study: Churn Prediction

A churn model is worth exactly the retention profit it unlocks.
This case study takes the archive telecom churn table from raw CSV to a costed contact list, and every number below comes from one script.

## TL;DR

- The deliverable is a decision rule ("who gets a retention offer"), so the model is judged by campaign profit, not by AUC alone.
- The audit finds three problems before any modeling: an identifier column, four charge columns that are exact multiples of minutes, and area codes that contradict the states.
- Gradient boosting reaches a cross-validated PR AUC of about 0.845 against about 0.444 for logistic regression, because churn here is driven by thresholds and interactions (heavy daytime use, four or more service calls).
- Contacting customers whose expected saved revenue exceeds the $50 offer cost earns about $19,400 on the 834-customer test set, versus $7,004 for a hand-written rule and a $13,235 loss for contacting everyone.
- The threshold is chosen on out-of-fold training predictions and the test set is read once.

## Problem

A telecom operator wants to cut voluntary churn with a retention offer: a bill credit plus a call from a retention agent.
The marketing team can call a limited list each month and asks: whom should we call?

Framing it as a decision makes the requirements concrete (see [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md)):

| Element | Choice in this case | Why |
| :--- | :--- | :--- |
| Decision | Contact or not, per customer, once per campaign | The model output must become a yes or no |
| Unit | Customer account | Churn and revenue are per account |
| Label | `Churn?` is `True.` | Provided by the dataset; in production define the window explicitly |
| Offer cost $c$ | $50 per contacted customer | Credit plus agent time |
| Save rate $s$ | 30 percent of contacted would-be churners stay | The least certain number; varied in the results |
| Value of a save | 12 months of the customer's current bill | A simple customer-lifetime-value proxy |
| Primary metric | Expected campaign profit on held-out customers | Matches the decision |
| Diagnostic metrics | ROC AUC, PR AUC, Brier score | Ranking quality and probability quality |

The expected profit of contacting customer $i$ with churn probability $p_i$ and monthly bill $m_i$ is

$$
\mathbb{E}[\text{profit}_i] = p_i \cdot s \cdot 12\, m_i - c ,
$$

so contact when $p_i > c / (s \cdot 12\, m_i)$.
At the average bill of $59.45 the break-even probability is $50 / (0.3 \times 12 \times 59.45) = 0.234$, but it is lower for big spenders and higher for small ones.
This is the per-customer version of the cost-optimal threshold derived in [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).

> [!tip] Intuition
> A churn score alone does not tell you whom to call.
> A 30 percent churn risk on a $90 bill is worth a call; the same risk on a $30 bill is not.

## Data

The table is [90-Archive/Legacy/data/churn.csv](../90-Archive/Legacy/data/churn.csv): 3,333 customers, 21 columns, 483 churners (14.5 percent).
Columns cover account length, international and voicemail plans, minutes, calls and charges for four time bands, and customer-service calls.

### Audit before modeling

The first pass looks for structural problems, following the [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md):

- No missing values and no duplicate rows.
- `Phone` is unique per row: an identifier, never a feature.
- Each `Charge` column is a fixed tariff times the matching `Mins` column: day charge per minute has median 0.170 and standard deviation 0.00003, and the evening, night and international bands behave the same way (0.085, 0.045, 0.270).
  The charge columns are redundant with minutes and are dropped as features, but their sum is kept as the monthly bill $m_i$ for the value model.
- `Area Code` takes three values (408, 415 and 510, all California codes), yet each code appears with all 51 states.
  Geography in this table is unreliable, which is common in anonymized or synthetic extracts, so `State` and `Area Code` are dropped.

> [!warning] Audit findings are results
> Dropping a column is a decision someone downstream needs to know about.
> Write each one into the project log with the evidence, as above.

### What drives churn

| Segment | Churn rate | Comparison |
| :--- | :--- | :--- |
| International plan: yes | 42.4 percent | 11.5 percent without |
| Four or more service calls | 51.7 percent | 11.3 percent with three or fewer |
| Voicemail plan: yes | 8.7 percent | 16.7 percent without |
| Top decile of monthly bill (from $73.01) | 63.0 percent | 9.1 percent for the other nine deciles |

The pattern is not linear.
Churn is flat across the bottom nine bill deciles and then jumps; it is flat from zero to three service calls and then jumps.
That shape tells you before any modeling that a linear model on raw features will underfit and that trees, or engineered threshold features, will help.

## Approach

```mermaid
flowchart LR
    A[Raw CSV] --> B[Audit: ids, redundancy, geography]
    B --> C[Stratified 75/25 split]
    C --> D[5-fold CV on train: compare models]
    D --> E[Out-of-fold probabilities]
    E --> F[Choose decision rule by profit]
    F --> G[Refit on all train]
    G --> H[Read test once: profit, AUC]
    H --> I[Sensitivity and importance]
```

1. **Split.** Hold out 25 percent (834 customers, 121 churners), stratified by the label, and do not look at it until the end.
2. **Features.** Thirteen raw features: account length, the two plan flags, voicemail messages, minutes and calls for four bands, and service calls.
   A second set adds two engineered features for the linear model: the monthly bill and a flag for four or more service calls.
3. **Compare models with 5-fold stratified CV on the training set:** a prior-only dummy, logistic regression on raw features, logistic regression with the two engineered features, and scikit-learn's `HistGradientBoostingClassifier` (learning rate 0.05, 200 iterations).
   Scaling sits inside the pipeline, so no fold sees statistics from another (see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
4. **Choose the decision rule on out-of-fold predictions,** never on the test set.
5. **Refit on the full training set, score the test set once,** and compare strategies by profit.
6. **Check robustness:** vary the save rate and compute permutation importance on the test set.

> [!example] In code
> Every number in this note is printed and asserted by [code/case_study_churn_prediction.py](code/case_study_churn_prediction.py).

## Results

### Model comparison (5-fold CV on the training set)

| Model | ROC AUC | PR AUC | Brier |
| :--- | :--- | :--- | :--- |
| Dummy (prior) | 0.498 | 0.144 | 0.1239 |
| Logistic regression | about 0.806 | about 0.444 | about 0.1010 |
| Logistic regression + 2 engineered features | about 0.845 | about 0.458 | about 0.0994 |
| Gradient boosting | about 0.905 | about 0.845 | about 0.0435 |

The engineered features help the linear model only a little, because one threshold flag per variable cannot express interactions such as "heavy day use without an international plan".
Gradient boosting nearly doubles PR AUC and cuts the Brier score by more than half: it ranks better and its probabilities are better.
PR AUC is the headline ranking metric here because positives are 14.5 percent of the data and the campaign acts on the top of the list.

### The decision rule

On out-of-fold training predictions, the single global threshold that maximizes profit is about 0.14, well below the 0.234 break-even at the average bill.
The reason is visible in the EDA: churners skew toward the highest bills, so a save is worth more than the average customer suggests.
The per-customer rule $p_i \cdot s \cdot 12\, m_i > c$ captures this directly and needs no tuning at all.

### Test set, read once

The refit model scores ROC AUC about 0.956 and PR AUC about 0.924 on the 834 held-out customers, above the CV estimates.
The ROC AUC gap of about 0.051 is about 3 times the 0.016 split-to-split standard deviation measured for the logistic model in [the project checklist](01-End-to-End-Project-Checklist.md), so this test split is probably a favorable draw.
Plan with the CV numbers, and read the test-set profits below as somewhat optimistic.

| Strategy | Contacted | Churners reached | Campaign profit |
| :--- | :--- | :--- | :--- |
| Contact nobody | 0 | 0 | $0 |
| Contact everybody | 834 | 121 | -$13,235 |
| Rule: international plan or 4+ service calls | 146 | 69 | $7,004 |
| Model, threshold 0.5 | about 110 | about 102 | about $18,700 |
| Model, OOF-tuned threshold (about 0.14) | about 135 | about 109 | about $19,100 |
| Model, per-customer expected-value rule | about 125 | about 108 | about $19,400 |

- A blanket offer loses money: 713 of the 834 offers go to customers who were staying anyway.
- The hand-written rule is profitable, but it misses 52 of the 121 churners and spends 77 of its 146 offers on non-churners.
- The model nearly triples the rule's profit.
- The three model-based rules differ by less than 5 percent, because this model is sharp: most customers sit near 0 or near 1, so few fall in the band where the threshold matters.
  With a weaker model the threshold choice moves profit far more.

### Sensitivity to the save rate

| Save rate | Contacted | Profit |
| :--- | :--- | :--- |
| 0.15 | about 116 | about $6,700 |
| 0.30 | about 125 | about $19,400 |
| 0.50 | about 135 | about $36,300 |

The recommendation (run the campaign with the model) holds across the plausible range, and the contact list barely changes.
What changes is the business case, which is why the save rate should be measured with a holdout group in the first campaign: randomly withhold the offer from some flagged customers and compare their churn with the contacted group.
That turns the assumption into an estimate; see [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).

### What the model relies on

Permutation importance on the test set, measured as the drop in PR AUC when a feature is shuffled:

| Feature | Drop in PR AUC |
| :--- | :--- |
| Day minutes | about 0.457 |
| International plan | about 0.303 |
| Customer-service calls | about 0.267 |
| International calls | about 0.138 |
| Voicemail plan | about 0.135 |

These match the EDA and suggest actions beyond the offer: heavy day users may be on the wrong price plan, and four or more service calls signal an unresolved problem that support could escalate.
Importance is not causation; see [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) for why correlated features share credit unpredictably.

## Lessons

- **Start from the decision and its economics.** The cost model turned a vague "predict churn" into a ranking problem with a profit metric and a threshold rule.
- **Audit before modeling.** Six of 21 columns were redundant or unreliable (four charge columns, `State` and `Area Code`), and one was an identifier; each would have produced a misleading model or a misleading importance plot.
- **Let the EDA shape suggest the model family.** Step-shaped churn rates said "trees" before any fitting.
- **Tune the decision rule on out-of-fold predictions.** The test set stays a one-time read, so the reported profit is honest.
- **Report the business result next to the uncertainty that drives it.** The save rate is a guess until a holdout measures it; the sensitivity table makes that visible.
- **This dataset is a single snapshot.** A production churn model needs a point-in-time feature table (features as of the scoring date, label from the following window), or it leaks the future; churn is also naturally a survival problem, see [Survival Analysis](../06-Statistics-for-Data-Science/12-Survival-Analysis.md).

> [!question]- Check yourself
> The marketing team can call only 60 customers this month: what do you change?
> Rank customers by expected profit $p_i \cdot s \cdot 12\, m_i - c$ and call the top 60; capacity replaces the threshold, and precision in the top 60 becomes the metric to watch.

## Flashcards

#flashcards/ds/proj

When should a churn model contact a customer, given churn probability p, save rate s, monthly bill m and offer cost c?
?
When the expected saved revenue exceeds the cost: $p \cdot s \cdot 12m > c$, so the threshold $c/(12 s m)$ is lower for high-value customers.

Why were the four Charge columns dropped as features in the churn case study?
?
Each is a fixed tariff times the matching minutes column, so they add no information and split importance between duplicate features.
Their sum was kept as the monthly bill for the value model.

What did the area-code audit reveal?
?
Three California area codes each appear with all 51 states, so the geography columns are unreliable and were dropped.

Why did gradient boosting nearly double the PR AUC of logistic regression on this data?
?
Churn depends on thresholds and interactions (top-decile bills, four or more service calls, international plan), which trees capture and a linear model on raw features cannot.

Why is the profit-optimal global threshold (about 0.14) below the break-even probability at the average bill (0.234)?
?
Churners skew toward high bills, so the value of a save among likely churners is above average and a lower probability already pays for the offer.

Why can contacting everyone lose money even when churn is costly?
?
Most offers go to customers who would have stayed: here 713 of 834 offers are wasted and the campaign loses $13,235.

How do you turn the assumed save rate into a measured one?
?
Randomly withhold the offer from part of the flagged list and compare churn between contacted and withheld customers.

Where should the decision threshold be tuned, and why?
?
On out-of-fold predictions from the training set, so the test set stays an unbiased one-time estimate of profit.

## Connections

- Before this: [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- Methods used: [Exploratory Data Analysis Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md), [Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md), [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) and [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md).
- Next: [Customer Analytics: Churn, CLV and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) for churn definitions and lifetime value, and [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md) for keeping the model alive.
- In The-Quant-Prep: [Expected Value and Betting Decisions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/11-Risk-and-Trading/02-Expected-Value-and-Betting-Decisions.md) frames the same act-when-expected-value-is-positive rule for trading.
- Labs: [the churn table](../90-Archive/Legacy/data/churn.csv), [a churn EDA notebook](../90-Archive/05-EDA-and-Visualization/Data-Analysis) and [a neural-network churn model](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/11_chrun_prediction).

## Further reading

- Provost and Fawcett, *Data Science for Business* (2013), chapters 7 and 11: expected-value framing for targeting decisions, with a churn example.
- Verbeke, Dejaeger, Martens, Hur and Baesens, "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach", *European Journal of Operational Research* (2012): evaluating churn models by profit.
- Elkan, "The foundations of cost-sensitive learning", IJCAI (2001): the threshold rule behind the per-customer decision.
- Ascarza, "Retention futility: Targeting high-risk customers might be ineffective", *Journal of Marketing Research* (2018): why targeting should use the treatment effect of the offer, not just churn risk.
- [scikit-learn user guide: permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
