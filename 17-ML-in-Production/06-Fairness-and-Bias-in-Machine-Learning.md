---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [classification-metrics, probability-calibration, ethics-privacy-and-responsible-data-science]
est_hours: 4
sources: [Barocas Hardt and Narayanan - Fairness and Machine Learning - MIT Press 2023, Hardt Price and Srebro - Equality of Opportunity in Supervised Learning - NeurIPS 2016, Chouldechova - Fair prediction with disparate impact - Big Data 2017, Kleinberg Mullainathan and Raghavan - Inherent Trade-Offs in the Fair Determination of Risk Scores - ITCS 2017, Kamiran and Calders - Data preprocessing techniques for classification without discrimination - KAIS 2012, Suresh and Guttag - A Framework for Understanding Sources of Harm throughout the ML Life Cycle - EAAMO 2021, https://fairlearn.org/]
---

# Fairness and Bias in Machine Learning

A model that is accurate on average can still treat groups of people very differently.
Fairness work makes those differences visible with numbers, decides which differences are unacceptable, and changes the data, the model or the decision rule to reduce them.

## TL;DR

- Bias enters at every stage: historical bias in the world, representation and measurement bias in the data, aggregation and evaluation bias in modeling, and deployment bias in how outputs are used (Suresh and Guttag, 2021).
- Group fairness criteria compare rates across groups: **demographic parity** (equal selection rates), **equalized odds** (equal true and false positive rates), **equal opportunity** (equal true positive rates), and **calibration within groups** (a score of 0.7 means 70 percent in every group).
- Dropping the protected attribute does not help when proxies remain: an "unaware" lending model learned a negative weight on a neighborhood proxy and approved group B at about 0.74 times group A's rate, below the four-fifths line.
- When base rates differ, calibration within groups and equal error rates cannot both hold (Kleinberg et al., 2017; Chouldechova, 2017): a calibrated model here had true positive rates of about 0.79 and 0.43 for the two groups.
- Mitigation happens before training (reweighing cut the parity gap from about 0.15 to about 0.04), during training (fairness constraints), or after (group thresholds equalized TPR at about 0.71 for about a point of accuracy); each choice encodes a value judgment that stakeholders, not the data scientist alone, must own.

## Learning objectives

- Trace where bias enters an ML system and name the stage for a given example.
- Compute demographic parity, disparate impact, equalized odds, equal opportunity, predictive parity and calibration within groups from predictions.
- Explain the impossibility results and derive Chouldechova's identity.
- Explain why fairness through unawareness fails.
- Apply and compare pre-processing, in-processing and post-processing mitigations.
- Write a fairness section of a model review: groups, metrics, findings, decision and residual risk.

## Core concepts

### Where bias comes from

Suresh and Guttag (2021) give a life-cycle map of harms:

| Source | What happens | Example |
| :--- | :--- | :--- |
| Historical bias | The world itself is unequal, and accurate data reflect it | Past lending discrimination lowers recorded wealth in some neighborhoods |
| Representation bias | Some groups are under-sampled | A face dataset with few darker-skinned faces |
| Measurement bias | Features or labels measure the construct worse for some groups | Thin credit files make scores noisier; arrests used as a proxy for crime |
| Aggregation bias | One model for groups whose relationships differ | A diabetes marker whose meaning differs by ethnicity |
| Evaluation bias | Benchmarks do not represent the deployment population | Reporting only the overall AUC |
| Deployment bias | The system is used differently from its design | A risk score used to set sentences rather than to offer support |

A widely cited case: Obermeyer et al. (2019) found that a commercial algorithm used health-care **cost** as the label for health **need**; because less was spent on equally sick Black patients, the algorithm under-referred them.
The label, not the model class, was the bias.

### Group fairness criteria

Let $A$ be the group, $Y$ the true outcome, $\hat Y$ the decision and $S$ the score.

| Criterion | Condition | Metric to report | Intuition |
| :--- | :--- | :--- | :--- |
| Demographic parity (independence) | $\hat Y \perp A$ | Selection rate per group; difference or ratio | Same share of each group is approved |
| Disparate impact ratio | $P(\hat Y=1 \mid A=b) / P(\hat Y=1 \mid A=a)$ | Ratio; under 0.8 flags adverse impact | The "four-fifths rule" from US employment guidelines |
| Equalized odds (separation) | $\hat Y \perp A \mid Y$ | TPR and FPR per group | Qualified people are treated alike, and so are unqualified people |
| Equal opportunity | Equal TPR only | TPR per group | Qualified people have the same chance of approval |
| Predictive parity | Equal PPV | Precision per group | An approval means the same thing in every group |
| Calibration within groups (sufficiency) | $P(Y=1 \mid S=s, A) = s$ | Reliability curve per group | A score means the same probability in every group |

> [!tip] Intuition
> Demographic parity looks at decisions alone; equalized odds looks at decisions given the truth; calibration looks at the truth given the score.
> Each answers a different question about what "treating people alike" means.

Barocas, Hardt and Narayanan group these into **independence**, **separation** and **sufficiency**, and show that any two are incompatible when base rates differ, apart from degenerate predictors.
Independence and separation can both hold only if the predictor is uninformative about the outcome.
Separation and sufficiency can both hold with a perfect predictor, which still violates independence because its decisions inherit the different base rates.
Independence and sufficiency cannot both hold at all.

Individual fairness (similar people get similar outcomes, Dwork et al., 2012) and counterfactual fairness (the decision would not change had the person's group been different) are alternatives that need a similarity metric or a causal model, both hard to justify in practice.

### The impossibility results

For each group, with prevalence $p = P(Y=1)$, the confusion-matrix identities give Chouldechova's (2017) relation:

$$
\text{FPR} = \frac{p}{1-p} \cdot \frac{1-\text{PPV}}{\text{PPV}} \cdot \text{TPR} .
$$

If two groups have different prevalence $p$ and the score has equal PPV in both (predictive parity), then FPR and TPR cannot both be equal.
Kleinberg, Mullainathan and Raghavan (2017) prove the score version: calibration within groups and balance of the average score for positives and for negatives cannot hold together unless base rates are equal or prediction is perfect.

This is arithmetic, not a modeling failure.
It forces a choice: which error matters more in this decision, and for whom?

```mermaid
flowchart TD
    A[What does the decision do?] --> B{Scores read as probabilities by downstream users?}
    B -- yes --> C[Require calibration within groups; report error-rate gaps]
    B -- no --> D{Is a false negative the main harm, a missed opportunity?}
    D -- yes --> E[Equal opportunity: equal TPR]
    D -- no --> F{Are both error types harmful?}
    F -- yes --> G[Equalized odds]
    F -- no --> H{Is the goal equal access regardless of labels, and are labels themselves biased?}
    H -- yes --> I[Demographic parity]
    H -- no --> J[Discuss with stakeholders and legal; document the trade-off]
```

### Fairness through unawareness fails

Dropping the protected attribute from the features ("unawareness") does not remove its influence when other features correlate with it: postcode, first name, school, purchase history.
The model reconstructs the group from proxies whenever doing so improves the loss.
Worse, you can no longer measure the disparity if you never collect the attribute.
The usual practice is the opposite: keep the attribute out of the model where law or policy requires, but keep it in the evaluation data so disparities can be measured.

### Mitigation

| Stage | Method | Idea | Trade-off |
| :--- | :--- | :--- | :--- |
| Pre-processing | Reweighing (Kamiran and Calders, 2012) | Weight each (group, label) cell by $P(A)P(Y)/P(A, Y)$ so group and label look independent in training | Simple and model-agnostic; targets demographic parity only |
| Pre-processing | Better data and labels | Collect more data for under-represented groups, fix the label definition | Often the most effective; slow and costly |
| In-processing | Constrained optimization (Agarwal et al., 2018, exponentiated gradient) | Minimize loss subject to a fairness constraint | Directly targets a criterion; needs a library and the attribute at training |
| Post-processing | Group-specific thresholds (Hardt, Price and Srebro, 2016) | Choose a threshold per group to equalize TPR (randomized thresholds to equalize both TPR and FPR) | Easy and transparent; uses the attribute at decision time, which some laws forbid |

The fairlearn library implements metrics (`MetricFrame`) and mitigations (`ExponentiatedGradient`, `ThresholdOptimizer`).
Not executed here (fairlearn is not installed in this environment):

```python
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds

mf = MetricFrame(
    metrics={"selection": selection_rate, "tpr": true_positive_rate},
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=group_test,
)
mf.by_group, mf.difference()

mitigator = ExponentiatedGradient(LogisticRegression(), constraints=EqualizedOdds())
mitigator.fit(X_train, y_train, sensitive_features=group_train)
```

### Fairness in the model life cycle

1. **Framing**: who is affected, which groups, which harms, which criterion, and whether ML should make this decision at all.
2. **Data**: coverage per group, label quality per group, proxies.
3. **Evaluation**: every metric reported per group with intervals; small groups need bootstrap intervals.
4. **Decision**: thresholds and mitigations chosen with stakeholders and legal review, and written down.
5. **Documentation**: a model card (Mitchell et al., 2019) with intended use, groups evaluated and known limitations; see [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).
6. **Monitoring**: per-group metrics in production, since drift can differ by group ([Monitoring, Drift and Retraining](05-Monitoring-Drift-and-Retraining.md)).

## Worked examples

All numbers below are computed in [code/fairness_and_bias_in_machine_learning.py](code/fairness_and_bias_in_machine_learning.py).
The synthetic lending data have 60,000 applicants, 30 percent in group B; true creditworthiness has the same distribution in both groups, but group B has a lower historical repayment rate (base rates 0.570 for A and 0.387 for B in the test half) and a noisier credit score (thin files).
A neighborhood feature correlates with group membership.
A positive label means the applicant repays; a positive decision means approve.

### Example 1: an "unaware" model

A logistic regression on credit score and neighborhood, without the group attribute, approving at $p \ge 0.5$:

| Group | Base rate | Selection rate | TPR | FPR | PPV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | 0.570 | about 0.57 | about 0.75 | about 0.34 | about 0.74 |
| B | 0.387 | about 0.43 | about 0.62 | about 0.30 | about 0.56 |

- Demographic parity difference about 0.15; disparate impact ratio about 0.74, below the 0.8 line.
- Equalized odds gaps: TPR about 0.13, FPR about 0.04.
- The neighborhood feature has a negative coefficient: the model uses it partly as a stand-in for group.

### Example 2: calibrated, yet unequal error rates

A group-aware model (score, group and their interaction) is calibrated within each group: in every score bin, mean predicted probability and observed repayment rate differ by less than 0.03 in either group.

| Group | TPR | FPR | PPV |
| :--- | ---: | ---: | ---: |
| A | about 0.79 | about 0.39 | about 0.73 |
| B | about 0.43 | about 0.16 | about 0.63 |

Qualified applicants in group B are approved about 43 percent of the time against about 79 percent in group A.
Two causes stack: the lower base rate, and the noisier score, which squeezes group B's calibrated probabilities toward the middle so fewer clear the 0.5 bar.
Chouldechova's identity reproduces each group's FPR exactly from its prevalence, PPV and TPR (about 0.39 and 0.16).

### Example 3: post-processing for equal opportunity

Keep the same scores, and choose a threshold per group so both groups reach the same TPR:

| | Threshold A | Threshold B | TPR A | TPR B | FPR A | FPR B | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single threshold | 0.500 | 0.500 | about 0.79 | about 0.43 | about 0.39 | about 0.16 | about 0.70 |
| Equal opportunity | about 0.57 | about 0.36 | about 0.71 | about 0.71 | about 0.29 | about 0.39 | about 0.69 |

Equal TPR costs about a point of accuracy and flips the FPR gap: group B now has the higher false positive rate.
Equalized odds would need randomized thresholds to equalize both rates (Hardt et al., 2016).
Whether this is the right trade is a policy decision, and in some jurisdictions group-specific thresholds are not lawful at all.

### Example 4: reweighing before training

Reweighing assigns each (group, label) cell the weight $P(A)P(Y)/P(A,Y)$: 1.127 and 0.904 for group A's negatives and positives, 0.790 and 1.333 for group B's.

| Model | Selection A | Selection B | Parity difference | Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Plain (score and neighborhood) | about 0.57 | about 0.43 | about 0.15 | about 0.70 |
| Reweighed | about 0.54 | about 0.50 | about 0.04 | about 0.69 |

The parity gap shrinks by about three quarters for less than a point of accuracy, without using the group at decision time.

## Pitfalls

- **Reporting one fairness number.**
  Different criteria disagree by construction; report selection rates, TPR, FPR, PPV and calibration per group, then explain which one the decision prioritizes.
- **Unawareness as a fix.**
  Removing the attribute while keeping proxies leaves the disparity and removes your ability to measure it.
- **Ignoring label bias.**
  If the label itself is biased (cost for need, arrests for crime), every criterion computed against it inherits the bias; question the label first.
- **No intervals on small groups.**
  A gap of 5 points on a group of 200 is mostly noise; bootstrap the per-group metrics.
- **Treating fairness as a final-step patch.**
  Post-processing cannot fix missing data or a wrong label; most of the leverage is in framing and data.
- **Choosing a criterion alone.**
  The choice encodes values and has legal consequences; involve domain owners, legal and affected stakeholders, and document it.
- **Forgetting intersections.**
  A model fair for each of two attributes can be unfair for their intersection; check the combinations that matter.
- **Not monitoring after launch.**
  Population and drift differ by group; per-group metrics belong on the production dashboard.

## Flashcards

#flashcards/ds/ops

Define demographic parity, equalized odds and equal opportunity.
?
Demographic parity: equal selection rates across groups.
Equalized odds: equal TPR and equal FPR across groups.
Equal opportunity: equal TPR only.

What is the four-fifths rule?
?
A selection-rate ratio below 0.8 between a group and the most-selected group is treated as evidence of adverse impact under US employment guidelines.

What does calibration within groups require?
?
Among people of any group who receive score $s$, the fraction with a positive outcome is $s$; a score means the same thing for everyone.

State the impossibility result in one sentence.
?
When base rates differ and prediction is imperfect, a score cannot be calibrated within groups and also have equal false positive and false negative rates across groups.

Write Chouldechova's identity.
?
$\text{FPR} = \frac{p}{1-p} \cdot \frac{1-\text{PPV}}{\text{PPV}} \cdot \text{TPR}$, so with different prevalence $p$, equal PPV forces unequal FPR or TPR.

Why does fairness through unawareness fail?
?
Other features act as proxies for the removed attribute, so the model reconstructs it, and you lose the ability to measure the disparity.

How does reweighing work?
?
Each training row in cell (group $a$, label $y$) gets weight $P(A=a)P(Y=y)/P(A=a, Y=y)$, making group and label independent in the weighted training data.

What is the trade-off of group-specific thresholds?
?
They equalize a chosen error rate exactly and transparently, but cost some accuracy, can shift other gaps, and use the protected attribute at decision time, which may be unlawful.

Give an example of measurement bias in a label.
?
Using health-care cost as the label for health need, when less is spent on equally sick patients of one group (Obermeyer et al., 2019).

## Connections

- Before this: [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) and [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).
- Next: [Privacy-Preserving Data Science](07-Privacy-Preserving-Data-Science.md).
- Related: [Testing ML Systems](04-Testing-ML-Systems.md) (invariance tests as fairness probes), [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) (counterfactual fairness needs a causal model), and [Model Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md) (finding proxies).
- In The-Distinguished-Engineer: [AI Safety, Guardrails and Governance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_07_AI_Safety_Guardrails_and_Governance.md) for audit trails and governance controls on AI systems.
- Interview practice: [Machine Learning Interview Questions](../18-Interview-Playbook/03-Machine-Learning-Interview-Questions.md).

## Further reading

- Barocas, Hardt and Narayanan, *Fairness and Machine Learning: Limitations and Opportunities* (MIT Press, 2023), free at [fairmlbook.org](https://fairmlbook.org/).
- Hardt, Price and Srebro, "Equality of Opportunity in Supervised Learning", NeurIPS 2016.
- Chouldechova, "Fair prediction with disparate impact: A study of bias in recidivism prediction instruments", *Big Data* 5(2), 2017.
- Kleinberg, Mullainathan and Raghavan, "Inherent Trade-Offs in the Fair Determination of Risk Scores", ITCS 2017.
- Kamiran and Calders, "Data preprocessing techniques for classification without discrimination", *Knowledge and Information Systems* 33, 2012.
- Suresh and Guttag, "A Framework for Understanding Sources of Harm throughout the Machine Learning Life Cycle", EAAMO 2021.
- Obermeyer, Powers, Vogeli and Mullainathan, "Dissecting racial bias in an algorithm used to manage the health of populations", *Science* 366, 2019.
- Agarwal, Beygelzimer, Dudik, Langford and Wallach, "A Reductions Approach to Fair Classification", ICML 2018.
- Mitchell et al., "Model Cards for Model Reporting", FAT* 2019.
- [Fairlearn documentation](https://fairlearn.org/) and the [Uniform Guidelines on Employee Selection Procedures, 29 CFR 1607](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607) for the four-fifths rule.
