---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [problem-framing-and-success-metrics, data-leakage, data-storytelling-and-communicating-results]
est_hours: 3
sources: [Minto - The Pyramid Principle - Pearson 2009, Knaflic - Storytelling with Data - Wiley 2015, Huyen - Introduction to Machine Learning Interviews - 2021, Wilson et al - Good enough practices in scientific computing - PLOS Comp Bio 2017, Kaufman et al - Leakage in Data Mining - ACM TKDD 2012]
---

# Take-Home Assignments and Presentations

A take-home gives you a dataset and a question, and a few hours or days to answer it; usually you then present the work to a panel.
It is the closest an interview gets to the real job, and it is graded the way the job is: on judgment, rigor and clarity, much more than on model accuracy.

## TL;DR

- Graders reward a clear question, honest data handling, a sensible baseline and a crisp recommendation; they penalize leakage, unexplained complexity and a notebook dump.
- Expect planted traps: in the miniature take-home here, an exit-survey column leaks the label (AUC 0.949 on its own), and a boosted model that uses it scores about 0.97 against about 0.73 for an honest logistic baseline.
- Run a baseline ladder (prior, simple model, complex model); here the simple logistic regression beat default gradient boosting (about 0.73 versus about 0.67), and saying so is a strength.
- Budget time like a project: for an 8-hour assignment, about 0.8 hours scoping, 2.0 on data checks and EDA, 2.4 on modeling, 2.4 on the write-up and 0.4 on a final reproducibility check.
- Lead the deliverable with the answer (pyramid principle), keep the main document short, put detail in an appendix, and state limitations and next steps.

## Learning objectives

- Scope a take-home: restate the question, the decision it supports, and the success criteria.
- Plan and timebox the work so the communication gets the time it needs.
- Detect common traps (leakage, duplicates, wrong splits, imbalance) and handle them visibly.
- Structure the deliverable and the presentation around a recommendation.
- Anticipate what graders look for and the follow-up questions in the review.

## Core concepts

### What graders look for

Companies differ, but rubrics converge on the same dimensions.
The weights below are an illustrative assumption used in the worked example, not a published standard.

| Dimension | Strong signal | Weak signal | Illustrative weight |
| :--- | :--- | :--- | ---: |
| Problem framing | Restates the business question, the decision and the metric; states assumptions | Jumps to modeling; optimizes the wrong target | 0.20 |
| Data handling and validity | Checks types, missing values, duplicates, leakage, split design | Uses columns blindly; random split on temporal data | 0.25 |
| Modeling and evaluation | Baseline first, appropriate metric, honest validation, error analysis | Many models, one metric, no baseline, test-set tuning | 0.20 |
| Communication | Answer first, few clear charts, limitations, next steps | 40-page notebook, unlabeled plots, no conclusion | 0.25 |
| Code quality and reproducibility | Runs end to end, seeded, readable, requirements listed | Hidden state, hard-coded paths, cannot rerun | 0.10 |

> [!tip] Intuition
> The grader is asking "would I trust this person's analysis next quarter, without supervision?"
> Every choice in the deliverable is evidence for or against that.

### Scoping

Spend the first 10 percent of the time on scoping, before writing code:

1. **Restate the question** in one sentence, and the decision it will inform ("which customers should the retention team call each week").
2. **Define success**: the metric that matches the decision, and a baseline to beat ([Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md)).
3. **List assumptions** you will make where the prompt is silent, and ask the recruiter one or two clarifying questions if allowed.
4. **Decide the deliverable**: a short report, a slide deck, a notebook, or a small package; follow the prompt exactly.
5. **Respect the time limit**: overshooting by days signals poor prioritization, and some companies ask you to report hours spent.

### Working the problem

```mermaid
flowchart LR
    A[Scope: question, decision, metric] --> B[Data checks: schema, nulls, duplicates, leakage]
    B --> C[EDA tied to the question]
    C --> D[Baseline ladder]
    D --> E[Error analysis and segments]
    E --> F[Recommendation and limits]
    F --> G[Reproducibility check]
```

- **Data checks first.**
  Profile every column, check keys and duplicates, look at the time range, and ask of each feature: "would this be known at prediction time?" ([Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).
  Take-home datasets often contain a planted leak or a duplicated block; finding it is part of the test.
- **EDA tied to the question.**
  Five charts that bear on the decision beat thirty generic histograms ([Exploratory Data Analysis Workflow](../05-EDA-and-Visualization/01-Exploratory-Data-Analysis-Workflow.md)).
- **Baseline ladder.**
  A dummy predictor, a simple interpretable model, then one stronger model; report all three, so the reader sees what complexity buys.
- **Honest validation.**
  The right split for the data (grouped or temporal), the metric chosen in scoping, tuning on validation only, the test set used once ([Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).
- **Error analysis.**
  Where does the model fail, for which segments, and what would fix it.
- **Turn the model into a decision.**
  A threshold from costs or capacity, the expected impact in business units ([Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).
- **Reproducibility.**
  Restart and run all, pin requirements, set seeds, and include a one-line command that rebuilds every number ([From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md)).

For analytics and product take-homes the same flow applies with a different core: a metric investigation or an experiment readout instead of a model, with [Root Cause Analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md) or [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) as the method.

### Structuring the deliverable

Use the pyramid principle (Minto): the answer first, then the supporting arguments, then the evidence.

1. **Executive summary** (half a page): the question, the answer, the expected impact, the main caveat.
2. **Approach** (a few bullets): data, method, validation.
3. **Findings**: three to five, each with one chart and a takeaway title that states the point ("Customers who contact support often churn far more than average").
4. **Recommendation and impact**: what to do, for whom, how much it is worth, how to test it.
5. **Limitations and next steps**: data gaps, assumptions, what you would do with more time.
6. **Appendix**: detail, extra charts, model diagnostics, the reproducibility command.

[Data Storytelling and Communicating Results](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) and [Principles of Effective Visualization](../05-EDA-and-Visualization/04-Principles-of-Effective-Visualization.md) cover the craft.

### Presenting

- **Time**: plan for about half the slot; the rest is questions.
- **Open with the answer**, then the two or three findings that support it.
- **Know your weak spots** and raise them yourself: the leak you removed, the assumption that drives the result, the segment where the model fails.
- **Expect these follow-ups**: why this metric, why this split, what if the base rate changes, how would you deploy and monitor it, what would you do with another week, how would you A/B test the recommendation.
- **Answer "I don't know, but here is how I would find out"** rather than guessing.

## Worked examples

All numbers below are computed in [code/take_home_assignments_and_presentations.py](code/take_home_assignments_and_presentations.py).

### Example 1: a planted leak and a baseline ladder

A synthetic subscription dataset of 12,000 customers (11.4 percent churned) has tenure, monthly fee, logins in the last 30 days, support tickets in the last 90 days, and `exit_survey_sent`.
The survey is sent almost only to customers who have already cancelled, so it is recorded after the outcome.

| Model | Features | Test AUC |
| :--- | :--- | ---: |
| Dummy (predicts the prior) | none | 0.5000 |
| Logistic regression, standardized | 4 honest features | about 0.73 |
| Gradient boosting, defaults | 4 honest features | about 0.67 |
| Gradient boosting, defaults | honest features plus the survey flag | about 0.97 |
| The survey flag alone | 1 column | 0.9493 |

What a strong submission says:

- The survey flag is a leak: one column alone scores 0.949, and it cannot be known before the customer churns; it is excluded.
- The honest logistic baseline reaches about 0.73; default gradient boosting does worse (about 0.67) because the signal is weak and nearly linear, so the recommendation uses the simple, explainable model.
- The next step is a threshold set by the retention team's weekly call capacity, and an experiment to measure whether calls actually prevent churn.

A weak submission reports about 0.97 and a feature-importance chart topped by the survey flag.

### Example 2: a time budget for an 8-hour take-home

| Phase | Share | Hours |
| :--- | ---: | ---: |
| Scope and plan | 0.10 | 0.8 |
| Data checks and EDA | 0.25 | 2.0 |
| Baselines and modeling | 0.30 | 2.4 |
| Write-up and slides | 0.30 | 2.4 |
| Review and reproducibility check | 0.05 | 0.4 |

The write-up gets as much time as the modeling because communication carries 0.25 of the rubric weight in Example 3, more than modeling and evaluation at 0.20, and the write-up is also where graders read your framing.

### Example 3: why the clear submission wins

Two submissions scored 1 to 5 on each rubric dimension with the illustrative weights above:

| Dimension | Weight | "Fancy" submission | "Clear" submission |
| :--- | ---: | ---: | ---: |
| Problem framing | 0.20 | 2 | 5 |
| Data handling and validity | 0.25 | 2 | 5 |
| Modeling and evaluation | 0.20 | 5 | 3 |
| Communication | 0.25 | 2 | 5 |
| Code quality and reproducibility | 0.10 | 3 | 4 |
| **Weighted score** | | **2.7** | **4.5** |

The fancy submission's best-in-class model cannot make up for weak framing, data handling and communication.

## Pitfalls

- **Modeling before reading the data.**
  Leaks, duplicates and broken columns are part of the test; profile first.
- **Optimizing the wrong metric.**
  Accuracy on 11 percent churn, or AUC when the team can call only a few hundred customers a week; derive the metric from the decision.
- **No baseline.**
  Without a dummy and a simple model, the reader cannot judge any result.
- **A notebook as the deliverable.**
  Unless asked, submit a short report or deck with the notebook as an appendix.
- **Hiding limitations.**
  Graders find them anyway; naming them first earns trust.
- **Overshooting the time limit.**
  Scope down instead; say what you would do next.
- **Unreproducible results.**
  A submission that does not run end to end on a fresh environment fails the most basic check.
- **Copying a template blindly.**
  Generic EDA and boilerplate slides read as effort without thought; every chart must answer a question.

## Flashcards

#flashcards/ds/int

What do take-home graders weight most?
?
Problem framing, data handling and validity, and communication; model sophistication matters less than judgment and clarity.

What should you check before modeling in a take-home?
?
Schema, missing values, duplicates, the time range, and for every feature whether it would be known at prediction time.

How do you spot a planted leak?
?
A single feature with near-perfect predictive power, or one that could only be recorded after the outcome; check its timing and its standalone score.

What is a baseline ladder?
?
A dummy predictor, a simple interpretable model and one stronger model, all reported, so the value of complexity is visible.

What is the pyramid principle?
?
Lead with the answer, then the supporting arguments, then the evidence.

How should you split time in an 8-hour take-home?
?
About 10 percent scoping, 25 percent data checks and EDA, 30 percent modeling, 30 percent write-up, 5 percent reproducibility review.

What belongs in the executive summary?
?
The question, the answer, the expected impact in business units, and the main caveat, in half a page.

Name three follow-up questions to prepare for in the presentation.
?
Why this metric and split; how you would deploy and monitor it; how you would test the recommendation in an experiment.

## Connections

- Before this: [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md).
- Related: [End-to-End Project Checklist](../19-Projects-and-Case-Studies/01-End-to-End-Project-Checklist.md), [Case Study: Churn Prediction](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md) and [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md).
- Next: [ML System Design Interviews](07-ML-System-Design-Interviews.md).
- In The-Quant-Prep: [Research Case Studies and Take-Homes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/08-Research-Case-Studies-and-Take-Homes.md) for the quant research version, where backtest hygiene replaces churn modeling.
- Labs: [Case Study: School Budgeting with Machine Learning](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python), [DataCamp projects](../90-Archive/19-Projects/DataCamp-Projects) and the [churn dataset](../90-Archive/Legacy/data/churn.csv) for a practice take-home.

## Further reading

- Barbara Minto, *The Pyramid Principle* (Pearson, 2009).
- Cole Nussbaumer Knaflic, *Storytelling with Data* (Wiley, 2015).
- Chip Huyen, *Introduction to Machine Learning Interviews* (2021), on take-homes from the hiring side.
- Wilson et al., "Good enough practices in scientific computing", *PLOS Computational Biology* (2017).
- Kaufman, Rosset, Perlich and Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance", *ACM TKDD* 6(4), 2012.
