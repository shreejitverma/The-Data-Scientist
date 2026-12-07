---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [what-data-science-is-and-the-role-landscape]
est_hours: 2
sources: [Singh and Huo - Ace the Data Science Interview - 2021, Huyen - Introduction to Machine Learning Interviews - 2021, Kohavi Tang and Xu - Trustworthy Online Controlled Experiments - Cambridge 2020, Brown Roediger and McDaniel - Make It Stick - Harvard University Press 2014, https://huyenchip.com/ml-interviews-book/]
---

# Data Science Interview Loop and Preparation Plan

"Data scientist" names at least three different jobs, and each has a different interview loop.
This note maps the role variants to the rounds they use, gives a 6-week and a 12-week plan built from this vault's notes, and explains how to practice so the knowledge is there under pressure.

## TL;DR

- Identify the role variant first: **analyst** loops weight SQL and business cases, **product** loops weight experimentation and product sense, **ML** loops weight modeling, ML coding and system design; all include a behavioral round.
- A typical loop is recruiter screen, a technical screen (SQL or stats or coding), sometimes a take-home, then a 4 to 6 interview onsite; prepare for the rounds your target companies actually run.
- Plan the hours: the 12-week plan here is 120 hours at 10 a week, and an ML candidate spends 60 of them on ML rounds while an analyst spends 42 on SQL and pandas.
- The funnel is multiplicative: with illustrative pass rates, about 1 application in 111 becomes an offer, so 255 applications give a 90 percent chance of at least one offer; raising the onsite pass rate from 0.30 to 0.45 cuts that to 170, and referrals that triple the response rate cut it to 85.
- Practice by retrieval, not rereading: timed problems, explaining aloud, mock interviews, and spaced-repetition flashcards from every note in this vault.

## Learning objectives

- Map a job description to a role variant and predict its interview rounds.
- Build a preparation schedule with hours allocated by round type.
- Use this vault's notes and problem sets as a structured curriculum for each round.
- Practice with retrieval, timing and feedback rather than passive review.
- Reason about the application funnel and where effort pays off most.

## Core concepts

### Role variants

| Variant | Typical titles | Core work | What the loop weights |
| :--- | :--- | :--- | :--- |
| Analytics | Data analyst, data scientist (analytics), business intelligence | Dashboards, ad hoc analysis, metrics, reporting | SQL, pandas, statistics, business cases, communication |
| Product | Product data scientist, decision scientist | Experiments, metrics design, causal questions, product strategy | A/B testing, statistics, product sense, SQL |
| Machine learning | ML data scientist, applied scientist, ML engineer | Building and shipping models | ML theory, modeling coding, ML system design, some SQL |
| Research | Research scientist | Novel methods, papers | Deep theory, research discussion, coding |
| Quantitative | Quant researcher, quant analyst | Trading signals, pricing, risk | Probability, statistics, brainteasers, coding |

The differences are covered in [What Data Science Is and the Role Landscape](../01-Foundations-and-Workflow/01-What-Data-Science-Is-and-the-Role-Landscape.md).
Quant loops are a different sport: The-Quant-Prep's [How Quant Interviews Work](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/01-How-Quant-Interviews-Work.md) covers them.

> [!tip] Read the job description as a test plan
> Count the verbs: "design experiments", "define metrics" point to a product loop; "deploy models", "build pipelines" to an ML loop; "dashboards", "stakeholder reporting" to an analytics loop.
> Then ask the recruiter for the round list; most will tell you.

### The loop

```mermaid
flowchart LR
    A[Application or referral] --> B[Recruiter screen]
    B --> C[Technical screen: SQL, stats or coding]
    C --> D{Take-home?}
    D -- yes --> E[Take-home and review]
    D -- no --> F[Onsite or virtual loop]
    E --> F
    F --> G[Debrief and hiring committee]
    G --> H[Offer and negotiation]
```

| Round | Format | What is graded | Where to practice in this vault |
| :--- | :--- | :--- | :--- |
| SQL and data manipulation | Live coding on tables, 30 to 60 minutes | Correctness, grain, edge cases, speed | [SQL and Data Manipulation Interview Prep](05-SQL-and-Data-Manipulation-Interview-Prep.md) |
| Statistics and probability | Whiteboard or verbal | Choosing the method, computing, interpreting | [Statistics and Probability Interview Questions](02-Statistics-and-Probability-Interview-Questions.md) |
| Product and case | Open-ended discussion | Structure, metrics, judgment, experiment design | [Product and Case Interview Questions](04-Product-and-Case-Interview-Questions.md) |
| Machine learning | Conceptual and applied questions | Understanding, trade-offs, evaluation | [Machine Learning Interview Questions](03-Machine-Learning-Interview-Questions.md) |
| ML system design | 45 to 60 minute design | Framing, architecture, production sense | [ML System Design Interviews](07-ML-System-Design-Interviews.md) |
| Take-home | 4 to 48 hours plus a presentation | Rigor, clarity, honesty about limits | [Take-Home Assignments and Presentations](06-Take-Home-Assignments-and-Presentations.md) |
| Coding (Python or algorithms) | Live coding | Clean, correct code; sometimes data structures | The-Distinguished-Engineer's [Data Structures and Algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/README.md) |
| Behavioral | Past-experience questions | Ownership, impact, collaboration, conflict | The-Distinguished-Engineer's [STAR method](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/01-Behavioral/star_method.md) |

### A 6-week plan (about 15 hours a week)

For someone who already works with data and needs to sharpen, not learn from scratch.

| Week | Focus | Notes to work through |
| :--- | :--- | :--- |
| 1 | SQL and pandas drills | [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md), [SQL interview prep](05-SQL-and-Data-Manipulation-Interview-Prep.md) |
| 2 | Statistics, probability and A/B testing | [Choosing Statistical Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Power and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md), [stats questions](02-Statistics-and-Probability-Interview-Questions.md) |
| 3 | ML fundamentals and evaluation | [Splits and CV](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [ML questions](03-Machine-Learning-Interview-Questions.md) |
| 4 | Product cases and metrics | [Metrics Design](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md), [Product Sense Framework](../16-Product-Analytics/03-Product-Sense-and-Analytical-Case-Framework.md), [product cases](04-Product-and-Case-Interview-Questions.md) |
| 5 | System design or a practice take-home | [ML System Design](07-ML-System-Design-Interviews.md) for ML roles; [Take-Home Assignments](06-Take-Home-Assignments-and-Presentations.md) for analytics and product roles |
| 6 | Mocks, behavioral stories, flashcard review | Two full mock loops; [STAR stories](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/01-Behavioral/star_method.md) |

### A 12-week plan (about 10 hours a week)

For a career switcher or a student; it rebuilds the foundations before the drills.

| Week | Focus | Notes |
| :--- | :--- | :--- |
| 1 | Python data stack | [NumPy](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md), [pandas indexing](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md), [GroupBy](../03-Python-Data-Stack/04-pandas-GroupBy-Aggregation-and-Window-Operations.md) |
| 2 | SQL and joins | [SQL for Data Scientists](../04-Data-Acquisition-and-Wrangling/03-SQL-for-Data-Scientists.md), [Joins](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md), [SQL interview prep](05-SQL-and-Data-Manipulation-Interview-Prep.md) |
| 3 | Describing data and sampling | [Descriptive Statistics](../06-Statistics-for-Data-Science/01-Descriptive-Statistics-and-Robust-Summaries.md), [Distributions](../06-Statistics-for-Data-Science/02-Probability-Distributions-in-Practice.md), [Sampling and the CLT](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) |
| 4 | Inference | [Choosing Tests](../06-Statistics-for-Data-Science/04-Choosing-and-Running-Statistical-Tests.md), [Effect Sizes](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md), [Power and MDE](../07-Experimentation-and-Causal-Inference/02-Power-Sample-Size-and-MDE.md) |
| 5 | Experiments and causality | [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md), [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md), [stats questions](02-Statistics-and-Probability-Interview-Questions.md) |
| 6 | ML foundations | [Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md), [Bias and Variance](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md), [Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 7 | Supervised models | [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md), [Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) |
| 8 | Unsupervised, features, interpretability | [k-Means](../10-Unsupervised-Learning/02-k-Means-and-Variants.md), [PCA](../10-Unsupervised-Learning/06-PCA-in-Practice.md), [Feature Engineering](../08-Machine-Learning-Foundations/06-Feature-Engineering.md), [Interpretability](../08-Machine-Learning-Foundations/13-Model-Interpretability-and-Explainability.md), [ML questions](03-Machine-Learning-Interview-Questions.md) |
| 9 | Product analytics | [Metrics Design](../16-Product-Analytics/01-Metrics-Design-North-Star-and-Metric-Trees.md), [Funnels and Cohorts](../16-Product-Analytics/02-Funnels-Cohorts-and-Retention-Analysis.md), [Root Cause Analysis](../16-Product-Analytics/04-Root-Cause-Analysis-of-Metric-Changes.md), [product cases](04-Product-and-Case-Interview-Questions.md) |
| 10 | Production and system design | [Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md), [Monitoring](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md), [ML System Design](07-ML-System-Design-Interviews.md) |
| 11 | A take-home and its presentation | [Take-Home Assignments](06-Take-Home-Assignments-and-Presentations.md), [Data Storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md), one [case study](../19-Projects-and-Case-Studies/02-Case-Study-Churn-Prediction.md) |
| 12 | Mock loops and weak spots | Two full mocks, flashcard review, behavioral stories |

Weight the hours by role.
Of the 120 hours in the 12-week plan:

| Round type | Analyst | Product | ML |
| :--- | ---: | ---: | ---: |
| SQL and pandas | 42 | 30 | 18 |
| Statistics and experimentation | 30 | 30 | 18 |
| Product and cases | 30 | 36 | 12 |
| ML and system design | 6 | 12 | 60 |
| Behavioral | 12 | 12 | 12 |

### How to practice

Rereading notes feels productive and is not; what transfers to an interview is **retrieval** under conditions like the interview (Brown, Roediger and McDaniel, *Make It Stick*).

- **Flashcards with spaced repetition.**
  Every note in this vault ends with cards in the Obsidian Spaced Repetition format; review the decks for your round types daily, 15 minutes.
- **Timed problems.**
  Do SQL problems with a 15-minute timer, statistics problems with 5 minutes, then compare with the solution.
- **Talk aloud.**
  Interviewers grade the reasoning; practice narrating, stating assumptions, and checking your answer.
- **Mock interviews.**
  At least two full loops with someone who interviews data scientists, with written feedback; see The-Distinguished-Engineer's [Mock Interviews](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/03-Mock-Interviews/transcript.md).
- **A project you can defend.**
  One end-to-end project, explained in five minutes and defended for thirty, beats ten notebooks; see [Building a Data Science Portfolio](../19-Projects-and-Case-Studies/05-Building-a-Data-Science-Portfolio.md).
- **Behavioral stories.**
  Prepare 6 to 8 stories (impact, failure, conflict, ambiguity, influence without authority) in STAR form with numbers.
- **Keep an error log.**
  Every missed question goes into a list with the concept behind it; review the list weekly.

### The application funnel

The process is a chain of filters, so the probabilities multiply.
With illustrative pass rates (response 0.15, recruiter screen 0.5, technical screen 0.4, onsite 0.3), one application becomes an offer with probability $0.15 \times 0.5 \times 0.4 \times 0.3 = 0.009$.
The number of applications $n$ for a 90 percent chance of at least one offer solves $1 - (1-p)^n \ge 0.9$:

$$
n = \left\lceil \frac{\ln 0.1}{\ln(1 - p)} \right\rceil .
$$

| Scenario | P(offer per application) | Applications for 90 percent |
| :--- | ---: | ---: |
| Baseline | 0.0090 | 255 |
| Onsite pass rate 0.30 to 0.45 (better preparation) | 0.0135 | 170 |
| Response rate 0.15 to 0.45 (referrals, targeted applications) | 0.0270 | 85 |

The rates are assumptions for the arithmetic, not measured data, but the structure holds: improve the weakest multiplier first, and referrals move the top of the funnel more than mass applying.
Resumes and applications are covered in The-Distinguished-Engineer's [Resume guide](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/02-Resume/resume_guide.md) and The-Quant-Prep's [Resume and Application Strategy](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/10-Resume-and-Application-Strategy.md); offers and negotiation in The-Quant-Prep's [Offers, Compensation and Negotiation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/11-Offers-Compensation-and-Negotiation.md).

## Worked examples

All numbers below are computed in [code/data_science_interview_loop_and_preparation_plan.py](code/data_science_interview_loop_and_preparation_plan.py).

### Example 1: planning hours for an ML role

A candidate targets ML data scientist roles with 12 weeks at 10 hours a week: 120 hours.
Half (60 hours) goes to ML concepts, ML coding and system design; 18 each to SQL and statistics, 12 to product cases, 12 to behavioral.
Weeks 6 to 8 and 10 carry most of the ML hours; the problem sets [ML questions](03-Machine-Learning-Interview-Questions.md) and [ML system design](07-ML-System-Design-Interviews.md) are the checkpoints.

### Example 2: where to spend the next 20 hours

After 30 applications the same candidate has 5 recruiter screens, 2 technical screens passed and 0 offers from 2 onsites.
The onsite has the lowest observed rate, but two onsites are thin evidence: at the assumed 0.30 pass rate, zero offers from two happens with probability 0.49.
Read the interviewer feedback before acting; if it points at the onsite, the next 20 hours go to mock onsites and system design, not more applications.
In the funnel arithmetic above, moving the onsite pass rate from 0.30 to 0.45 cuts the applications needed for a 90 percent chance from 255 to 170.

## Pitfalls

- **Preparing for the wrong loop.**
  An analytics candidate drilling transformer internals, or an ML candidate who cannot write a window function; ask for the round list.
- **Passive review.**
  Reading solutions creates familiarity, not recall; attempt first, then check.
- **Skipping behavioral preparation.**
  Many rejections come from vague stories; prepare specific stories with numbers.
- **Memorizing without understanding.**
  Interviewers follow up ("why does that work?"); every answer should come with its intuition and its failure mode.
- **Not asking clarifying questions.**
  Open-ended rounds reward scoping; jumping to an answer is the most common product-case failure.
- **Mass applying with a weak onsite.**
  The funnel multiplies; fix the weakest stage.
- **Burning out.**
  A sustainable 10 to 15 hours a week for 6 to 12 weeks beats a cram week.

## Flashcards

#flashcards/ds/int

Which rounds does a product data science loop weight most?
?
Experimentation and statistics, product sense and metrics cases, and SQL, plus behavioral.

Which rounds does an ML data scientist loop add?
?
ML theory and applied questions, ML coding, and ML system design, usually with less weight on product cases.

How do you find out which rounds a company runs?
?
Ask the recruiter for the round list and read the job description's verbs; most companies share the format.

Why is the application funnel multiplicative, and what follows?
?
Each stage filters the survivors of the previous one, so the offer probability is the product of pass rates; improve the weakest stage first.

How many applications give a 90 percent chance of an offer when each succeeds with probability $p$?
?
$n = \lceil \ln 0.1 / \ln(1-p) \rceil$; for $p = 0.009$ that is 255.

What practice method transfers best to interviews?
?
Retrieval practice: timed problems, flashcards with spaced repetition, explaining aloud, and mock interviews with feedback.

How many behavioral stories should you prepare, and in what format?
?
About 6 to 8 stories covering impact, failure, conflict, ambiguity and influence, in STAR form with concrete numbers.

What should an error log contain?
?
Each missed question, the concept it tested, and the note that teaches it, reviewed weekly.

## Connections

- Before this: [What Data Science Is and the Role Landscape](../01-Foundations-and-Workflow/01-What-Data-Science-Is-and-the-Role-Landscape.md).
- Next: the round-by-round notes in this section, starting with [Statistics and Probability Interview Questions](02-Statistics-and-Probability-Interview-Questions.md).
- Related: [Building a Data Science Portfolio](../19-Projects-and-Case-Studies/05-Building-a-Data-Science-Portfolio.md) and the [End-to-End Project Checklist](../19-Projects-and-Case-Studies/01-End-to-End-Project-Checklist.md).
- In The-Distinguished-Engineer: [Interview Prep](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md) for behavioral, resume and mock interviews, and the [Interview Command Center](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/16-Interview-Command-Center/00-Dashboard.md) for tracking a pipeline of applications.
- In The-Quant-Prep: the [Interview Playbook](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/README.md) for quant research and trading loops.
- Labs: [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path) (a full curriculum ending in SQL interview prep) and [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap).

## Further reading

- Nick Singh and Kevin Huo, *Ace the Data Science Interview* (2021): question banks for every round type.
- Chip Huyen, [*Introduction to Machine Learning Interviews*](https://huyenchip.com/ml-interviews-book/) (2021): the ML engineer and ML scientist loop from both sides of the table.
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (Cambridge, 2020): the reference for experimentation rounds.
- Brown, Roediger and McDaniel, *Make It Stick: The Science of Successful Learning* (Harvard University Press, 2014): why retrieval and spacing work.
