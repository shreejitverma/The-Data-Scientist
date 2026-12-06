---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [what-data-science-is-and-the-role-landscape]
est_hours: 2
sources: [Chapman et al - CRISP-DM 1.0 Step-by-step data mining guide 2000, Wirth and Hipp - CRISP-DM Towards a standard process model for data mining 2000, https://learn.microsoft.com/en-us/azure/architecture/data-science-process/overview, Mason and Wiggins - A Taxonomy of Data Science 2010, Sculley et al - Hidden Technical Debt in Machine Learning Systems - NeurIPS 2015, Amershi et al - Software Engineering for Machine Learning - A Case Study - ICSE-SEIP 2019]
---

# The Data Science Lifecycle

A data-science project is a loop, not a line: you frame a question, look at data, model, evaluate against the decision, deploy, and the results send you back to an earlier step.
Process models such as CRISP-DM, TDSP and OSEMN name the steps; their real value is in telling you where to put the cheap checks that kill bad projects early.

## TL;DR

- CRISP-DM has six phases (business understanding, data understanding, data preparation, modeling, evaluation, deployment) with arrows back to earlier phases; it is the de facto reference model.
- Microsoft's TDSP keeps the same loop but adds roles, a standard project structure and customer acceptance as an explicit stage; OSEMN (obtain, scrub, explore, model, interpret) is the lightweight version for analyses.
- Most projects fail outside modeling: at framing (no decision depends on the answer), at data (the needed data do not exist or leak the label) and at deployment and adoption.
- A failure discovered late wastes every stage before it, so order the work to surface the likely killers cheaply and early; in the worked portfolio, gates cut the cost per shipped model by 55 percent.
- An early check pays only if it costs less than (fraction of projects it kills) times (expected downstream cost it avoids).

## Learning objectives

- Name the phases of CRISP-DM, TDSP and OSEMN and map them onto each other.
- Draw the lifecycle with its main feedback loops and say what triggers each loop.
- List where data-science projects typically fail and the cheap check that catches each failure.
- Compute the expected cost per shipped model for a stage-gate portfolio and decide whether an extra early check is worth adding.

## Core concepts

### CRISP-DM

The Cross-Industry Standard Process for Data Mining was written in 1996 to 2000 by a consortium including SPSS, NCR and DaimlerChrysler (Chapman et al. 2000).
It is the most widely used process model and the one other models are measured against.

| Phase | Key questions | Typical outputs |
| :--- | :--- | :--- |
| Business understanding | What decision is being made, by whom, and how will we know we helped? | Objectives, success criteria, project plan |
| Data understanding | What data exist, how were they generated, what is their quality? | Data inventory, quality report, first EDA |
| Data preparation | What table does the model need, at what grain, with what features? | Analysis-ready dataset, cleaning log |
| Modeling | Which model families, which validation scheme? | Candidate models, validation results |
| Evaluation | Does the best model meet the business success criteria, not just a metric? | Go or no-go decision, review of the process |
| Deployment | How will predictions reach the decision, and how will we monitor them? | Deployment plan, monitoring plan, final report |

> [!tip] Intuition
> CRISP-DM puts two of its six phases (business understanding and evaluation) explicitly on the business, not the model.
> Evaluation asks "does this solve the business problem?", which is a different question from "is the AUC high?".

### Microsoft TDSP

The [Team Data Science Process](https://learn.microsoft.com/en-us/azure/architecture/data-science-process/overview) keeps the CRISP-DM loop and adds what a team needs to run many projects:

- Five lifecycle stages: business understanding, data acquisition and understanding, modeling, deployment, and customer acceptance.
- Defined roles (group manager, team lead, project lead, individual contributors) and the artifacts each produces.
- A standardized project directory structure and document templates, so any team member can find the charter, the data report and the model report in any project.
- Shared infrastructure and tooling for storage, compute and version control.

Customer acceptance as a named stage is the useful addition: a model is not done when it is deployed, only when the consumer has confirmed it meets their need.

### OSEMN

Mason and Wiggins (2010) described data science as five steps: **O**btain, **S**crub, **E**xplore, **M**odel, i**N**terpret.
It has no business-understanding or deployment phase, so it fits a one-off analysis better than a production model.

### Mapping the three

| CRISP-DM | TDSP | OSEMN | Where it lives in this vault |
| :--- | :--- | :--- | :--- |
| Business understanding | Business understanding | (implicit) | [Problem framing](03-Problem-Framing-and-Success-Metrics.md) |
| Data understanding | Data acquisition and understanding | Obtain, Explore | [Section 04](../04-Data-Acquisition-and-Wrangling/README.md), [Section 05](../05-EDA-and-Visualization/README.md) |
| Data preparation | Data acquisition and understanding | Scrub | [Data cleaning workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md) |
| Modeling | Modeling | Model | [Section 08](../08-Machine-Learning-Foundations/README.md) onward |
| Evaluation | Modeling, customer acceptance | Interpret | [Classification metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [experiments](../07-Experimentation-and-Causal-Inference/README.md) |
| Deployment | Deployment, customer acceptance | (absent) | [Section 17](../17-ML-in-Production/README.md) |

### The lifecycle as a loop

```mermaid
flowchart TD
    F[Frame the decision and the success metric] --> D[Acquire and understand the data]
    D --> P[Prepare the analysis table]
    P --> M[Model and validate]
    M --> E{Meets the business success criteria?}
    E -- yes --> DEP[Deploy or deliver]
    DEP --> MON[Monitor and measure online impact]
    MON --> A{Still delivering value?}
    A -- yes --> MON
    A -- drift or new question --> F
    D -- data cannot answer the question --> F
    P -- quality problems found --> D
    M -- features too weak --> P
    E -- wrong metric or target --> F
    E -- not good enough --> M
```

The back edges are the real lifecycle.
The most common ones, in rough order of frequency:

1. **Preparation to data understanding**: cleaning reveals that a field means something different from what its name suggests.
2. **Modeling to preparation**: the model is weak, and the fix is a better feature or a better grain, not a better algorithm.
3. **Evaluation to framing**: the offline metric improved but it does not track the decision, so the target or the metric was wrong.
4. **Monitoring to framing**: the world changed (drift, a new product, a policy change) and the model must be rebuilt or retired.

### Where projects fail

| Failure | Stage where it is caused | Stage where it is usually discovered | Cheap early check |
| :--- | :--- | :--- | :--- |
| No decision depends on the output | Framing | Adoption, after deployment | Ask "what will you do differently for each possible answer?" |
| Label leaks into features | Preparation | Online, when performance collapses | Point-in-time feature audit, suspiciously high offline score |
| Data unavailable at prediction time | Data understanding | Deployment | List every feature with its availability timestamp |
| Offline metric does not move the business metric | Framing | Online test | Agree on the online metric and a baseline before modeling |
| Training-serving skew | Deployment | Monitoring | Score the same rows offline and online and compare |
| Users ignore or override the model | Framing | Adoption | Shadow mode, involve the users in evaluation |
| Silent decay | Monitoring | Months later, from a complaint | Drift and performance monitors with owners |

Sculley et al. (2015) add the long-run failure: the ML code is a small fraction of a production system, and the surrounding glue code, pipelines and configuration accumulate technical debt faster than the model does.
Amershi et al. (2019), from a study of ML teams at Microsoft, found that data management and the differences between ML and ordinary software, not the algorithms, were where teams struggled.

### The stage-gate view

Treat a portfolio of projects as passing through stages with costs $c_k$ and pass probabilities $p_k$.
A project pays for stage $k$ only if it survived the earlier stages, so

$$
E[\text{cost per started project}] = \sum_{k} c_k \prod_{j<k} p_j, \qquad P(\text{ship}) = \prod_k p_k,
$$

and the number that matters is their ratio, the expected cost per shipped model.
Two consequences follow.
First, a failure discovered late is expensive because every earlier stage was paid for.
Second, an early check that kills a fraction $q$ of projects is worth adding only if its cost is below $q$ times the expected downstream cost those projects would have spent.

## Worked examples

All numbers below are computed in [code/the_data_science_lifecycle.py](code/the_data_science_lifecycle.py).
The stage costs and pass rates are illustrative inputs, not industry statistics.

| Stage | Cost (person-weeks) | Pass probability |
| :--- | --: | --: |
| Framing | 1 | 0.7 |
| Data | 3 | 0.6 |
| Modeling | 4 | 0.7 |
| Evaluation | 1 | 0.8 |
| Deployment | 5 | 0.5 |

### Example 1: what gates buy you

- The fraction of started projects that reach each stage is 1.0, 0.7, 0.42, 0.294 and 0.2352, so fewer than a quarter of projects ever pay for deployment.
- $P(\text{ship}) = 0.7 \times 0.6 \times 0.7 \times 0.8 \times 0.5 = 0.1176$: about one project in eight ships.
- Expected cost per started project is $1 + 0.7(3) + 0.42(4) + 0.294(1) + 0.2352(5) = 6.25$ weeks.
- Expected cost per shipped model is $6.25 / 0.1176 = 53.1$ weeks.
- Without gates, where every project runs all stages and failures are only discovered at the end, each project costs 14 weeks and each shipped model 119.0 weeks.

Gating, which here just means stopping a project as soon as it fails a stage, cuts the cost per shipped model by 55 percent.

### Example 2: which stage to improve

Raise one stage's pass rate by 0.1 at a time and recompute the cost per shipped model (base 53.1):

| Stage improved | Cost per shipped model |
| :--- | --: |
| Framing, 0.7 to 0.8 | 52.1 |
| Data, 0.6 to 0.7 | 49.4 |
| Modeling, 0.7 to 0.8 | 48.1 |
| Evaluation, 0.8 to 0.9 | 48.4 |
| Deployment, 0.5 to 0.6 | 44.3 |

Improving the last stage helps most, because a deployment failure wastes everything spent before it.
Improving framing helps least: a framing failure is cheap, and letting more weak ideas through just sends them on to expensive stages.
The practical lesson is to move deployment risk earlier: agree on how predictions will be consumed, check feature availability at prediction time, and run a shadow deployment before investing heavily in modeling.

### Example 3: is an extra early check worth it?

Suppose 40 percent of deployment failures are data problems, and a data audit inserted before modeling catches half of them.
It kills $0.5 \times 0.4 \times 0.5 = 0.10$ of the projects that reach it, and the survivors pass deployment with probability $0.5/0.9 = 0.556$, so the overall ship rate is unchanged.

- A project caught by the audit avoids the expected downstream cost $4 + 0.7(1) + 0.56(5) = 7.5$ weeks.
- Break-even audit cost is $0.10 \times 7.5 = 0.75$ weeks.
- A one-week audit raises the cost per shipped model from 53.1 to 54.0: it costs more than it saves.
- A quarter-week audit, such as a checklist and a one-hour review, lowers it to 51.4.

Early checks must be cheap to be worth it; a heavy process gate can cost more than the failures it prevents.

## Pitfalls

- **Treating the lifecycle as a waterfall.**
  Plan for the back edges: budget time for at least one return from modeling to preparation and one from evaluation to framing.
- **Skipping business understanding because the request is clear.**
  "Build a churn model" is a solution, not a problem; ask what action will be taken on each prediction (see [problem framing](03-Problem-Framing-and-Success-Metrics.md)).
- **Declaring victory at deployment.**
  TDSP's customer-acceptance stage exists because a deployed model that nobody uses has delivered nothing; measure adoption and online impact.
- **Polishing the model before testing the pipeline end to end.**
  Ship a baseline through the whole path first; the deployment stage hides the most expensive surprises.
- **Adding gates that cost more than they save.**
  Use the break-even rule: a check is worth its cost only if the fraction of projects it kills times the downstream cost it avoids is larger.
- **No owner for monitoring.**
  Every deployed model needs a named owner and a retirement criterion, or it decays silently (see [monitoring and drift](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md)).

## Flashcards

#flashcards/ds/found

Name the six phases of CRISP-DM.
?
Business understanding, data understanding, data preparation, modeling, evaluation, deployment, with feedback arrows between them.

What does OSEMN stand for, and what does it leave out?
?
Obtain, scrub, explore, model, interpret.
It leaves out business understanding and deployment, so it suits one-off analyses better than production models.

What does TDSP add to CRISP-DM?
?
Team structure: defined roles, a standard project directory and document templates, shared infrastructure, and customer acceptance as an explicit final stage.

What is the difference between CRISP-DM's evaluation phase and model validation?
?
Validation asks whether the model scores well on held-out data; evaluation asks whether it meets the business success criteria and should be deployed at all.

Give the expected cost per started project in a stage-gate model.
?
$\sum_k c_k \prod_{j<k} p_j$: each stage's cost weighted by the probability of reaching it.
Divide by $\prod_k p_k$ to get the cost per shipped model.

Why does improving the pass rate of the last stage lower cost per shipped model the most?
?
A late failure wastes the cost of every earlier stage, so each late failure avoided saves the most sunk work.

When is an extra early check worth adding?
?
When its cost is below the fraction of projects it kills times the expected downstream cost those projects would have spent.

Name three common failures that are caused early but discovered late.
?
No decision depends on the output (found at adoption), label leakage (found online), and features unavailable at prediction time (found at deployment).

What is the most common back edge in the lifecycle?
?
From data preparation back to data understanding: cleaning reveals that a field does not mean what its name suggests.

## Connections

- Before this: [What Data Science Is and the Role Landscape](01-What-Data-Science-Is-and-the-Role-Landscape.md).
- Next: [Problem Framing and Success Metrics](03-Problem-Framing-and-Success-Metrics.md) for the first phase in depth, then [Data Types, Measurement and Data Quality](04-Data-Types-Measurement-and-Data-Quality.md).
- Later: [End-to-End Project Checklist](../19-Projects-and-Case-Studies/01-End-to-End-Project-Checklist.md) turns this lifecycle into a checklist, and [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) covers the deployment phase.
- In The-Distinguished-Engineer: [MLOps pipelines](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_04_MLOps_Pipelines_SageMaker_vs_Vertex_AI.md) automate the deploy and monitor loop at platform scale.
- In The-Quant-Prep: [research case studies and take-homes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/08-Research-Case-Studies-and-Take-Homes.md) apply the same loop to a trading-research question.
- Labs: [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) (its first lesson walks the workflow end to end) and [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap).

## Further reading

- Chapman et al., *CRISP-DM 1.0: Step-by-step data mining guide* (2000): the original process model, still the best checklist for each phase.
- Microsoft, [Team Data Science Process lifecycle](https://learn.microsoft.com/en-us/azure/architecture/data-science-process/lifecycle): stages, roles and artifacts.
- Sculley et al., ["Hidden Technical Debt in Machine Learning Systems"](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems), NeurIPS (2015).
- Amershi et al., "Software Engineering for Machine Learning: A Case Study", ICSE-SEIP (2019): a nine-stage ML workflow observed at Microsoft.
- Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): practical rules for the deploy and iterate loop, starting with launching without ML.
- Studer et al., "Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology", *Machine Learning and Knowledge Extraction* 3 (2021): CRISP-DM extended with monitoring and quality assurance.
- Mason and Wiggins, "A Taxonomy of Data Science", dataists blog (2010): the origin of OSEMN.
