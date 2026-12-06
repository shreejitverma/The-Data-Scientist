---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: []
est_hours: 1.5
sources: [Donoho - 50 Years of Data Science - Journal of Computational and Graphical Statistics 2017, Breiman - Statistical Modeling - The Two Cultures - Statistical Science 2001, Provost and Fawcett - Data Science for Business ch 1 and 2, Robinson and Nolis - Build a Career in Data Science 2020, http://drewconway.com/zia/2013/3/26/the-data-science-venn-diagram]
---

# What Data Science Is and the Role Landscape

Data science is the discipline of turning data into better decisions, either directly through analysis or indirectly through models that make decisions at scale.
The job titles around it overlap so much that the title tells you little; the decision you support and the artifact you ship tell you everything.

## TL;DR

- Data science sits where statistics, computing and domain knowledge meet; it differs from statistics mainly in scale, in automation and in owning the path from raw data to a decision.
- Classify any data role by two questions: what artifact does it ship (an answer, an experiment readout, a model, a pipeline, a strategy) and who consumes it (a person or a machine).
- The six common roles are data analyst, product (decision) data scientist, ML data scientist, ML engineer, data engineer and quant researcher; adjacent pairs share most skills, distant pairs share only SQL and Python.
- Breiman's two cultures still describe the split: inference roles explain how the data were generated, prediction roles optimize out-of-sample accuracy.
- This vault owns the decision and modeling skills; probability and math theory live in The-Quant-Prep, software and platforms in The-Distinguished-Engineer, pipelines and SQL depth in The-Data-Engineer.

## Learning objectives

- Define data science and say what it adds to classical statistics and to software engineering.
- Place a job description on the role map by its artifact and its consumer.
- Compare the six common data roles on a skills matrix and name each role's nearest neighbor.
- Compute a skill-gap vector for a role transition and turn it into a study plan using this vault.
- Route any topic to the vault that owns it.

## Core concepts

### A working definition

Donoho (2017) defines data science as the science of learning from data, and lists six activities: data gathering, preparation and exploration; data representation and transformation; computing with data; data modeling; data visualization and presentation; and science about data science.
Conway's Venn diagram (2010) gives the folk version: hacking skills, math and statistics knowledge, and substantive expertise, with "danger zone" where hacking meets domain knowledge but no statistics.

A sharper operational definition for practice:

> [!tip] Intuition
> Data science is decision support under uncertainty, delivered through code.
> If no decision changes when your work is done, it was not data science; it was data processing.

Three things separate it from its neighbors:

| Neighbor | What it shares | What data science adds |
| :--- | :--- | :--- |
| Statistics | Inference, uncertainty, study design | Messy observational data at scale, prediction as a goal, ownership of the code and the pipeline |
| Software engineering | Code, testing, version control | Uncertainty in the output, experiments as the unit of work, evaluation against a decision |
| Business intelligence | Dashboards, SQL, metrics | Causal questions, forecasting, models that act automatically |

### Breiman's two cultures

Breiman (2001) split statistical modeling into two cultures.
The **data modeling** culture assumes a stochastic model of how nature produces $y$ from $x$, fits its parameters and reads conclusions off them.
The **algorithmic modeling** culture treats nature as a black box and judges a model only by its predictive accuracy on new data.

Modern roles inherit this split:

- Product data scientists and analysts mostly ask inference and causal questions: did the launch raise retention, and by how much, with what uncertainty?
- ML data scientists and ML engineers mostly ask prediction questions: which transactions are fraudulent, which item will this user click?
- The best practitioners move between both and know which one a question needs; a model with an AUC of 0.95 says nothing about what will happen if you intervene on one of its features.

### The role landscape

Every data role can be placed by what it ships and who consumes it.

```mermaid
flowchart TD
    Q[What does the role ship?] --> A{Consumed by a person or a machine?}
    A -- person --> B{Descriptive or causal question?}
    B -- descriptive: what happened --> AN[Data analyst: dashboards, reports, ad hoc answers]
    B -- causal: what will happen if we change X --> PDS[Product data scientist: experiments, metrics, causal studies]
    A -- machine --> C{Builds the model or the system around it?}
    C -- the model --> MLDS[ML data scientist: features, training, evaluation]
    C -- the system --> D{Model serving or data movement?}
    D -- serving, training infra --> MLE[ML engineer: pipelines, serving, monitoring]
    D -- data movement --> DE[Data engineer: ingestion, warehouse, orchestration]
    A -- a trading strategy --> QR[Quant researcher: signals, portfolios, risk]
```

| Role | Primary artifact | Typical question | Core tools | Owning vault for depth |
| :--- | :--- | :--- | :--- | :--- |
| Data analyst | Dashboard, report, ad hoc answer | What happened, where, to whom? | SQL, spreadsheets, BI, pandas | This vault (sections 04 to 06) |
| Product data scientist | Experiment readout, metric definition, causal estimate | Did the change cause the lift, and should we ship? | SQL, Python or R, statsmodels | This vault (sections 06, 07, 16) |
| ML data scientist | Trained, evaluated model and its write-up | Can we predict $y$ well enough to act on it? | pandas, scikit-learn, gradient boosting, PyTorch | This vault (sections 08 to 15) |
| ML engineer | Production training and serving system | Can the model run reliably at scale? | Python, containers, orchestration, feature stores | The-Distinguished-Engineer |
| Data engineer | Pipelines, tables, data contracts | Is the right data in the right place on time? | SQL, Spark, dbt, orchestration | The-Data-Engineer |
| Quant researcher | Trading signal, portfolio, risk model | Does this signal predict returns after costs? | Python, C++, stochastic calculus, econometrics | The-Quant-Prep |

> [!info] Type A and type B
> A common shorthand, usually attributed to Michael Hochster, splits data scientists into type A (analysis: inference, experiments, communication) and type B (building: models in production).
> It maps onto the product data scientist and the ML data scientist columns above.

### The skills matrix

The matrix below is this note's rubric, on a 0 to 3 scale (0 none, 1 working knowledge, 2 strong, 3 expert).
It is a judgment, not a survey; its value is that it makes the comparison explicit and lets you compute with it.

| Role | SQL | Statistics | Experimentation | ML modeling | Software eng. | Data infra | Quant finance | Communication |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| Data analyst | 3 | 2 | 1 | 0 | 1 | 1 | 0 | 3 |
| Product DS | 3 | 3 | 3 | 1 | 1 | 1 | 0 | 3 |
| ML DS | 2 | 2 | 1 | 3 | 2 | 1 | 0 | 2 |
| ML engineer | 1 | 1 | 1 | 2 | 3 | 3 | 0 | 1 |
| Data engineer | 3 | 0 | 0 | 0 | 3 | 3 | 0 | 1 |
| Quant researcher | 1 | 3 | 1 | 2 | 2 | 1 | 3 | 1 |

Treat each row as a vector and compare roles by cosine similarity, which measures how alike the skill profiles are in shape regardless of overall seniority:

$$
\cos(a, b) = \frac{a^\top b}{\lVert a\rVert\,\lVert b\rVert}.
$$

A transition from role $c$ to role $t$ needs the **gap vector** $\max(t - c, 0)$, taken skill by skill: the levels you must gain, ignoring skills you already exceed.

### How the four vaults map to roles

```mermaid
flowchart LR
    DS[The-Data-Scientist: wrangling, EDA, statistics, experiments, ML, DL] --- AN[Analyst]
    DS --- PDS[Product DS]
    DS --- MLDS[ML DS]
    QP[The-Quant-Prep: probability, statistics theory, linear algebra, finance] --- QR[Quant researcher]
    QP -. math prerequisites .- MLDS
    QP -. testing theory .- PDS
    TDE[The-Distinguished-Engineer: Python, DSA, system design, LLMs, MLOps] --- MLE[ML engineer]
    TDE -. software practice .- MLDS
    DENG[The-Data-Engineer: SQL, modeling, pipelines, warehouses] --- DE[Data engineer]
    DENG -. SQL depth .- AN
```

Use [the Vault Map](../00-Start-Here/Vault-Map.md) as the routing table: when a topic has a home elsewhere, the note here links to it and adds only the data-science angle.

## Worked examples

All numbers below are computed in [code/what_data_science_is_and_the_role_landscape.py](code/what_data_science_is_and_the_role_landscape.py) from the rubric above.

### Example 1: which roles are neighbors?

Cosine similarity of the rubric rows gives each role's nearest neighbor:

| Role | Nearest role | Cosine |
| :--- | :--- | --: |
| Data analyst | Product DS | 0.929 |
| Product DS | Data analyst | 0.929 |
| ML DS | Product DS | 0.832 |
| ML engineer | ML DS | 0.830 |
| Data engineer | ML engineer | 0.815 |
| Quant researcher | ML DS | 0.773 |

The roles form a chain: analyst, product DS, ML DS, ML engineer, data engineer, with the quant researcher hanging off the ML data scientist.
The ML engineer is almost equidistant from the ML data scientist (0.830) and the data engineer (0.815), which is exactly why MLE job descriptions vary so much between companies.
The least similar pair is data engineer and quant researcher, at 0.449: they share SQL and code, and little else.

### Example 2: planning a transition

Gap vectors for common moves:

| Move | Gap (levels to gain) | Total |
| :--- | :--- | --: |
| Analyst to product DS | statistics +1, experimentation +2, ML +1 | 4 |
| Analyst to ML DS | ML modeling +3, software engineering +1 | 4 |
| ML DS to ML engineer | software engineering +1, data infra +2 | 3 |
| Data engineer to ML engineer | statistics +1, experimentation +1, ML +2 | 4 |
| ML DS to quant researcher | statistics +1, quant finance +3 | 4 |

The totals are similar, but the shape is not.
The analyst-to-product move spreads across three adjacent skills taught in sections [06](../06-Statistics-for-Data-Science/README.md) and [07](../07-Experimentation-and-Causal-Inference/README.md) of this vault.
The analyst-to-ML move concentrates three levels in one new skill, sections [08](../08-Machine-Learning-Foundations/README.md) to [11](../11-Deep-Learning/README.md), which is a longer climb.
The ML DS to quant move needs three levels of a skill this vault does not teach, so the plan lives in The-Quant-Prep.

### Example 3: the shared core

Across analyst, product DS, ML DS and ML engineer, the skills everyone needs at working level or above are SQL, statistics, experimentation, software engineering, data infrastructure and communication.
ML modeling and quant finance are the two missing: analysts can do their job without ML modeling, and none of the four roles needs quant finance.
That is the argument for [section 01](README.md) and the statistics sections coming before machine learning in this vault.

## Pitfalls

- **Reading the title instead of the job.**
  "Data scientist" at one company is a SQL analyst and at another a research engineer; read the day-to-day tasks and the artifact shipped, then place the role on the map.
- **Treating prediction as explanation.**
  A highly accurate model does not tell you what will happen if you change an input; causal questions need [experiments or causal methods](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).
- **Learning tools before questions.**
  Tools change every few years; framing, statistics and evaluation do not.
  Start with [problem framing](03-Problem-Framing-and-Success-Metrics.md) and the [lifecycle](02-The-Data-Science-Lifecycle.md).
- **Underestimating data engineering.**
  Most project time goes to getting and cleaning data; a data scientist who cannot write SQL or reason about pipelines waits on others.
- **Skipping communication.**
  Analysis that the decision maker does not understand changes nothing; [storytelling](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md) is a core skill, not a soft extra.
- **Over-reading the skills matrix.**
  It is a rubric for planning, not a measurement; recompute it with your own weights for the roles you are targeting.

## Flashcards

#flashcards/ds/found

Give a one-line operational definition of data science.
?
Decision support under uncertainty, delivered through code: if no decision changes, it was data processing, not data science.

What are Breiman's two cultures?
?
Data modeling assumes a stochastic model of how the data were generated and reads conclusions from its parameters.
Algorithmic modeling treats the process as a black box and judges a model only by predictive accuracy on new data.

Which two questions place any data role on the role map?
?
What artifact does it ship (answer, experiment readout, model, pipeline, strategy), and who consumes it (a person or a machine)?

How does a product data scientist differ from an ML data scientist?
?
The product data scientist ships causal answers and experiment readouts for people to decide on; the ML data scientist ships models whose predictions machines act on.

Why is the ML engineer role so variable across companies?
?
It sits between the ML data scientist and the data engineer, almost equally similar to both (cosine 0.830 and 0.815 on the rubric), so companies lean it either way.

What is a skill-gap vector for a role transition?
?
The skill-by-skill positive part of target minus current levels, $\max(t - c, 0)$: what you must gain, ignoring skills you already exceed.

Which vault owns probability theory and linear algebra, and which owns system design and MLOps platforms?
?
The-Quant-Prep owns probability, statistics theory and linear algebra; The-Distinguished-Engineer owns system design, Python the language and MLOps platforms.

What does Conway's "danger zone" warn about?
?
Hacking skills plus domain knowledge without statistics: people who can produce plausible-looking analyses without knowing whether the results are real.

Why does a highly accurate model not answer "what happens if we change X"?
?
Prediction exploits correlations in the observed data; intervening breaks the mechanisms that produced those correlations, so causal questions need experiments or causal identification.

## Connections

- Next: [The Data Science Lifecycle](02-The-Data-Science-Lifecycle.md) for how a project runs, and [Problem Framing and Success Metrics](03-Problem-Framing-and-Success-Metrics.md) for how it starts.
- Career: [Data Science Interview Loop and Preparation Plan](../18-Interview-Playbook/01-Data-Science-Interview-Loop-and-Preparation-Plan.md) and [Building a Data Science Portfolio](../19-Projects-and-Case-Studies/05-Building-a-Data-Science-Portfolio.md).
- In The-Quant-Prep: [how quant interviews work](https://github.com/shreejitverma/The-Quant-Prep/blob/main/13-Interview-Playbook/01-How-Quant-Interviews-Work.md), for the quant researcher path.
- In The-Distinguished-Engineer: [interview preparation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/README.md) for behavioral rounds and resumes, and [MLOps and data platforms](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/README.md) for the ML engineer path.
- In The-Data-Engineer: [the data engineering vault](https://github.com/shreejitverma/The-Data-Engineer) for the data engineer path.
- Labs: [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap) (a topic-by-topic roadmap with short scripts) and [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path) (a full course outline from Python to deep learning).

## Further reading

- Donoho, "50 Years of Data Science", *Journal of Computational and Graphical Statistics* 26 (2017): the clearest argument for what data science is and how it relates to statistics.
- Breiman, ["Statistical Modeling: The Two Cultures"](https://doi.org/10.1214/ss/1009213726), *Statistical Science* 16 (2001), with the discussion by Cox and Efron.
- Provost and Fawcett, *Data Science for Business* (2013), chapters 1 and 2: data-analytic thinking and the canonical task types.
- Robinson and Nolis, *Build a Career in Data Science* (Manning, 2020): role types, company types and the job search.
- Conway, ["The Data Science Venn Diagram"](http://drewconway.com/zia/2013/3/26/the-data-science-venn-diagram) (2010).
- Davenport and Patil, ["Data Scientist: The Sexiest Job of the 21st Century"](https://hbr.org/2012/10/data-scientist-the-sexiest-job-of-the-21st-century), *Harvard Business Review* (2012): the article that named the role, useful for historical context.
