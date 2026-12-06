---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [data-types-measurement-and-data-quality, pandas-data-model-indexing-and-selection]
est_hours: 3
sources: [Tukey - Exploratory Data Analysis - Addison-Wesley 1977, Tukey - The future of data analysis - Annals of Mathematical Statistics 1962, Wickham Cetinkaya-Rundel and Grolemund - R for Data Science 2nd ed ch 10, Peng and Matsui - The Art of Data Science 2015, Leek and Peng - What is the question - Science 2015, Kaufman Rosset and Perlich - Leakage in data mining - KDD 2011]
---

# Exploratory Data Analysis Workflow

Exploratory data analysis (EDA) is the disciplined first conversation with a dataset: you ask it questions, look at the answers, and let the surprises shape the next question.
Done well, it catches the broken column, the leaking feature and the wrong unit before they cost you a model or a decision.

## TL;DR

- EDA is question-driven: write the questions down first, then let each answer generate the next one; aimless plotting is not EDA.
- Every dataset gets the same mechanical first look: shape and types, duplicates, missingness, ranges and impossible values, cardinality, constant columns and the target rate.
- Screen for leakage early: a single column that predicts the target almost perfectly (single-feature AUC near 1) is usually information from the future, not a great feature.
- Sentinel codes (`-1`, `999`, `1900-01-01`) masquerade as real values and silently bias every summary; convert them to missing before you compute anything.
- Keep a findings log as you go: each entry is an observation, its evidence, and the decision or follow-up it triggers.
- Tukey's stance still holds: exploration finds the questions, confirmation (tests, held-out data) answers them, and you never confirm on the data that suggested the hypothesis.

## Learning objectives

- Turn a vague business ask into three to five concrete analytical questions before opening the data.
- Run a reproducible first-look profile and interpret every line of it.
- Detect duplicates, sentinel codes, inconsistent category labels, constant and ID-like columns.
- Screen features for target leakage with single-feature AUC and missingness checks.
- Keep a findings log that a colleague can audit and that feeds the cleaning and modeling steps.
- Explain the difference between exploratory and confirmatory analysis and why mixing them inflates false discoveries.

## Core concepts

### Tukey's philosophy: detective work before the trial

John Tukey split data analysis into two activities.
Exploratory analysis is detective work: look for clues, patterns and anomalies with minimal assumptions.
Confirmatory analysis is the trial: test a pre-stated hypothesis with controlled error rates.

> [!tip] Intuition
> "Far better an approximate answer to the right question, which is often vague, than an exact answer to the wrong question, which can always be made precise." (Tukey, 1962)
> EDA is how you find out which question is the right one.

Two consequences shape everything below:

- Exploration is cheap and plentiful, so it generates many candidate patterns; most of them are noise.
- A pattern discovered in a dataset cannot be confirmed by that same dataset, because you chose to look at it after seeing it.
  Confirm on a held-out split, a new time period or an experiment.

### The workflow

```mermaid
flowchart TD
    A[Business ask] --> B[Write 3 to 5 analytical questions and the decision each supports]
    B --> C[First look: structure, quality, target, leakage screen]
    C --> D{Data fit for the questions?}
    D -- no --> E[Log the problem, fix or re-scope, ask the data owner]
    E --> C
    D -- yes --> F[Univariate: each variable alone]
    F --> G[Bivariate and multivariate: relationships with the target and each other]
    G --> H[Log findings: observation, evidence, decision]
    H --> I{New question raised?}
    I -- yes --> F
    I -- no --> J[Summarize: answers, caveats, hypotheses to confirm on fresh data]
```

The loop is the point: a finding in the bivariate step often sends you back to check a single column, and a quality problem sends you back to the data owner.

### Start with questions, not with plots

Leek and Peng distinguish six kinds of question: descriptive, exploratory, inferential, predictive, causal and mechanistic.
Naming the kind tells you what evidence will count as an answer.

| Vague ask | Analytical question | Kind | Decision it supports |
| :--- | :--- | :--- | :--- |
| "Why are we losing customers?" | Which customer attributes differ most between churners and stayers in the last 6 months? | Exploratory | Where to focus retention research |
| "Is support hurting us?" | Does churn rate rise with the number of support tickets, within each plan? | Exploratory, then causal | Whether to fund a support-quality project |
| "Can we predict churn?" | Can attributes known 30 days before renewal rank churners above stayers? | Predictive | Whether to build a retention model |

The third row already fixes the prediction point ("known 30 days before renewal"), which is exactly what the leakage screen below enforces.

### The first-look checklist

Run this on every new table, in code, so it is repeatable when the data refreshes.

| Check | pandas | What it catches |
| :--- | :--- | :--- |
| Shape, dtypes, memory | `df.shape`, `df.dtypes`, `df.memory_usage(deep=True)` | Numbers stored as strings, dates as objects, unexpected row counts |
| Grain | `df[key].is_unique`, `df.duplicated().sum()` | Duplicate rows, a join that fanned out, the wrong unit of observation |
| Missingness | `df.isna().mean()` | Columns that are mostly empty; missingness that depends on the target |
| Ranges | `df.describe()`, min and max per column | Negative ages, future dates, percentages above 100, unit mix-ups |
| Cardinality | `df.nunique()` | Constant columns, ID-like columns, free-text masquerading as a category |
| Category labels | `value_counts()` | `"Pro"` vs `"pro"` vs `"pro "`; typos; "N/A" as a real level |
| Target | `y.mean()` or `y.describe()` | Class imbalance, a target defined differently than you thought |
| Leakage screen | single-feature AUC or correlation with the target | Columns created after the outcome |

> [!info] Covered in depth elsewhere
> Measurement levels and the data-quality dimensions live in [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md).
> Fixing what the first look finds is the job of the [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md).

### Spotting target leakage during EDA

Leakage is information in a feature that would not be available at prediction time.
It usually enters through columns recorded after the outcome: a cancellation reason, a refund flag, a "closed date", a final diagnosis code.

The cheapest screen is to score each column on its own.
For a binary target, the single-feature ROC AUC (symmetrized as $\max(\text{AUC}, 1-\text{AUC})$ so direction does not matter) says how well that column alone ranks positives above negatives.
For columns with missing values, also score the missingness indicator, because many leaks look like "filled only for positives".

$$
\text{flag column } j \text{ if } \max\big(\text{AUC}_j,\ 1-\text{AUC}_j\big) > 0.9 \text{ and nothing in the domain explains it.}
$$

A flagged column is not automatically a leak, but it must be explained by someone who knows when it is written.

> [!warning] Common mistake
> Celebrating a feature with AUC 0.97 on its own.
> Real-world single features rarely exceed 0.8; one that does is guilty until its timestamp is proven innocent.
> See [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) for leakage during preprocessing and validation.

### The findings log

Keep a running log next to the notebook, one row per finding:

| # | Observation | Evidence | Decision or follow-up |
| :--- | :--- | :--- | :--- |
| 1 | 40 exact duplicate rows | `df.duplicated().sum() == 40` | Drop; ask the owner whether the export double-counts |
| 2 | `age == -1` in 82 rows | min of age is -1 | Treat as missing; confirm the code with the owner |
| 3 | `cancellation_reason` predicts churn with AUC 0.97 | single-feature screen | Exclude from models: written after churn |

The log is what turns EDA from private exploration into an auditable input to cleaning, modeling and the final write-up.
It also records what you ruled out, which saves the next analyst from repeating it.

### Exploratory versus confirmatory

Every plot you look at is an implicit hypothesis test.
Look at twenty segments and one will show a "significant" difference at the 5 percent level by chance alone.
The [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md) note shows how aggregation can even reverse a real effect.

Practical rules:

- Label every EDA finding as a hypothesis, not a result.
- Hold out a slice of data (or a later time window) that EDA never touches, and confirm the few findings that matter on it.
- Count how many comparisons you made; [multiple-comparison theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) explains why the count matters.

## Worked examples

All numbers below are computed in [code/exploratory_data_analysis_workflow.py](code/exploratory_data_analysis_workflow.py).
The data are a synthetic subscription table of 5,000 customers with problems planted on purpose, so we can check that the first look finds them.

### Example 1: the first look finds every planted problem

The profile function reports:

- 5,040 rows and 10 columns, of which 40 are exact duplicate rows: the true grain is 5,000 customers.
- `country` is constant (every row is `"US"`), so it carries no information.
- `customer_id` is ID-like (unique per row), so it must never be a model feature.
- `age` has 82 negative values, all equal to `-1`: a sentinel for "unknown", not a real age.
- `monthly_spend` is 2.5 percent missing; `cancellation_reason` is 90.2 percent missing.
- The churn rate is 10.4 percent.

The single-feature AUC screen ranks the columns:

| Column | Single-feature AUC |
| :--- | ---: |
| `cancellation_reason` (missingness indicator) | 0.972 |
| `tenure_months` | 0.642 |
| `support_tickets` | 0.620 |
| `days_since_login` | 0.600 |
| `plan`, `monthly_spend`, `age`, `customer_id` | about 0.50 to 0.51 |

The cancellation reason is filled for 94 percent of churners and for no one else, so its missingness alone almost separates the classes.
It is written after the customer leaves, so it is a leak.
The honest features top out at 0.64, which is what real churn signals look like.

### Example 2: five plan labels that are really three

`plan` has five distinct values: `basic`, `basic ` (trailing space), `pro`, `Pro` and `enterprise`.
`df["plan"].str.strip().str.lower()` reduces them to three.
Any group-by before this fix splits the basic and pro customers into two groups each, and their churn rates would be compared as if they were different plans.

### Example 3: a question-driven pass

Question: do customers who contact support more often churn more?
After dropping duplicates and turning the `-1` ages into missing values:

| Support tickets | Churn rate | Customers |
| :--- | ---: | ---: |
| 0 | 6.7% | 1,470 |
| 1 | 8.0% | 1,802 |
| 2 | 14.3% | 1,118 |
| 3+ | 19.3% | 610 |

Churn rises with every bucket, almost tripling from zero tickets to three or more.
This is a hypothesis, not a causal finding: tickets may signal a struggling customer rather than cause churn.
The next questions write themselves: does the pattern hold within each plan, and within tenure bands?

The sentinel also matters: the mean age is 47.8 with the `-1` codes included and 48.6 after converting them to missing.
A 0.8-year shift is small here, but the same mistake with `999` codes would move the mean the other way by years.

## Pitfalls

- **Plotting everything without a question.**
  Write the questions and the decision each one supports before opening the data; stop exploring a branch when it no longer informs a decision.
- **Profiling once by hand.**
  Put the first look in a function so it reruns on every refresh; a manual check catches today's problems and misses next month's.
- **Trusting summaries before checking sentinel codes.**
  Look at the min, max and most frequent values of every numeric column; replace codes such as `-1`, `999` and `9999` with missing values first.
- **Ignoring the grain.**
  Confirm what one row means and that the key is unique; a duplicated join silently doubles revenue and halves rates.
- **Missing a leak because it is a missingness pattern.**
  Score missingness indicators in the leakage screen, and ask the data owner when each column is written relative to the outcome.
- **Confirming on the exploration data.**
  Keep a holdout that EDA never touches; treat every EDA finding as a hypothesis.
- **Not writing things down.**
  An unlogged finding is lost the moment the notebook is rerun; the log is also the backbone of the final write-up.

## Flashcards

#flashcards/ds/viz

What distinguishes exploratory from confirmatory data analysis?
?
Exploratory analysis generates hypotheses with few assumptions; confirmatory analysis tests a pre-stated hypothesis with controlled error rates.
A pattern found by exploring must be confirmed on data that did not suggest it.

Name six checks in a first-look profile.
?
Shape and dtypes, duplicates and the grain, missingness per column, ranges and impossible values, cardinality (constant and ID-like columns), and the target rate.
Add category-label consistency and a leakage screen.

How does the single-feature AUC screen catch leakage?
?
Score each column (and each missingness indicator) alone against the target; a value above about 0.9 is suspicious because real single features rarely rank that well, so check when the column is written.

Why must sentinel codes be converted to missing before any summary?
?
Codes such as -1 or 999 are treated as real values, so means, variances, correlations and model fits are biased toward the code.

What is a findings log and why keep one?
?
A running table of observation, evidence and decision for every finding.
It makes EDA auditable, feeds cleaning and modeling, and records what was ruled out.

Why can missingness itself be a leak?
?
A column filled only after the outcome (a cancellation reason, a closed date) is present almost only for positives, so its missingness indicator separates the classes.

Which Tukey quote captures the purpose of EDA?
?
"Far better an approximate answer to the right question, which is often vague, than an exact answer to the wrong question, which can always be made precise."

You looked at 20 customer segments and one shows a significant difference at the 5 percent level.
What do you conclude?
?
Nothing yet: about one in twenty segments differs at that level by chance alone.
Treat it as a hypothesis and confirm it on held-out data or a later period.

Name the six kinds of data-analysis question in Leek and Peng's taxonomy.
?
Descriptive, exploratory, inferential, predictive, causal and mechanistic.

## Connections

- Before this: [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md) and [pandas Data Model, Indexing and Selection](../03-Python-Data-Stack/03-pandas-Data-Model-Indexing-and-Selection.md).
- Next: [Univariate Analysis and Distributions](02-Univariate-Analysis-and-Distributions.md), then [Bivariate and Multivariate Analysis](03-Bivariate-and-Multivariate-Analysis.md).
- Fixing what you find: [Data Cleaning Workflow](../04-Data-Acquisition-and-Wrangling/04-Data-Cleaning-Workflow.md), [Missing Data](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md) and [Outliers](../04-Data-Acquisition-and-Wrangling/06-Outliers-and-Anomalous-Values.md).
- Leakage in modeling: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).
- Where EDA sits in a project: [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md).
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) explains why many exploratory looks inflate false discoveries.
- In The-Data-Engineer: [profiling at the source with SQL](https://github.com/shreejitverma/The-Data-Engineer) when the table is too big to pull into pandas.
- Labs: [Exploratory Data Analysis in Python](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python) (read, clean and validate, distributions, relationships) and [churn data analysis](../90-Archive/05-EDA-and-Visualization/Data-Analysis).

## Further reading

- Tukey, *Exploratory Data Analysis*, Addison-Wesley (1977): the founding text; read the first chapters for the mindset.
- Tukey, "The future of data analysis", *Annals of Mathematical Statistics* 33 (1962): the case for data analysis as a science of its own.
- Wickham, Cetinkaya-Rundel and Grolemund, *R for Data Science* 2nd ed. (2023), chapter "Exploratory data analysis" ([r4ds.hadley.nz](https://r4ds.hadley.nz/EDA.html)): a compact, question-driven treatment that transfers directly to pandas.
- Peng and Matsui, *The Art of Data Science* (2015): the epicycle of analysis, setting expectations and comparing them with data.
- Leek and Peng, "What is the question?", *Science* 347 (2015): the six question types.
- Kaufman, Rosset and Perlich, "Leakage in data mining: formulation, detection, and avoidance", KDD (2011): real competition leaks and how to detect them.
