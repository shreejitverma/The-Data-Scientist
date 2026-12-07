---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [end-to-end-project-checklist, reproducible-data-science-projects]
est_hours: 2
sources: [Robinson and Nolis - Build a Career in Data Science 2020 ch 4, Cawley and Talbot - On over-fitting in model selection and subsequent selection bias in performance evaluation - JMLR 2010, Efron and Tibshirani - An Introduction to the Bootstrap 1993, Wilson et al - Good enough practices in scientific computing - PLOS Computational Biology 2017]
---

# Building a Data Science Portfolio

A portfolio is evidence that you can take a vague question to a defensible answer without supervision.
Reviewers skim quickly, and they look for judgment: a real question, honest baselines, stated uncertainty, and a result someone could reproduce.

## TL;DR

- Three to five deep projects beat twenty tutorials; each should answer a question someone would pay to have answered.
- Lead every write-up with the question, the answer and its uncertainty; put the method second.
- Report the baseline: 92 percent accuracy on 90 percent majority-class data is a 20 percent error reduction, not a triumph.
- Never pick the best of many models on the test set you report: the best of 100 coin-flip models scores 0.59 on a 200-row test set.
- Report intervals: a test AUC on 300 rows carries a 95 percent interval about 0.12 wide.

## Learning objectives

- Choose portfolio projects that signal the role you want.
- Structure a project write-up so a reviewer gets the answer in the first screen.
- Report results with baselines and uncertainty, and avoid selection-inflated metrics.
- Make a project reproducible with one command.
- Decide where and how to showcase each project.

## Core concepts

### What reviewers look for

A hiring manager or interviewer reading a portfolio asks four questions, roughly in this order:

1. **Is the question real?** Someone could make a decision with the answer.
2. **Is the answer honest?** Baselines, held-out evaluation, intervals and stated limitations.
3. **Did they do the unglamorous parts?** Acquiring and cleaning messy data, framing, choosing metrics.
4. **Can I run it or at least follow it?** A clean repository, a short README, pinned environment.

Model sophistication comes far behind these; a well-framed logistic regression with a clear decision beats a fine-tuned transformer on a Kaggle dataset with no question.

> [!tip] Intuition
> A portfolio project is a work sample, not a homework assignment.
> Write it the way you would write for a manager who has to act on it.

### Choosing projects by target role

| Target track | Projects that signal it | Example |
| :--- | :--- | :--- |
| Analyst | Own data acquisition, cleaning, EDA, a clear chart-driven story, SQL | City 311 complaints: which neighborhoods wait longest, and why |
| Product | A metric definition, an experiment or quasi-experiment, a decision memo | Did a pricing change on a public app store listing move ratings? Difference-in-differences against similar apps |
| ML | A full model lifecycle: framing, validation design, error analysis, a served model or batch job | Forecast bike-share demand by station with a backtest and a scheduled retraining script |

Cover the track you want first, and add one project that shows breadth.
For each, follow the stages in the [End-to-End Project Checklist](01-End-to-End-Project-Checklist.md); the three case studies in this section ([churn](02-Case-Study-Churn-Prediction.md), [A/B test](03-Case-Study-AB-Test-Analysis.md), [forecasting](04-Case-Study-Demand-Forecasting.md)) model the write-up structure.

```mermaid
flowchart TD
    A[Candidate project idea] --> B{Would someone act on the answer?}
    B -- no --> X[Drop or reframe]
    B -- yes --> C{Can you get the data yourself?}
    C -- no --> D[Find a public or scrapable source, or drop]
    C -- yes --> E{Does it fit your target track?}
    E -- no --> F[Keep only as the breadth project]
    E -- yes --> G{Is it overdone: Titanic, MNIST, Iris?}
    G -- yes --> H[Add a real twist or drop]
    G -- no --> I[Build it through the checklist]
```

### Data you acquired yourself

Using a cleaned Kaggle CSV skips the part of the job that takes most of the time.
Projects built on data you collected (a public API, a government portal, a scrape done legally and politely, your own app logs) show acquisition, cleaning and judgment about data quality.
See [APIs and Web Scraping](../04-Data-Acquisition-and-Wrangling/02-APIs-and-Web-Scraping.md) for the mechanics and the legal and ethical limits, and [Datasets and Competitions](../20-Resources/05-Datasets-and-Competitions.md) for sources.

### The write-up

Structure each project README like the case studies:

| Section | Content | Length |
| :--- | :--- | :--- |
| Title and one-line answer | The question and the answer with its uncertainty | 2 lines |
| Why it matters | Who would act on this, and what decision changes | 3 to 5 lines |
| Data | Source, time range, size, known quality problems | A short table |
| Approach | Validation design, baselines, models, in order | A diagram and 5 to 10 lines |
| Results | Primary metric against baseline, with intervals; one key chart | A table and one figure |
| Limitations and next steps | What could be wrong and what you would do with more time | 3 to 6 bullets |
| Reproduce | One command, environment file, data download step | A code block |

This is the [pyramid principle](../05-EDA-and-Visualization/09-Data-Storytelling-and-Communicating-Results.md): answer first, then support.

### Honest results

Three habits separate credible results from impressive-looking ones.

**Baselines.**
Always report the dummy baseline next to the model.
The informative number is often the error reduction relative to it:

$$
\text{error reduction} = \frac{\text{err}_{\text{baseline}} - \text{err}_{\text{model}}}{\text{err}_{\text{baseline}}} .
$$

**No selection on the test set.**
Every model, feature set or threshold you try and then choose by its test score makes the reported test score optimistic.
The maximum of $K$ noisy estimates is biased upward even when every model is equally good; this is the same winner's curse that inflates backtests.
Select on validation or cross-validation, then read the test set once ([Splits and Cross-Validation](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)).

**Intervals.**
A metric on a finite test set is an estimate.
A percentile bootstrap (resample test rows with replacement, recompute the metric, take the 2.5th and 97.5th percentiles) gives a usable interval; its width shrinks roughly like $1/\sqrt{n}$.
See [Nonparametric Methods and Permutation Tests](../06-Statistics-for-Data-Science/06-Nonparametric-Methods-and-Permutation-Tests.md).

### Reproducibility

A reviewer who can run your project in five minutes trusts it.

- One repository per project, with the layout from [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md): `data/raw` (never edited), `src/`, `notebooks/`, `reports/`.
- A pinned environment (`uv.lock`, `environment.yml` or `requirements.txt` with versions).
- A single entry point (`make all`, `uv run python -m project.pipeline`) that downloads data, trains, evaluates and writes figures.
- Fixed seeds, and notebooks that pass restart-and-run-all.
- Large or private data replaced by a download script or a small synthetic sample.

### Showcasing

| Channel | Best for | Notes |
| :--- | :--- | :--- |
| GitHub repository with a strong README | Every project | Pin your best 3 to 6 repositories on your profile |
| Blog post or article | Analyst and product projects | Explains reasoning to non-specialists; link the repository |
| Interactive app (Streamlit, Dash) | ML and analytics demos | Keep it running or record a short video; see [Dashboards and Data Apps](../05-EDA-and-Visualization/08-Dashboards-and-Data-Apps.md) |
| Rendered notebook | Exploratory work | Clean it: no dead cells, no 200-line outputs |
| Resume bullet | All | Lead with the outcome and the number |

A strong resume bullet names the problem, the method and a measured result: "Forecast daily demand for 10 products with a global LightGBM model; cut error about 44 percent against the seasonal-naive baseline in a 6-origin backtest."
Resume craft in general is covered in [The-Distinguished-Engineer's resume guide](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/02-Resume/resume_guide.md).

## Worked examples

All numbers are computed in [code/building_a_data_science_portfolio.py](code/building_a_data_science_portfolio.py).

### Example 1: the honest headline

A project reports 92 percent accuracy on data where 90 percent of rows belong to one class.

- Majority-class error is 0.10; the model's error is 0.08.
- The error reduction is $(0.10 - 0.08)/0.10 = 20$ percent.

"Reduces classification errors by 20 percent against always predicting the majority class" is the honest headline; "92 percent accurate" invites the reviewer to discover the base rate and discount everything else.

### Example 2: picking the winner on the test set

Labels are pure coin flips, so every model's true accuracy is 0.50.
Try 100 random models, score each on the same 200-row test set, and report the best; repeat the whole exercise 500 times.

- The reported (best) test accuracy averages 0.588.
- The same selected models score 0.498 on fresh data.

Nothing was learned; the 0.09 gap is pure selection.
With real models the bias is smaller but has the same sign, and it grows with the number of things you tried and shrinks with the test-set size.

### Example 3: how wide is a test AUC?

A classifier with true AUC near 0.80 is evaluated on test sets of two sizes, with 2,000 bootstrap resamples each:

| Test rows | AUC | 95 percent bootstrap interval | Width |
| :--- | :--- | :--- | :--- |
| 300 | 0.797 | 0.735 to 0.857 | 0.122 |
| 3,000 | 0.793 | 0.771 to 0.813 | 0.041 |

Ten times the data narrows the interval by a factor of 2.95, close to $\sqrt{10} \approx 3.16$.
On a 300-row test set, two models whose AUCs differ by 0.03 cannot be ranked from these numbers alone.

## Pitfalls

- **Tutorial projects.**
  Titanic, MNIST and Iris show that you can follow instructions; reviewers skip them.
  Fix: pick a question you care about and data you had to get yourself, or add a genuine twist to a classic dataset.
- **Method-first write-ups.**
  A README that opens with "I used XGBoost" buries the answer.
  Fix: question and answer first, method second.
- **Metrics without context.**
  Fix: report the baseline, the error reduction and an interval.
- **Test-set shopping.**
  Fix: choose models on validation data, keep a log of everything tried, and read the test set once.
- **Unrunnable repositories.**
  Fix: pin the environment, provide one command and a data download step, and test it from a fresh clone.
- **Breadth without depth.**
  Twenty shallow notebooks signal less than three finished projects.
  Fix: finish fewer projects, each through limitations and next steps.
- **Leaking private or personal data.**
  Fix: never publish credentials, employer data or personal information; use public or synthetic data ([Ethics and Privacy](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md)).

## Flashcards

#flashcards/ds/proj

What four questions does a reviewer ask of a portfolio project, in order?
?
Is the question real, is the answer honest, did they do the unglamorous data work, and can I run or follow it.

How should a project write-up open?
?
With the question and the answer, including its uncertainty; method and details come after.

A model scores 92 percent accuracy where the majority class is 90 percent: what is the honest headline?
?
A 20 percent reduction in errors against always predicting the majority class: $(0.10 - 0.08)/0.10$.

Why does choosing the best of many models by test score inflate the reported score?
?
The maximum of many noisy estimates is biased upward; in the simulation the best of 100 coin-flip models scored 0.588 on the test set and 0.498 on fresh data.

How wide is a 95 percent bootstrap interval for an AUC near 0.80 on 300 test rows, and how does it scale?
?
About 0.12 wide; it shrinks roughly like $1/\sqrt{n}$, to about 0.04 at 3,000 rows.

What makes a portfolio project reproducible for a reviewer?
?
A pinned environment, one command that runs the pipeline end to end, a data download step, fixed seeds and notebooks that pass restart-and-run-all.

Why prefer data you acquired yourself over a cleaned Kaggle CSV?
?
It demonstrates acquisition, cleaning and data-quality judgment, which is most of the real job and invisible in pre-cleaned data.

What does a strong resume bullet for a project contain?
?
The problem, the method and a measured result against a baseline, for example the error removed in a backtest.

## Connections

- Before this: [End-to-End Project Checklist](01-End-to-End-Project-Checklist.md) and [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md).
- Models to copy: [Churn Prediction](02-Case-Study-Churn-Prediction.md), [A/B Test Analysis](03-Case-Study-AB-Test-Analysis.md) and [Demand Forecasting](04-Case-Study-Demand-Forecasting.md).
- Next: [Take-Home Assignments and Presentations](../18-Interview-Playbook/06-Take-Home-Assignments-and-Presentations.md) and [The Data Science Interview Loop](../18-Interview-Playbook/01-Data-Science-Interview-Loop-and-Preparation-Plan.md).
- In The-Distinguished-Engineer: [Project Portfolio Ideas](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/07-Project-Portfolio/README.md) for software and systems projects that pair well with a data portfolio, and the [resume guide](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/02-Resume/resume_guide.md).
- Labs: [DataCamp guided projects](../90-Archive/19-Projects/DataCamp-Projects) as short, complete examples, and [Unique Things](../90-Archive/19-Projects/Unique-Things), a collection of small projects built on self-collected data (YouTube, FRED, flights, chess), the kind of originality reviewers look for.

## Further reading

- Robinson and Nolis, *Build a Career in Data Science* (2020), chapter 4: building a portfolio and what hiring managers look for.
- Cawley and Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation", *Journal of Machine Learning Research* 11 (2010): why selecting on the evaluation set inflates results.
- Efron and Tibshirani, *An Introduction to the Bootstrap* (1993): the percentile interval used here.
- Wilson et al., "Good enough practices in scientific computing", *PLOS Computational Biology* (2017): practical reproducibility habits for small projects.
