---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [principles-of-effective-visualization]
est_hours: 3
sources: [Knaflic - Storytelling with Data - Wiley 2015, Minto - The Pyramid Principle, Duarte - Resonate - Wiley 2010, Heath and Heath - Made to Stick - Random House 2007, Gigerenzer and Hoffrage - How to improve Bayesian reasoning without instruction frequency formats - Psychological Review 1995, Kay Kola Hullman and Munson - When (ish) is my bus - CHI 2016, Hullman Resnick and Adar - Hypothetical outcome plots outperform error bars and violin plots - PLOS ONE 2015, Mauboussin and Mauboussin - If you say something is likely how likely do people think it is - Harvard Business Review 2018, Spiegelhalter - The Art of Statistics - Pelican 2019]
---

# Data Storytelling and Communicating Results

An analysis changes nothing until someone acts on it, and people act on what they understand and remember.
Storytelling here is not decoration: it is the discipline of leading with the answer, showing only the evidence that supports it, and stating the uncertainty honestly enough that the decision-maker can weigh it.

## TL;DR

- Know the audience and the decision before writing: what do they need to decide, what do they already believe, and how much time will they give you?
- Write the big idea in one sentence (your point of view plus what is at stake) and make everything else serve it.
- Lead with the answer: the pyramid principle puts the conclusion first, then the supporting arguments, then the evidence; executives read the first paragraph and the slide titles.
- Every chart gets an action title that states the finding ("Basic-plan churn nearly doubled after the June price rise"), one accent color for the point, and direct labels.
- Communicate uncertainty as ranges in the reader's units: "between a \$18k loss and a \$658k gain per month, most likely about \$320k" beats "p = 0.064".
- Use natural frequencies and absolute risks: "9 of the 98 people who test positive have the condition" is understood far better than "PPV is 9.2 percent", and "doubles the risk" can mean 2 in 10,000 becoming 4.

## Learning objectives

- Analyze an audience and frame the decision an analysis supports.
- Write a one-sentence big idea and a storyline that supports it.
- Structure a memo, executive summary or slide deck with the pyramid principle and SCQA.
- Turn an exploratory chart into an explanatory one with an action title, decluttering and annotation.
- Communicate uncertainty with intervals, scenarios, natural frequencies and calibrated language.
- Recognize and avoid misleading framings such as relative-only risks and unlabeled error bars.

## Core concepts

### Exploratory versus explanatory

Exploratory analysis is for you: dozens of charts to find what is true (see [EDA Workflow](01-Exploratory-Data-Analysis-Workflow.md)).
Explanatory communication is for them: a few charts, chosen and designed to make one point.
The most common failure is showing the audience the exploration, all 30 charts in the order you made them, and hoping they find the conclusion you did.

> [!tip] Intuition
> Do not make the reader repeat your analysis.
> You did the work to find the one insight; hand it over first, then show just enough evidence for them to trust it.

### Audience and the big idea

Before building anything, answer:

| Question | Why it matters |
| :--- | :--- |
| Who exactly is the audience? | A VP, an engineering team and a regulator need different depth and vocabulary |
| What decision will they make? | Defines what counts as relevant evidence |
| What do they believe now? | Tells you whether you are confirming or overturning, and what objections to pre-empt |
| How will they consume it? | Live presentation, a memo read alone, a slide forwarded without you |
| What is the cost of being wrong either way? | Sets how much uncertainty detail they need |

Then write the **big idea** (a term Knaflic adapts from Duarte's *Resonate*): one complete sentence that states your point of view and what is at stake.

- Weak: "Q3 churn analysis."
- Strong: "Reversing the Basic-plan price rise would keep more revenue through retained customers than the higher price brings in."

If you cannot write that sentence, the analysis is not finished.

### Structure: the pyramid principle and SCQA

Barbara Minto's pyramid principle: start with the answer, group the supporting arguments beneath it, and support each with evidence.
Readers who stop early still get the conclusion.

```mermaid
flowchart TD
    A[Answer: reverse the Basic price rise] --> B[Churn on Basic nearly doubled right after the change]
    A --> C[No other plan or segment moved]
    A --> D[Lost revenue from churn exceeds the price gain]
    B --> B1[Monthly churn chart with the change marked]
    C --> C1[Small multiples by plan and region]
    D --> D1[Revenue model with a range]
```

The introduction often follows **SCQA**:

- **Situation**: what the reader already knows and accepts ("Basic is our largest plan").
- **Complication**: what changed or is at risk ("since June, Basic churn has nearly doubled").
- **Question**: what this raises ("was it the price rise, and what should we do?").
- **Answer**: your recommendation, which the rest of the document supports.

### Formats

| Format | Structure | Tips |
| :--- | :--- | :--- |
| Executive summary | Answer and recommendation in the first two sentences; three supporting bullets; the ask and its deadline | Fits on one screen; no jargon; numbers rounded to what matters |
| Memo (one to six pages) | SCQA intro, sections in pyramid order, appendix for methods | Narrative prose forces complete reasoning in a way bullet slides do not |
| Slide deck | One message per slide, stated as the slide title; titles read in sequence tell the whole story | Draft the titles first (a "ghost deck"), then build each chart to prove its title |
| Notebook or report for peers | Question, data, method, results, limitations, next steps | Reproducible; still lead with the result |

> [!example] The headline test
> Read only the titles of your slides, or only the first sentence of each section of your memo.
> If that sequence does not tell the story and land the recommendation, restructure before polishing charts.

### From exploratory chart to explanatory chart

The makeover below applies the [principles](04-Principles-of-Effective-Visualization.md) to a default plot:

1. Replace the descriptive title with an **action title** that states the finding.
2. Grey out the context; give the **one series that matters** the only accent color.
3. Replace the legend with **direct labels** at the line ends.
4. **Annotate** the cause or the event at the point where it happened.
5. Remove borders, heavy gridlines and markers that add no information; fix the axis label units.
6. Check that the chart still makes sense printed in grayscale and to a colorblind reader.

![Before and after: a default multi-line plot, and the same data with an action title, one accent color, an annotation and direct labels](assets/chart-makeover-before-after.png)

### Communicating uncertainty

Decision-makers need to know how wrong you might be, in units they care about.

- **Give ranges, not just points**: "about 8 percent, plausibly anywhere from roughly zero to 16 percent" (an interval, here from Example 2), and say what the interval means.
- **Translate into decision units**: dollars, customers, days, not standard errors or p-values.
- **Use scenarios** when the uncertainty is about assumptions rather than sampling: low, base and high cases with the assumption that drives each.
- **Show uncertainty visually**: intervals with a labeled meaning, gradient or quantile dot plots (Kay et al.), or animated hypothetical outcomes (Hullman et al.), which lay readers interpret more accurately than error bars.
- **Use calibrated words carefully**: surveys find people attach widely different probabilities to words such as "likely" or "probably" (Mauboussin and Mauboussin), so pair words with numbers.
- **Separate what you know from what you assume**, and state the main limitation in the summary, not only in the appendix.

Statistical significance is not the decision: a non-significant result with a wide interval that is mostly positive and a cheap, reversible change may still be worth shipping, and a significant result with a tiny effect may not be.
See [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).

### Natural frequencies and absolute risk

Gigerenzer and Hoffrage showed that people reason about conditional probabilities far better when they are given as counts of people ("natural frequencies") rather than as percentages.
The same applies to risk: relative risks ("doubles the risk") sound alarming or impressive regardless of the base rate, while absolute risks ("from 2 in 10,000 to 4 in 10,000") let the reader judge.
Always give the absolute numbers, and add the relative figure only alongside them.

The probability theory behind Example 1 is Bayes' rule, covered in [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md); the skill here is saying it so a non-specialist gets it right.

## Worked examples

All numbers below are computed in [code/data_storytelling_and_communicating_results.py](code/data_storytelling_and_communicating_results.py); the makeover figure comes from the same file run with `--figures`, on simulated churn data.

### Example 1: the same result in two languages

A screening test has 90 percent sensitivity and a 9 percent false-positive rate, for a condition with 1 percent prevalence.

- Percentages: "the positive predictive value is 9.2 percent."
- Natural frequencies: "Of 1,000 people, 10 have the condition and 9 of them test positive. Of the 990 who do not, 89 also test positive. So of the 98 people who test positive, only 9 have the condition."

Both say $P(\text{condition} \mid \text{positive}) = 0.092$; the second is the one people get right.

### Example 2: an A/B result in business terms

Control converts 1,000 of 10,000 visitors (10.0 percent); treatment converts 1,080 of 10,000 (10.8 percent).

- Lift: 0.8 percentage points, or 8 percent relative.
- 95% confidence interval for the lift: $-0.05$ to $1.65$ percentage points; $z = 1.85$, two-sided $p = 0.064$.
- At 1,000,000 visitors a month and \$40 per conversion, the central estimate is \$320,000 a month, with a 95% range from about an \$18,000 loss to a \$658,000 gain.

Weak write-up: "The result was not statistically significant (p = 0.064)."
Strong write-up: "The new page most likely adds about \$320k a month; the data rule out a meaningful loss (at worst about \$18k) and allow a gain as large as \$660k. Because the change is cheap to reverse, we recommend shipping it and monitoring for four weeks."
The test itself is analyzed in [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md); this example is about how to say it.

### Example 3: "doubles the risk"

A side effect rises from 2 in 10,000 to 4 in 10,000 people.

- Relative: a 100 percent increase, "doubles the risk".
- Absolute: 0.02 percentage points, or one extra case for every 5,000 people treated.

Both are true; only the pair lets a reader weigh it against the benefit.

### Example 4: the makeover's title is a computed claim

In the simulated data, Basic-plan monthly churn averaged 4.2 percent from January to May and 7.9 percent from June to December, a ratio of 1.89; Pro, Team and Enterprise stayed near 2.5, 1.9 and 1.0 percent.
"Nearly doubled" is therefore an accurate title, while "doubled" would overstate it; an action title is a claim, and it must be checked like any other number.

## Pitfalls

- **Presenting the exploration.**
  Cut to the charts that support the big idea; move the rest to an appendix.
- **Burying the conclusion.**
  Put the answer and the recommendation in the first two sentences and in the slide titles.
- **Descriptive titles.**
  "Churn by month" makes the reader find the point; "Basic churn nearly doubled after June" gives it to them.
- **Reporting p-values instead of effects.**
  Give the effect size and its interval in decision units; significance alone does not tell anyone what to do.
- **Relative risks without base rates.**
  Always state absolute numbers; add relative changes only alongside them.
- **Vague probability words.**
  Pair "likely" with a number or a range.
- **Hiding limitations.**
  State the main caveat in the summary; it builds trust and stops the result from being over-applied.
- **One deck for every audience.**
  Re-cut the story for each audience's decision, vocabulary and time.

## Flashcards

#flashcards/ds/viz

What is the "big idea" of a data story?
?
A single complete sentence that states your point of view and what is at stake for the audience, which every chart and section must support.

State the pyramid principle.
?
Start with the answer, then group the supporting arguments, then the evidence for each, so a reader who stops early still gets the conclusion.

What does SCQA stand for?
?
Situation, complication, question, answer: a structure for introductions that leads to the recommendation.

What is an action title?
?
A chart or slide title that states the finding (for example "Basic churn nearly doubled after June") rather than describing the variables.

Rephrase "PPV is 9.2 percent" (1 percent prevalence, 90 percent sensitivity, 9 percent false positives) as natural frequencies.
?
Of 1,000 people, 10 have the condition and 9 test positive; of the 990 without it, 89 test positive; so 9 of the 98 positives have the condition.

How should you report an A/B test with p = 0.064 and a 95 percent interval from -0.05 to 1.65 percentage points?
?
As an effect with a range in business units (about \$320k a month, from roughly an \$18k loss to a \$658k gain) and a recommendation that weighs it against reversibility and cost, not as "not significant".

Why report absolute rather than only relative risk?
?
Relative changes hide the base rate: "doubles the risk" can mean 2 in 10,000 becoming 4 in 10,000, one extra case per 5,000 people.

Why pair probability words with numbers?
?
People attach widely different probabilities to words such as "likely", so words alone cause miscommunication.

What is the headline test for a deck or memo?
?
Read only the slide titles or first sentences in order; if they do not tell the story and land the recommendation, restructure before polishing charts.

## Connections

- Before this: [Principles of Effective Visualization](04-Principles-of-Effective-Visualization.md).
- Related: [Dashboards and Data Apps](08-Dashboards-and-Data-Apps.md) for recurring questions, and [Exploratory Data Analysis Workflow](01-Exploratory-Data-Analysis-Workflow.md) for the findings log that feeds the story.
- Numbers to communicate: [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md) and [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).
- Where it is tested: [Take-Home Assignments and Presentations](../18-Interview-Playbook/06-Take-Home-Assignments-and-Presentations.md) and [Building a Data Science Portfolio](../19-Projects-and-Case-Studies/05-Building-a-Data-Science-Portfolio.md).
- In The-Quant-Prep: [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) for the base-rate reasoning behind natural frequencies.
- In The-Distinguished-Engineer: the [RFC template](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/09-Engineering-Leadership/01-Technical-Writing/rfc_template.md) applies the same answer-first, decision-oriented structure to engineering proposals.
- Labs: [Sharing visualizations with others](../90-Archive/05-EDA-and-Visualization/Data-Visualization-with-Matplotlib/Sharing-visualizations-with-others.py) and [Data Visualization for Everyone](../90-Archive/05-EDA-and-Visualization/Data-Visualization-for-Everyone).

## Further reading

- Knaflic, *Storytelling with Data*, Wiley (2015): context, the big idea, decluttering and focus, with many before-and-after makeovers.
- Minto, *The Pyramid Principle: Logic in Writing and Thinking*: the answer-first structure used by consulting firms.
- Spiegelhalter, *The Art of Statistics* (2019): communicating risk, uncertainty and natural frequencies.
- Gigerenzer and Hoffrage, "How to improve Bayesian reasoning without instruction: frequency formats", *Psychological Review* 102(4) (1995).
- Kay, Kola, Hullman and Munson, "When (ish) is my bus? User-centered visualizations of uncertainty in everyday, mobile predictive systems", CHI (2016): quantile dot plots.
- Hullman, Resnick and Adar, "Hypothetical outcome plots outperform error bars and violin plots for inferences about reliability of variable ordering", *PLOS ONE* (2015).
- Mauboussin and Mauboussin, "If you say something is 'likely,' how likely do people think it is?", *Harvard Business Review* (2018).
- Heath and Heath, *Made to Stick*, Random House (2007): why simple, concrete, unexpected messages are remembered.
