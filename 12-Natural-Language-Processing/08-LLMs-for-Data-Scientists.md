---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [transformer-models-for-nlp, classification-metrics, effect-sizes-and-practical-significance]
est_hours: 3
sources: [Gilardi Alizadeh and Kubli - ChatGPT outperforms crowd workers for text-annotation tasks - PNAS 2023, Ziems et al - Can Large Language Models Transform Computational Social Science - Computational Linguistics 2024, Cohen - A Coefficient of Agreement for Nominal Scales - Educational and Psychological Measurement 1960, Rogan and Gladen - Estimating prevalence from the results of a screening test - American Journal of Epidemiology 1978, Northcutt Jiang and Chuang - Confident Learning - JAIR 2021, Shumailov et al - AI models collapse when trained on recursively generated data - Nature 2024]
---

# LLMs for Data Scientists

Large language models are a new instrument for data work: they label, classify, extract and generate text on demand.
Treat them like any other measurement instrument: estimate their error against a gold standard, propagate that error into your conclusions, and watch it drift.

## TL;DR

- Good uses: bootstrapping labels, zero- or few-shot classification, extraction into a schema, normalizing messy categories, summarizing open-ended responses, and generating candidate synthetic examples.
- Always hold out human-labeled gold data; report accuracy with a confidence interval, per-class errors and chance-corrected agreement (Cohen's kappa).
- Counting LLM labels gives biased prevalence estimates; correct with sensitivity and specificity measured on the gold set.
- Random label noise mostly washes out when you train on LLM labels; systematic errors are learned and reproduced.
- Pin model versions and re-run the gold set on every change; a provider update is a change to your measuring stick.
- At high volume, distill: use the LLM to label, train a small model, and serve the small model if it matches on the gold set.

## Learning objectives

- Design an LLM labeling or extraction workflow with a gold set, a development set and a frozen test set.
- Compute and interpret agreement statistics and confidence intervals for LLM labels.
- Correct a prevalence estimate for labeler error and quantify the remaining uncertainty.
- Predict how LLM label noise affects a model trained on those labels.
- Decide between an LLM, a fine-tuned small model and a classical baseline using accuracy, cost, latency and stability.

## Core concepts

### What LLMs are good for in data work

| Task | Pattern | Watch out for |
| :--- | :--- | :--- |
| Labeling for training data | Prompt with guidelines and a few examples; label a pool | Systematic errors become model errors |
| Classification in production | Zero- or few-shot prompt, constrained output | Cost and latency at volume; drift across versions |
| Extraction | Fields into a JSON schema | Hallucinated fields; normalization of values |
| Normalizing categories | Map free-text entries to a taxonomy | Unstable mappings for ambiguous items |
| Summarizing open text | Themes from survey or support text | Unverifiable summaries; sample and check |
| Synthetic data | Generate examples for rare classes or tests | Low diversity, distribution mismatch, contamination |
| Analysis assistant | Draft code and queries | Verify every number by running the code |

The mechanics of prompting, sampling and structured output are owned by The-Distinguished-Engineer and are linked in Connections.
This note covers the statistics around them.

### The workflow

```mermaid
flowchart TD
    A[Define the task and written guidelines] --> B[Human-label a gold set: dev split and frozen test split]
    B --> C[Iterate prompts on the dev split only]
    C --> D[Evaluate once on the test split: accuracy with CI, per-class errors, kappa]
    D --> E{Good enough for the decision?}
    E -- no --> F[Fix guidelines, add examples, or fall back to human labels]
    F --> C
    E -- yes --> G{Volume high or latency tight?}
    G -- yes --> H[Distill: LLM labels train a small model, verified on the gold test split]
    G -- no --> I[Use the LLM directly with a pinned version]
    H --> J[Monitor: re-run gold set on model changes, track label distribution]
    I --> J
```

Two disciplines carry over from classical ML: never tune the prompt on the test split ([Train, Validation and Test Splits](../08-Machine-Learning-Foundations/03-Train-Validation-Test-Splits-and-Cross-Validation.md)), and choose metrics from the decision the labels feed ([Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).

Not executed: a provider-agnostic sketch, where `call_llm` wraps your provider's SDK with a pinned model version, temperature 0 and a structured-output schema.

```python
LABELS = ["billing", "bug", "feature_request", "other"]
PROMPT = """Classify the support ticket into exactly one label: {labels}.
Guidelines: {guidelines}
Ticket: {text}
Answer with JSON: {{"label": "..."}}"""


def label(text: str) -> str:
    out = call_llm(PROMPT.format(labels=LABELS, guidelines=GUIDELINES, text=text))
    lab = json.loads(out)["label"]
    return lab if lab in LABELS else "INVALID"  # count invalid outputs, never drop them
```

### Measuring agreement

Accuracy against gold labels is the headline, with a confidence interval because gold sets are small.
For a proportion $\hat p = k/n$ use the Wilson interval rather than the normal approximation:

$$
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} .
$$

Agreement can be high by chance when one class dominates; Cohen's kappa corrects for it:

$$
\kappa = \frac{p_o - p_e}{1 - p_e},
$$

where $p_o$ is observed agreement and $p_e$ the agreement expected if both labelers labeled independently at their own marginal rates.
Compare LLM-human kappa with human-human kappa on the same items: the second is the ceiling, and low human-human agreement means the guidelines, not the model, need work.

To compare two prompts or models on the same items, use a paired test on the items where they disagree (McNemar), not two separate intervals.

### Prevalence estimation with an imperfect labeler

If the LLM labels every document and you report the share labeled positive, the estimate is biased whenever errors are asymmetric.
With true prevalence $\pi$, sensitivity $Se$ and specificity $Sp$, the expected labeled rate is $\pi Se + (1-\pi)(1-Sp)$; solving gives the Rogan-Gladen estimator

$$
\hat\pi = \frac{\hat p_{\text{LLM}} + \widehat{Sp} - 1}{\widehat{Se} + \widehat{Sp} - 1},
$$

with $Se$ and $Sp$ estimated on the gold set.
Its uncertainty is dominated by the gold set, so bootstrap the gold sample to get an interval.
The same logic applies to any downstream statistic built from model labels (prediction-powered inference, Angelopoulos et al. 2023, generalizes it).

### Training on LLM labels

Label noise that is random with respect to the input mostly averages out with enough data: the model learns the majority label for each region of feature space.
Noise that depends on the input (the LLM misreads sarcasm, negation, a dialect, a product line) is a different target function, and a student model learns it faithfully.
Find systematic errors by slicing the gold-set disagreements by input features before scaling up.
Confident learning (Northcutt et al., 2021) and its `cleanlab` implementation flag likely label errors from out-of-fold predictions.

### Synthetic data

LLM-generated examples can fill rare classes, create test cases and stress-test models.
Their risks: low diversity (many near-duplicates), a distribution that differs from production text, leakage of benchmark content, and quality decay when models are trained recursively on generated data (Shumailov et al., 2024).
Use synthetic data for training or augmentation if it helps on real validation data, and never as the evaluation set.

### Cost, latency, stability and privacy

- **Cost** is tokens times price; at volume a fine-tuned encoder or a TF-IDF model costs almost nothing per prediction ([Transformer Models for NLP](06-Transformer-Models-for-NLP.md)).
- **Latency** of an API call is far above a local model; batch interfaces trade latency for price.
- **Stability**: pin the model version; even at temperature 0 outputs are not guaranteed identical across runs or versions; re-run the gold set whenever anything changes and monitor the label distribution ([Monitoring Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md)).
- **Privacy**: sending customer text to an external API is a data transfer; check contracts, redact identifiers and follow [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).

> [!tip] Intuition
> An LLM is a fast, cheap, slightly biased annotator that never gets tired and occasionally changes its mind when the vendor ships an update.
> Everything you would do to manage a team of human annotators applies: guidelines, gold questions, agreement, audits.

## Worked examples

All numbers below are computed in [code/llms_for_data_scientists.py](code/llms_for_data_scientists.py).
The LLM is simulated with a stated error profile so that every estimate can be checked against the truth; the procedures are the ones you would run on real output.

### Example 1: 93 percent agreement, kappa 0.59

On 200 tickets with 20 human-labeled positives, the LLM and the human agree on 12 positives and 174 negatives; the LLM misses 8 positives and adds 6 false positives.

- Observed agreement $p_o = 186/200 = 0.930$.
- Marginals: human 10 percent positive, LLM 9 percent, so $p_e = 0.1 \times 0.09 + 0.9 \times 0.91 = 0.828$.
- $\kappa = (0.930 - 0.828)/(1 - 0.828) = 0.593$, matching `cohen_kappa_score`.
- A labeler that always says "negative" agrees 90 percent of the time and has $\kappa = 0$.

### Example 2: how big must the gold set be?

An LLM that is right 88 percent of the time:

| Gold items | 95 percent Wilson interval for accuracy |
| ---: | :--- |
| 100 | 0.802 to 0.930 |
| 300 | 0.838 to 0.912 |
| 1,000 | 0.858 to 0.899 (width 0.040) |

With 100 items you cannot tell an 82 percent labeler from a 92 percent one.
Comparing two prompts on the same 300 items, where prompt A alone is right on 31 items and prompt B alone on 15, McNemar's exact test gives $p = 0.026$.

### Example 3: correcting a prevalence estimate

50,000 documents have a true positive rate of 0.1019.
A simulated LLM with sensitivity 0.85 and specificity 0.95 labels 0.1307 of them positive, overstating prevalence by 28 percent because false positives from the large negative class outnumber missed positives.
On a gold sample of 1,000 the estimated sensitivity is 0.804 and specificity 0.942, and the Rogan-Gladen estimate is 0.0970.
Bootstrapping the gold sample gives a 95 percent interval of 0.077 to 0.118, which contains the truth; the gold set, not the 50,000 LLM labels, sets the precision.

### Example 4: random versus systematic label noise

Two-phrase reviews ("the film was not dull the film was good"), 51.1 percent of which contain a negation, are labeled three ways for 6,000 training examples; a TF-IDF bigram logistic regression is tested on 3,000 gold-labeled reviews.
The accuracies come from a solver, so they are approximate: each 1.00 is above 0.99, and the last row is about right, within 0.02.

| Training labels | Test accuracy | Accuracy on reviews with a negation |
| :--- | ---: | ---: |
| Gold, only 500 examples | 1.00 | 1.00 |
| Gold, 6,000 | 1.00 | 1.00 |
| 26.0 percent flipped at random | 1.00 | 1.00 |
| 26.0 percent flipped, all errors on reviews with a negation | 0.91 | 0.82 |

The same error rate is harmless when random and costly when systematic.
The first row is also a reminder that for a clean, narrow task a few hundred gold labels and a linear model may be all you need.

### Example 5: cost arithmetic

With assumed prices of 1 dollar per million input tokens and 5 dollars per million output tokens (illustrative; use your provider's current prices), labeling 200,000 documents of 600 input and 30 output tokens costs about 150 dollars.
A 2,000-item human gold set at an assumed 0.50 dollars per label costs 1,000 dollars.
The gold set is the expensive part, and it is the part you cannot skip.

## Pitfalls

- **No gold set.**
  Without human labels you cannot measure the LLM's error, correct estimates or detect drift; budget for them first.
- **Tuning prompts on the evaluation items.**
  Keep a frozen test split; iterate on a dev split only.
- **Reporting the raw share of LLM labels as a prevalence.**
  Correct for sensitivity and specificity and report an interval.
- **Dropping invalid or refused outputs.**
  Count them as errors or as a separate class; dropping them biases every metric.
- **Assuming temperature 0 means reproducible.**
  Store prompts, model versions and raw outputs; re-run the gold set on changes.
- **Evaluating on synthetic data.**
  Synthetic examples can train or augment; only real, human-labeled data can evaluate.
- **Sending sensitive data to an external API without review.**
  Check data agreements, redact identifiers, or use a local model.
- **Using an LLM where a cheap model suffices.**
  Compare against TF-IDF plus logistic regression and a small fine-tuned encoder on the same gold set.

## Flashcards

#flashcards/ds/nlp

Why report Cohen's kappa alongside accuracy for LLM labels?
?
When one class dominates, high agreement happens by chance; kappa subtracts the agreement expected from the marginal rates, so an always-negative labeler scores 0.

Write Cohen's kappa.
?
$\kappa = (p_o - p_e)/(1 - p_e)$, with $p_o$ the observed agreement and $p_e$ the chance agreement from the two labelers' marginal rates.

How do you correct prevalence estimated from LLM labels?
?
Rogan-Gladen: $(\hat p + Sp - 1)/(Se + Sp - 1)$ with sensitivity and specificity estimated on a gold sample; bootstrap the gold sample for an interval.

Which label noise from an LLM hurts a student model more, random or systematic?
?
Systematic: input-dependent errors form a consistent wrong target that the student learns, while random flips mostly average out.

How do you compare two prompts on the same gold items?
?
A paired test on the discordant items, McNemar's test, rather than comparing two separate confidence intervals.

What sets the precision of a corrected LLM-based estimate?
?
Mostly the size of the human gold set used to estimate sensitivity and specificity, not the number of LLM-labeled items.

What is the distillation pattern for LLM classification at volume?
?
Label a large pool with the LLM, train a small model on those labels, and serve the small model if it matches the LLM on the human gold test set.

Why must the gold set be re-run when the provider updates the model?
?
A model update changes the measuring instrument; error rates and label distributions can shift silently, invalidating earlier accuracy estimates and corrections.

Can synthetic LLM-generated data be used as a test set?
?
No: it does not reflect the production distribution and can share the generator's biases; use it only for training or augmentation, validated on real data.

## Connections

- Before this: [Transformer Models for NLP](06-Transformer-Models-for-NLP.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) and [Effect Sizes and Practical Significance](../06-Statistics-for-Data-Science/05-Effect-Sizes-and-Practical-Significance.md).
- Related: [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md), [Monitoring Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md), [Privacy-Preserving Data Science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md), [Sequence Labeling and NER](05-Sequence-Labeling-and-Named-Entity-Recognition.md) for extraction metrics.
- In The-Distinguished-Engineer, Volume 02 Working With LLMs: [Sampling and Decoding](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_02_Sampling_and_Decoding.md) (why temperature 0 is not deterministic), [Prompt Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_03_Prompt_Engineering.md) and [Structured Output](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_04_Structured_Output.md).
- In The-Distinguished-Engineer, Volume 10 Evaluation and Observability: [Evals Are The Bottleneck](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_10_Evaluation_and_Observability/Chapter_01_Evals_Are_The_Bottleneck.md), [Eval Types and Graders](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_10_Evaluation_and_Observability/Chapter_02_Eval_Types_and_Graders.md) and [LLM As Judge](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_10_Evaluation_and_Observability/Chapter_05_LLM_As_Judge.md) for calibrating a judge against human labels.
- In The-Quant-Prep: [NLP and LLMs for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/09-NLP-and-LLMs-for-Finance.md) on using LLMs responsibly in research, including look-ahead leakage.
- Labs: [NLP cheat sheet](../90-Archive/12-NLP/NLP) for the classical pipeline that LLM labels can feed.

## Further reading

- Gilardi, Alizadeh and Kubli, "ChatGPT outperforms crowd workers for text-annotation tasks", *PNAS* 120(30), 2023.
- Ziems et al., "Can Large Language Models Transform Computational Social Science?", *Computational Linguistics* 50(1), 2024: where LLM annotation works and where it does not.
- Cohen, "A Coefficient of Agreement for Nominal Scales", *Educational and Psychological Measurement* 20(1), 1960.
- Rogan and Gladen, "Estimating prevalence from the results of a screening test", *American Journal of Epidemiology* 107(1), 1978.
- Angelopoulos, Bates, Fannjiang, Jordan and Zrnic, "Prediction-Powered Inference", *Science* 382, 2023.
- Northcutt, Jiang and Chuang, "Confident Learning: Estimating Uncertainty in Dataset Labels", *JAIR* 70, 2021.
- Shumailov et al., "AI models collapse when trained on recursively generated data", *Nature* 631, 2024.
