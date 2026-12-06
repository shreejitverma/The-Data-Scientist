---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [logistic-regression, classification-metrics]
est_hours: 2.5
sources: [Manning Raghavan and Schutze - Introduction to Information Retrieval ch 13, Domingos and Pazzani - On the optimality of the simple Bayesian classifier under zero-one loss - Machine Learning 1997, Ng and Jordan - On discriminative vs generative classifiers - NIPS 2001, Rennie Shih Teevan and Karger - Tackling the poor assumptions of naive Bayes text classifiers - ICML 2003, McCallum and Nigam - A comparison of event models for naive Bayes text classification - AAAI Workshop 1998, https://scikit-learn.org/stable/modules/naive_bayes.html]
---

# Naive Bayes

Naive Bayes is Bayes' rule plus one bold simplification: features are independent given the class.
The assumption is almost always false, yet the classifier is fast, needs little data, and remains a hard baseline to beat for text.

## TL;DR

- Score each class by $\log P(y) + \sum_j \log P(x_j \mid y)$ and predict the largest; the independence assumption turns one hard density into many easy one-dimensional ones.
- Pick the variant by feature type: Gaussian for continuous, multinomial for counts, Bernoulli for presence or absence, complement for imbalanced text.
- Laplace smoothing adds a pseudo-count $\alpha$ to every feature count, so one unseen word cannot veto a class.
- It ranks well even when independence fails, but its probabilities are overconfident: duplicating a feature 10 times left AUC at about 0.86 and raised log loss from about 0.464 to about 1.873.
- It converges with few examples but to a worse limit when features are dependent: logistic regression pulled clearly ahead by 200 rows and finished at about 0.77 against about 0.65 accuracy.

## Learning objectives

- Derive the naive Bayes classifier from Bayes' rule and the conditional-independence assumption.
- Compute a multinomial naive Bayes prediction with Laplace smoothing by hand.
- Choose among Gaussian, multinomial, Bernoulli and complement naive Bayes.
- Explain why it classifies well despite wrong independence, and why its probabilities are poor.
- Place naive Bayes against logistic regression on the generative versus discriminative trade-off.

## Core concepts

### From Bayes' rule to a classifier

For class $y$ and features $x = (x_1, \dots, x_p)$,

$$
P(y \mid x) = \frac{P(y)\,P(x \mid y)}{P(x)} \propto P(y)\,P(x \mid y).
$$

Estimating the joint density $P(x \mid y)$ in $p$ dimensions needs enormous data.
Naive Bayes assumes the features are conditionally independent given the class:

$$
P(x \mid y) = \prod_{j=1}^p P(x_j \mid y)
\quad\Longrightarrow\quad
\hat y = \arg\max_y \Big[\log P(y) + \sum_{j=1}^p \log P(x_j \mid y)\Big].
$$

Each $P(x_j \mid y)$ is a one-dimensional estimate (a mean and variance, or a count ratio), so training is a single pass of counting.
Work in logs: a product of thousands of small probabilities underflows to zero in floating point.

> [!info] Covered in depth elsewhere
> Bayes' rule, the odds form and the difference between independence and conditional independence are in [The-Quant-Prep: Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md).

> [!tip] Intuition
> In log-odds form each feature adds its own piece of evidence, $\log\frac{P(x_j \mid \text{spam})}{P(x_j \mid \text{ham})}$, to the prior log-odds.
> Naive Bayes is a scoring rule where every feature votes independently, which is exactly why correlated features vote twice.

### The variants

| Variant | Feature model $P(x_j \mid y)$ | Typical data | scikit-learn |
| :--- | :--- | :--- | :--- |
| Gaussian | Normal with class-specific mean and variance | Continuous measurements | `GaussianNB` |
| Multinomial | Word $j$ drawn with probability $\theta_{yj}$ each time a token is drawn | Word or event counts, TF-IDF | `MultinomialNB` |
| Bernoulli | Feature $j$ present with probability $\theta_{yj}$; absence is evidence too | Binary indicators, short texts | `BernoulliNB` |
| Complement | Multinomial fitted on all classes except $y$, then inverted | Imbalanced text classes | `ComplementNB` |
| Categorical | Category frequency per class | Label-encoded categorical features | `CategoricalNB` |

For mixed feature types, fit one variant per block and add their log-likelihoods, or bin the continuous features.

### Multinomial naive Bayes and Laplace smoothing

For text, $x_j$ counts how often word $j$ appears.
The estimate of $\theta_{yj} = P(\text{word } j \mid y)$ with smoothing is

$$
\hat\theta_{yj} = \frac{N_{yj} + \alpha}{N_y + \alpha V},
$$

where $N_{yj}$ is the count of word $j$ in class-$y$ documents, $N_y$ the total token count of the class, and $V$ the vocabulary size.

Without smoothing ($\alpha = 0$), a word never seen in class $y$ has $\hat\theta_{yj} = 0$, so any document containing it gets probability exactly 0 for that class, regardless of all other evidence.
$\alpha = 1$ is Laplace's add-one rule; $\alpha < 1$ (Lidstone) is often better for large vocabularies, so tune it by cross-validation.

### Why it works when the assumption is wrong

Classification only needs the right class to have the highest score, not correct probabilities.
Dependence between features distorts the scores, but often in the same direction for every class, leaving the arg max intact.
Domingos and Pazzani (1997) showed naive Bayes can be optimal under zero-one loss on problems with strong dependence.

The cost lands on the probabilities.
If a feature is duplicated $m$ times, its evidence is counted $m$ times, so the log-odds are inflated and probabilities are pushed toward 0 and 1.
Text is full of such redundancy ("New" and "York"), so naive Bayes probabilities are typically extreme.
Use it for ranking and classification, and calibrate before reading its outputs as probabilities ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).

### Generative versus discriminative

Naive Bayes is generative: it models $P(x \mid y)P(y)$.
Logistic regression is discriminative: it models $P(y \mid x)$ directly.
For Gaussian features with shared variances, naive Bayes implies a log-odds that is linear in $x$, the same functional form as logistic regression; the two differ only in how the coefficients are estimated.

Ng and Jordan (2001) made the trade-off precise:

- Naive Bayes approaches its asymptotic error with a number of examples logarithmic in $p$; logistic regression needs a number linear in $p$.
- When the independence assumption is wrong, naive Bayes's asymptotic error is higher.

So naive Bayes tends to win with little data and lose with a lot, especially when features are correlated.

```mermaid
flowchart TD
    A[Classification task] --> B{Features?}
    B -- word or event counts --> C{Classes imbalanced?}
    C -- yes --> D[ComplementNB]
    C -- no --> E[MultinomialNB]
    B -- binary presence --> F[BernoulliNB]
    B -- continuous --> G[GaussianNB, or bin and use CategoricalNB]
    D --> H[Tune alpha by CV; compare with linear model on TF-IDF]
    E --> H
    F --> H
    G --> I[Compare with logistic regression; calibrate if probabilities matter]
```

### Where naive Bayes earns its place

- Text classification baselines: spam, topic, sentiment, routing tickets; train in seconds on millions of documents.
- Very small labeled sets, where its low variance matters most.
- Streaming and incremental learning: counts update with `partial_fit`.
- As a feature: the log-count ratios of multinomial NB make excellent features for a linear model (the NB-SVM idea of Wang and Manning 2012).

For text, compare it against logistic regression on TF-IDF features ([Bag of Words, TF-IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md)).

## Worked examples

All numbers below are computed in [code/naive_bayes.py](code/naive_bayes.py).

### Example 1: spam by hand

Training documents:

| Spam | Ham |
| :--- | :--- |
| win money now | meeting at noon |
| win prize money | project meeting now |
| claim prize now | lunch at noon |

The vocabulary has $V = 10$ words, and each class has $N_y = 9$ tokens, so every smoothed probability has denominator $9 + 10 = 19$.
Classify "win meeting now" with $\alpha = 1$ and equal priors:

| Word | Count in spam | $P(\cdot \mid \text{spam})$ | Count in ham | $P(\cdot \mid \text{ham})$ |
| :--- | ---: | ---: | ---: | ---: |
| win | 2 | 3/19 | 0 | 1/19 |
| meeting | 0 | 1/19 | 2 | 3/19 |
| now | 2 | 3/19 | 1 | 2/19 |

The spam score is proportional to $3 \cdot 1 \cdot 3 = 9$ and the ham score to $1 \cdot 3 \cdot 2 = 6$ (the common $19^{-3}$ and the equal priors cancel).
So $P(\text{spam} \mid \text{doc}) = 9/15 = 0.600$, matching `MultinomialNB(alpha=1)`.

Without smoothing, "meeting" has zero probability under spam and "win" has zero probability under ham, so both class scores are exactly zero and the posterior is $0/0$.
With $\alpha = 10^{-10}$ scikit-learn returns 0.667.
Each class has exactly one zero-count word, so the two near-zero factors cancel; because both classes also have three documents and nine tokens, the priors and the per-class denominators cancel too, and the answer comes from the remaining counts alone: $2 \cdot 2 = 4$ for spam ("win", "now") against $2 \cdot 1 = 2$ for ham ("meeting", "now"), and $4/6 = 0.667$.
The result rests on a tie in zero counts: one more unseen query word in either class would push that class's score far below the other's, whatever the rest of the document said.

### Example 2: correlated features inflate confidence

One informative feature separates two classes; it is then copied $m$ times, so the copies are perfectly correlated.
Gaussian naive Bayes trained on 4,000 rows and tested on 4,000:

| Copies $m$ | Accuracy | ROC AUC | Log loss |
| ---: | ---: | ---: | ---: |
| 1 | about 0.78 | about 0.86 | about 0.464 |
| 3 | about 0.78 | about 0.86 | about 0.666 |
| 10 | about 0.78 | about 0.86 | about 1.873 |

Only the likelihood part of each class score is multiplied by $m$; the prior is not, so the ranking is essentially unchanged but the decision threshold moves.
With fitted priors of 0.493 and 0.507, about 25 of the 4,000 test decisions near the boundary flip at $m = 3$ and about 26 at $m = 10$, while accuracy stays about 0.78.
The probabilities get steadily worse: with 10 copies the log loss is four times the single-copy value.
Logistic regression on the same 10 copies has log loss about 0.463, because it fits the weights jointly and splits the credit.

### Example 3: variants on imbalanced text

A synthetic corpus with a 2,000-word vocabulary and four classes in proportions 70, 15, 10 and 5 percent; each class boosts 40 of its own words.
2,000 training and 5,000 test documents:

| Model | Accuracy | Macro-F1 |
| :--- | ---: | ---: |
| MultinomialNB | about 0.84 | about 0.66 |
| ComplementNB | about 0.88 | about 0.77 |
| BernoulliNB | about 0.82 | about 0.55 |
| Logistic regression ($C = 0.1$) | about 0.88 | about 0.76 |

Complement NB estimates each class's parameters from the other classes' documents, which have far more data for small classes, and it lifts macro-F1 by about 0.12 over multinomial NB.
Bernoulli NB throws away counts and does worst on documents this long.
Complement NB matches a logistic regression with a fixed, untuned $C = 0.1$ here, at a fraction of the training cost.

### Example 4: fast to learn, worse in the limit

Twenty Gaussian features with small mean shifts between two classes, averaged over 20 training samples per size and scored on 20,000 test rows.
Logistic regression uses a weak fixed penalty, $C = 100$, to stand in for the unpenalized fit of Ng and Jordan.
A linear-programming feasibility check finds all 20 of the independent-feature 50-row samples and 17 of the 20 correlated ones perfectly separable.
On a separable sample the unpenalized optimum does not exist, so its accuracy would depend on where the solver stopped.

| Rows | NB, independent features | LR, independent | NB, correlation 0.5 | LR, correlation 0.5 |
| ---: | ---: | ---: | ---: | ---: |
| 50 | about 0.78 | about 0.75 | about 0.64 | about 0.65 |
| 200 | about 0.85 | about 0.84 | about 0.64 | about 0.74 |
| 1,000 | about 0.86 | about 0.86 | about 0.65 | about 0.77 |
| 5,000 | about 0.87 | about 0.87 | about 0.65 | about 0.77 |

With independent features (the NB assumption holds), naive Bayes beats the nearly unpenalized logistic regression clearly at 50 rows and both meet at the same limit.
A moderate penalty, $C = 1$, is the other way to borrow strength with few rows: it lifts logistic regression on 50 rows of independent features to about 0.78, level with naive Bayes.
With equicorrelated features, naive Bayes plateaus at about 0.65 immediately, while logistic regression keeps learning to about 0.77.

## Pitfalls

- **Forgetting smoothing, or leaving $\alpha$ at its default without tuning.**
  Unseen features zero out classes; tune $\alpha$ on a log grid by CV.
- **Reading its probabilities as calibrated.**
  Redundant features push them to 0 and 1; calibrate, or use it only to rank.
- **Feeding negative values to MultinomialNB.**
  It expects counts or nonnegative weights such as TF-IDF; standardized features break it.
- **Using GaussianNB on skewed or multimodal features.**
  Transform (log) or bin them first; the Gaussian assumption per feature does matter.
- **Ignoring class imbalance in text.**
  Multinomial NB favors big classes; try ComplementNB and check macro-F1.
- **Learning priors from a resampled training set.**
  The prior $P(y)$ is part of the model; set `class_prior` or `fit_prior` deliberately when the deployment base rate differs.

## Flashcards

#flashcards/ds/sup

What assumption makes naive Bayes "naive"?
?
Features are conditionally independent given the class, so $P(x \mid y) = \prod_j P(x_j \mid y)$.

Write the naive Bayes decision rule in log form.
?
$\hat y = \arg\max_y [\log P(y) + \sum_j \log P(x_j \mid y)]$.

Write the Laplace-smoothed multinomial estimate.
?
$\hat\theta_{yj} = (N_{yj} + \alpha)/(N_y + \alpha V)$, with $\alpha = 1$ for add-one smoothing.

What goes wrong without smoothing?
?
A feature never seen in a class gets probability 0, so any document containing it scores exactly 0 for that class, whatever the other evidence.

Why does naive Bayes classify well even when features are dependent?
?
Classification only needs the correct class to have the highest score; dependence distorts scores but often preserves the arg max (Domingos and Pazzani 1997).

Why are naive Bayes probabilities usually overconfident?
?
Correlated features are counted as independent evidence, so the log-odds are inflated.
Ten copies of one feature kept AUC at about 0.86 but raised log loss from about 0.464 to about 1.873.

When does Bernoulli NB differ from multinomial NB?
?
Bernoulli uses only presence or absence and counts absent words as evidence; multinomial uses counts and ignores absent words.
Bernoulli suits short texts and binary features.

What does complement naive Bayes do and when should you use it?
?
It estimates each class's word distribution from all other classes' documents, which stabilizes small classes; use it for imbalanced text.

Naive Bayes or logistic regression with very few labeled rows?
?
Often naive Bayes: it reaches its asymptotic error with far fewer examples (Ng and Jordan 2001).
With plenty of data and correlated features, logistic regression usually wins.

## Connections

- Before this: [Logistic Regression](02-Logistic-Regression.md), its discriminative counterpart, and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Next: [Bag of Words, TF-IDF and Text Classification](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md), where naive Bayes is the first baseline, and [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md) to repair its probabilities.
- Related: [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for log-likelihood scoring and [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md).
- In The-Quant-Prep: [Conditional Probability and Bayes](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/02-Conditional-Probability-and-Bayes.md) for Bayes' rule and conditional independence.
- Labs: [Codebasics naive Bayes](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/14_naive_bayes) (Titanic and an email spam filter) and [text categorization lesson](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python).

## Further reading

- Manning, Raghavan and Schutze, *Introduction to Information Retrieval* (2008), chapter 13: multinomial and Bernoulli naive Bayes for text, with worked examples.
- Domingos and Pazzani, "On the optimality of the simple Bayesian classifier under zero-one loss", *Machine Learning* 29, 1997.
- Ng and Jordan, "On discriminative vs. generative classifiers: a comparison of logistic regression and naive Bayes", *NIPS* 14, 2001.
- Rennie, Shih, Teevan and Karger, "Tackling the poor assumptions of naive Bayes text classifiers", *ICML* 2003: complement naive Bayes.
- McCallum and Nigam, "A comparison of event models for naive Bayes text classification", AAAI Workshop on Learning for Text Categorization, 1998.
- Wang and Manning, "Baselines and bigrams: simple, good sentiment and topic classification", *ACL* 2012: NB-SVM.
- [scikit-learn user guide: naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html).
