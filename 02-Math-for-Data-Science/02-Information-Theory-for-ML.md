---
type: concept
level: core
track: [ml]
status: solid
prereqs: [matrix-calculus-and-gradients-for-ml]
est_hours: 3
sources: [Cover and Thomas - Elements of Information Theory 2nd ed (Wiley 2006) ch 2, MacKay - Information Theory Inference and Learning Algorithms (CUP 2003) ch 2 and 8, Shannon - A Mathematical Theory of Communication - Bell System Technical Journal 1948, Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) sec 3.13 and 5.5, https://www.inference.org.uk/itila/book.html]
---

# Information Theory for ML

Information theory measures uncertainty and the cost of being wrong about a distribution.
Four quantities, entropy, cross-entropy, KL divergence and mutual information, explain why classifiers are trained with log loss, how decision trees choose splits, how language models are scored, and how feature relevance and distribution drift are measured.

## TL;DR

- Entropy $H(p) = -\sum_x p(x)\log p(x)$ is the average surprise of outcomes drawn from $p$: 1 bit for a fair coin, 0.469 bits for a 90/10 coin, maximal for the uniform distribution.
- Cross-entropy $H(p, q) = -\sum_x p(x)\log q(x)$ is the average surprise when outcomes come from $p$ but you predict with $q$; it equals $H(p) + D_{\mathrm{KL}}(p \Vert q)$, so minimizing it over $q$ minimizes KL.
- KL divergence is nonnegative, zero only when $q = p$, asymmetric, and infinite when $q$ gives zero probability to something $p$ allows.
- Log loss is cross-entropy against the labels; minimizing it is maximum likelihood, it is a proper scoring rule, and its gradient in the logit is $p - y$, which does not vanish when the model is confidently wrong.
- Mutual information $I(X; Y) = H(Y) - H(Y \mid X)$ measures any dependence, linear or not; information gain in decision trees is mutual information between a split and the label; perplexity is $e^{\text{cross-entropy}}$.

## Learning objectives

- Compute entropy, cross-entropy, KL divergence and mutual information for discrete distributions, in bits and nats.
- Derive the decomposition $H(p, q) = H(p) + D_{\mathrm{KL}}(p \Vert q)$ and use it to explain why cross-entropy is the classification loss.
- Compare the gradients of cross-entropy and squared error for a sigmoid output.
- Compute information gain for a decision-tree split and reproduce scikit-learn's entropy criterion.
- Compute and interpret perplexity for a language model, and the baseline log loss of a constant predictor.

## Core concepts

### Entropy: average surprise

The surprise (information content) of an outcome with probability $p$ is $-\log p$: certain events carry no information, rare events carry a lot.
Entropy is its expectation:

$$
H(X) = -\sum_x p(x)\log p(x) = \mathbb{E}[-\log p(X)].
$$

With $\log_2$ the unit is the **bit**, with $\ln$ the **nat**; $1$ nat $= 1/\ln 2 \approx 1.443$ bits.
Machine-learning libraries use nats; tree implementations and textbooks often use bits.

> [!tip] Intuition
> Entropy is the average number of yes-or-no questions an optimal questioner needs to pin down the outcome.
> A fair coin needs one; a fair die about 2.585; a coin that lands heads 90 percent of the time needs only 0.469 on average, if you encode long runs cleverly.

Properties:

- $0 \le H(X) \le \log K$ for $K$ outcomes, with the maximum at the uniform distribution.
- Joint and conditional entropy: $H(X, Y) = H(X) + H(Y \mid X)$, and conditioning never increases entropy on average, $H(Y \mid X) \le H(Y)$.
- Shannon's source coding theorem: no lossless code can use fewer than $H(X)$ bits per symbol on average, and codes can get arbitrarily close.

### Cross-entropy and KL divergence

If the data come from $p$ but you encode or predict with $q$, the average surprise is the cross-entropy:

$$
H(p, q) = -\sum_x p(x)\log q(x) = H(p) + D_{\mathrm{KL}}(p \Vert q), \qquad D_{\mathrm{KL}}(p \Vert q) = \sum_x p(x)\log\frac{p(x)}{q(x)} .
$$

KL divergence is the extra cost of using the wrong distribution.

| Property | Statement | Consequence |
| :--- | :--- | :--- |
| Gibbs' inequality | $D_{\mathrm{KL}}(p \Vert q) \ge 0$, equal to 0 iff $p = q$ | Cross-entropy is minimized by the true distribution |
| Asymmetry | $D_{\mathrm{KL}}(p \Vert q) \ne D_{\mathrm{KL}}(q \Vert p)$ in general | Not a distance; the direction is a modeling choice |
| Support | Infinite if $q(x) = 0$ where $p(x) > 0$ | Never predict a hard 0 or 1; clip or smooth probabilities |
| Invariance | Unchanged by any invertible reparameterization of $x$ (continuous case) | A property of distributions, not of coordinates |

> [!info] Which direction?
> Fitting $q$ by minimizing $D_{\mathrm{KL}}(p \Vert q)$ (forward KL, maximum likelihood) is **mass-covering**: $q$ must put probability everywhere $p$ does.
> Minimizing $D_{\mathrm{KL}}(q \Vert p)$ (reverse KL, variational inference) is **mode-seeking**: $q$ may ignore regions of $p$ but must not put mass where $p$ has none.
> Variational autoencoders and variational Bayes use the reverse direction ([autoencoders and VAEs](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md)).

Symmetric relatives: the Jensen-Shannon divergence $\tfrac12 D_{\mathrm{KL}}(p \Vert m) + \tfrac12 D_{\mathrm{KL}}(q \Vert m)$ with $m = (p + q)/2$ is bounded and finite; the population stability index used for drift monitoring is the symmetrized sum $D_{\mathrm{KL}}(a \Vert e) + D_{\mathrm{KL}}(e \Vert a)$ over bins ([monitoring and drift](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md)).

### Why cross-entropy is the classification loss

Three arguments, each sufficient:

**1. It is maximum likelihood.**
For labels $y_i$ and predicted class probabilities $q_\theta(y \mid x_i)$, the average negative log-likelihood is

$$
-\frac{1}{n}\sum_i \log q_\theta(y_i \mid x_i) = H(\hat p, q_\theta),
$$

the cross-entropy between the empirical label distribution $\hat p$ and the model.
Minimizing log loss is fitting by maximum likelihood, and in the limit it minimizes $D_{\mathrm{KL}}(p \Vert q_\theta)$ to the true conditional distribution.

**2. It is a proper scoring rule.**
The expected log loss is minimized by reporting the true probabilities, so it rewards calibrated predictions ([classification metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
Accuracy is not proper and is not differentiable.

**3. Its gradient does not vanish when the model is wrong.**
With $p = \sigma(z)$, the cross-entropy gradient in the logit is $p - y$ ([matrix calculus](01-Matrix-Calculus-and-Gradients-for-ML.md)).
Squared error on the probability gives $2(p - y)\,p(1 - p)$: the extra $p(1-p)$ factor goes to zero exactly when the model is confidently wrong, so learning stalls where it is most needed.

> [!example] The baseline every classifier must beat
> A model that ignores the features and predicts the base rate $\pi$ for everyone has log loss equal to the label entropy $H(\pi)$, in nats.
> With 5 percent positives that is 0.1985; a model scoring 0.25 is worse than knowing nothing but the base rate.

### Mutual information

$$
I(X; Y) = \sum_{x, y} p(x, y)\log\frac{p(x, y)}{p(x)p(y)} = D_{\mathrm{KL}}\big(p(x, y) \Vert p(x)p(y)\big) = H(Y) - H(Y \mid X).
$$

It is the reduction in uncertainty about $Y$ from knowing $X$: zero if and only if they are independent, symmetric, and invariant to invertible transformations of either variable.
Unlike correlation, it detects any dependence, so $Y = X^2$ with symmetric $X$ has zero correlation and large mutual information.

For continuous variables it must be estimated, usually with $k$-nearest-neighbor estimators (Kraskov et al. 2004), which is what scikit-learn's `mutual_info_regression` and `mutual_info_classif` use; estimates are noisy and biased upward on small samples.
Uses: feature screening ([feature selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md)), association between categorical variables ([correlation and contingency tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md)), and clustering comparison (normalized mutual information, [clustering evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md)).

### Information gain in decision trees

A split $S$ of a node into children $c$ with fractions $w_c$ has information gain

$$
\text{IG}(S) = H(\text{parent}) - \sum_c w_c\, H(c) = I(S; Y),
$$

the mutual information between the split indicator and the label within the node.
Trees choose the split with the largest gain; Gini impurity $1 - \sum_k p_k^2$ is the common alternative and usually picks the same split.

```mermaid
flowchart TD
    P["Parent: 10 positive, 10 negative, H = 1 bit"] --> L["Left: 8 positive, 2 negative, H = 0.722"]
    P --> R["Right: 2 positive, 8 negative, H = 0.722"]
    L --> G["Gain = 1 - 0.5 x 0.722 - 0.5 x 0.722 = 0.278 bits"]
    R --> G
```

> [!warning] Information gain favors many-valued features
> A feature with a unique value per row (an ID) splits every node into pure children and gets maximal gain while generalizing not at all.
> C4.5 corrects with the gain ratio; CART uses binary splits; in practice drop IDs and use validation.

### Perplexity

For a language model that assigns probability $q(w_t \mid w_{<t})$ to each token of a held-out text of length $T$,

$$
\text{PPL} = \exp\Big(-\frac{1}{T}\sum_t \ln q(w_t \mid w_{<t})\Big) = 2^{\text{cross-entropy in bits}} .
$$

It is the effective number of equally likely choices the model is torn between per token: a uniform model over $V$ words has perplexity $V$, a perfect model 1.
Perplexities are comparable only with the same tokenizer and the same test text.
How perplexity is used for LLM pretraining is covered in [The-Distinguished-Engineer](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_01_From_N_Grams_to_Neural_Language_Models.md).

## Worked examples

All numbers below are computed in [code/information_theory_for_ml.py](code/information_theory_for_ml.py).

### Example 1: entropies

| Distribution | Entropy (bits) |
| :--- | --: |
| Fair coin | 1.0 |
| Coin with $P(\text{heads}) = 0.9$ | 0.469 |
| Fair die | 2.585 |
| Loaded die, one face 0.5 and five faces 0.1 | 2.161 |

### Example 2: cross-entropy and KL are asymmetric

True distribution $p = (0.8, 0.15, 0.05)$, model $q$ uniform over three classes:

- $H(p) = 0.8842$ bits and $H(p, q) = \log_2 3 = 1.585$ bits, so $D_{\mathrm{KL}}(p \Vert q) = 0.7008$ bits.
- The reverse direction, $D_{\mathrm{KL}}(q \Vert p) = 0.8753$ bits, is different.
- A model that assigns probability 0 to an outcome that occurs, $D_{\mathrm{KL}}((0.5, 0.5) \Vert (1, 0))$, is infinite.

### Example 3: log-loss baselines

On 100,000 labels with a 5.00 percent positive rate, predicting the base rate for everyone gives log loss 0.1985, exactly the label entropy in nats.
Predicting 0.5 for everyone gives $\ln 2 = 0.6931$.
These are the two numbers to quote next to any model's log loss.

### Example 4: why not squared error

A sigmoid unit outputs $p = \sigma(-6) = 0.00247$ for a positive example: confidently wrong.

- Cross-entropy gradient in the logit: $p - 1 = -0.9975$.
- Squared-error gradient in the logit: $2(p - 1)p(1 - p) = -0.00492$.

The cross-entropy gradient is 203 times larger exactly where the model most needs to move.

### Example 5: mutual information

Device type against conversion, 1,000 users:

|  | Not converted | Converted |
| :--- | --: | --: |
| Mobile | 700 | 50 |
| Desktop | 150 | 100 |

$I(\text{device}; \text{converted}) = 0.1021$ bits, against $H(\text{converted}) = 0.6098$ bits: knowing the device removes 16.7 percent of the uncertainty about conversion.
The hand computation matches `sklearn.metrics.mutual_info_score`.

With $x$ uniform on $[-1, 1]$ and $y = x^2$ plus small noise (2,000 points), the Pearson correlation is 0.019 but the estimated mutual information is about 1.6 nats: a strong dependence that correlation cannot see.

### Example 6: information gain

The split in the diagram above, 10 positives and 10 negatives into (8, 2) and (2, 8), has child entropy 0.7219 bits and information gain $1 - 0.7219 = 0.2781$ bits.
A depth-1 `DecisionTreeClassifier(criterion="entropy")` reports node impurities 1.0, 0.7219 and 0.7219, the same gain: scikit-learn's entropy criterion is in bits.

### Example 7: perplexity of n-gram models

Train add-one-smoothed unigram and bigram word models on a 34-token toy corpus about cats and dogs, vocabulary 10, and score a 14-token held-out sentence pair:

| Model | Perplexity |
| :--- | --: |
| Uniform over the vocabulary | 10 |
| Unigram | 8.75 |
| Bigram | 5.20 |

Context halves the effective branching factor; modern language models push the same quantity much further.

## Pitfalls

- **Mixing bits and nats.**
  Libraries report log loss in nats; tree criteria and textbooks often use bits; divide by $\ln 2$ to convert.
- **Predicting exact 0 or 1.**
  One confident mistake makes the log loss infinite; clip probabilities or compute the loss from logits.
- **Treating KL as a distance.**
  It is asymmetric and violates the triangle inequality; say which direction you mean and why.
- **Reading log loss without a baseline.**
  Compare with the base-rate entropy; a log loss of 0.2 is excellent at 50 percent positives and useless at 5 percent.
- **Trusting small-sample mutual information estimates.**
  kNN estimators are biased upward and noisy; compare against a permutation baseline before using MI to rank features.
- **Information gain on high-cardinality features.**
  IDs and near-unique codes win every split; remove them or use the gain ratio.
- **Comparing perplexities across tokenizers.**
  Perplexity per token depends on what a token is; compare per character or per word, on the same text.

## Flashcards

#flashcards/ds/math

What is the entropy of a fair coin, a fair die and a 90/10 coin, in bits?
?
1, $\log_2 6 = 2.585$, and 0.469.

State the relationship between cross-entropy, entropy and KL divergence.
?
$H(p, q) = H(p) + D_{\mathrm{KL}}(p \Vert q)$, so minimizing cross-entropy over $q$ is minimizing KL to the true $p$.

Why is minimizing log loss the same as maximum likelihood?
?
The average negative log-likelihood of the labels is the cross-entropy between the empirical label distribution and the model's predicted distribution.

Give two key properties of KL divergence.
?
It is nonnegative and zero only when the distributions match, and it is asymmetric; it is infinite when $q$ assigns zero probability where $p$ does not.

Why does squared error train a sigmoid classifier slowly when it is confidently wrong?
?
Its logit gradient is $2(p - y)p(1-p)$, and $p(1-p)$ is near zero at confident outputs; cross-entropy's gradient $p - y$ stays near $-1$.

What log loss does a model that always predicts the base rate achieve?
?
The entropy of the label distribution, $H(\pi)$ in nats: 0.1985 for a 5 percent positive rate.

Define mutual information and say what it detects that correlation misses.
?
$I(X;Y) = H(Y) - H(Y \mid X)$, the KL divergence between the joint and the product of marginals; it detects any dependence, including nonlinear ones like $y = x^2$.

What is information gain in a decision tree?
?
Parent entropy minus the weighted average child entropy, which is the mutual information between the split and the label within the node.

What is perplexity, and what is the perplexity of a uniform model over $V$ tokens?
?
The exponential of the per-token cross-entropy in nats, the effective number of choices per token; a uniform model has perplexity $V$.

Which KL direction is mass-covering and which is mode-seeking?
?
Forward $D_{\mathrm{KL}}(p \Vert q)$, used by maximum likelihood, is mass-covering; reverse $D_{\mathrm{KL}}(q \Vert p)$, used by variational inference, is mode-seeking.

## Connections

- Before this: [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md) for the gradient of cross-entropy.
- Next: [Distance, Similarity and Kernels](03-Distance-Similarity-and-Kernels.md) and [Optimization for Machine Learning](04-Optimization-for-Machine-Learning.md).
- Used in: [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Decision Trees](../09-Supervised-Learning/06-Decision-Trees.md), [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md), [Autoencoders and VAEs](../11-Deep-Learning/09-Autoencoders-and-Variational-Autoencoders.md), [Manifold Learning, t-SNE and UMAP](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md) (t-SNE minimizes a KL divergence) and [Monitoring, Drift and Retraining](../17-ML-in-Production/05-Monitoring-Drift-and-Retraining.md).
- In The-Quant-Prep: [Random Variables and Distributions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/03-Random-Variables-and-Distributions.md) for the distributions, [Estimation, MLE and Method of Moments](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) for maximum likelihood, and [ML Production and Monitoring](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/10-ML-Production-and-Monitoring.md) for the Jeffreys divergence in drift monitoring.
- In The-Distinguished-Engineer: [From N-Grams to Neural Language Models](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_01_From_N_Grams_to_Neural_Language_Models.md) for perplexity in language modeling.
- Labs: [Maths for Machine Learning](../90-Archive/02-Math/Maths-For-Machine-Learning) (logarithms and distributions notebooks) and [Math for Data Science](../90-Archive/02-Math/Math-for-Data-Science).

## Further reading

- Cover and Thomas, *Elements of Information Theory* (2nd ed., Wiley, 2006), chapter 2: entropy, relative entropy and mutual information with proofs.
- MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itila/book.html) (Cambridge, 2003), free online: chapters 2 and 8 connect information theory to inference.
- Shannon, "A Mathematical Theory of Communication", *Bell System Technical Journal* 27 (1948).
- Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016): section 3.13 on information theory and section 5.5 on maximum likelihood and cross-entropy.
- Kraskov, Stoegbauer and Grassberger, "Estimating Mutual Information", *Physical Review E* 69 (2004): the kNN estimator behind scikit-learn's MI functions.
- Quinlan, *C4.5: Programs for Machine Learning* (Morgan Kaufmann, 1993): information gain and the gain ratio.
