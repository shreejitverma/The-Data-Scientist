---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [linear-and-regularized-regression-for-prediction, matrix-calculus-and-gradients-for-ml, classification-metrics]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 4.4, James Witten Hastie and Tibshirani - An Introduction to Statistical Learning 2nd ed ch 4, Agresti - Categorical Data Analysis 3rd ed ch 5 and 6, Albert and Anderson - On the existence of maximum likelihood estimates in logistic regression models - Biometrika 1984, Firth - Bias reduction of maximum likelihood estimates - Biometrika 1993, https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression]
---

# Logistic Regression

Logistic regression is linear regression for the log-odds of a binary outcome.
It is the default first classifier: convex to fit, fast, hard to overfit when penalized, and its probabilities are often usable as they come.

## TL;DR

- The model is $\log\frac{p}{1-p} = b + w^\top x$, so $p = \sigma(b + w^\top x)$ with the sigmoid $\sigma(z) = 1/(1+e^{-z})$.
- Fitting by maximum likelihood is the same as minimizing cross-entropy (log loss); the loss is convex and its gradient is $X^\top(p - y)$.
- A coefficient is a constant multiplicative effect on the odds ($e^{w_j}$ per unit), but its effect on the probability depends on where you start.
- scikit-learn's `LogisticRegression` is L2-penalized by default with `C=1`; larger `C` means a weaker penalty.
- Under perfect separation the unpenalized MLE does not exist: coefficients grow without bound, which a penalty fixes.
- Multiclass uses the softmax; the decision boundary at any threshold is a hyperplane.

## Learning objectives

- Write the logistic model, derive its likelihood and connect it to cross-entropy.
- Fit it from scratch with Newton's method and match scikit-learn.
- Interpret coefficients as odds ratios and translate them into probability changes.
- Choose and tune L1, L2 or elastic-net penalties for prediction.
- Recognize and fix separation.
- Extend to $K$ classes with the softmax and explain its parameterization.

## Core concepts

### From a linear score to a probability

A linear score $z = b + w^\top x$ ranges over all real numbers, while a probability lives in $[0, 1]$.
The logistic model maps one to the other through the log-odds:

$$
\log\frac{p(x)}{1 - p(x)} = b + w^\top x
\quad\Longleftrightarrow\quad
p(x) = \sigma(b + w^\top x) = \frac{1}{1 + e^{-(b + w^\top x)}} .
$$

![The sigmoid and the per-example cross-entropy](assets/sigmoid-and-cross-entropy.png)

> [!tip] Intuition
> The model is linear where linearity makes sense: on the log-odds scale, where evidence adds up.
> Each feature contributes a vote $w_j x_j$; the sigmoid only converts the vote total into a probability.

### Maximum likelihood is cross-entropy minimization

Each label is Bernoulli with probability $p_i = \sigma(z_i)$, so the log-likelihood is $\sum_i [y_i\log p_i + (1-y_i)\log(1-p_i)]$.
Maximizing it is minimizing the mean cross-entropy, which is exactly log loss:

$$
L(w, b) = -\frac{1}{n}\sum_{i=1}^n \left[y_i \log p_i + (1 - y_i)\log(1 - p_i)\right].
$$

Using $\sigma'(z) = \sigma(z)(1-\sigma(z))$, the gradient and Hessian are

$$
\nabla L = \frac{1}{n} X^\top (p - y), \qquad \nabla^2 L = \frac{1}{n} X^\top \operatorname{diag}\big(p_i(1-p_i)\big) X \succeq 0 .
$$

The Hessian is positive semidefinite, so the loss is convex and any minimum is global.
The gradient has the same "features times residual" form as least squares, with $p - y$ in place of $\hat y - y$.

> [!info] Covered in depth elsewhere
> The gradient and Hessian derivation step by step is in [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md).
> Why cross-entropy is the right loss for probabilities is in [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
> MLE asymptotics and Fisher information are in [The-Quant-Prep: Estimation and MLE](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md).
> Logistic regression as a GLM, with Wald tests and deviance, is in [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md).

Newton's method uses that Hessian: $w \leftarrow w - (\nabla^2 L)^{-1}\nabla L$.
Each step is a weighted least-squares fit, hence the name iteratively reweighted least squares (IRLS); it typically converges in under ten steps.
scikit-learn's default `lbfgs` solver is a quasi-Newton method; `saga` and `liblinear` handle L1 penalties.

### Reading coefficients for prediction

- $e^{w_j}$ is the **odds ratio** for a one-unit increase in $x_j$, holding the other features fixed.
- The change in probability is not constant: $\partial p/\partial x_j = w_j\,p(1-p)$, largest at $p = 0.5$ and tiny near 0 or 1.
- With standardized features, $|w_j|$ ranks features by how much a one-standard-deviation change moves the log-odds.
- Coefficients of a penalized model are shrunk: good for prediction, biased for inference.

For causal or inferential reading (confidence intervals, confounders), use the GLM treatment and the causal notes; a predictive coefficient answers "how does the score move", not "what happens if we intervene".

### Decision boundaries and thresholds

The model predicts class 1 when $p \ge t$, which is the same as $b + w^\top x \ge \operatorname{logit}(t)$.
So the decision boundary is the hyperplane $w^\top x = \operatorname{logit}(t) - b$ for every threshold, and changing $t$ slides it parallel to itself.
Nonlinear boundaries need nonlinear features (splines, interactions), exactly as in [linear regression](01-Linear-and-Regularized-Regression-for-Prediction.md).
Choose $t$ from costs, not 0.5 by habit ([Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).

### Regularization and scikit-learn's C

scikit-learn minimizes

$$
\frac{1-\rho}{2}\|w\|_2^2 + \rho\|w\|_1 + C\sum_{i=1}^n \ell(y_i, z_i), \qquad \rho = \text{the l1 ratio},
$$

so $C$ multiplies the data term and is an inverse penalty strength.

| Setting | Meaning |
| :--- | :--- |
| Default `C=1.0`, `l1_ratio=0` | L2 penalty on, moderate strength |
| `C=np.inf` | No penalty: plain MLE |
| `l1_ratio=1`, solver `saga` or `liblinear` | Lasso-style sparse coefficients |
| `0 < l1_ratio < 1`, solver `saga` | Elastic net |
| `LogisticRegressionCV` | Picks `C` (and the L1 ratio) by cross-validation |

As with any penalized model, standardize features inside a pipeline first.
The intercept is not penalized by the `lbfgs`, `newton-cg` and `saga` solvers; `liblinear` does penalize it, which matters only when the intercept is large.

> [!warning] Common mistake
> Treating `LogisticRegression()` as the textbook MLE.
> It is ridge-penalized with `C=1`, so on small data its coefficients disagree with statsmodels or R's `glm`; set `C=np.inf` for the unpenalized fit.

### The separation problem

If some hyperplane splits the classes perfectly, the likelihood keeps rising as $\|w\| \to \infty$: steeper sigmoids fit the training labels ever more confidently.
The MLE does not exist (Albert and Anderson 1984).
Symptoms: huge coefficients, huge standard errors, convergence warnings, predicted probabilities of exactly 0 or 1.
Quasi-complete separation, where a single category of a dummy variable has only one outcome, causes the same blow-up for that coefficient.

Fixes, in order of preference for prediction:

- Keep a penalty (any finite `C`); L2 makes the problem strictly convex with a unique finite solution.
- Use Firth's bias-reduced logistic regression when you need inference (Firth 1993; not in scikit-learn).
- Merge sparse categories that cause quasi-separation.

### More than two classes: the softmax

With $K$ classes, each class gets a score $z_k = b_k + w_k^\top x$ and

$$
P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} .
$$

Adding the same vector to every $w_k$ leaves the probabilities unchanged, so one class can be pinned at zero as a reference (the statistics convention, with $K-1$ coefficient vectors).
scikit-learn keeps all $K$ vectors and lets the penalty pick a unique solution.
The loss is the multiclass cross-entropy; one-versus-rest (`OneVsRestClassifier`) is the alternative, with $K$ separate binary fits whose probabilities do not naturally sum to one.

```mermaid
flowchart TD
    A[Binary or multiclass target] --> B[Standardize numeric features in a Pipeline]
    B --> C{Many features relative to rows?}
    C -- yes --> D[LogisticRegressionCV with L1 or elastic net]
    C -- no --> E[LogisticRegressionCV with L2]
    D --> F{Converged with huge coefficients?}
    E --> F
    F -- yes --> G[Separation: keep the penalty, merge sparse levels]
    F -- no --> H[Check calibration, choose threshold from costs]
```

### Why its probabilities are often good

If the log-odds really are linear in the features, the MLE is consistent and the probabilities are calibrated in large samples.
With penalties or misspecification they drift, so check a reliability diagram before using them as probabilities ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
Resampling to balance classes shifts the intercept and breaks calibration ([Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md)).

## Worked examples

All numbers below are computed in [code/logistic_regression.py](code/logistic_regression.py).

### Example 1: odds ratios versus probability changes

A churn model has log-odds $-2 + 0.7x$, where $x$ is the number of support tickets.

- At $x = 0$, $p = \sigma(-2) = 0.119$; at $x = 1$, $p = 0.214$: one ticket adds 9.5 percentage points.
- At $x = 3$, $p = \sigma(0.1) = 0.525$; at $x = 4$, $p = 0.690$: one ticket adds 16.5 points.
- In both cases the odds multiply by $e^{0.7} = 2.014$.

The odds ratio is the constant; the probability effect depends on the baseline.
At threshold 0.5 the model flags customers with $x \ge 2/0.7 = 2.857$ tickets.
At threshold 0.2 the boundary moves to $(\operatorname{logit}(0.2) + 2)/0.7 = (-1.386 + 2)/0.7 = 0.877$ tickets.

### Example 2: maximum likelihood from scratch

Simulate 2,000 rows from a logistic model with coefficients $(-1, 1.5, -2, 0.5)$.
Newton's method on the cross-entropy, written in ten lines of NumPy, converges in 7 iterations to about $(-0.955, 1.460, -2.116, 0.483)$.
`LogisticRegression(C=np.inf)` agrees to within $10^{-4}$, and the mean cross-entropy at the optimum is about 0.3775.
The fitted values differ from the truth only by sampling noise.

### Example 3: separation makes coefficients explode

One feature perfectly separates 100 labels (all negatives below -0.2, all positives above 0.2).

| C | Fitted slope | Training log loss |
| ---: | ---: | ---: |
| 1 | about 3.0 | about 0.062 |
| 100 | about 11.3 | about 0.0041 |
| 10,000 | about 25.6 | about 0.0001 |
| 1,000,000 | about 42.0 | about 0.0000017 |

Weakening the penalty never reaches a finite optimum: the slope keeps growing and the training loss heads to zero.
The predictions become 0 and 1, which is overconfident for any new point near the boundary.

### Example 4: penalties on 100 features and 300 rows

Five features carry signal and 95 are noise; the test set has 20,000 rows.

| Model | Test log loss | Test ROC AUC | Nonzero coefficients |
| :--- | ---: | ---: | ---: |
| Unpenalized (`C=np.inf`) | about 2.9 | about 0.67 | 100 |
| L2, `C` by 5-fold CV | about 0.61 | about 0.73 | 100 |
| L1, `C` by 5-fold CV | about 0.51 | about 0.84 | 21 |

The unpenalized model's log loss is worse than the 0.684 of always predicting the training base rate: it fits noise and is confidently wrong.
L2 fixes the confidence but still spreads weight over 95 useless features.
L1 keeps all 5 signal features, drops 79 of the 95 noise features, and gets both the best ranking and the best probabilities.

### Example 5: softmax on the wine data

Three cultivars, 13 chemical measurements, a stratified 70/30 split.
Standardize plus multinomial `LogisticRegression` reaches test accuracy 1.000 with log loss about 0.042.
The coefficient matrix is $3 \times 13$; subtracting class 0's scores from every class leaves every predicted probability unchanged, confirming that only differences between class scores matter.

## Pitfalls

- **Assuming `LogisticRegression()` is unpenalized.**
  It is L2 with `C=1`; set `C` deliberately and tune it with `LogisticRegressionCV`.
- **Comparing coefficient sizes on unscaled features.**
  Standardize first, or compare odds ratios per standard deviation.
- **Reporting a coefficient as "a 0.7 increase in probability".**
  It is 0.7 on the log-odds scale; translate it at a stated baseline.
- **Ignoring separation warnings.**
  Huge coefficients mean the MLE does not exist; keep a penalty or merge sparse levels.
- **Thresholding at 0.5 on imbalanced data.**
  Pick the threshold from costs or capacity on validation data.
- **Using one-versus-rest probabilities as if they sum to one.**
  Use the multinomial loss or renormalize, and check calibration.
- **Expecting a curved boundary.**
  Logistic regression is linear in its features; add splines or interactions, or switch to a tree ensemble.

## Flashcards

#flashcards/ds/sup

Write the logistic regression model.
?
$\log\frac{p}{1-p} = b + w^\top x$, equivalently $p = \sigma(b + w^\top x)$ with $\sigma(z) = 1/(1+e^{-z})$.

Why is maximizing the logistic likelihood the same as minimizing log loss?
?
Each label is Bernoulli($p_i$), so the negative log-likelihood per example is $-[y\log p + (1-y)\log(1-p)]$, which is the cross-entropy.

What is the gradient of the mean log loss for logistic regression?
?
$\frac{1}{n}X^\top(p - y)$: features times the residual between predicted probability and label.

What does $e^{w_j}$ mean?
?
The factor by which the odds multiply when $x_j$ rises by one unit, other features fixed.
The probability change depends on the baseline: $\partial p/\partial x_j = w_j p(1-p)$.

What does `C` control in scikit-learn's LogisticRegression, and what is the default?
?
$C$ multiplies the data loss, so it is the inverse penalty strength.
Default `C=1` with an L2 penalty; `C=np.inf` gives the unpenalized MLE.

What happens to the unpenalized MLE under perfect separation?
?
It does not exist: the likelihood keeps increasing as the coefficients grow without bound.
Keep a penalty, merge sparse categories, or use Firth's method for inference.

What shape is the decision boundary at threshold $t$?
?
The hyperplane $b + w^\top x = \operatorname{logit}(t)$; changing $t$ shifts it parallel to itself.

Why can one class's softmax coefficients be fixed at zero?
?
Adding the same vector to every class score leaves the softmax unchanged, so only differences between classes are identified.

Why do resampled training sets break logistic regression probabilities?
?
Changing the class ratio shifts the fitted intercept, so predicted probabilities reflect the resampled base rate, not the real one.

When is L1-penalized logistic regression the better choice?
?
When many features are noise relative to the number of rows; in the example it cut test log loss from about 0.61 (L2) to about 0.51 and kept 21 of 100 features.

## Connections

- Before this: [Linear and Regularized Regression](01-Linear-and-Regularized-Regression-for-Prediction.md), [Matrix Calculus](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md) and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md).
- Next: [Naive Bayes](04-Naive-Bayes.md), its generative counterpart; [Support Vector Machines](05-Support-Vector-Machines.md), which swap log loss for hinge loss; and [scorecards](10-Interpretable-Models-GAMs-and-Rule-Lists.md), built on binned logistic regression.
- Related: [Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md), [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md), [Generalized Linear Models](../06-Statistics-for-Data-Science/09-Generalized-Linear-Models.md) for inference, and [Neural Network Fundamentals](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md), where logistic regression is a one-neuron network.
- In The-Quant-Prep: [MLE theory](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/01-Estimation-MLE-and-Method-of-Moments.md) and [online linear models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/04-Online-Learning-and-Linear-Models-at-Scale.md).
- Labs: [Codebasics logistic regression](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/7_logistic_reg), [multiclass logistic regression](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/8_logistic_reg_multiclass) and [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn).

## Further reading

- James, Witten, Hastie and Tibshirani, *An Introduction to Statistical Learning* (2nd ed.), chapter 4: logistic regression and multinomial logistic regression.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed.), section 4.4: fitting by IRLS and L1-regularized logistic regression.
- Agresti, *Categorical Data Analysis* (3rd ed.), chapters 5 and 6: interpretation, separation and model building.
- Albert and Anderson, "On the existence of maximum likelihood estimates in logistic regression models", *Biometrika* 71(1), 1984.
- Firth, "Bias reduction of maximum likelihood estimates", *Biometrika* 80(1), 1993.
- [scikit-learn user guide: logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), including the solver table.
