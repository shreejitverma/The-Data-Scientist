---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [the-machine-learning-problem-setup]
est_hours: 4
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed ch 2 3 7, James Witten Hastie Tibshirani and Taylor - An Introduction to Statistical Learning with Python 2023 ch 2 and 6, Geman Bienenstock and Doursat - Neural networks and the bias/variance dilemma - Neural Computation 1992, Belkin Hsu Ma and Mandal - Reconciling modern machine-learning practice and the classical bias-variance trade-off - PNAS 2019, Nakkiran et al - Deep double descent - ICLR 2020, Prechelt - Early stopping but when - Neural Networks Tricks of the Trade 1998, https://scikit-learn.org/stable/modules/learning_curve.html]
---

# Bias, Variance, Overfitting and Regularization

A model fails on new data for one of two reasons: it is too rigid to capture the pattern, or so flexible that it memorizes the noise.
Learning curves and validation curves tell you which failure you have, and regularization is the main lever for fixing the second.

## TL;DR

- Expected test error on squared loss splits into noise, squared bias and variance; you can only trade the last two against each other.
- Training error always falls as capacity rises; validation error is U-shaped, and the bottom of the U is the model you want.
- A learning curve plots error against training-set size: a high-bias model has train and validation errors that meet at a high value, a high-variance model has a gap that more data or more regularization closes.
- Regularization reduces effective capacity without changing the model family: L2 shrinks, L1 shrinks and selects, early stopping caps the number of fitting steps, ensembling averages away variance, augmentation adds invariances.
- Highly overparameterized models can show double descent: test error peaks where the model can first interpolate the training data, then falls again as capacity keeps growing.

## Learning objectives

- Diagnose a model as high-bias or high-variance from its learning and validation curves.
- Estimate bias and variance by simulation and connect them to model capacity.
- Choose a regularization family for a given model and tune its strength by cross-validation.
- Use early stopping correctly, with a validation set that is not the test set.
- Explain double descent and why it does not overturn the classical advice for tabular data.

## Core concepts

### The decomposition, in one line

For $y = f(x) + \varepsilon$ with noise variance $\sigma^2$, and a model $\hat f$ trained on a random sample,

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{\big(f(x) - \mathbb{E}\hat f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big(\hat f(x)\big)}_{\text{variance}} .
$$

> [!info] Covered in depth elsewhere
> The proof, an exact enumeration check, and why low signal-to-noise makes variance dominate are in [The-Quant-Prep ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md).
> This note uses the decomposition as a diagnostic tool.

- **Bias** is error from wrong assumptions: a straight line fitted to a sine wave is wrong on average, however much data it sees.
- **Variance** is error from sensitivity to the particular sample: a degree-15 polynomial swings wildly between training sets.
- **Noise** is the floor: no model beats $\sigma^2$ on average.

For classification with 0-1 loss the decomposition is not additive, but the same intuition holds; log loss behaves much like squared error.

> [!tip] Intuition
> Bias is aiming at the wrong target; variance is a shaky hand.
> More data steadies the hand but does not move the aim.

### Capacity and the validation curve

**Capacity** is how many different functions a model family can fit: polynomial degree, tree depth, number of neighbors (inverted), number of boosting rounds, network width.
A **validation curve** plots training and cross-validated error against one capacity knob.

```mermaid
flowchart LR
    A[Low capacity] -->|train error high, val error high, small gap| B[Underfitting: high bias]
    C[Right capacity] -->|val error at its minimum| D[Good fit]
    E[High capacity] -->|train error near zero, val error rising, large gap| F[Overfitting: high variance]
```

![Validation curve for polynomial degree and double-descent curve for random ReLU features](assets/validation-curve-and-double-descent.png)

The left panel is the classic picture: training error falls with every extra degree, validation error falls, bottoms out and rises.
Training error below the noise floor $\sigma^2$ is a red flag: the model is fitting noise.

### Learning curves

A **learning curve** plots training and validation error against the number of training rows, at fixed capacity.

| Pattern | Diagnosis | What helps | What does not help |
| :--- | :--- | :--- | :--- |
| Both errors high and close together | High bias | More capacity, better features, less regularization | More rows |
| Training error low, validation error high, gap narrowing with $n$ | High variance | More rows, more regularization, simpler model, ensembling | More capacity |
| Training error low, gap not narrowing | Variance that data alone will not fix (an interpolating model) | Regularization: depth limits, minimum leaf size | More rows |
| Validation error falls steeply at the right edge | Data-limited | Collect more data or augment | |

`sklearn.model_selection.learning_curve` and `validation_curve` compute both with cross-validation in one call.

### Regularization families

Regularization is anything that lowers effective capacity in exchange for a little bias.

| Family | Mechanism | Typical knobs | Where it is used |
| :--- | :--- | :--- | :--- |
| L2 (ridge, weight decay) | Penalty $\lambda\lVert w\rVert_2^2$ shrinks all weights toward zero | `alpha`, `C = 1/lambda`, `weight_decay` | Linear and logistic models, neural nets |
| L1 (lasso) | Penalty $\lambda\lVert w\rVert_1$ sets some weights exactly to zero | `alpha`, `l1_ratio` | Sparse linear models, feature selection |
| Elastic net | Mix of L1 and L2 | `alpha`, `l1_ratio` | Correlated features where pure L1 is unstable |
| Structural limits | Cap the size of the function | `max_depth`, `min_samples_leaf`, `num_leaves`, number of neighbors | Trees, boosting, k-NN |
| Early stopping | Stop iterative fitting when validation error stops improving | `n_iter_no_change`, `early_stopping_rounds`, patience | Boosting, neural nets, SGD |
| Ensembling | Average many high-variance models | Number of models, subsampling rate | Bagging, random forests, model averaging |
| Data augmentation | Add transformed copies that encode invariances | Augmentation policy | Images, audio, text |
| Noise and dropout | Randomly perturb inputs or units during training | Dropout rate, input noise | Neural nets |

Two facts make the penalty families concrete.
Ridge regression has the closed form $\hat w = (X^\top X + \lambda I)^{-1}X^\top y$ and shrinks most along low-variance directions of $X$.
The L1 penalty is the Laplace prior and L2 the Gaussian prior in a maximum a posteriori fit.
Both derivations are in [The-Quant-Prep Regularization: Ridge, Lasso and Elastic Net](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md).

> [!warning] Penalties need scaled features
> L1 and L2 penalties treat every coefficient alike, so a feature measured in cents is penalized differently from the same feature in dollars.
> Put a `StandardScaler` before any penalized linear model, inside the pipeline.

For neural nets, dropout, batch normalization and weight decay are covered in [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).

### Early stopping

Iterative learners (boosting, gradient descent on neural nets) start simple and grow more complex with each step, so the number of steps is itself a capacity knob.
Early stopping monitors a validation score and keeps the iteration with the best one.
For a linear model trained by gradient descent from zero, early stopping behaves approximately like L2 regularization with $\lambda \approx 1/(\eta t)$ for learning rate $\eta$ and $t$ steps.

> [!warning] Common mistake
> Early-stopping on the test set.
> The stopping round is a hyperparameter; choose it on a validation split carved from the training data, as `validation_fraction` does in scikit-learn.

### Double descent, briefly

Classical theory says validation error is U-shaped in capacity.
Belkin and colleagues (2019) showed that for many models the curve continues: error peaks at the **interpolation threshold**, where the number of parameters equals the number of training rows and the model can just barely fit every point, then falls again as capacity keeps growing.

Why the second descent happens: beyond the threshold there are infinitely many interpolating solutions, and the training algorithm (gradient descent from zero, or the pseudo-inverse) picks the one with the smallest norm, which gets smoother as more features are added.
At the threshold exactly one solution fits, and it must contort itself to hit every noisy point.
Nakkiran and colleagues (2020) showed the same effect in deep networks as a function of width, epochs and data size.

What it means in practice:

- It explains why huge neural networks generalize, and why "more parameters than rows" is not automatically a disaster.
- It does not change the advice for tabular models of modest size: tune capacity and regularization by cross-validation.
- Adding the right amount of ridge regularization removes the peak.

## Worked examples

All numbers below are computed in [code/bias_variance_overfitting_and_regularization.py](code/bias_variance_overfitting_and_regularization.py).
The examples use $y = \sin(2\pi x) + \varepsilon$ with $x$ uniform on $[0, 1]$ and noise standard deviation 0.3, so the noise floor is $\sigma^2 = 0.09$.

### Example 1: a validation curve for polynomial degree

60 training points, 5-fold cross-validation, degrees 1 to 15 (selected rows; the full curve is the left panel of the figure):

| Degree | Training MSE | Validation MSE |
| :--- | :--- | :--- |
| 1 | 0.294 | 0.315 |
| 3 | 0.093 | 0.120 |
| 5 | 0.077 | 0.102 |
| 7 | 0.066 | 0.098 |
| 9 | 0.063 | 0.114 |
| 15 | 0.061 | about 0.15 |

- Training MSE falls with every step, and from degree 4 on it is below the noise floor of 0.09: those models are fitting noise.
- Validation MSE is minimized at degree 7 (0.098), and degree 15 is about 50 percent worse.
- Degree 1 has a small gap but a high level: high bias.
- The bottom of the U is flat: degrees 5 to 7 are within 0.005 of each other, so prefer the simpler model when scores tie within noise.

### Example 2: learning curves for a line and a deep tree

2,000 rows, 5-fold cross-validation, training sizes from 50 to 1,600.

| Rows | Line: train | Line: validation | Deep tree: train | Deep tree: validation |
| :--- | :--- | :--- | :--- | :--- |
| 50 | 0.209 | 0.291 | 0.000 | 0.18 |
| 200 | 0.272 | 0.286 | 0.000 | 0.17 |
| 800 | 0.281 | 0.285 | 0.000 | 0.16 |
| 1,600 | 0.284 | 0.285 | 0.000 | 0.17 |

- The line's curves meet at about 0.285, far above the noise floor: more data cannot help, it needs more capacity.
- The unpruned tree memorizes every row, so its training error is zero, and its validation error stays near 0.17 however much data it gets.
  An interpolating tree behaves like 1-nearest-neighbor, whose error tends to about $2\sigma^2 = 0.18$, so its variance never washes out.
  The fix is regularization (`min_samples_leaf`, `max_depth`) or averaging (a random forest), not more rows.

### Example 3: bias and variance by simulation

Draw 300 independent training sets of 30 points, fit each model, and measure on a grid of $x$ values how far the average fit is from the truth (bias squared) and how much the fits scatter (variance).

| Degree | Bias squared | Variance | Expected MSE ($\sigma^2$ + bias$^2$ + variance) |
| :--- | :--- | :--- | :--- |
| 1 | 0.155 | 0.021 | 0.266 |
| 3 | 0.003 | 0.013 | 0.106 |
| 9 | 0.0001 | 0.099 | 0.189 |

Bias falls monotonically with degree; variance is lowest at degree 3, where a cubic matches one period of the sine well, and explodes at degree 9 with only 30 points.
Degree 3 wins because it has nearly zero bias without paying for it in variance.

### Example 4: regularization instead of a smaller model

Keep degree 15 but add a ridge penalty after standardizing the polynomial features:

| Ridge alpha | Validation MSE |
| :--- | :--- |
| 0.000001 | about 0.12 |
| 0.001 | 0.108 |
| 0.01 | 0.105 |
| 0.1 | 0.116 |
| 1 | 0.160 |
| 100 | 0.331 |

At $\alpha = 0.01$ the degree-15 model scores 0.105, close to the best unpenalized degree (0.098) and far better than unpenalized degree 15 (about 0.15).
Regularization lets you choose a rich model family and tune one continuous knob instead of searching over discrete architectures.
Too much penalty underfits: at $\alpha = 100$ the model is worse than a straight line.

### Example 5: early stopping in gradient boosting

A gradient-boosted tree ensemble (depth 3, learning rate 0.1) on 400 points, scored on 2,000 fresh validation points after each tree:

- Validation MSE bottoms at about 0.10 after 30 to 60 trees, where the curve is flat; after 1,000 trees it has risen to about 0.16.
- scikit-learn's built-in early stopping (`validation_fraction=0.2`, `n_iter_no_change=20`), which never sees the external validation set, stops after 30 to 60 trees with validation MSE about 0.10.

### Example 6: double descent with random features

A different setup to see the effect clearly: 100 training rows with 20 Gaussian inputs, a target that is linear plus a small interaction, noise standard deviation 0.5, and $p$ random ReLU features fitted by minimum-norm least squares (the pseudo-inverse).
Error is the MSE against the noise-free true function on fresh test inputs, so it excludes label noise.
The table shows its median over 20 repetitions, quoted to two or three significant figures and asserted within 5 percent because least squares near the threshold is numerically fragile:

| Features $p$ | 10 | 50 | 90 | 100 | 110 | 200 | 1,000 | 3,000 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MSE against the true function on test inputs | about 1.15 | about 0.82 | about 3.8 | above 100 | about 4.3 | about 0.72 | about 0.33 | about 0.28 |

- The classical U bottoms at about 0.82 with 25 to 50 features, then error explodes to more than 100 at $p = n = 100$, the interpolation threshold.
- Past the threshold it falls again, and at 3,000 features it reaches about 0.28, a third of the best underparameterized model.

## Pitfalls

- **Judging a model by its training score.**
  Training error measures memorization as much as learning; always report a cross-validated or held-out score beside it.
- **Adding data to a high-bias model.**
  If training and validation error have already met at a high level, more rows will not help; add features or capacity.
- **Adding capacity to a high-variance model.**
  A large train-validation gap needs regularization, simpler models, averaging or more data, not a bigger network.
- **Penalizing unscaled features.**
  L1 and L2 penalties depend on feature units; standardize inside the pipeline so that the scaler is fit on training folds only ([Data Leakage](04-Data-Leakage.md)).
- **Choosing the early-stopping round on the test set.**
  Use an internal validation split; the test set is touched once at the end.
- **Reading one learning curve as a law.**
  Curves from a single split are noisy; use cross-validation and look at the spread across folds.
- **Treating double descent as license to skip regularization.**
  The second descent relies on minimum-norm or implicitly regularized training and large width; tuned regularization still matters for tabular models.

## Flashcards

#flashcards/ds/ml

State the bias-variance decomposition of expected squared error.
?
Expected error equals noise variance plus squared bias plus variance: $\sigma^2 + (f - \mathbb{E}\hat f)^2 + \operatorname{Var}(\hat f)$.

What does a learning curve with training and validation error converging at a high value tell you?
?
The model has high bias.
More data will not help; add capacity or better features, or reduce regularization.

An unpruned decision tree has zero training error and flat validation error as data grows. Why?
?
It interpolates every point, like 1-nearest-neighbor, so its expected test error stays near $2\sigma^2$ (the noise $\sigma^2$ plus a variance of about $\sigma^2$) however large $n$ is.
Regularize with depth or leaf-size limits, or average many trees.

How does L1 regularization differ from L2 in its effect on coefficients?
?
L1 sets some coefficients exactly to zero, so it selects features.
L2 shrinks all coefficients smoothly toward zero and never zeroes them.

Why must features be standardized before ridge or lasso?
?
The penalty treats every coefficient equally, so a feature's penalty depends on its units.
Standardizing makes the penalty compare features on the same scale.

What is early stopping, and which hyperparameter does it tune?
?
Stopping an iterative learner when validation error stops improving.
It tunes the number of iterations, which acts as a capacity knob similar to an L2 penalty.

Where does the test-error peak occur in double descent?
?
At the interpolation threshold, where the number of parameters roughly equals the number of training rows and the model can just fit every point.

Why does test error fall again past the interpolation threshold?
?
Among the many interpolating solutions, minimum-norm fitting picks the smoothest one, which becomes smoother as more features are added.

Training MSE has dropped below the known noise variance. What does that mean?
?
The model is fitting noise: no function can beat the noise floor on new data, so the training score is optimistic and the model is overfitting.

## Connections

- Before this: [The Machine Learning Problem Setup](01-The-Machine-Learning-Problem-Setup.md).
- Next: [Splits and Cross-Validation](03-Train-Validation-Test-Splits-and-Cross-Validation.md) to estimate the validation curve honestly, and [Hyperparameter Optimization](10-Hyperparameter-Optimization.md) to search over regularization strength.
- Used in: [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md), [Bagging and Random Forests](../09-Supervised-Learning/07-Bagging-and-Random-Forests.md), [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) and [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).
- In The-Quant-Prep: [ML Fundamentals and Generalization](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/01-ML-Fundamentals-and-Generalization.md) proves the decomposition and shows why variance dominates in low signal-to-noise finance data; [Regularization: Ridge, Lasso and Elastic Net](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/06-Regularization-Ridge-Lasso.md) derives the penalties.
- Labs: [The Bias-Variance Tradeoff script](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python/The_Bias-Variance_Tradeoff.py), [regularization notebook](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/16_regularization) and [scikit-learn validation notebook](../90-Archive/08-Machine-Learning/Scikit-Learn/scikit-learn-validation.ipynb).

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* (2023), chapters 2 and 6: bias-variance and shrinkage at the right level.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., chapters 3 and 7: ridge, lasso and model assessment.
- Geman, Bienenstock and Doursat, "Neural networks and the bias/variance dilemma", *Neural Computation* 4(1) (1992): the paper that named the trade-off.
- Belkin, Hsu, Ma and Mandal, "Reconciling modern machine-learning practice and the classical bias-variance trade-off", *PNAS* 116(32) (2019): double descent.
- Nakkiran, Kaplun, Bansal, Yang, Barak and Sutskever, "Deep double descent: where bigger models and more data hurt", ICLR (2020).
- Prechelt, "Early stopping - but when?", in *Neural Networks: Tricks of the Trade* (1998): practical stopping criteria.
- [scikit-learn user guide: validation curves and learning curves](https://scikit-learn.org/stable/modules/learning_curve.html).
