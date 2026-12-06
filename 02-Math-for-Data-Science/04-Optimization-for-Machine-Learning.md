---
type: concept
level: core
track: [ml]
status: solid
prereqs: [matrix-calculus-and-gradients-for-ml]
est_hours: 4
sources: [Bottou Curtis and Nocedal - Optimization Methods for Large-Scale Machine Learning - SIAM Review 2018, Kingma and Ba - Adam - A Method for Stochastic Optimization - ICLR 2015, Loshchilov and Hutter - Decoupled Weight Decay Regularization - ICLR 2019, Duchi Hazan and Singer - Adaptive Subgradient Methods - JMLR 2011, Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 8, Nocedal and Wright - Numerical Optimization 2nd ed ch 6 and 7, https://pytorch.org/docs/stable/optim.html]
---

# Optimization for Machine Learning

Fitting a model means minimizing an average loss over data, usually with millions of parameters and too much data to look at in one step.
This note derives the optimizers you will actually use, from stochastic gradient descent to Adam and AdamW, explains what the learning rate does, and says when a second-order method such as L-BFGS is the better tool.
It is the single home for optimizer math in this vault.

## TL;DR

- Gradient descent on a loss with curvature at most $L$ is stable only for a learning rate below $2/L$; above it the iterates diverge, well below it progress is slow.
- Stochastic gradient descent replaces the full gradient with a mini-batch average: unbiased, with variance proportional to $1/B$, so a constant learning rate converges only to a noise floor.
- Momentum averages past gradients to damp oscillation across steep directions; Nesterov evaluates the gradient at the look-ahead point.
- AdaGrad, RMSProp and Adam scale each coordinate by a running root mean square of its gradients, which fixes badly scaled features; Adam adds momentum and bias correction, so its first step has size equal to the learning rate whatever the gradient scale.
- AdamW decays the weights directly instead of adding an L2 term to the gradient; under Adam, L2 is divided by the adaptive scale and barely regularizes noisy coordinates.
- For small or medium smooth deterministic problems (logistic regression, GLMs), L-BFGS converges in tens to hundreds of iterations where gradient descent needs tens of thousands; for noisy mini-batch training, use SGD with momentum or AdamW.

## Learning objectives

- Derive the stability condition for gradient descent and explain learning-rate effects.
- Explain why mini-batch gradients are unbiased and how their variance scales with batch size.
- Write down and implement the update rules of SGD, momentum, Nesterov, AdaGrad, RMSProp, Adam and AdamW, and match them to `torch.optim`.
- Derive Adam's bias correction and explain why decoupled weight decay differs from L2 under adaptive methods.
- Choose between first-order and quasi-Newton methods for a given problem.

## Core concepts

### The problem

Supervised learning minimizes the empirical risk

$$
F(w) = \frac{1}{n}\sum_{i=1}^n \ell(w; x_i, y_i) + \lambda R(w),
$$

an average over examples, often plus a regularizer.
Two features shape everything below: $n$ is large, so even one exact gradient is expensive, and the problem is often ill-conditioned, curving sharply in some directions and gently in others.

> [!info] Covered in depth elsewhere
> Convexity, KKT conditions and duality are in [The-Quant-Prep: Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md).
> Deterministic methods (gradient descent, heavy ball, Newton, BFGS, line searches) and their convergence rates on quadratics are in [The-Quant-Prep: Numerical Optimization and Root Finding](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/10-Numerical-Optimization-and-Root-Finding.md).
> This note adds the stochastic and adaptive methods used to train ML models.

**Convexity recap.**
Linear and logistic regression, SVMs and GLMs have convex losses: every local minimum is global, and the choice of optimizer affects only speed.
Neural networks are non-convex, with many minima and saddle points; there the optimizer also affects which solution you reach and how well it generalizes.

### Gradient descent and the learning rate

$$
w_{t+1} = w_t - \eta\,\nabla F(w_t).
$$

On a quadratic $F(w) = \tfrac12 w^\top A w$ with eigenvalues $\mu \le \lambda_i \le L$, each eigendirection evolves as $w^{(i)}_{t+1} = (1 - \eta\lambda_i)\,w^{(i)}_t$.
It shrinks only if $|1 - \eta\lambda_i| < 1$, so stability requires

$$
\eta < \frac{2}{L}.
$$

The flattest direction then contracts by $1 - \eta\mu$ per step, so with $\eta \approx 1/L$ progress along it takes about $\kappa = L/\mu$ steps: ill-conditioning, not dimension, makes gradient descent slow.

| Learning rate | Symptom in the loss curve | Fix |
| :--- | :--- | :--- |
| Too small | Smooth, slow, nearly linear decrease | Increase by factors of 3 |
| Good | Fast drop, then slow steady decrease | Keep; decay late in training |
| Too large but stable | Loss oscillates or plateaus at a high level | Decrease, or add momentum |
| Above $2/L$ | Loss rises, then NaN | Decrease by 10x; check for bad data or exploding gradients |

> [!tip] Finding the learning rate
> Search on a log grid (1e-4, 3e-4, 1e-3, ...) and pick the largest value that trains stably, or run a learning-rate range test: increase the rate every step and pick a value just below where the loss starts to climb.
> Schedules (warmup, step decay, cosine, one-cycle) are covered in [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md).

### Stochastic and mini-batch gradient descent

Sample a mini-batch $\mathcal{B}$ of $B$ examples and step along its average gradient:

$$
g_t = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla \ell(w_t; x_i, y_i), \qquad \mathbb{E}[g_t] = \nabla F(w_t), \qquad \mathbb{E}\lVert g_t - \nabla F(w_t)\rVert^2 \approx \frac{\sigma^2}{B}.
$$

- Each step costs $B$ examples instead of $n$, so far more steps fit in the same compute; early in training, a noisy step in roughly the right direction is worth more than a precise one.
- With a constant learning rate, SGD does not converge to the minimum but bounces in a region whose size scales with $\eta\sigma^2/B$; decaying $\eta$ (with $\sum_t \eta_t = \infty$ and $\sum_t \eta_t^2 < \infty$, the Robbins-Monro conditions) removes the noise floor.
- Larger batches reduce the noise but give diminishing returns per example; the gradient noise is also thought to help find flatter minima that generalize better.
- An **epoch** is one pass over the data; shuffle every epoch so batches are not correlated.

### Momentum and Nesterov

Momentum (Polyak's heavy ball) keeps a running sum of gradients:

$$
b_t = \mu\, b_{t-1} + g_t, \qquad w_{t+1} = w_t - \eta\, b_t .
$$

Along a consistent direction the steps add up to an effective learning rate $\eta/(1 - \mu)$, ten times $\eta$ for $\mu = 0.9$; across an oscillating steep direction the alternating gradients cancel.
**Nesterov momentum** uses the gradient at the look-ahead point; in the form PyTorch implements, the step is $w_{t+1} = w_t - \eta(g_t + \mu b_t)$.

### Adaptive methods: AdaGrad, RMSProp, Adam

Ill-conditioning often comes from features on different scales.
Adaptive methods divide each coordinate's step by a running estimate of its gradient magnitude, a cheap diagonal preconditioner.

**AdaGrad** (Duchi, Hazan and Singer 2011) accumulates all squared gradients:

$$
s_t = s_{t-1} + g_t^2, \qquad w_{t+1} = w_t - \eta\,\frac{g_t}{\sqrt{s_t} + \epsilon}.
$$

Rare features (sparse text, categorical one-hots) keep large steps, frequent ones get small steps; but $s_t$ only grows, so the effective learning rate decays to zero, which stalls long training runs.

**RMSProp** (Hinton's lecture notes, 2012) replaces the sum with an exponential moving average, $v_t = \alpha v_{t-1} + (1 - \alpha)g_t^2$, so the scale tracks recent gradients and the step does not die out.

**Adam** (Kingma and Ba 2015) combines an exponential average of the gradient (momentum) with RMSProp's scaling:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2,
$$

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_{t+1} = w_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon},
$$

with defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

**Why the bias correction.**
Both averages start at zero.
Unrolling, $m_t = (1 - \beta_1)\sum_{k=1}^t \beta_1^{t-k} g_k$; if the gradients have constant mean $\bar g$, then $\mathbb{E}[m_t] = (1 - \beta_1^t)\,\bar g$, biased toward zero early on.
Dividing by $1 - \beta_1^t$ removes the bias, and the same for $v_t$.
Without the correction, the first step is $\eta(1 - \beta_1)/\sqrt{1 - \beta_2} \approx 3.16\eta$ per coordinate, because $v$ is biased far more strongly than $m$; with it, the first step is exactly $\eta\,\text{sign}(g)$.

**What Adam buys.**
The step $\hat m/\sqrt{\hat v}$ is invariant to rescaling the gradient, so its size is set by $\eta$ in parameter units, about $\eta$ per coordinate when gradients are consistent and smaller when they are noisy.
This makes one learning rate work across layers and features of very different scales, which is why Adam is the default for deep networks.

### Weight decay: L2 versus AdamW

For plain SGD, adding $\frac{\lambda}{2}\lVert w\rVert^2$ to the loss and shrinking the weights by $(1 - \eta\lambda)$ each step are the same thing.
For adaptive methods they are not.
With L2 in the loss, the decay term $\lambda w$ enters $g_t$ and is divided by $\sqrt{\hat v_t}$, so coordinates with large or noisy gradients are barely regularized.
**AdamW** (Loshchilov and Hutter 2019) decouples the two:

$$
w_t \leftarrow (1 - \eta\lambda)\,w_t, \quad \text{then the Adam step without the decay term},
$$

so every weight shrinks at the same rate, as intended.
In PyTorch, `torch.optim.Adam(weight_decay=...)` is L2; `torch.optim.AdamW` is decoupled.
Regularization in deep learning is covered in [Regularization and Normalization in Deep Learning](../11-Deep-Learning/03-Regularization-and-Normalization-in-Deep-Learning.md).

### Second-order and quasi-Newton methods

Newton's method uses the Hessian to rescale every direction, $w_{t+1} = w_t - [\nabla^2 F]^{-1}\nabla F$, and converges in a handful of iterations near the minimum, but costs $O(d^3)$ per step and needs exact, noise-free gradients.
Quasi-Newton methods build a curvature estimate from successive gradients; **L-BFGS** keeps only the last $m$ (typically 5 to 20) gradient differences, so it costs $O(md)$ memory and time per iteration.

| Situation | Use | Why |
| :--- | :--- | :--- |
| Smooth convex loss, data fits in memory, $d$ up to about $10^6$ | L-BFGS (scikit-learn's default `lbfgs` solver for `LogisticRegression`) | Full gradients are affordable; curvature information gives fast, tuning-free convergence |
| Small $d$, very high accuracy needed (GLMs, calibration fits) | Newton or IRLS | Quadratic convergence |
| Non-smooth penalty (lasso, elastic net) | Coordinate descent, proximal methods | Gradients do not exist at zero |
| Huge $n$, noisy mini-batches, deep networks | SGD with momentum, Adam or AdamW | Quasi-Newton curvature estimates break down under gradient noise |
| Sparse features, online learning | AdaGrad, FTRL | Per-coordinate rates suit rare features |

```mermaid
flowchart TD
    A[What are you fitting?] --> B{Smooth loss and the full gradient affordable?}
    B -- yes --> C{Non-smooth penalty such as L1?}
    C -- yes --> CD[Coordinate descent or proximal gradient]
    C -- no --> LB[L-BFGS, or Newton if d is small]
    B -- no: mini-batches --> D{Deep network or many differently scaled parameters?}
    D -- yes --> AW[AdamW, lr near 1e-3, warmup and decay]
    D -- no --> E{Sparse features or online stream?}
    E -- yes --> AG[AdaGrad or FTRL]
    E -- no --> SM[SGD with momentum 0.9, tuned lr and decay]
```

## Worked examples

All numbers below are computed in [code/optimization_for_machine_learning.py](code/optimization_for_machine_learning.py).
Examples 2, 3 and 7 use a logistic regression with 5,000 rows and 10 features whose scales range from 0.1 to 10, an ill-conditioned but convex problem with minimum loss 0.4278.

### Example 1: the 2/L threshold

Gradient descent on $\tfrac12(x_1^2 + 50x_2^2)$ from $(1, 1)$, so $L = 50$ and the threshold is $2/L = 0.04$.
After 200 steps, $\lVert x\rVert$ is 0.367 for $\eta = 0.005$, 0.0176 for $\eta = 0.02$, 0.000352 for $\eta = 0.039$, and $1.73 \times 10^4$ for $\eta = 0.041$.
Just below the threshold is fast; just above it diverges.

### Example 2: mini-batch noise falls as 1/B

At $w = 0$, the mean squared deviation of the mini-batch gradient from the full gradient over 2,000 random batches is 40.72 for $B = 1$, 3.898 for $B = 10$ and 0.3901 for $B = 100$: each tenfold increase in batch size cuts the variance by a factor of about 10 (10.45 and 9.99).

### Example 3: optimizers on an ill-conditioned problem

Each optimizer runs 300 steps with batch 64, at its best learning rate from the grid 0.001 to 1, averaged over three batch-sampling seeds:

| Optimizer | Best learning rate | Excess training loss after 300 steps |
| :--- | --: | --: |
| SGD | 0.1 | 0.0833 |
| Momentum 0.9 | 0.01 | 0.0609 |
| Nesterov 0.9 | 0.03 | 0.0406 |
| AdaGrad | 0.3 | 0.0034 |
| RMSProp | 0.03 | 0.0083 |
| Adam | 0.03 | 0.0097 |

The adaptive methods end 8 to 25 times closer to the optimum than plain SGD, because per-coordinate scaling undoes the hundredfold spread in feature scales that limits SGD.
Momentum's best rate is one tenth of SGD's, matching the effective rate $\eta/(1 - \mu)$.

![Excess training loss against step for five optimizers on the ill-conditioned logistic regression](assets/optimizers-ill-conditioned.png)

### Example 4: the update rules match PyTorch

The numpy implementations of SGD with momentum, Nesterov, AdaGrad, RMSProp, Adam, Adam with L2 and AdamW reproduce `torch.optim` to within $10^{-12}$ over five steps on a random quadratic, so the formulas above are exactly what the library does.

### Example 5: Adam's bias correction

For a first gradient of 0.01 or of 10,000, Adam's bias-corrected first step is 0.001, exactly the learning rate.
Without the correction it is 0.003162, the factor $0.1/\sqrt{0.001} = 3.162$ derived above.

### Example 6: L2 inside Adam versus AdamW

Two weights start at 1 and see pure-noise gradients of scale 1 and 100; only weight decay ($\lambda = 0.1$, $\eta = 0.001$, 5,000 steps) pulls them toward zero.

| Optimizer | Weight with gradient scale 1 | Weight with gradient scale 100 |
| :--- | --: | --: |
| Adam with L2 | 0.584 | 1.038 |
| AdamW | 0.581 | 0.643 |

Under Adam with L2, the decay on the noisy weight is divided by its gradient scale and does nothing; AdamW shrinks both toward the pure-decay factor $(1 - 10^{-4})^{5000} = 0.607$, up to the random walk the noise adds.

### Example 7: L-BFGS versus gradient descent

On the full logistic regression, L-BFGS reaches the minimum (loss 0.427770) in 106 iterations.
Full-batch gradient descent with the safe step $1/L$ is still $8.0 \times 10^{-4}$ above the minimum after 20,000 iterations, with gradient norm $1.6 \times 10^{-3}$: on an ill-conditioned problem that fits in memory, curvature information wins by orders of magnitude.

## Pitfalls

- **Tuning everything except the learning rate.**
  It is the most important hyperparameter of every first-order method; search it on a log scale before anything else.
- **Using Adam's `weight_decay` and expecting weight decay.**
  `torch.optim.Adam(weight_decay=...)` is L2 and is weakened by the adaptive scaling; use `AdamW`.
- **Comparing optimizers at one learning rate.**
  Each has its own good range (here 0.01 for momentum, 0.3 for AdaGrad); compare at each one's best.
- **Unscaled features with SGD.**
  Badly scaled inputs make the problem ill-conditioned; standardize features or use an adaptive method.
- **Constant learning rate to the end.**
  SGD stalls at a noise floor; decay the rate (step, cosine) in the last part of training.
- **L-BFGS on noisy mini-batches.**
  Its curvature pairs assume exact gradients; use it on full-batch or large-batch deterministic problems.
- **Reading the training loss as the goal.**
  The optimizer minimizes training loss; generalization is measured on held-out data ([bias, variance and regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md)).

## Flashcards

#flashcards/ds/math

What learning rate makes gradient descent diverge on a quadratic with largest curvature $L$?
?
Any rate above $2/L$: each eigendirection is multiplied by $1 - \eta\lambda$, which exceeds 1 in magnitude when $\eta\lambda > 2$.

Why is a mini-batch gradient useful, and how does its noise scale?
?
It is an unbiased estimate of the full gradient at a fraction of the cost, and its variance falls as $1/B$ with batch size $B$.

Why does SGD with a constant learning rate not converge exactly?
?
Gradient noise keeps the iterates bouncing in a region whose size scales with $\eta\sigma^2/B$; the rate must decay to converge.

What is the effective learning rate of momentum with coefficient $\mu$?
?
$\eta/(1 - \mu)$ along a consistent direction, ten times $\eta$ for $\mu = 0.9$.

Write the Adam update.
?
$m = \beta_1 m + (1-\beta_1)g$, $v = \beta_2 v + (1-\beta_2)g^2$, $\hat m = m/(1-\beta_1^t)$, $\hat v = v/(1-\beta_2^t)$, $w \leftarrow w - \eta\,\hat m/(\sqrt{\hat v} + \epsilon)$.

Why does Adam need bias correction?
?
The moving averages start at zero, so early $m_t$ and $v_t$ are scaled down by $1 - \beta^t$; without correction the first step is about $3.16\eta$ instead of $\eta$.

What is the problem with AdaGrad on long training runs?
?
Its accumulated squared gradients only grow, so the effective learning rate decays toward zero and training stalls.

How does AdamW differ from Adam with L2 regularization?
?
AdamW shrinks the weights directly by $(1 - \eta\lambda)$; with L2 the decay term passes through the adaptive scaling, so weights with large gradients are barely regularized.

When is L-BFGS the right optimizer?
?
For smooth, deterministic problems whose full gradient is affordable, such as logistic regression and GLMs; it converges in far fewer iterations than gradient descent.

Why do adaptive methods help on badly scaled features?
?
They divide each coordinate's step by its running gradient magnitude, a diagonal preconditioner that equalizes progress across scales.

## Connections

- Before this: [Matrix Calculus and Gradients for ML](01-Matrix-Calculus-and-Gradients-for-ML.md).
- Next: [Training Neural Networks](../11-Deep-Learning/02-Training-Neural-Networks.md) for schedules, initialization and batch size, and [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) for `torch.optim` in a training loop.
- Used in: [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Linear and Regularized Regression for Prediction](../09-Supervised-Learning/01-Linear-and-Regularized-Regression-for-Prediction.md) and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- In The-Quant-Prep: [Convex Optimization and KKT](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/08-Convex-Optimization-and-KKT.md), [Numerical Optimization and Root Finding](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/10-Numerical-Optimization-and-Root-Finding.md) for deterministic convergence rates, and [Online Learning and Linear Models at Scale](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/04-Online-Learning-and-Linear-Models-at-Scale.md) for SGD as online learning and regret.
- In The-Distinguished-Engineer: [Pretraining and Scaling Laws](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_04_Pretraining_and_Scaling_Laws.md) for optimizer settings at LLM scale.
- Labs: [Maths for Machine Learning](../90-Archive/02-Math/Maths-For-Machine-Learning) and [Linear Algebra notebook](../90-Archive/02-Math/Linear-Algebra).

## Further reading

- Bottou, Curtis and Nocedal, ["Optimization Methods for Large-Scale Machine Learning"](https://arxiv.org/abs/1606.04838), *SIAM Review* 60 (2018): the theory of SGD and its variants for ML.
- Kingma and Ba, ["Adam: A Method for Stochastic Optimization"](https://arxiv.org/abs/1412.6980), ICLR (2015).
- Loshchilov and Hutter, ["Decoupled Weight Decay Regularization"](https://arxiv.org/abs/1711.05101), ICLR (2019): AdamW.
- Duchi, Hazan and Singer, "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization", *JMLR* 12 (2011): AdaGrad.
- Ruder, ["An overview of gradient descent optimization algorithms"](https://arxiv.org/abs/1609.04747) (2016): a readable survey of the update rules.
- Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016), chapter 8: optimization for training deep models.
- Nocedal and Wright, *Numerical Optimization* (2nd ed., 2006), chapters 6 and 7: quasi-Newton methods and L-BFGS.
- [PyTorch `torch.optim` documentation](https://pytorch.org/docs/stable/optim.html): the exact update rules implemented.
