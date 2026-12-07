---
type: concept
level: core
track: [ml]
status: solid
prereqs: []
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 4 and 6, Parr and Howard - The Matrix Calculus You Need For Deep Learning - arXiv 1802.01528, Baydin Pearlmutter Radul and Siskind - Automatic Differentiation in Machine Learning - A Survey - JMLR 2018, Petersen and Pedersen - The Matrix Cookbook, Nocedal and Wright - Numerical Optimization 2nd ed ch 8]
---

# Matrix Calculus and Gradients for ML

Training a model means following the gradient of a loss with respect to thousands or billions of parameters.
You need enough matrix calculus to derive the gradients of the common losses, to read a backpropagation derivation, to check a gradient numerically, and to know what automatic differentiation is doing for you.

## TL;DR

- Write gradients in the shape of the parameter: for a loss $L(w)$ with $w \in \mathbb{R}^d$, $\nabla_w L \in \mathbb{R}^d$; for a matrix $W$, $\partial L/\partial W$ has the shape of $W$.
- Three gradients to know cold: MSE gives $\frac{2}{n}X^\top(Xw - y)$, logistic loss gives $\frac{1}{n}X^\top(\sigma(Xw) - y)$, softmax cross-entropy gives $\frac{1}{n}X^\top(\text{softmax}(XW) - Y)$: always "features transposed times (prediction minus target)".
- The chain rule in matrix form multiplies Jacobians; backpropagation evaluates that product from the loss backward, so each layer needs only the gradient arriving from above and its local derivative.
- Check analytic gradients with central differences at $h \approx 10^{-5}$ to $10^{-6}$ and a relative error below about $10^{-7}$; too small a step drowns in rounding error.
- Forward-mode autodiff costs one pass per input, reverse mode one pass per output; a scalar loss of many parameters is why deep learning uses reverse mode.

## Learning objectives

- Compute gradients, Jacobians and Hessians of vector and matrix expressions, keeping track of shapes.
- Derive the gradients of MSE, logistic loss and softmax cross-entropy, and the Hessian of the logistic loss.
- Apply the chain rule in matrix form to backpropagate through a small network.
- Implement a numerical gradient check and choose its step size.
- Explain forward-mode and reverse-mode automatic differentiation on a small computational graph and say when each is cheaper.

## Core concepts

### Shapes, layouts and the three objects

> [!info] Covered in depth elsewhere
> Taylor expansions, gradients and Hessians of scalar functions, and the standard identities for $a^\top x$, $x^\top A x$ and $\lVert Ax - b\rVert^2$ are in [The-Quant-Prep: Calculus and Taylor Expansions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/07-Calculus-and-Taylor-Expansions.md).
> This note builds on them for machine-learning losses and automatic differentiation.

| Object | Function type | Shape | Entry $(i, j)$ |
| :--- | :--- | :--- | :--- |
| Gradient $\nabla f$ | $\mathbb{R}^d \to \mathbb{R}$ | $d$ (same as the input) | $\partial f/\partial x_i$ |
| Jacobian $J_f$ | $\mathbb{R}^d \to \mathbb{R}^m$ | $m \times d$ | $\partial f_i/\partial x_j$ |
| Hessian $\nabla^2 f$ | $\mathbb{R}^d \to \mathbb{R}$ | $d \times d$, symmetric | $\partial^2 f/\partial x_i \partial x_j$ |

This note uses the **denominator layout** for gradients (the gradient has the shape of the variable, the convention of PyTorch and of most ML papers) and the **numerator layout** for Jacobians (rows index outputs).
Most sign and transpose errors come from mixing the two; the cure is to check shapes at every step.

> [!tip] Intuition
> The gradient answers "if I nudge each parameter a little, how much does the loss change?", one number per parameter.
> The Jacobian answers the same for every output at once; the Hessian describes how the gradient itself changes, the curvature.

### The gradients of the common losses

Let $X \in \mathbb{R}^{n \times d}$ be the design matrix, $w \in \mathbb{R}^d$ the weights, and $z = Xw$ the scores.

**Mean squared error.**
$L(w) = \frac{1}{n}\lVert Xw - y\rVert^2$.
The derivative of $\lVert r\rVert^2$ in $r$ is $2r$, and $r = Xw - y$ has Jacobian $X$ in $w$, so

$$
\nabla_w L = \frac{2}{n}X^\top(Xw - y), \qquad \nabla_w^2 L = \frac{2}{n}X^\top X .
$$

**Logistic loss (binary cross-entropy).**
$p_i = \sigma(z_i)$ with $\sigma(z) = 1/(1 + e^{-z})$, and $L = -\frac{1}{n}\sum_i [y_i \log p_i + (1 - y_i)\log(1 - p_i)]$.
Using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, the derivative of each term in $z_i$ collapses to $p_i - y_i$:

$$
\frac{\partial L}{\partial z_i} = \frac{1}{n}(p_i - y_i), \qquad \nabla_w L = \frac{1}{n}X^\top(p - y), \qquad \nabla_w^2 L = \frac{1}{n}X^\top S X,\ S = \text{diag}(p_i(1 - p_i)).
$$

$S$ has positive entries, so the Hessian is positive semidefinite and the loss is convex in $w$.

**Softmax cross-entropy.**
For $K$ classes, $Z = XW$ with $W \in \mathbb{R}^{d \times K}$, $P = \text{softmax}(Z)$ row by row, and one-hot targets $Y$.
The softmax Jacobian for one row is

$$
\frac{\partial p_k}{\partial z_j} = p_k(\delta_{kj} - p_j), \qquad J = \text{diag}(p) - pp^\top,
$$

whose rows sum to zero because the probabilities always sum to one.
Combined with $-\sum_k y_k \log p_k$, the Jacobian cancels against the log and leaves

$$
\frac{\partial L}{\partial Z} = \frac{1}{n}(P - Y), \qquad \frac{\partial L}{\partial W} = \frac{1}{n}X^\top(P - Y).
$$

| Loss | Gradient in the scores | Gradient in the weights | Hessian in the weights |
| :--- | :--- | :--- | :--- |
| MSE | $\frac{2}{n}(z - y)$ | $\frac{2}{n}X^\top(Xw - y)$ | $\frac{2}{n}X^\top X$ |
| Logistic | $\frac{1}{n}(p - y)$ | $\frac{1}{n}X^\top(p - y)$ | $\frac{1}{n}X^\top \text{diag}(p(1-p)) X$ |
| Softmax cross-entropy | $\frac{1}{n}(P - Y)$ | $\frac{1}{n}X^\top(P - Y)$ | Kronecker structure; rarely formed explicitly |

> [!tip] One pattern, three losses
> All three are generalized linear models with their canonical link, so the gradient in the scores is (prediction minus target), and the weight gradient is $X^\top$ times that residual.
> This is also why cross-entropy and not squared error is used with a sigmoid or softmax output: see [Information Theory for ML](02-Information-Theory-for-ML.md).

### The chain rule in matrix form

For a composition $L = \ell(g(f(x)))$ with vector-valued $f$ and $g$,

$$
\frac{\partial L}{\partial x} = J_f^\top\, J_g^\top\, \nabla \ell ,
$$

the transposed Jacobians applied right to left, starting from the gradient of the scalar loss.
Evaluating from the right means every product is a matrix times a vector, never a matrix times a matrix: that is backpropagation.

For a one-hidden-layer network with $a = W_1 x$, $h = \tanh(a)$, $\hat y = W_2 h$ and $L = \lVert\hat y - y\rVert^2$:

$$
\delta_2 = \frac{\partial L}{\partial \hat y} = 2(\hat y - y), \quad
\frac{\partial L}{\partial W_2} = \delta_2 h^\top, \quad
\delta_1 = \frac{\partial L}{\partial a} = (W_2^\top \delta_2) \odot (1 - h^2), \quad
\frac{\partial L}{\partial W_1} = \delta_1 x^\top .
$$

Each weight gradient is an outer product of "error arriving at the layer's output" and "input to the layer", which has the shape of the weight matrix.
The elementwise product $\odot$ appears because $\tanh$ acts elementwise, so its Jacobian is diagonal.
Neural-network backpropagation in full is in [Neural Network Fundamentals and Backpropagation](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md).

### Numerical gradient checking

The central difference

$$
\frac{\partial f}{\partial w_i} \approx \frac{f(w + h e_i) - f(w - h e_i)}{2h}
$$

has truncation error $O(h^2)$, against $O(h)$ for the forward difference $(f(w + he_i) - f(w))/h$.
Rounding error grows like $\epsilon_{\text{mach}}/h$ with $\epsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$ in double precision.
Balancing the two gives an optimal step near $\sqrt{\epsilon} \approx 10^{-8}$ for forward differences and $\epsilon^{1/3} \approx 10^{-5}$ for central differences.

Compare with the relative error

$$
\frac{\lVert g_{\text{analytic}} - g_{\text{numeric}}\rVert}{\lVert g_{\text{analytic}}\rVert + \lVert g_{\text{numeric}}\rVert},
$$

which should be around $10^{-7}$ or below in double precision; around $10^{-2}$ almost always means a bug.

![Finite-difference error against step size for the derivative of exp at 1](assets/finite-difference-step-size.png)

> [!warning] Gradient checks have blind spots
> Check in float64, at a random point (not at zero, where many terms vanish), on a small batch, with regularization included, and away from kinks such as ReLU at 0 or the hinge at margin 1.
> A check costs two loss evaluations per parameter, so check a subset of coordinates on large models.

### Automatic differentiation: forward and reverse mode

Automatic differentiation (AD) applies the chain rule to the elementary operations a program executes, giving derivatives exact to rounding error, with none of the step-size problems of finite differences and none of the expression swell of symbolic differentiation.

Take the example of Baydin et al. (2018), $f(x_1, x_2) = \ln x_1 + x_1 x_2 - \sin x_2$:

```mermaid
flowchart LR
    x1((x1)) --> v1["v1 = ln x1"]
    x1 --> v2["v2 = x1 * x2"]
    x2((x2)) --> v2
    x2 --> v3["v3 = sin x2"]
    v1 --> v4["v4 = v1 + v2"]
    v2 --> v4
    v4 --> f["f = v4 - v3"]
    v3 --> f
```

- **Forward mode** carries a derivative along with each value, $(v, \dot v)$, in the direction of one chosen input.
  Seeding $\dot x_1 = 1, \dot x_2 = 0$ gives $\partial f/\partial x_1$ in one pass; a second pass gives $\partial f/\partial x_2$.
  Cost: one pass per **input**.
  Dual numbers implement it: $(a, \dot a)(b, \dot b) = (ab, \dot a b + a \dot b)$.
- **Reverse mode** runs the program forward, storing the intermediate values, then propagates adjoints $\bar v = \partial f/\partial v$ backward from $\bar f = 1$.
  One backward sweep gives the whole gradient.
  Cost: one pass per **output**, plus memory for the stored intermediates.

| | Forward mode | Reverse mode |
| :--- | :--- | :--- |
| Passes for $f: \mathbb{R}^n \to \mathbb{R}^m$ | $n$ (one per input) | $m$ (one per output) |
| Memory | Constant extra | Stores the forward intermediates |
| Best when | Few inputs, many outputs (sensitivities of a simulation to a few parameters) | Many inputs, scalar output (a training loss) |
| Used by | JAX `jvp`, dual numbers | PyTorch `backward`, JAX `grad`, TensorFlow |

A neural-network loss has millions of inputs (the parameters) and one output, so reverse mode, which is backpropagation, computes the full gradient for a small constant multiple of the cost of evaluating the loss.

## Worked examples

All numbers below are computed in [code/matrix_calculus_and_gradients_for_ml.py](code/matrix_calculus_and_gradients_for_ml.py) on random data with 200 rows and 5 features.

### Example 1: checking the three loss gradients

The analytic gradients from the table agree with central differences ($h = 10^{-6}$) to relative errors below $10^{-9}$ for MSE, logistic loss and softmax cross-entropy (3 classes).
The exact digits at that level are rounding noise and vary across machines, so only the bound is meaningful.
They agree with PyTorch's autograd (squared error, `binary_cross_entropy_with_logits`, `cross_entropy`) to relative errors below $10^{-15}$, which is rounding error: autograd computes the same formula, not an approximation.

### Example 2: the logistic Hessian and the softmax Jacobian

- The logistic Hessian $\frac{1}{n}X^\top \text{diag}(p(1-p))X$ matches a Hessian built by differencing the analytic gradient to a relative error below $10^{-9}$.
  Its eigenvalues run from 0.17 to 0.30, all positive: the loss is strictly convex at this point.
- For scores $z = (2, 1, 0.1)$ the softmax is $(0.659, 0.2424, 0.0986)$, and the Jacobian $\text{diag}(p) - pp^\top$ matches finite differences with rows summing to zero.

### Example 3: backpropagation by hand

For the one-hidden-layer tanh network above (4 inputs, 3 hidden units, 2 outputs), the hand-derived $\delta_2 h^\top$ and $\delta_1 x^\top$ match PyTorch's gradients to rounding error (relative error below $10^{-14}$), and each has the shape of its weight matrix.

### Example 4: choosing the step size

Differentiate $e^x$ at $x = 1$ (true value $e$) with steps $h = 10^{-1}, \dots, 10^{-12}$:

| Scheme | Best step | Smallest error |
| :--- | --: | --: |
| Forward difference | $10^{-8}$ | between $10^{-9}$ and $10^{-7}$ |
| Central difference | $10^{-7}$ to $10^{-5}$ | below $10^{-9}$ |

At $h = 10^{-12}$ the central difference is off by more than $10^{-5}$: the subtraction cancels almost all significant digits.
The central error is nearly flat from $h = 10^{-7}$ to $10^{-5}$, so the platform's rounding decides which step in that range wins.
The best steps sit near the theory, $\sqrt{\epsilon}$ and $\epsilon^{1/3}$.

### Example 5: forward and reverse mode on a tiny graph

At $(x_1, x_2) = (2, 5)$: $f = \ln 2 + 10 - \sin 5 = 11.652$.

- Forward mode, pass 1 with seed $(1, 0)$: $\partial f/\partial x_1 = 1/x_1 + x_2 = 5.5$.
- Forward mode, pass 2 with seed $(0, 1)$: $\partial f/\partial x_2 = x_1 - \cos x_2 = 1.7163$.
- Reverse mode, one forward sweep and one backward sweep with adjoints $\bar v_4 = 1$, $\bar v_3 = -1$, $\bar v_1 = \bar v_2 = 1$, gives both: $\bar x_1 = \bar v_1/x_1 + \bar v_2 x_2 = 5.5$ and $\bar x_2 = \bar v_2 x_1 + \bar v_3 \cos x_2 = 1.7163$.

All three agree with `torch.autograd`.
With $n$ inputs forward mode would need $n$ passes, reverse mode still one.

## Pitfalls

- **Transposes from mixed layouts.**
  Fix one convention (gradient has the shape of the variable) and check the shape of every intermediate.
- **Forgetting the $1/n$ or the factor 2.**
  A gradient off by a constant still points downhill, so training "works" with a mis-tuned learning rate; a numerical check catches it.
- **Computing softmax naively.**
  $e^{z}$ overflows for large scores; subtract the row maximum first, and compute cross-entropy from logits (`log_softmax`, `cross_entropy`, `binary_cross_entropy_with_logits`), never as `log(softmax(z))`.
- **Gradient checking in float32 or with a tiny step.**
  Use float64 and $h \approx 10^{-5}$ to $10^{-6}$ for central differences.
- **Checking at a special point.**
  At $w = 0$ or exactly at a kink, a wrong gradient can look right; check at a random point.
- **Forming the Hessian when you only need products.**
  A $d \times d$ Hessian is infeasible for large $d$; Hessian-vector products cost about two gradients via autodiff, which is what Newton-CG and other truncated-Newton methods use ([optimization](04-Optimization-for-Machine-Learning.md)).
- **Assuming autograd differentiates the math.**
  It differentiates the code: non-differentiable operations (rounding, argmax, in-place edits) silently give zero or wrong gradients.

## Flashcards

#flashcards/ds/math

What is the gradient of the MSE loss $\frac{1}{n}\lVert Xw - y\rVert^2$?
?
$\frac{2}{n}X^\top(Xw - y)$, with Hessian $\frac{2}{n}X^\top X$.

What is the gradient of the logistic loss with respect to the weights?
?
$\frac{1}{n}X^\top(\sigma(Xw) - y)$: features transposed times (predicted probability minus label).

What is the Jacobian of the softmax, and why do its rows sum to zero?
?
$\text{diag}(p) - pp^\top$; the probabilities always sum to one, so their total derivative in any direction is zero.

What is the gradient of softmax cross-entropy with respect to the logits?
?
$P - Y$ (per sample, divided by $n$ for the mean): predicted probabilities minus the one-hot target.

Why is the logistic loss convex?
?
Its Hessian $\frac{1}{n}X^\top \text{diag}(p(1-p))X$ has nonnegative weights $p(1-p)$, so it is positive semidefinite.

In backpropagation, what is the gradient of a linear layer's weight matrix?
?
The outer product of the error arriving at the layer's output and the layer's input, $\delta\, x^\top$, which has the shape of the weight matrix.

Why use central rather than forward differences, and with what step?
?
Central differences have $O(h^2)$ truncation error against $O(h)$; balance with rounding error gives $h \approx \epsilon^{1/3} \approx 10^{-5}$ in double precision.

What relative error should a correct gradient check give in float64?
?
Around $10^{-7}$ or smaller; errors near $10^{-2}$ almost always mean a bug.

When is reverse-mode autodiff cheaper than forward mode?
?
When there are many inputs and few outputs, such as a scalar loss of many parameters: reverse needs one pass per output, forward one per input.

What does reverse-mode autodiff cost in memory, and why?
?
It stores the forward pass's intermediate values, because the backward sweep needs them to evaluate local derivatives.

## Connections

- Next: [Information Theory for ML](02-Information-Theory-for-ML.md) for why cross-entropy is the loss, and [Optimization for Machine Learning](04-Optimization-for-Machine-Learning.md) for what to do with the gradient.
- Used in: [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), [Neural Network Fundamentals and Backpropagation](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md) and [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md).
- In The-Quant-Prep: [Calculus and Taylor Expansions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/07-Calculus-and-Taylor-Expansions.md) for the scalar and quadratic-form identities, [Vectors, Matrices and Linear Maps](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/01-Vectors-Matrices-and-Linear-Maps.md) for the linear algebra, and [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for backpropagation on market data.
- In The-Distinguished-Engineer: [The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) applies these gradients at LLM scale.
- Labs: [Linear Algebra notebook](../90-Archive/02-Math/Linear-Algebra) and [Maths for Machine Learning](../90-Archive/02-Math/Maths-For-Machine-Learning).

## Further reading

- Parr and Howard, ["The Matrix Calculus You Need For Deep Learning"](https://arxiv.org/abs/1802.01528) (2018): the gentlest complete derivation of vector and matrix chain rules for ML.
- Baydin, Pearlmutter, Radul and Siskind, ["Automatic Differentiation in Machine Learning: a Survey"](https://arxiv.org/abs/1502.05767), *JMLR* 18 (2018): forward and reverse mode, with the example used here.
- Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016): chapter 4 (numerical computation) and section 6.5 (back-propagation).
- Petersen and Pedersen, *The Matrix Cookbook*: the reference table of matrix derivatives.
- Nocedal and Wright, *Numerical Optimization* (2nd ed., 2006), chapter 8: finite differences, step sizes and automatic differentiation.
