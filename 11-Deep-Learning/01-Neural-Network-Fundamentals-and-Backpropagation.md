---
type: concept
level: core
track: [ml]
status: solid
prereqs: [matrix-calculus-and-gradients-for-ml, logistic-regression]
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 6, Rumelhart Hinton and Williams - Learning representations by back-propagating errors - Nature 1986, Rosenblatt - The perceptron - Psychological Review 1958, Minsky and Papert - Perceptrons (MIT Press 1969), Cybenko - Approximation by superpositions of a sigmoidal function - MCSS 1989, Hornik Stinchcombe and White - Multilayer feedforward networks are universal approximators - Neural Networks 1989, Nielsen - Neural Networks and Deep Learning (online book 2015), https://cs231n.github.io/optimization-2/]
---

# Neural Network Fundamentals and Backpropagation

A neural network is a stack of linear maps with nonlinearities in between, trained by gradient descent.
Backpropagation is the bookkeeping that makes the gradient of millions of parameters cost about two extra forward passes.

## TL;DR

- A perceptron is logistic regression with a hard threshold; it can only draw one straight line, so it cannot learn XOR, while two ReLU hidden units represent XOR exactly.
- An MLP computes $a_l = \phi(a_{l-1} W_l + b_l)$ layer by layer; without the nonlinearity $\phi$ the whole stack collapses into one linear map.
- Backpropagation is reverse-mode automatic differentiation: one backward sweep gives every gradient, with $\partial L/\partial W_l = a_{l-1}^\top \delta_l$ and $\delta_{l-1} = (\delta_l W_l^\top) \odot \phi'(z_{l-1})$.
- Universal approximation says one wide hidden layer can approximate any continuous function; it says nothing about how many units, how much data, or whether gradient descent finds the weights.
- Always check a hand-written gradient against finite differences or autograd before trusting it: in the example, numpy backprop matches torch autograd to machine precision (below $10^{-13}$).

## Learning objectives

- Explain why a single linear threshold unit fails on XOR and how a hidden layer fixes it.
- Compare sigmoid, tanh, ReLU and GELU by range, slope and failure mode.
- Derive the forward and backward pass of an MLP with softmax cross-entropy in matrix form.
- Implement a small MLP in numpy and verify its gradients against finite differences and torch autograd.
- State what the universal approximation theorem does and does not promise.

## Core concepts

### From the perceptron to the multilayer perceptron

Rosenblatt's perceptron (1958) computes $\hat y = \mathbb{1}[x^\top w + b > 0]$ and nudges $w$ toward each misclassified example.
It converges whenever the classes are linearly separable, and never otherwise.
Minsky and Papert (1969) made the limitation famous with XOR: the four points $(0,0),(1,1)$ versus $(0,1),(1,0)$ cannot be split by one line, and the best any linear rule can do is 3 out of 4.

The fix is to compose units.
With $h_1 = \mathrm{ReLU}(x_1 + x_2)$ and $h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$, the output $h_1 - 2h_2$ is exactly XOR.
The hidden layer bends the input space so that a line in the new coordinates $(h_1, h_2)$ separates the classes.
That is the whole idea of representation learning: the network learns the features that make the last layer's job linear.

> [!tip] Intuition
> Logistic regression is a one-layer network.
> An MLP is logistic regression on features that the network learns for itself.
> See [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) for the output layer in isolation.

A multilayer perceptron (MLP, or fully connected feedforward network) with $L$ layers computes, for a batch $X$ of shape $n \times d$:

$$
a_0 = X, \qquad z_l = a_{l-1} W_l + b_l, \qquad a_l = \phi(z_l) \quad (l < L), \qquad \hat p = \mathrm{softmax}(z_L).
$$

Here $W_l$ has shape $d_{l-1} \times d_l$, so the layer has $d_{l-1} d_l + d_l$ parameters.
The 2-32-32-2 network in the worked example has $2\cdot 32 + 32 + 32 \cdot 32 + 32 + 32 \cdot 2 + 2 = 1{,}218$ parameters.

```mermaid
flowchart LR
    X["input x (d)"] --> Z1["z1 = x W1 + b1"] --> A1["a1 = phi(z1)"]
    A1 --> Z2["z2 = a1 W2 + b2"] --> A2["a2 = phi(z2)"]
    A2 --> ZL["logits z3 = a2 W3 + b3"] --> P["softmax"] --> L["cross-entropy loss"]
    L -. "delta3 = p - y" .-> ZL
    ZL -. "delta2 = delta3 W3^T * phi'(z2)" .-> Z2
    Z2 -. "delta1 = delta2 W2^T * phi'(z1)" .-> Z1
```

### Why the nonlinearity matters

Without $\phi$, $z_L = X W_1 W_2 \cdots W_L + \text{const}$, and the product of matrices is a single matrix.
A 100-layer linear network has exactly the expressive power of linear regression.
The nonlinearity is what lets depth buy anything.

| Activation | Formula | Range | Max slope | Typical use and failure mode |
| :--- | :--- | :--- | :--- | :--- |
| Sigmoid | $1/(1+e^{-z})$ | $(0,1)$ | 0.25 | Binary output and gates; saturates, so gradients vanish in deep stacks |
| Tanh | $\tanh z$ | $(-1,1)$ | 1 | RNN hidden states; zero-centered but still saturates |
| ReLU | $\max(0,z)$ | $[0,\infty)$ | 1 | Default hidden layer for MLPs and CNNs; units with always-negative input die |
| Leaky ReLU | $\max(\alpha z, z)$ | $\mathbb{R}$ | 1 | Avoids dead units at almost no cost |
| GELU | $z\,\Phi(z)$ | $\approx(-0.17,\infty)$ | about 1.13 | Transformers; smooth version of ReLU |

The max-slope column matters because backpropagation multiplies one slope per layer.
Through 10 sigmoid layers, even in the best case where every unit sits at its steepest point, the gradient shrinks by $0.25^{10} \approx 9.5 \times 10^{-7}$.
That is the vanishing-gradient problem in its simplest form, and why ReLU-family activations and careful initialization (see [Training Neural Networks](02-Training-Neural-Networks.md)) made deep networks trainable.

### The forward pass and the loss

For classification, the last layer emits logits $z_L$, softmax turns them into probabilities, and the loss is the mean cross-entropy:

$$
L = -\frac{1}{n}\sum_{i=1}^n \log \hat p_{i, y_i}, \qquad \hat p_{ik} = \frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}} .
$$

Cross-entropy is the negative log-likelihood of a categorical model; [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) explains why it, and not squared error, is the classification loss.
For regression, the last layer is linear with no softmax and the loss is usually mean squared error.

### Backpropagation, derived

Backpropagation is the chain rule evaluated from the loss backward, reusing each intermediate result once.
Define the error signal at layer $l$ as $\delta_l = \partial L / \partial z_l$, a matrix the same shape as $z_l$.

**Output layer.**
For softmax plus cross-entropy the Jacobian collapses to a famous one-liner:

$$
\delta_L = \frac{\partial L}{\partial z_L} = \frac{1}{n}\left(\hat P - Y\right),
$$

where $Y$ is the one-hot label matrix.
The gradient is "predicted minus actual", the same form as in logistic and linear regression.

**Parameters of layer $l$.**
Since $z_l = a_{l-1} W_l + b_l$ is linear in $W_l$:

$$
\frac{\partial L}{\partial W_l} = a_{l-1}^\top \delta_l, \qquad \frac{\partial L}{\partial b_l} = \mathbf{1}^\top \delta_l .
$$

Each weight's gradient is (input activation) times (error at its output), summed over the batch.

**Passing the error back.**
$z_l$ depends on $z_{l-1}$ through $a_{l-1} = \phi(z_{l-1})$, so

$$
\delta_{l-1} = \left(\delta_l W_l^\top\right) \odot \phi'(z_{l-1}) .
$$

The error travels backward through the transpose of the same weights the signal used going forward, and is gated elementwise by the activation's slope.
For ReLU, $\phi'(z) = \mathbb{1}[z > 0]$, so the backward pass simply zeroes the error at units that were off.

> [!info] Covered in depth elsewhere
> The chain rule in matrix form, Jacobians and the forward-versus-reverse-mode argument live in [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md).
> A scalar, by-hand backprop through a tanh unit with every intermediate number is in [The-Quant-Prep Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md); this note does the batched, multi-layer version you implement in practice.

### What backpropagation costs

- **Time.** The backward pass does about two matrix products per layer (one for $\partial W$, one for $\delta$), so a training step costs roughly three forward passes, independent of the number of parameters.
  This is the reverse-mode advantage: one scalar loss, millions of inputs, one sweep.
- **Memory.** Every $a_{l-1}$ and $\phi'(z_l)$ must be kept from the forward pass until the backward pass uses it.
  Activation memory grows with batch size times depth times width, and it is usually what limits batch size on a GPU.
- **Frameworks.** PyTorch builds the computation graph as the forward pass runs and walks it in reverse on `loss.backward()`; see [PyTorch Fundamentals](04-PyTorch-Fundamentals.md).

### Universal approximation, and what it does not say

Cybenko (1989) and Hornik, Stinchcombe and White (1989) proved that a single hidden layer with enough units can approximate any continuous function on a compact set to any accuracy.
A constructive way to see it for ReLU: the function

$$
f(x) = v_0 + s_0 (x - x_0) + \sum_{j=1}^{k-1} (s_j - s_{j-1})\, \mathrm{ReLU}(x - x_j)
$$

is the piecewise-linear interpolant through $k+1$ knots, so a width-$k$ ReLU layer can trace any curve one kink at a time.
For $\sin x$ on $[-\pi, \pi]$, the error falls from 0.21 at width 4 to 0.019 at width 16 and 0.0012 at width 64, tracking the interpolation bound $h^2/8$.

> [!warning] What the theorem does not promise
> It does not say how many units are needed (for some functions, exponentially many in the input dimension).
> It does not say gradient descent will find those weights, or that they will generalize from finite data.
> In practice depth is far more parameter-efficient than width, because each layer reuses the features the previous one built.

## Worked examples

All numbers below are computed in [code/neural_network_fundamentals_and_backpropagation.py](code/neural_network_fundamentals_and_backpropagation.py).

### Example 1: XOR, linear versus one hidden layer

- The perceptron learning rule reaches 100 percent on AND and stops updating after epoch 4.
- On XOR it is still updating at epoch 99 of 100 and ends at 50 percent accuracy.
- A brute-force search over a grid of lines confirms 75 percent is the best any linear rule achieves on XOR.
- The two-unit ReLU network above outputs exactly $[0, 1, 1, 0]$.

### Example 2: how much gradient survives

The maximum derivative of the sigmoid is $0.25$ (at $z = 0$) and of tanh is $1$.
Through 10 sigmoid layers the best-case gradient factor is $9.54 \times 10^{-7}$, before even counting the weights.
GELU, computed with torch autograd on the same grid, dips to $-0.170$ and peaks in slope at $1.129$, which is where the table's numbers come from.
The same script finds that $e^z$ overflows above $z = 709.8$ in float64 and $88.7$ in float32, the reason every softmax implementation subtracts the row maximum.

### Example 3: a ReLU net is a piecewise-linear interpolant

The code builds the width-$k$ network from the formula above, checks it equals `np.interp` through the knots to $10^{-12}$, and measures the worst-case error against $\sin x$:

| Width $k$ | Max error | Bound $h^2/8$ |
| :--- | :--- | :--- |
| 4 | 0.2105 | 0.3084 |
| 16 | 0.0188 | 0.0193 |
| 64 | 0.0012 | 0.0012 |

From width 16 to 64, quadrupling the width cuts the error about sixteenfold, as the $h^2$ bound predicts.
From width 4 to 16 it cuts the error only about elevenfold, because with four knots the interpolant is too coarse for the asymptotic bound to be tight.

### Example 4: gradient check against torch autograd and finite differences

A 4-5-3 ReLU network with softmax cross-entropy on 16 random points, implemented with the `forward`, `softmax_xent` and `backward` functions in the code:

- Loss from numpy and from `torch.nn.functional.cross_entropy` agree: 1.803355.
- The largest difference between the numpy gradients and torch autograd's, in float64, is at machine precision (below $10^{-13}$).
- Central finite differences with $\epsilon = 10^{-6}$ over all 35 weights give a relative error $\lVert g_{num} - g_{ana}\rVert / \lVert g_{num} + g_{ana}\rVert$ of order $10^{-10}$.

> [!tip] Reading a gradient check
> In float64, a relative error below $10^{-7}$ means the gradient is right; around $10^{-4}$ usually means a bug in a rarely active branch; above $10^{-2}$ the gradient is wrong.
> Use a norm-based relative error, not a per-entry one, so tiny entries dominated by rounding do not raise false alarms.

### Example 5: an MLP from scratch on two moons

1,000 points from `make_moons(noise=0.25)`, split half and half.
A 2-32-32-2 ReLU MLP (1,218 parameters, He initialization) trained by full-batch gradient descent with learning rate 0.5 for 2,000 epochs takes the training loss from 2.063 to about 0.13.

| Model | Test accuracy |
| :--- | :--- |
| Logistic regression | about 0.88 |
| Numpy MLP 2-32-32-2 | about 0.94 |

![Decision boundaries of logistic regression and a numpy MLP on two moons](assets/mlp-vs-logistic-moons.png)

The linear model can only draw a line through the interlocking moons; the MLP bends its boundary around them.
On tabular data this gap is usually much smaller, and gradient-boosted trees often win; see [Gradient Boosting](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md).

## Pitfalls

- **Forgetting the nonlinearity.**
  Stacking `Linear` layers without an activation gives a linear model with extra parameters and a harder optimization problem.
  Check that every hidden `Linear` is followed by an activation.
- **Initializing all weights to zero (or the same value).**
  Every hidden unit then computes the same function and receives the same gradient, so they never differentiate.
  Use random initialization scaled to the layer width, as derived in [Training Neural Networks](02-Training-Neural-Networks.md).
- **Applying softmax before a loss that expects logits.**
  `torch.nn.CrossEntropyLoss` applies log-softmax internally; feeding it probabilities squashes the gradient and puts a floor under the loss.
  [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md) measures how bad it gets.
- **Computing softmax naively.**
  $e^{z}$ overflows for logits above about 709 in float64 and 88 in float32; subtract the row maximum first, as `softmax_xent` does.
- **Trusting a hand-written gradient without a check.**
  A wrong gradient still lowers the loss for a while, so the bug hides; run a finite-difference check in float64 on a tiny network.
- **Reaching for a neural network on small tabular data.**
  With a few thousand rows and meaningful columns, regularized linear models and boosted trees are usually as good, faster and easier to explain.
- **Reading the universal approximation theorem as a guarantee.**
  It is an existence result about representation, not about learning or generalization.

## Flashcards

#flashcards/ds/dl

Why can a single perceptron not learn XOR?
?
It draws one linear decision boundary, and the XOR classes are not linearly separable.
The best linear rule gets 3 of 4 points right; a hidden layer that re-represents the inputs fixes it.

What does an MLP become if you remove every activation function?
?
A single linear map: the product $W_1 W_2 \cdots W_L$ is one matrix, so depth adds no expressive power.

What is the gradient of mean softmax cross-entropy with respect to the logits?
?
$(\hat P - Y)/n$: predicted probabilities minus the one-hot labels, divided by the batch size.

Write the backpropagation recursion for an MLP layer $z_l = a_{l-1} W_l + b_l$.
?
$\partial L/\partial W_l = a_{l-1}^\top \delta_l$, $\partial L/\partial b_l = \mathbf{1}^\top \delta_l$, and $\delta_{l-1} = (\delta_l W_l^\top) \odot \phi'(z_{l-1})$.

Why does backpropagation cost only a small constant times a forward pass?
?
It is reverse-mode differentiation: one backward sweep over the graph gives the gradient of the scalar loss with respect to every parameter, about two matrix products per layer.

What is the maximum derivative of the sigmoid, and why does it matter?
?
0.25, at $z = 0$.
Backprop multiplies one such factor per layer, so 10 sigmoid layers shrink the gradient by at least $0.25^{10} \approx 10^{-6}$.

What does the universal approximation theorem guarantee, and what not?
?
One sufficiently wide hidden layer can approximate any continuous function on a compact set.
It does not bound the width, nor guarantee that gradient descent finds the weights or that they generalize.

How do you verify a hand-written backward pass?
?
Compare it with central finite differences in float64 (and with autograd), using a norm-based relative error; below about $10^{-7}$ is correct.

What limits batch size in backpropagation on a GPU?
?
Usually activation memory: every layer's activations must be stored from the forward pass until the backward pass uses them.

## Connections

- Before this: [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md) for the chain rule and [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md), the one-layer special case.
- Next: [Training Neural Networks](02-Training-Neural-Networks.md) for initialization, losses and schedules, then [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) to stop writing backward passes by hand.
- Optimizers (SGD, momentum, Adam) are derived in [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) does backprop by hand on a single tanh unit and shows why nets struggle on low signal-to-noise financial data.
- In The-Distinguished-Engineer: a from-scratch [perceptron implementation](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/01-Topics/Machine-Learning-Basics/Perceptron/README.md).
- Labs: [neural network from scratch](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/7_nn_from_scratch), [activation functions](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/2_activation_functions), [derivatives exercise](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/3_derivatives) and the [Theano MLP tutorial](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/theano-tutorial/theano_mlp).

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 6: feedforward networks and back-propagation, free at deeplearningbook.org.
- Michael Nielsen, *Neural Networks and Deep Learning* (2015), chapters 1 and 2: the gentlest complete derivation of backprop.
- [Stanford CS231n notes: backpropagation, intuitions](https://cs231n.github.io/optimization-2/): gradient flow through computational graphs, with patterns for each gate.
- Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323 (1986).
- Minsky and Papert, *Perceptrons* (MIT Press 1969): the XOR limitation.
- Cybenko, "Approximation by superpositions of a sigmoidal function", *Mathematics of Control, Signals and Systems* 2 (1989), and Hornik, Stinchcombe and White, "Multilayer feedforward networks are universal approximators", *Neural Networks* 2 (1989).
