---
type: concept
level: core
track: [ml]
status: solid
prereqs: [neural-network-fundamentals-and-backpropagation, optimization-for-machine-learning]
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 8, Glorot and Bengio - Understanding the difficulty of training deep feedforward neural networks - AISTATS 2010, He Zhang Ren and Sun - Delving deep into rectifiers - ICCV 2015, Loshchilov and Hutter - SGDR - Stochastic gradient descent with warm restarts - ICLR 2017, Smith and Topin - Super-convergence - 2019, Goyal et al. - Accurate large minibatch SGD - Training ImageNet in 1 hour - 2017, Micikevicius et al. - Mixed precision training - ICLR 2018, Pascanu Mikolov and Bengio - On the difficulty of training recurrent neural networks - ICML 2013, https://pytorch.org/docs/stable/optim.html]
---

# Training Neural Networks

The architecture decides what a network can represent; the training recipe decides whether it ever gets there.
This note covers the knobs that matter most in practice: the loss, the initial weights, the learning-rate schedule, the batch size, gradient clipping and numeric precision.

## TL;DR

- Match the loss to the output: cross-entropy on logits for classification, squared error for well-behaved regression, Huber when outliers would dominate; a confidently wrong sigmoid output gets a 405 times larger gradient from cross-entropy than from squared error.
- Initialize so activations neither explode nor vanish: Xavier ($\mathrm{Var}\,w = 2/(n_{in}+n_{out})$) for tanh, He ($\mathrm{Var}\,w = 2/n_{in}$) for ReLU; with the wrong scale, 20 ReLU layers of width 256 leave activations with a standard deviation of about $8 \times 10^{20}$ or $8 \times 10^{-20}$.
- The learning rate is the most important hyperparameter; warm it up, then decay it (cosine or one-cycle), and find its range with a short sweep.
- Bigger batches give less noisy gradients (error falls like $1/\sqrt{B}$) but fewer updates per epoch; scale the learning rate with the batch size or you silently lose accuracy.
- Clip gradients by global norm to survive rare spikes, and train in bfloat16 or float16 with loss scaling for speed and memory.

## Learning objectives

- Choose a loss function for a prediction task and explain its gradient behavior.
- Derive the Xavier and He initialization variances from a variance-preservation argument.
- Implement linear warmup with cosine decay and read a one-cycle schedule.
- Predict how batch size changes gradient noise, update count and the right learning rate.
- Explain gradient clipping by norm versus by value, and why float16 training needs loss scaling.

## Core concepts

### The training loop in one picture

```mermaid
flowchart LR
    I[Initialize weights] --> B[Sample a mini-batch]
    B --> F[Forward pass, loss]
    F --> G[Backward pass, gradients]
    G --> C[Clip gradient norm]
    C --> U[Optimizer step at lr from schedule]
    U --> E{Epoch done?}
    E -- no --> B
    E -- yes --> V[Validate, checkpoint, early-stop check]
    V --> B
```

Every box is a design decision.
The optimizer update itself (SGD, momentum, Adam, AdamW) is derived once, in [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md); this note covers everything around it.

### Loss functions

| Task | Output layer | Loss | PyTorch | Note |
| :--- | :--- | :--- | :--- | :--- |
| Binary classification | 1 logit | Binary cross-entropy | `BCEWithLogitsLoss` | Takes logits; numerically stable |
| Multiclass, one label | $K$ logits | Cross-entropy | `CrossEntropyLoss` | Takes logits and integer labels |
| Multilabel | $K$ logits | Per-label BCE | `BCEWithLogitsLoss` | Labels are a 0/1 matrix |
| Regression | linear | Mean squared error | `MSELoss` | Predicts the conditional mean |
| Regression with outliers | linear | Huber or MAE | `HuberLoss`, `L1Loss` | Huber is quadratic near 0, linear beyond $\delta$ |
| Quantiles | linear | Pinball loss | write it yourself | One output per quantile |

Two gradient facts explain most of this table.

**Cross-entropy, not squared error, for probabilities.**
With a sigmoid output $p = \sigma(z)$, the squared-error gradient is $\partial/\partial z\, \tfrac12(p-y)^2 = (p-y)\,p(1-p)$, which vanishes when $p$ is near 0 or 1, including when it is confidently wrong.
Cross-entropy's gradient is just $p - y$, so a confidently wrong prediction gets the strongest push.

**Huber, not squared error, when outliers are real.**
Squared error's gradient grows with the residual, so one wild point can dominate a batch; Huber caps the gradient at $\delta$.

### Initialization: keeping the signal alive

Consider one layer $z_j = \sum_{i=1}^{n_{in}} w_{ji} x_i$ with independent zero-mean weights and inputs.
Then

$$
\mathrm{Var}(z_j) = n_{in}\, \mathrm{Var}(w)\, \mathbb{E}[x_i^2] .
$$

To keep the signal's scale constant through depth, choose $\mathrm{Var}(w)$ so the factor is 1:

- **Linear or tanh units** (Glorot and Bengio 2010): near zero tanh is the identity, so the forward pass wants $\mathrm{Var}(w) = 1/n_{in}$ and the backward pass wants $1/n_{out}$; Xavier initialization compromises at $\mathrm{Var}(w) = 2/(n_{in} + n_{out})$.
- **ReLU units** (He et al. 2015): ReLU zeroes half its inputs, so $\mathbb{E}[\mathrm{ReLU}(z)^2] = \tfrac12 \mathrm{Var}(z)$, and the fix is $\mathrm{Var}(w) = 2/n_{in}$.

Each layer multiplies the signal's second moment by a constant $c$; over $L$ layers that becomes $c^L$, so anything other than $c \approx 1$ explodes or vanishes exponentially.
PyTorch encodes these choices as a gain on top of $1/\sqrt{n_{in}}$: `nn.init.calculate_gain` returns $\sqrt{2}$ for ReLU and $5/3$ for tanh, the latter slightly above 1 to offset tanh's squashing.

> [!tip] Intuition
> Initialization is not about finding good weights; it is about making sure the first gradient step has a signal to work with.
> Normalization layers ([Regularization and Normalization](03-Regularization-and-Normalization-in-Deep-Learning.md)) and residual connections ([CNNs](05-Convolutional-Neural-Networks.md)) make networks far less sensitive to it, which is why modern architectures train at depths where careful initialization alone would fail.

### The learning rate and its schedule

The learning rate $\eta$ multiplies every update.
Too small and training crawls; too large and the loss oscillates or diverges to NaN.
A good starting value comes from a learning-rate range test (Smith 2017): train for a few hundred steps while increasing $\eta$ exponentially, and pick a value about ten times below where the loss starts rising.

A schedule then varies $\eta$ over training:

- **Warmup.** Start tiny and ramp linearly over the first few hundred to few thousand steps.
  At initialization the gradients are large and poorly scaled, and Adam's second-moment estimates are based on only a handful of steps; a full-size step can push the weights into a bad region the network never recovers from.
  Transformers with post-norm layers are notoriously unstable without it.
- **Cosine decay** (Loshchilov and Hutter 2017): after warmup, $\eta_t = \tfrac12 \eta_{max}\left(1 + \cos(\pi\, t/T)\right)$.
  Large steps early explore, small steps late settle into a minimum.
- **Step decay**: divide $\eta$ by 10 at fixed epochs; the classic ResNet recipe.
- **One-cycle** (Smith and Topin 2019): with PyTorch's `OneCycleLR` defaults, ramp from $\eta_{max}/25$ up to $\eta_{max}$ over 30 percent of training, then anneal far below the start; it often reaches a given accuracy in fewer epochs.

![Linear warmup with cosine decay, and the one-cycle schedule](assets/learning-rate-schedules.png)

> [!warning] Schedules are tied to the step count
> Cosine and one-cycle schedules need the total number of steps up front.
> Changing the batch size or the number of epochs without updating `total_steps` silently truncates or stretches the schedule.

### Batch size

A mini-batch gradient is an average of $B$ per-example gradients, so its error around the full-data gradient shrinks like $1/\sqrt{B}$.
That cuts both ways:

| Batch size | Gradient noise | Updates per epoch | Hardware | Generalization |
| :--- | :--- | :--- | :--- | :--- |
| Small (8 to 64) | High | Many | Underuses a GPU | Noise acts as a regularizer |
| Large (512 and up) | Low | Few | Saturates a GPU | Needs a larger learning rate and warmup |

The **linear scaling rule** (Goyal et al. 2017): when you multiply the batch size by $k$, multiply the learning rate by $k$ too, so each epoch moves the weights about as far.
It holds up to a problem-dependent critical batch size, beyond which more data per step buys almost nothing.
When memory limits the batch, **gradient accumulation** sums gradients over several small batches before one optimizer step, giving the large-batch gradient at small-batch memory.

### Gradient clipping

Occasionally one batch produces a huge gradient: a rare example, a near-singular layer, or the exploding gradients of a recurrent network (Pascanu et al. 2013).
One such step can undo hours of training.
Clipping by global norm rescales the whole gradient vector when its norm exceeds a threshold $c$:

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert}\right).
$$

It keeps the direction and shortens the step.
Clipping each coordinate by value instead changes the direction, which is why norm clipping is the default (`torch.nn.utils.clip_grad_norm_`).
A threshold around 1 is common for transformers; log the pre-clip norm, because constant clipping means the learning rate is too high.

### Numeric precision and mixed precision

Float32 is the safe default.
Half-precision formats halve memory and, on GPUs with tensor cores, multiply throughput, but each loses something:

| Format | Exponent bits | Mantissa bits | Largest value | Machine epsilon |
| :--- | :--- | :--- | :--- | :--- |
| float32 | 8 | 23 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-7}$ |
| float16 | 5 | 10 | 65,504 | $9.8 \times 10^{-4}$ |
| bfloat16 | 8 | 7 | $3.4 \times 10^{38}$ | $7.8 \times 10^{-3}$ |

Float16 has precision but little range: small gradients underflow to zero.
**Loss scaling** multiplies the loss by a large factor (say $2^{16}$) before the backward pass, so gradients land in the representable range, and divides by the same factor before the optimizer step, in float32.
Bfloat16 keeps float32's range, so it needs no loss scaling, but it is coarser: $1 + 0.001$ rounds to exactly 1.
**Mixed precision** (Micikevicius et al. 2018) runs matrix multiplies in the half format while keeping a float32 master copy of the weights and doing the update in float32.

```python
# Not executed here (needs a CUDA GPU); shown for the API shape.
scaler = torch.amp.GradScaler("cuda")
for X, y in loader:
    opt.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(X), y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)  # so clipping sees true gradient norms
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)  # skips the step if gradients overflowed
    scaler.update()
```

> [!info] Covered in depth elsewhere
> Memory budgets for mixed-precision Adam at scale (bytes per parameter, ZeRO and FSDP sharding) are in [The-Distinguished-Engineer: Memory Optimization, ZeRO, FSDP](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_10_AI_Infrastructure_on_Cloud/Chapter_05_Memory_Optimization_ZeRO_FSDP_and_JAX_Sharding.md).
> This vault stays on a single machine.

## Worked examples

All numbers below are computed in [code/training_neural_networks.py](code/training_neural_networks.py).

### Example 1: initialization across 20 layers

A batch of 1,000 standard-normal vectors goes through 20 square layers of width 256 with no biases.
The table gives the standard deviation of the last layer's activations, to about two significant figures.

| Weight scale | ReLU network | Tanh network |
| :--- | :--- | :--- |
| $\mathcal N(0, 1)$ | $8.1 \times 10^{20}$ | 0.97 (saturated at $\pm 1$) |
| $\mathcal N(0, 0.01^2)$ | $8.1 \times 10^{-20}$ | $1.2 \times 10^{-16}$ |
| Xavier | 0.00067 | 0.16 |
| He | 0.69 | 0.55 |

- With unit-variance weights each ReLU layer multiplies the second moment by $256/2 = 128$; after 20 layers the activations are astronomically large.
- Tiny weights shrink the signal by the same exponential mechanism.
- Xavier on ReLU loses a factor 2 in second moment per layer, so 20 layers leave about $2^{-10} \approx 10^{-3}$ of the signal; He initialization holds it near 1.
- For tanh, unit-variance weights push every unit into saturation (std about 0.97, values near $\pm 1$), where the derivative is zero and nothing learns.

### Example 2: loss gradients at the extremes

- A sigmoid output with logit $-6$ predicts $p = 0.0025$ for a positive example.
  The squared-error gradient with respect to the logit is $-0.00246$; the cross-entropy gradient is $-0.9975$, 405 times larger.
- A residual of 10 gets gradient 20 from squared error and 1 from Huber with $\delta = 1$.

### Example 3: schedules

Linear warmup over 500 steps to a peak of $10^{-3}$, then cosine decay to step 10,000, implemented with `LambdaLR`:

- Step 0: $2 \times 10^{-6}$; step 249: $5 \times 10^{-4}$; step 499: $10^{-3}$ (peak).
- Step 5,250, halfway through the cosine: $5 \times 10^{-4}$.
- Step 9,999: about $3 \times 10^{-11}$, effectively zero.

PyTorch's `OneCycleLR` with `max_lr=0.1` over 1,000 steps starts at $0.004 = 0.1/25$, peaks at 0.1 at step 299 (30 percent of training), and ends at $4 \times 10^{-7}$.

### Example 4: gradient noise versus batch size

On the scikit-learn digits data (1,257 training images) with a 64-128-10 MLP at initialization, the mean distance between a random mini-batch gradient and the full-data gradient over 200 draws:

| Batch size | Mean gradient error |
| :--- | :--- |
| 16 | about 1.27 |
| 64 | about 0.63 |
| 256 | about 0.295 |

Each fourfold increase in batch size roughly halves the error (ratios about 2.02 and 2.14), the $1/\sqrt{B}$ law.
The second ratio runs a little above 2 because a batch of 256 is a fifth of the training set, and sampling without replacement from a finite set has less variance than the formula assumes.

### Example 5: batch size and the learning rate

The same MLP trained with plain SGD for 20 epochs:

| Batch | Learning rate | Optimizer steps | Test accuracy |
| :--- | :--- | :--- | :--- |
| 16 | 0.01 | 1,580 | about 0.95 |
| 512 | 0.01 | 60 | about 0.51 |
| 512 | 0.32 | 60 | about 0.95 |

Raising the batch size 32-fold at a fixed learning rate leaves the model badly undertrained: same epochs, 26 times fewer steps.
Scaling the learning rate by the same factor of 32 recovers the full accuracy here.
On harder problems the linear rule eventually breaks down and needs warmup, but the lesson stands: never change the batch size without revisiting the learning rate.

### Example 6: clipping

A gradient $(30, 40)$ with norm 50:

- `clip_grad_norm_(max_norm=1)` returns the pre-clip norm 50 and rescales to $(0.6, 0.8)$, the same direction.
- `clip_grad_value_(clip_value=1)` gives $(1, 1)$, a different direction.

### Example 7: half precision

- Float16 tops out at 65,504, has machine epsilon $2^{-10} \approx 9.77 \times 10^{-4}$ and smallest subnormal $2^{-24} \approx 5.96 \times 10^{-8}$.
- A gradient of $10^{-8}$ stored in float16 becomes exactly 0.
- Scaling by $2^{16}$ first, storing in float16, and unscaling in float32 recovers $9.997 \times 10^{-9}$, within 0.03 percent.
- In float16, $1 + 0.001 = 1.0009766$; in bfloat16 (epsilon $2^{-7} \approx 0.0078$) it is exactly 1.

## Pitfalls

- **Putting a sigmoid or softmax before `BCEWithLogitsLoss` or `CrossEntropyLoss`.**
  Both expect raw logits; the extra squashing flattens gradients and puts a floor under the loss.
- **Using default initialization with a custom activation or very deep plain stack.**
  PyTorch's `nn.Linear` default draws weights uniformly with bound $1/\sqrt{n_{in}}$, a variance of $1/(3n_{in})$, which is six times smaller than He initialization; for a deep plain network, check activation statistics at initialization layer by layer.
- **No warmup with Adam on a transformer.**
  The first few hundred steps can diverge or lock the model into a poor solution; use warmup of 1 to 5 percent of training.
- **Changing batch size or epochs without touching the learning rate or schedule length.**
  The run looks fine and is quietly worse; rescale the learning rate and recompute `total_steps`.
- **Clipping at a threshold that is always active.**
  Then clipping is just a hidden learning-rate cut; log the pre-clip gradient norm and set the threshold above its typical value.
- **Float16 without a gradient scaler.**
  Small gradients underflow to zero and some layers silently stop learning; use `GradScaler`, or prefer bfloat16 where the hardware supports it.
- **Tuning the learning rate once for one batch size and seed, then sweeping everything else.**
  The optimal learning rate moves with batch size, model width and optimizer; re-check it with a short range test after any of them change.

## Flashcards

#flashcards/ds/dl

Why is cross-entropy preferred over squared error for a sigmoid output?
?
Squared error's gradient with respect to the logit is $(p-y)p(1-p)$, which vanishes when the prediction is confidently wrong.
Cross-entropy's gradient is $p - y$, largest exactly when the model is most wrong.

State the Xavier and He initialization variances and what each is for.
?
Xavier: $\mathrm{Var}(w) = 2/(n_{in}+n_{out})$, for tanh or linear units.
He: $\mathrm{Var}(w) = 2/n_{in}$, for ReLU, doubling to compensate for ReLU zeroing half its inputs.

What happens to activations in a 20-layer ReLU network initialized with unit-variance weights at width 256?
?
They explode: each layer multiplies the second moment by about $256/2 = 128$, giving an activation standard deviation of about $8 \times 10^{20}$ after 20 layers.

Why use learning-rate warmup?
?
Early gradients and Adam's second-moment estimates are unreliable; full-size steps at initialization can diverge or push the model into a bad region.
Ramping the rate up over the first steps avoids it.

Write the cosine decay schedule.
?
$\eta_t = \tfrac12 \eta_{max}(1 + \cos(\pi t/T))$ after warmup: it starts at $\eta_{max}$, is at half by $t = T/2$, and reaches zero at $T$.

How does mini-batch gradient noise scale with batch size?
?
Its standard error falls like $1/\sqrt{B}$: four times the batch halves the noise.

What is the linear scaling rule?
?
When the batch size grows by a factor $k$, grow the learning rate by $k$ (with warmup), so each epoch moves the weights about as far; it holds up to a critical batch size.

Why clip by global norm rather than by value?
?
Norm clipping rescales the whole gradient and keeps its direction; value clipping changes each coordinate separately and changes the direction.

Why does float16 training need loss scaling but bfloat16 does not?
?
Float16 has a 5-bit exponent, so small gradients (below about $6 \times 10^{-8}$) underflow to zero; scaling the loss lifts them into range.
Bfloat16 has float32's 8-bit exponent and range, at the cost of precision.

What is gradient accumulation for?
?
Simulating a large batch under a memory limit: sum gradients over several small batches, then take one optimizer step.

## Connections

- Before this: [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md) and [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md), the single home of SGD, momentum, Adam and AdamW.
- Next: [Regularization and Normalization in Deep Learning](03-Regularization-and-Normalization-in-Deep-Learning.md), then [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) and [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md) for running all of this in a real loop.
- Learning rate and batch size are hyperparameters: search them as in [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) covers early stopping, weight decay and seed ensembles on noisy financial data.
- In The-Distinguished-Engineer: [Distributed Training Parallelism Strategies](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_10_AI_Infrastructure_on_Cloud/Chapter_04_Distributed_Training_Parallelism_Strategies.md) for when one machine is not enough.
- Labs: [loss functions](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/5_loss), [gradient descent](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/6_gradient_descent), [SGD versus batch gradient descent](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/8_sgd_vs_gd) and [TensorBoard logging](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/9_tensorboard).

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 8: optimization for training deep models.
- Glorot and Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS (2010): Xavier initialization.
- He, Zhang, Ren and Sun, "Delving deep into rectifiers", ICCV (2015): He initialization for ReLU.
- Loshchilov and Hutter, "SGDR: Stochastic gradient descent with warm restarts", ICLR (2017): cosine schedules.
- Smith and Topin, "Super-convergence: very fast training of neural networks using large learning rates" (2019): the one-cycle policy.
- Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour" (2017): the linear scaling rule with warmup.
- Micikevicius et al., "Mixed precision training", ICLR (2018): float16 with loss scaling and float32 master weights.
- [PyTorch documentation: torch.optim and learning-rate schedulers](https://pytorch.org/docs/stable/optim.html).
