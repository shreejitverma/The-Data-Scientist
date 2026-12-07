---
type: concept
level: core
track: [ml]
status: solid
prereqs: [pytorch-fundamentals, training-neural-networks]
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 10, Hochreiter and Schmidhuber - Long short-term memory - Neural Computation 1997, Gers Schmidhuber and Cummins - Learning to forget - Neural Computation 2000, Cho et al. - Learning phrase representations using RNN encoder-decoder - EMNLP 2014, Sutskever Vinyals and Le - Sequence to sequence learning with neural networks - NeurIPS 2014, Bahdanau Cho and Bengio - Neural machine translation by jointly learning to align and translate - ICLR 2015, Pascanu Mikolov and Bengio - On the difficulty of training recurrent neural networks - ICML 2013, Jozefowicz Zaremba and Sutskever - An empirical exploration of recurrent network architectures - ICML 2015, Olah - Understanding LSTM networks - 2015]
---

# Recurrent Networks, LSTM and GRU

A recurrent network reads a sequence one step at a time and carries a hidden state forward, so the same small set of weights handles sequences of any length.
Gated variants (LSTM and GRU) fixed its short memory well enough to dominate language and speech from 2014 to 2017, before attention replaced them.

## TL;DR

- An RNN computes $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b)$; unrolled over $T$ steps it is a $T$-layer network with tied weights, trained by backpropagation through time.
- The gradient from step $T$ back to step $t$ is a product of $T - t$ Jacobians, so it shrinks or grows geometrically: with recurrent gain 0.9 it falls to 0.005 after 50 steps, with gain 1.1 it grows to 117.
- The LSTM adds a cell state updated additively, $c_t = f_t \odot c_{t-1} + i_t \odot g_t$, so the gradient along it is a product of forget gates; biasing the forget gate open (bias 3 to 5) keeps a usable gradient across 100 steps where a vanilla RNN's falls to $10^{-22}$.
- The GRU merges the gates into update and reset gates with 3 weight blocks instead of 4 and performs about as well; bidirectional RNNs read both directions and must never be used for forecasting.
- Seq2seq encoder-decoders squeeze the input into one vector, which breaks down on long sequences; attention removed that bottleneck and then the recurrence itself, which is why transformers replaced RNNs.

## Learning objectives

- Unroll an RNN and explain backpropagation through time.
- Compute how gradients vanish or explode with sequence length and relate it to the recurrent weights.
- Write the LSTM and GRU equations and explain what each gate does.
- Count the parameters of RNN, GRU and LSTM layers.
- Explain when bidirectional models are valid and when they leak the future.
- Describe the seq2seq architecture, its bottleneck, and the case for attention.

## Core concepts

### Recurrence and unrolling

An RNN processes $x_1, \dots, x_T$ with one cell applied repeatedly:

$$
h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b), \qquad \hat y_t = W_{hy} h_t + c .
$$

The same weights are used at every step, so the parameter count does not depend on $T$, and the model can read sequences of any length.

```mermaid
flowchart LR
    h0((h0)) --> C1[cell] --> h1((h1)) --> C2[cell] --> h2((h2)) --> C3[cell] --> h3((h3))
    x1[x1] --> C1
    x2[x2] --> C2
    x3[x3] --> C3
    h1 --> y1[y1]
    h2 --> y2[y2]
    h3 --> y3[y3]
```

Unrolled, the RNN is a deep feedforward network whose layers share weights.
**Backpropagation through time** (BPTT) is ordinary backpropagation on that unrolled graph, summing each shared weight's gradient over time steps.
For long sequences, **truncated BPTT** backpropagates only through the last $k$ steps while carrying the hidden state forward, trading long-range credit assignment for memory and speed.

Common output patterns:

| Pattern | Example | Which outputs are used |
| :--- | :--- | :--- |
| Many to one | Sentiment of a review, churn from an event log | Last hidden state (or a pooled summary) |
| Many to many, aligned | Part-of-speech tagging, per-step anomaly score | Every $h_t$ |
| Many to many, unaligned | Translation, summarization | Encoder-decoder (seq2seq) |
| One to many | Captioning, generation | Decoder fed its own outputs |

### Vanishing and exploding gradients

The gradient of the loss at step $T$ with respect to an earlier state is a product of Jacobians:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{s=t+1}^{T} \mathrm{diag}\left(\tanh'(a_s)\right) W_{hh} .
$$

If the largest singular value of each factor is below 1, the product shrinks geometrically and early inputs receive no learning signal; above 1, it grows geometrically and one step can blow up the weights (Bengio et al. 1994, Pascanu et al. 2013).
Since $\tanh' \le 1$, the activation can only make vanishing worse.

> [!info] Covered in depth elsewhere
> A worked LSTM gradient check and the cell-state gradient product are in [The-Quant-Prep Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md), and the history from n-grams through RNNs to attention is in [The-Distinguished-Engineer: From N-Grams to Neural Language Models](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_01_From_N_Grams_to_Neural_Language_Models.md).
> This note adds the measurements and the practical choices.

Fixes for exploding gradients are easy: clip the gradient norm ([Training Neural Networks](02-Training-Neural-Networks.md)).
Fixes for vanishing gradients needed a new architecture.

### The LSTM

The long short-term memory cell (Hochreiter and Schmidhuber 1997, with the forget gate of Gers et al. 2000) keeps a separate cell state $c_t$ and controls it with three sigmoid gates computed from $[h_{t-1}, x_t]$:

$$
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f) && \text{forget: how much old memory to keep} \\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i) && \text{input: how much new content to write} \\
g_t &= \tanh(W_g [h_{t-1}, x_t] + b_g) && \text{candidate content} \\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o) && \text{output: how much memory to expose} \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t) .
\end{aligned}
$$

The cell update is additive, so along the cell path $\partial c_t / \partial c_{t-1} = \mathrm{diag}(f_t)$ with no weight matrix and no squashing.
The gradient survives $k$ steps as long as the product of forget gates stays away from zero, and the network learns when to hold ($f \approx 1$) and when to reset ($f \approx 0$).

> [!tip] Intuition
> The cell state is a conveyor belt running through time.
> Gates are valves that let the network add to the belt, remove from it, or read from it, without forcing every step's information through a full matrix multiply and a squashing function.

A practical consequence: initializing the forget-gate bias to a positive value (1 is the common default recommendation from Jozefowicz et al. 2015; larger values for very long dependencies) starts the network in "remember" mode.
PyTorch initializes it to small random values, so the forget gates start near 0.5 and memory is short, as Example 3 shows; Example 4 overwrites the bias to measure what opening the gate buys.

### The GRU

The gated recurrent unit (Cho et al. 2014) merges the forget and input gates into one update gate $z_t$ and drops the separate cell state:

$$
\begin{aligned}
z_t &= \sigma(W_z [h_{t-1}, x_t]), \qquad r_t = \sigma(W_r [h_{t-1}, x_t]), \\
\tilde h_t &= \tanh(W_h [r_t \odot h_{t-1}, x_t]), \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde h_t .
\end{aligned}
$$

The update $h_t = (1 - z_t) h_{t-1} + z_t \tilde h_t$ is an interpolation, which gives the same additive gradient path as the LSTM cell.
With three weight blocks instead of four it has 25 percent fewer parameters and is slightly faster; on most benchmarks the two are within noise of each other, so try both and keep the one the validation set prefers.

| Layer | Weight blocks | Parameters (PyTorch, $d$ inputs, $h$ units) | $d = 10$, $h = 32$ |
| :--- | :--- | :--- | :--- |
| `nn.RNN` | 1 | $h(d + h + 2)$ | 1,408 |
| `nn.GRU` | 3 | $3h(d + h + 2)$ | 4,224 |
| `nn.LSTM` | 4 | $4h(d + h + 2)$ | 5,632 |

The "+2" is because PyTorch keeps two bias vectors per block (one on the input path, one on the recurrent path).

### Bidirectional and stacked RNNs

A **bidirectional** RNN runs one RNN left-to-right and another right-to-left and concatenates their states, so $h_t$ summarizes the whole sequence around $t$.
That is ideal when the full sequence is available at prediction time (tagging, classification of a finished document) and wrong whenever it is not (forecasting, real-time scoring), because the backward pass reads the future.
**Stacked** RNNs feed one layer's hidden sequence into the next (`num_layers=2` or 3); dropout between layers (`dropout=` argument) is the standard regularizer.

### Sequence to sequence

For unaligned input and output sequences, Sutskever et al. (2014) and Cho et al. (2014) used two RNNs: an **encoder** reads the input and its final state initializes a **decoder** that generates the output one token at a time, fed its own previous output.
During training the decoder is fed the true previous token instead (**teacher forcing**), which is fast and stable but creates a train-test mismatch, since at inference it sees its own mistakes.

```mermaid
flowchart LR
    subgraph Encoder
    e1[x1] --> E1[GRU] --> E2[GRU] --> E3[GRU]
    e2[x2] --> E2
    e3[x3] --> E3
    end
    E3 -- "single context vector" --> D1
    subgraph Decoder
    s[start] --> D1[GRU] --> y1[y1]
    y1 --> D2[GRU] --> y2[y2]
    D1 --> D2
    end
```

The whole input must pass through one fixed-size vector, and quality falls as sequences get longer.
Bahdanau et al. (2015) let the decoder look back at every encoder state with learned weights at each step: attention.

### Why transformers replaced them

| Property | RNN, LSTM, GRU | Self-attention (transformer) |
| :--- | :--- | :--- |
| Sequential operations per layer | $O(T)$: step $t$ waits for step $t-1$ | $O(1)$: all positions at once |
| Path length between positions $i$ and $j$ | $\lvert i - j \rvert$ steps | 1 step |
| Cost per layer | $O(T d^2)$ | $O(T^2 d)$ |
| Memory of the past | Fixed-size state | Every previous position, explicitly |
| Training parallelism on GPUs | Poor across time | Excellent |

The decisive factor was parallelism: transformers train on far more data in the same wall-clock time.
RNNs remain reasonable for streaming and on-device inference, where their constant memory per step is an advantage, and for small sequence datasets; state-space models revisit the same trade-off with parallel training.
See [Attention and Transformers](07-Attention-and-Transformers.md).

## Worked examples

All numbers below are computed in [code/recurrent_networks_lstm_and_gru.py](code/recurrent_networks_lstm_and_gru.py).

### Example 1: parameter counts

With $d = 10$ inputs and $h = 32$ units: RNN 1,408, GRU 4,224, LSTM 5,632, and a bidirectional LSTM 11,264 (two independent LSTMs).

### Example 2: gradients through a linear recurrence

For $h_t = W h_{t-1}$ with $W = \rho Q$ and $Q$ a random $32 \times 32$ orthogonal matrix, every singular value of $\partial h_T/\partial h_0 = W^T$ equals $\rho^T$:

| Gain $\rho$ | $T = 10$ | $T = 50$ |
| :--- | :--- | :--- |
| 0.9 | 0.349 | 0.00515 |
| 1.0 | 1 | 1 |
| 1.1 | 2.59 | 117 |

A 10 percent change in the recurrent gain is the difference between forgetting everything and exploding within 50 steps.

### Example 3: how far back does the last state look, at initialization?

The mean $\lvert \partial h_T / \partial x_t \rvert$ over a batch of 64 random sequences of length 100, for 32-unit layers with PyTorch's default initialization (float32 products, quoted to two significant figures and asserted within 5 percent):

| Layer | Lag 0 | Lag 20 | Lag 99 |
| :--- | :--- | :--- | :--- |
| RNN (tanh) | $2.6 \times 10^{-1}$ | $2.8 \times 10^{-5}$ | $1.2 \times 10^{-22}$ |
| GRU | $1.4 \times 10^{-1}$ | $4.5 \times 10^{-6}$ | $3.8 \times 10^{-20}$ |
| LSTM | $1.1 \times 10^{-1}$ | $2.6 \times 10^{-6}$ | $2.0 \times 10^{-21}$ |

At default initialization the gated cells forget almost as fast as the vanilla RNN: their gates start near 0.5, so the product of forget gates over 99 steps is tiny.
Gating does not give memory automatically; it gives the network a way to learn it.

### Example 4: opening the forget gate

The same LSTM with the forget-gate bias set to $b$ (and the recurrent-path forget bias zeroed), measured as the ratio of the gradient at lag 99 to the gradient at lag 0:

| Forget bias $b$ | $\sigma(b)$ | Gradient ratio, lag 99 over lag 0 |
| :--- | :--- | :--- |
| 0 | 0.5000 | $6.7 \times 10^{-20}$ |
| 1 | 0.7311 | $5.5 \times 10^{-7}$ |
| 3 | 0.9526 | 0.24 |
| 5 | 0.9933 | 2.1 |

One scalar per unit moves the effective memory from a handful of steps to beyond 100, which a vanilla RNN has no comparable knob for.
The common bias of 1 is still short-memory over 100 steps; for long dependencies, start higher.

### Example 5: bidirectional models read the future

For a GRU over 10 steps, the gradient of the output at step 2 with respect to inputs 5 to 9 is exactly 0 for the unidirectional model and nonzero (about 0.27) for the bidirectional one, whose output has twice the width (16 instead of 8).

### Example 6: a seq2seq model and its bottleneck

A GRU encoder-decoder (64 units, teacher forcing, 1,500 Adam steps) learns to reverse random digit sequences:

| Length | Token accuracy | Whole-sequence accuracy |
| :--- | :--- | :--- |
| 5 | about 0.99 | above 0.9 |
| 15 | about 0.42 | under 0.05 |

At length 5 the context vector holds the sequence easily; at length 15 the same model and budget get most sequences wrong, because 15 digits must squeeze through one 64-dimensional vector and the decoder has no way to look back.
The transformer in [Attention and Transformers](07-Attention-and-Transformers.md) solves the length-15 task.

## Pitfalls

- **Bidirectional layers or full-sequence normalization in forecasting.**
  Both let step $t$ see the future; offline metrics look excellent and production collapses.
  Use causal models and fit scalers on the training window only.
- **Randomly splitting overlapping windows.**
  Windows cut from one series share most of their values, so a random split leaks; split by time, as in [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md).
- **No gradient clipping.**
  RNNs are the textbook case of exploding gradients; clip the global norm at around 1.
- **Assuming an LSTM remembers long histories by default.**
  Measure the gradient over the horizon you need (Example 3) or raise the forget-gate bias.
- **Padding without packing or masking.**
  Padded steps update the hidden state; use `nn.utils.rnn.pack_padded_sequence`, or take the state at each sequence's true last step.
- **Reaching for an RNN when a simpler model wins.**
  For most tabular forecasting, lag features plus gradient boosting beat RNNs; see [Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md).
- **Using `batch_first` inconsistently.**
  PyTorch RNNs default to $(T, N, d)$; pass `batch_first=True` if your tensors are $(N, T, d)$, or the model silently treats time as batch.

## Flashcards

#flashcards/ds/dl

What is backpropagation through time?
?
Ordinary backpropagation on the RNN unrolled over the sequence, with each shared weight's gradient summed over time steps.

Why do RNN gradients vanish or explode?
?
The gradient from step $T$ to step $t$ is a product of $T-t$ Jacobians $\mathrm{diag}(\tanh')W_{hh}$; singular values below 1 shrink it geometrically and above 1 grow it.

Which problem does gradient clipping fix, exploding or vanishing?
?
Exploding: it caps the step size.
Vanishing gradients need architectural fixes such as gating or attention.

Write the LSTM cell-state update and explain why it helps gradients.
?
$c_t = f_t \odot c_{t-1} + i_t \odot g_t$.
The update is additive, so $\partial c_t/\partial c_{t-1} = \mathrm{diag}(f_t)$ with no weight matrix or squashing; the gradient survives while forget gates stay near 1.

Why set the LSTM forget-gate bias to a positive value?
?
It starts the forget gate near 1, so the cell keeps its memory and gradients reach far back from the start of training.

How does a GRU differ from an LSTM?
?
It merges forget and input into one update gate, adds a reset gate, has no separate cell state, and uses 3 weight blocks instead of 4; accuracy is usually similar.

When is a bidirectional RNN invalid?
?
Whenever the future is unavailable at prediction time, such as forecasting or streaming; the backward direction reads it.

What is teacher forcing, and what is its drawback?
?
Feeding the decoder the true previous token during training; at inference it sees its own outputs instead, so errors it never trained on can compound.

What is the seq2seq bottleneck, and what fixed it?
?
The whole input passes through one fixed-size context vector, so long inputs degrade; attention lets the decoder look at every encoder state.

Give two reasons transformers replaced RNNs.
?
They process all positions in parallel during training instead of step by step, and any two positions are one step apart instead of $\lvert i - j\rvert$ steps.

## Connections

- Before this: [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) and [Training Neural Networks](02-Training-Neural-Networks.md) for clipping and initialization.
- Next: [Attention and Transformers](07-Attention-and-Transformers.md), then [Sequence Labeling and NER](../12-Natural-Language-Processing/05-Sequence-Labeling-and-Named-Entity-Recognition.md) and [Deep Learning and Foundation Models for Forecasting](../14-Time-Series-and-Forecasting/07-Deep-Learning-and-Foundation-Models-for-Forecasting.md) for applications.
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for an LSTM gradient check and causal evaluation on market data.
- In The-Distinguished-Engineer: [From N-Grams to Neural Language Models](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_01_From_N_Grams_to_Neural_Language_Models.md) for RNN language models and the birth of attention.
- Labs: Keras [RNN and LSTM notebooks](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial), the Theano [RNN and LSTM tutorial](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/theano-tutorial/rnn_tutorial) and the TensorFlow [LSTM exercise](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/tensor-flow-exercises).

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 10: sequence modeling with recurrent and recursive nets.
- Christopher Olah, "Understanding LSTM Networks" (colah.github.io, 2015): the canonical diagrams of the gates.
- Hochreiter and Schmidhuber, "Long short-term memory", *Neural Computation* 9 (1997); Gers, Schmidhuber and Cummins, "Learning to forget", *Neural Computation* 12 (2000).
- Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation", EMNLP (2014): the GRU and seq2seq.
- Sutskever, Vinyals and Le, "Sequence to sequence learning with neural networks", NeurIPS (2014).
- Bahdanau, Cho and Bengio, "Neural machine translation by jointly learning to align and translate", ICLR (2015): attention.
- Pascanu, Mikolov and Bengio, "On the difficulty of training recurrent neural networks", ICML (2013); Jozefowicz, Zaremba and Sutskever, "An empirical exploration of recurrent network architectures", ICML (2015).
