---
type: concept
level: core
track: [ml]
status: solid
prereqs: [pytorch-fundamentals, training-neural-networks]
est_hours: 3
sources: [Karpathy - A recipe for training neural networks - blog 2019, Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 11, Zhang et al. - Understanding deep learning requires rethinking generalization - ICLR 2017, Smith - Cyclical learning rates for training neural networks - WACV 2017, Bouthillier et al. - Accounting for variance in machine learning benchmarks - MLSys 2021, Google Research - Deep Learning Tuning Playbook - 2023, https://github.com/google-research/tuning_playbook, https://karpathy.github.io/2019/04/25/recipe/]
---

# Debugging and Practical Deep Learning

Neural network bugs rarely crash.
A wrong loss, a broadcast shape or a forgotten `eval()` produces a model that trains, reports a plausible number and is quietly worse than it should be.
The defense is a fixed routine of sanity checks that each take a minute and each rule out a whole class of bugs.

## TL;DR

- Follow Karpathy's recipe: understand the data, build the full pipeline with a dumb model, check the initial loss, overfit one small batch, then add capacity, then regularize, then tune.
- At initialization a $K$-class classifier should have loss near $\log K$ (2.303 for 10 classes); a much larger value means a badly scaled last layer.
- If the model cannot drive the loss on one batch of 32 examples to near zero, there is a bug in the model, the loss or the data pipeline; fix that before anything else.
- The silent killers: softmax before `CrossEntropyLoss` (loss stuck above $\log(1 + (K-1)/e) = 1.461$), `(N, 1)` predictions against `(N,)` targets (broadcasts to an $N \times N$ loss and $R^2$ falls from about 0.995 to about 0.01), evaluating in train mode, and forgetting `zero_grad`.
- Report the spread across seeds: five seeds of the same digits MLP ranged over about 1.5 points of accuracy, as large as many claimed improvements.

## Learning objectives

- Apply a step-by-step recipe for bringing up a new deep learning model.
- Run the standard sanity checks: initial loss, overfitting a batch, input-independent baselines, gradient checks on data flow.
- Recognize the symptoms of the most common silent bugs and fix them.
- Diagnose training curves: learning rate too high or low, overfitting, underfitting, data problems.
- Run experiments that are reproducible, comparable and honest about variance.

## Core concepts

### The recipe

Karpathy's "A Recipe for Training Neural Networks" (2019) is the best short guide to the process; it is reproduced here in condensed form.

```mermaid
flowchart TD
    A[1. Become one with the data: look at examples, label noise, class balance, duplicates] --> B[2. End-to-end skeleton with a dumb model and fixed seed]
    B --> C[3. Sanity checks: initial loss, input-independent baseline, overfit one batch]
    C --> D{All checks pass?}
    D -- no --> X[Fix the pipeline before touching the model] --> C
    D -- yes --> E[4. Overfit: a model big enough to reach low training loss]
    E --> F[5. Regularize: more data, augmentation, dropout, weight decay, early stopping]
    F --> G[6. Tune: learning rate first, then schedule, batch size, architecture]
    G --> H[7. Squeeze: ensembles, longer training, test-time augmentation]
```

Two principles run through it.
**Change one thing at a time**, so you know which change helped.
**Start simple and add complexity only when a check says you need it**: a linear model or a small MLP that runs end to end is worth more on day one than an elaborate architecture that does not.

### Sanity checks that catch most bugs

| Check | What you expect | What a failure usually means |
| :--- | :--- | :--- |
| Initial loss | About $\log K$ for $K$ balanced classes; about the target variance for MSE on standardized targets | Last layer badly scaled, wrong loss function, labels off by one |
| Input-independent baseline | Zeroing the inputs should make the model clearly worse | The model ignores its inputs, or labels leak through another path |
| Overfit one batch | Loss on 16 to 64 examples goes to near zero | A bug in the model, loss, labels or optimizer wiring |
| Visualize just before the model | Batches look like the raw data, labels match the inputs | Augmentation, normalization or collation bugs; shuffled labels |
| Gradient data-flow test | $\partial \mathrm{output}_i / \partial \mathrm{input}_j = 0$ for $j \ne i$ in a per-example model | Batch mixing, for example a `view` that interleaves samples or batch norm in the wrong place |
| Training loss decreases | Steady fall in the first few hundred steps | Learning rate wrong, `zero_grad` missing, gradients not reaching parameters |

The gradient data-flow test generalizes the causal-mask check in [Attention and Transformers](07-Attention-and-Transformers.md): backpropagate from one output and confirm that only the inputs that should influence it have nonzero gradient.

### The silent killers

| Bug | Symptom | Fix |
| :--- | :--- | :--- |
| Softmax or sigmoid before `CrossEntropyLoss` or `BCEWithLogitsLoss` | Loss stalls at a floor; training is slow | Return logits from `forward` |
| Predictions $(N, 1)$ against targets $(N,)$ | Loss is computed over an $N \times N$ broadcast; the model learns the mean | `pred.squeeze(-1)`, and assert shapes before the loss |
| Missing `optimizer.zero_grad()` | Erratic, exploding updates | Zero at the top of every step |
| Evaluating in train mode | Noisy, pessimistic validation numbers that change between calls | `model.eval()` and `torch.no_grad()` for evaluation |
| Layers in a plain Python list | Some layers never train | `nn.ModuleList` |
| Data and labels shuffled separately | Training accuracy rises (memorization), validation stays at chance | Shuffle indices once and index both |
| Augmentation applied to validation data | Validation does not match production | Separate transforms for train and eval |
| Leakage across splits (duplicates, the same user, future data) | Validation far better than production | Group or time-based splits; see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) |
| Wrong normalization statistics | Training works, inference on new data fails | Fit normalization on training data only and save it with the model |

### Reading loss curves

```mermaid
flowchart TD
    S[Look at training and validation loss] --> A{Training loss falling?}
    A -- no, flat --> B[Learning rate too low, dead units, or a pipeline bug: run the sanity checks]
    A -- no, rising or NaN --> C[Learning rate too high, missing clipping, or log of zero: lower lr, clip, check the loss]
    A -- yes --> D{Validation loss falling too?}
    D -- yes, both still falling --> E[Underfitting or undertrained: train longer, add capacity]
    D -- no, validation rising --> F[Overfitting: regularize, augment, early-stop, get more data]
    D -- "validation far below training" --> G[Suspicious: dropout or augmentation active only in training, or leakage]
```

A few more shapes to recognize:

- **Loss spikes** that recover: occasional bad batches or a learning rate on the edge of stability; clip gradients and check data for outliers.
- **A long plateau then a sudden drop**: common with poor initialization or very deep networks; warmup or normalization usually shortens it.
- **Validation accuracy improving while validation loss rises**: the model is becoming overconfident on the errors it still makes; watch calibration ([Probability Calibration](../08-Machine-Learning-Foundations/12-Probability-Calibration.md)).
- **Training and validation identical from step 0**: often the same data in both, or a validation set too easy to be informative.

### Tuning in the right order

The learning rate matters more than any other hyperparameter, so tune it first with a short range test ([Training Neural Networks](02-Training-Neural-Networks.md)).
Then the schedule and its length, then batch size (rescaling the learning rate), then regularization strength, and only then architecture.
Use random search or Bayesian optimization over log-scaled ranges rather than grids ([Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md)), and make every trial short enough to run many.
Google's Deep Learning Tuning Playbook (2023) is the most complete practical guide to this stage.

### Experiment hygiene

- **Log everything that defines a run**: code commit, config, data version, seed, library versions; use an experiment tracker ([Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md)).
- **Keep a baseline in every comparison**: a linear model, gradient boosting or the previous best model, evaluated on exactly the same split.
- **Repeat over seeds**: initialization, dropout and data order make results random; Bouthillier et al. (2021) show that seed variance alone can account for many published "improvements".
  Report mean and spread over at least 3 to 5 seeds, and treat differences smaller than the spread as noise.
- **Hold the test set back**: tune on validation, look at the test set once, at the end.
- **Save checkpoints and the exact preprocessing** so the model you report is the model you ship.

> [!tip] Intuition
> Debugging a neural network is mostly debugging a data pipeline.
> The architecture is a few dozen lines that thousands of people have used; the loader, the labels, the shapes and the loss wiring are yours alone.

## Worked examples

All numbers below are computed in [code/debugging_and_practical_deep_learning.py](code/debugging_and_practical_deep_learning.py) on the scikit-learn digits data with a 64-128-10 MLP.

### Example 1: the initial loss

The expected initial cross-entropy for 10 classes is $\log 10 = 2.303$; the freshly initialized MLP scores about 2.311.
Multiplying the last layer's weights by 30, a stand-in for a badly scaled head, gives about 5.185: the model starts confidently wrong, and the first hundreds of steps are spent undoing it.

### Example 2: overfit one batch

On a single batch of 32 images, Adam at learning rate $3 \times 10^{-3}$ takes the loss from 2.272 to about 0.004 in 300 steps, with 100 percent accuracy on that batch.
Any model that cannot do this has a bug worth finding before training on the full data.

### Example 3: double softmax

If the model ends in a softmax and the loss is `CrossEntropyLoss`, the probabilities $p \in [0, 1]$ are treated as logits.
The best case puts $p = 1$ on the true class and 0 elsewhere, giving loss $-\log\left(e^1 / (e^1 + 9e^0)\right) = \log(1 + 9/e) = 1.4612$ for 10 classes, and that floor is never beaten.

| Model output | Final training loss | Test accuracy |
| :--- | :--- | :--- |
| Logits (correct) | about 0.06 | about 0.98 |
| Softmax, then cross-entropy (bug) | about 1.49 | about 0.97 |

The bug costs little accuracy here, which is exactly why it survives in real code; it does cripple the gradients and the calibration of the outputs, and the loss curve flattening at about 1.49, just above the 1.4612 floor, is the tell.

### Example 4: the broadcasting bug

A linear regression on 1,000 standardized examples is trained twice: once comparing `pred.squeeze(-1)` with targets of shape `(N,)`, once comparing the raw `(N, 1)` predictions.
The second subtraction broadcasts to an $N \times N$ matrix (shape `(64, 64)` for a batch of 64), so the loss compares every prediction with every target and is minimized by predicting the mean.
In-sample $R^2$ is about 0.995 with the correct shapes and about 0.01 with the bug, and nothing crashes.

### Example 5: evaluating in train mode

With dropout 0.5, five evaluations of the same trained model in train mode give test accuracies that change from call to call, between about 0.95 and 0.97; in eval mode it scores about 0.98 every time.

### Example 6: learning rate scan

Mean training loss over the last 20 of 300 Adam steps:

| Learning rate | Loss |
| :--- | :--- |
| $10^{-5}$ | about 2.28 (has barely moved from about 2.31, Example 1) |
| $10^{-3}$ | about 0.21 |
| $10^{-1}$ | below 0.15 |
| $1$ | between 2.0 and 2.6 (diverged to about chance) |

Too small looks like a flat line, too large looks like chance or NaN; between them there is a wide good region, and on this easy problem the larger end of it trains fastest.
Always check the validation curve too: the fastest-falling training loss is not always the best model.

### Example 7: random labels

Shuffling the training labels and training a wider MLP for 3,000 steps reaches over 0.99 training accuracy and about 0.12 test accuracy, against chance at 0.100.
Neural networks can memorize pure noise (Zhang et al. 2017), so high training accuracy proves nothing; only held-out data does.
Running this check deliberately is also a good test that the evaluation code reports chance when there is no signal.

### Example 8: seed variance

The same model and data with seeds 0 to 4 give test accuracies between about 0.95 and 0.97: mean about 0.96, standard deviation about 0.005, range about 0.015.
A single-seed "improvement" of one point would be indistinguishable from this noise.

## Pitfalls

- **Skipping straight to a big model on the full data.**
  When it underperforms, you cannot tell a bug from a hard problem; bring the pipeline up with a small model and sanity checks first.
- **Changing several things between runs.**
  You learn nothing about which change mattered; one change per experiment, and log it.
- **No shape assertions.**
  Broadcasting turns shape bugs into wrong numbers instead of errors; assert the shapes of predictions and targets right before the loss.
- **Trusting the training loss.**
  Networks can drive it to zero on random labels; judge progress on held-out data.
- **Comparing single runs.**
  Seed noise of one to two points is common on small data; compare means over several seeds.
- **Tuning on the test set.**
  Every look at the test set leaks into your decisions; use a validation split or cross-validation.
- **Ignoring the data.**
  Mislabeled examples, duplicates across splits and class imbalance cause more failures than architecture choices; look at the examples the model gets most wrong.

## Flashcards

#flashcards/ds/dl

What should the initial loss of a 10-class classifier be, and why?
?
About $\log 10 = 2.303$: an untrained network should spread its probability evenly, so cross-entropy is $-\log(1/10)$.

Why overfit a single small batch first?
?
A correct model and pipeline can drive the loss on 16 to 64 examples to near zero; failure means a bug in the model, loss, labels or optimizer wiring.

What happens if you apply softmax before `CrossEntropyLoss`?
?
Probabilities are treated as logits, so the loss has a floor of $\log(1 + (K-1)/e)$ (1.461 for 10 classes) and gradients shrink; return logits instead.

What goes wrong when predictions of shape $(N, 1)$ meet targets of shape $(N,)$ in an MSE loss?
?
Broadcasting produces an $N \times N$ difference matrix, so the model is trained to predict the mean of all targets; squeeze the predictions and assert shapes.

How does a too-high and a too-low learning rate show up in the training loss?
?
Too low: the loss barely moves.
Too high: the loss oscillates, rises to chance, or becomes NaN.

What does it mean if training accuracy is high but validation accuracy is at chance?
?
The model is memorizing; the labels may be shuffled relative to the inputs, or there is no learnable signal.

In which order should deep learning hyperparameters be tuned?
?
Learning rate first, then schedule and training length, then batch size with the learning rate rescaled, then regularization, then architecture.

Why report results over several seeds?
?
Initialization, dropout and data order make results random; seed-to-seed spread can be as large as the improvement being claimed.

What is a gradient data-flow test?
?
Backpropagate from one output and check which inputs get nonzero gradient; for per-example models only that example's inputs should, and for causal models only past positions.

## Connections

- Before this: [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) and [Training Neural Networks](02-Training-Neural-Networks.md).
- Applies to every architecture note: [CNNs](05-Convolutional-Neural-Networks.md), [RNNs](06-Recurrent-Networks-LSTM-and-GRU.md), [Transformers](07-Attention-and-Transformers.md), [Transfer Learning](08-Transfer-Learning-and-Fine-Tuning.md).
- Process and tooling: [Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md), [Testing ML Systems](../17-ML-in-Production/04-Testing-ML-Systems.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) and [Hyperparameter Optimization](../08-Machine-Learning-Foundations/10-Hyperparameter-Optimization.md).
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for seed ensembles and honest evaluation on noisy data.
- In The-Distinguished-Engineer: [Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) for general testing and debugging discipline.
- Labs: [TensorBoard logging](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/9_tensorboard), [churn prediction network](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/11_chrun_prediction) and [imbalanced data](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/14_imbalanced): good material for practicing the sanity checks.

## Further reading

- Andrej Karpathy, ["A Recipe for Training Neural Networks"](https://karpathy.github.io/2019/04/25/recipe/) (2019): the source of the recipe in this note.
- Google Research, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) (2023): systematic hyperparameter tuning.
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 11: practical methodology.
- Zhang, Bengio, Hardt, Recht and Vinyals, "Understanding deep learning requires rethinking generalization", ICLR (2017): networks memorize random labels.
- Bouthillier et al., "Accounting for variance in machine learning benchmarks", MLSys (2021).
- Smith, "Cyclical learning rates for training neural networks", WACV (2017): the learning-rate range test.
