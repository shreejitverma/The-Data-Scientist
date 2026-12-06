---
type: concept
level: core
track: [ml]
status: solid
prereqs: [neural-network-fundamentals-and-backpropagation, numpy-arrays-broadcasting-and-vectorization]
est_hours: 4
sources: [https://pytorch.org/docs/stable/index.html, https://pytorch.org/tutorials/beginner/basics/intro.html, https://pytorch.org/docs/stable/notes/randomness.html, https://pytorch.org/docs/stable/notes/autograd.html, Stevens Antiga and Viehmann - Deep Learning with PyTorch (Manning 2020), Paszke et al. - PyTorch - an imperative style high-performance deep learning library - NeurIPS 2019]
---

# PyTorch Fundamentals

PyTorch is NumPy with three additions: tensors that can live on a GPU, automatic differentiation, and a small library of building blocks for models and data loading.
Once the training loop is second nature, every architecture in this section is just a different `forward` method.

## TL;DR

- A tensor is an n-dimensional array with a dtype, a shape, a device and, optionally, a gradient; `torch.from_numpy` shares memory with the array, `torch.tensor` copies it, and the default float is float32, not NumPy's float64.
- Autograd records operations on tensors with `requires_grad=True` and `loss.backward()` fills `.grad` on the leaf tensors; gradients accumulate, so call `optimizer.zero_grad()` every step.
- An `nn.Module` registers every `nn.Parameter` and sub-module assigned as an attribute; layers kept in a plain Python list are silently invisible to the optimizer.
- `Dataset` says how to fetch example $i$, `DataLoader` batches, shuffles and parallelizes; pass a seeded `generator` for reproducible order.
- The loop is always: `model.train()`, then for each batch zero the gradients, forward, loss, backward, step; evaluate under `model.eval()` and `torch.no_grad()`; save the `state_dict`, not the model object.

## Learning objectives

- Create and manipulate tensors, and predict when an operation shares memory or copies.
- Use autograd to compute gradients and control it with `no_grad` and `detach`.
- Write an `nn.Module`, count its parameters and inspect its `state_dict`.
- Build a `Dataset` and `DataLoader` and reason about batch counts.
- Write a complete, device-agnostic training and evaluation loop.
- Save, reload and reproduce a trained model.

## Core concepts

### Tensors

A tensor is NumPy's `ndarray` with a `device` and autograd support.
Almost every NumPy idiom carries over, including broadcasting, fancy indexing and the axis conventions taught in [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md).

| Concern | NumPy | PyTorch |
| :--- | :--- | :--- |
| Default float | float64 | float32 |
| Convert, sharing memory | | `torch.from_numpy(a)` (keeps the dtype), `t.numpy()` (CPU only) |
| Convert, copying | `np.array(a)` | `torch.tensor(a)` |
| Reshape without copy | `a.reshape` when possible | `t.view` (errors if impossible), `t.reshape` (copies if needed) |
| Axis argument | `axis=` | `dim=` |
| Move to GPU | not possible | `t.to("cuda")` |

A `view` reinterprets the same storage, so writing through it changes the original.
Some operations, such as transpose, produce non-contiguous tensors whose memory order no longer matches their shape; `view` refuses them and `reshape` or `.contiguous()` makes a copy.

> [!warning] float64 sneaks in from NumPy
> `torch.from_numpy` on a default NumPy array gives a float64 tensor, and multiplying it by float32 model weights raises a dtype error.
> Convert once at the data boundary: `torch.tensor(X, dtype=torch.float32)`.

### Autograd

PyTorch builds the computation graph dynamically, as your Python code runs.
Every operation on a tensor with `requires_grad=True` records a node holding the backward function; `loss.backward()` walks that graph in reverse, applying the chain rule from [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md), and adds each result into `.grad` of the leaf tensors (the parameters you created).

```mermaid
flowchart LR
    W[("w: leaf, requires_grad")] --> M["h = w * 3"]
    M --> S["loss = sum(h^2)"]
    S -. backward .-> M
    M -. "w.grad += dloss/dw" .-> W
```

Key rules:

- **Gradients accumulate.** A second `backward()` adds to `.grad` rather than replacing it; that is what makes gradient accumulation possible, and it is why every step starts with `optimizer.zero_grad()`.
- **Only leaves keep `.grad`.** Intermediate tensors are freed after the backward pass; call `retain_grad()` on one if you need to inspect it.
- **`torch.no_grad()`** turns off recording inside its block: use it for evaluation and for manual weight updates.
  `torch.inference_mode()` is a stricter and slightly faster variant for pure inference.
- **`t.detach()`** returns a tensor that shares data but is cut out of the graph, for example to log a loss value or to stop gradients flowing into a target network.

### Modules and parameters

`nn.Module` is the base class for layers and models.
Assigning an `nn.Parameter`, an `nn.Module`, an `nn.ModuleList` or an `nn.ModuleDict` as an attribute in `__init__` registers it, so that `model.parameters()`, `model.to(device)`, `model.train()` and `model.state_dict()` all find it.

```python
class MLP(nn.Module):
    def __init__(self, d_in=64, hidden=128, n_out=10, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, n_out)
        )

    def forward(self, x):
        return self.net(x)  # returns logits; the loss applies log-softmax
```

Call the model as `model(x)`, not `model.forward(x)`: the call runs registered hooks as well.
The `state_dict` is an ordered mapping from parameter and buffer names (for example `net.0.weight`, or batch norm's `running_mean`) to tensors, and it is what you save.

### Datasets and data loaders

A map-style `Dataset` implements `__len__` and `__getitem__(i)`.
A `DataLoader` wraps it and handles:

- **Batching**: `batch_size` examples are stacked by the `collate_fn`; there are $\lceil n / B \rceil$ batches per epoch, or $\lfloor n/B \rfloor$ with `drop_last=True`.
- **Shuffling**: `shuffle=True` for training only; pass `generator=torch.Generator().manual_seed(s)` to make the order reproducible.
- **Parallel loading**: `num_workers > 0` loads batches in worker processes, so decoding images or reading files overlaps with training; on macOS and Windows, guard the script with `if __name__ == "__main__":`.
- **Pinned memory**: `pin_memory=True` speeds up host-to-GPU copies.

For tabular data that already fits in memory, a `TensorDataset` or simple slicing of pre-built tensors is faster than per-item indexing.
For files too large for memory, an `IterableDataset` streams them.

### The training loop

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(epochs):
    model.train()  # dropout on, batch norm uses batch statistics
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()  # gradients accumulate otherwise
        loss = loss_fn(model(xb), yb)  # forward + loss
        loss.backward()  # backward: fill .grad
        opt.step()  # update parameters
    val_loss, val_acc = evaluate(model, val_loader, device)  # under eval() and no_grad()
```

```mermaid
flowchart TD
    A["model.train()"] --> B[Next batch, move to device]
    B --> C["opt.zero_grad()"]
    C --> D["logits = model(xb), loss = loss_fn(logits, yb)"]
    D --> E["loss.backward()"]
    E --> F["opt.step(), scheduler.step()"]
    F --> G{More batches?}
    G -- yes --> B
    G -- no --> H["model.eval() and torch.no_grad(): validate"]
    H --> I[Log, checkpoint, early stopping]
    I --> A
```

Everything else in deep learning practice, such as schedules, clipping, mixed precision and checkpointing, slots into this skeleton; see [Training Neural Networks](02-Training-Neural-Networks.md).

### Train mode and eval mode

`model.train()` and `model.eval()` set a flag on every sub-module.
Only some layers care: dropout is active in train mode and the identity in eval mode, and batch norm switches from batch statistics to running averages ([Regularization and Normalization](03-Regularization-and-Normalization-in-Deep-Learning.md)).
`eval()` does not turn off gradient tracking; combine it with `torch.no_grad()` to save memory and time.

### Saving and loading

Save the `state_dict`, and for resumable training save a checkpoint dictionary:

```python
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, "ckpt.pt")
ckpt = torch.load("ckpt.pt", weights_only=True, map_location="cpu")
model.load_state_dict(ckpt["model"])
opt.load_state_dict(ckpt["opt"])
```

- Saving the whole model object with `torch.save(model)` pickles the class by reference, so the checkpoint breaks when the code moves or changes.
- `weights_only=True` (the default since PyTorch 2.6) refuses to unpickle arbitrary objects, which matters because a checkpoint from an untrusted source can run code.
- `map_location` loads GPU-trained weights on a CPU-only machine.
- Serving and export formats (TorchScript, ONNX) are covered in [Model Serialization and Serving](../17-ML-in-Production/03-Model-Serialization-and-Serving.md).

### Devices

Write device-agnostic code: choose the device once and move the model and every batch to it.
The usual pattern prefers CUDA, then Apple's MPS backend, then CPU.
Tensors on different devices cannot be combined, so the most common runtime error after a dtype mismatch is a device mismatch.
All examples in this section deliberately run on the CPU, both to stay portable and because results on GPU and MPS backends are not bit-identical to CPU ones.

### Reproducibility

Three sources of randomness must be pinned: Python and NumPy (data splits and augmentation), PyTorch (initialization and dropout), and data-loader order.

```python
torch.manual_seed(seed)  # also seeds CUDA
np.random.seed(seed)
random.seed(seed)  # or pass explicit Generators
loader = DataLoader(ds, shuffle=True, generator=torch.Generator().manual_seed(seed))
torch.use_deterministic_algorithms(True)  # error on non-deterministic GPU kernels
```

Even then, results are reproducible only on the same hardware, library versions and thread count.
Treat bit-exact reproducibility as a debugging tool and report seed-to-seed variation as the real uncertainty; [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) covers environments and lockfiles.

## Worked examples

All numbers below are computed in [code/pytorch_fundamentals.py](code/pytorch_fundamentals.py).

### Example 1: memory sharing and views

- After `t = torch.from_numpy(a)` and `a[0] = 100`, `t[0]` is 100.0; a `torch.tensor(a)` copy still holds 0.0.
- The shared tensor is float64; `torch.zeros(1)` is float32.
- Writing through `m.view(3, 2)` changes `m`; `m.t()` is not contiguous, so `m.t().view(6)` raises and `m.t().reshape(6)` returns the copied values `[-1, 3, 1, 4, 2, 5]`.
- A `(3, 1)` tensor plus a `(4,)` tensor broadcasts to `(3, 4)`, as in NumPy.

### Example 2: autograd

- For $y = x^2 + 3x$ at $x = 2$, `y.backward()` gives $dy/dx = 7$.
- Recomputing $y$ and calling `backward()` again without zeroing leaves `x.grad` at 14: gradients add up.
- For $w = (1, -2)$, $h = 3w$ and loss $\sum h^2$, the leaf gradient is $18w = (18, -36)$; $h$ is not a leaf, so it keeps no `.grad`.

### Example 3: registration

A model that stores its two `nn.Linear` layers in a plain list reports 0 parameters, so an optimizer built from it would train nothing.
The `nn.Sequential` version reports $64 \cdot 128 + 128 + 128 \cdot 10 + 10 = 9{,}610$ parameters with `state_dict` keys `net.0.weight`, `net.0.bias`, `net.3.weight`, `net.3.bias` (index 1 is the ReLU and 2 the dropout, which have no parameters).

### Example 4: data loader arithmetic

The digits training split has 1,257 images.
With `batch_size=64` there are $\lceil 1257/64 \rceil = 20$ batches and the last holds $1257 - 19 \cdot 64 = 41$; with `drop_last=True` there are 19.
Two loaders built with the same seeded generator yield the same first batch.

### Example 5: the full loop

The 9,610-parameter MLP with dropout 0.2, trained with AdamW at learning rate $3 \times 10^{-3}$ and batch size 64 for 30 epochs on the CPU:

- Validation loss falls from about 1.50 after the first epoch to about 0.08 after the thirtieth.
- Validation accuracy is about 0.97 and test accuracy about 0.98.

### Example 6: eval mode matters

With dropout 0.5, two forward passes of the same input in train mode give different outputs; in eval mode they are identical.

### Example 7: save and reload

The `state_dict` serializes to the $9{,}610 \times 4$ bytes (37.5 KB) of float32 weights plus a header of under 4 KB.
Loading it with `weights_only=True` into a freshly constructed `MLP` matches every key and reproduces the original outputs exactly.

### Example 8: reproducibility

Training for three epochs twice with seed 1 gives bit-identical validation-loss histories (final loss about 0.49 both times).
Seed 2 gives a different history; the example checks that exactly, not through the size of the gap, which is smaller than the cross-platform tolerance on either loss.

## Pitfalls

- **Forgetting `optimizer.zero_grad()`.**
  Gradients from every previous batch pile up and training behaves erratically; zero at the top of each step.
- **Layers in a plain list or dict.**
  They are not registered, so they are not trained, moved to the GPU or saved; use `nn.ModuleList` or `nn.ModuleDict`.
- **Evaluating in train mode or with gradients on.**
  Dropout and batch norm misbehave and memory balloons; wrap evaluation in `model.eval()` and `torch.no_grad()`, and switch back with `model.train()`.
- **Softmax inside the model plus `CrossEntropyLoss`.**
  The loss already applies log-softmax; return logits from `forward`.
- **Dtype and device mismatches.**
  float64 data from NumPy, integer labels as float, or a batch left on the CPU while the model is on the GPU; convert and move at one boundary.
- **Accumulating the loss tensor for logging.**
  `total += loss` keeps every step's graph alive and leaks memory; log `loss.item()`.
- **Pickling the whole model.**
  Save and load the `state_dict` with `weights_only=True`, and never load checkpoints from untrusted sources without it.
- **Assuming one seed gives the answer.**
  Different seeds give different models; report the spread across several, as in [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md).

## Flashcards

#flashcards/ds/dl

What is the difference between `torch.from_numpy(a)` and `torch.tensor(a)`?
?
`from_numpy` shares memory with the array and keeps its dtype; `torch.tensor` copies the data.

Why must you call `optimizer.zero_grad()` every step?
?
`backward()` adds into `.grad` instead of overwriting it, so without zeroing each step's gradient includes all earlier ones.

What do `torch.no_grad()` and `tensor.detach()` each do?
?
`no_grad()` stops recording operations for autograd inside its block; `detach()` returns a tensor sharing the data but disconnected from the graph.

Why might a custom module report zero parameters?
?
Its layers were stored in a plain Python list or dict, which `nn.Module` does not register; use `nn.ModuleList` or `nn.ModuleDict`.

What does `model.eval()` change, and what does it not change?
?
It switches dropout off and makes batch norm use running statistics.
It does not disable gradient tracking; add `torch.no_grad()` for that.

How many batches does a DataLoader produce for 1,257 examples at batch size 64, with and without `drop_last`?
?
20 without (the last has 41 examples), 19 with `drop_last=True`.

What should you save to checkpoint a model, and how should you load it?
?
The `state_dict` (plus the optimizer's for resuming), loaded with `torch.load(..., weights_only=True, map_location=...)` into a freshly constructed model.

What is the difference between `view` and `reshape`?
?
`view` always shares memory and fails on non-contiguous tensors; `reshape` returns a view when possible and a copy otherwise.

Name the three sources of randomness to seed for a reproducible training run.
?
Python and NumPy (splits, augmentation), PyTorch (initialization, dropout) and the DataLoader's shuffle order, via a seeded `generator`.

## Connections

- Before this: [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md) for what autograd automates, and [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md) for the array model.
- Next: [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md), [Recurrent Networks](06-Recurrent-Networks-LSTM-and-GRU.md) and [Attention and Transformers](07-Attention-and-Transformers.md) all reuse this loop; [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md) covers what to do when it misbehaves.
- From notebook to package: [From Notebook to Production Code](../17-ML-in-Production/01-From-Notebook-to-Production-Code.md) and [Experiment Tracking and Model Registry](../17-ML-in-Production/02-Experiment-Tracking-and-Model-Registry.md).
- In The-Distinguished-Engineer: [Python](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/README.md) for the language itself, and [High-Throughput Data Loaders and Storage IO](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_10_AI_Infrastructure_on_Cloud/Chapter_07_High_Throughput_Data_Loaders_and_Storage_IO.md) for feeding GPUs at scale.
- Labs: [digits recognition](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/1_digits_recognition), [Fashion-MNIST network](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/1_keras_fashion_mnist_neural_net) and [GPU benchmarking](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/10_gpu_benchmarking), written in Keras; porting one to this loop is a good exercise.

## Further reading

- [PyTorch tutorials: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html): tensors, datasets, models, autograd, optimization and saving, in that order.
- [PyTorch notes: Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) and [Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html).
- Stevens, Antiga and Viehmann, *Deep Learning with PyTorch* (Manning 2020), part 1.
- Paszke et al., "PyTorch: an imperative style, high-performance deep learning library", NeurIPS (2019): the design of the dynamic graph.
