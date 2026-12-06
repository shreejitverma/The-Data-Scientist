---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [environments-notebooks-and-tooling]
est_hours: 4
sources: [Harris et al - Array programming with NumPy - Nature 585 (2020), van der Walt Colbert and Varoquaux - The NumPy array - a structure for efficient numerical computation - Computing in Science and Engineering 2011, VanderPlas - Python Data Science Handbook 2nd ed ch 4 to 11, McKinney - Python for Data Analysis 3rd ed ch 4, https://numpy.org/doc/stable/user/basics.broadcasting.html, https://numpy.org/neps/nep-0019-rng-policy.html]
---

# NumPy Arrays, Broadcasting and Vectorization

NumPy is the floor every other data library stands on: pandas columns, scikit-learn inputs, PyTorch tensors and Arrow buffers all share its idea of a typed block of memory with a shape.
Read NumPy fluently and the rest of the stack becomes predictable.

## TL;DR

- An `ndarray` is one contiguous buffer plus a dtype, a shape and strides; a basic slice is a view of the same buffer, while fancy and boolean indexing always copy.
- `axis=k` in a reduction means "collapse axis k": on an `(n_samples, n_features)` matrix, `X.mean(axis=0)` gives one mean per feature.
- Broadcasting aligns shapes from the right; each pair of dimensions must be equal or 1.
  Use `keepdims=True` or `[:, None]` when you mean rows.
- Vectorized code moves the loop into compiled C: a z-score over a million floats is typically two to three orders of magnitude faster than a Python loop.
- Broadcasting can silently allocate huge temporaries: an `(n, n, p)` pairwise difference is $8n^2p$ bytes.
- Use `rng = np.random.default_rng(seed)` and pass it around; the global `np.random.seed` is legacy.

## Learning objectives

- Predict the shape, dtype and memory sharing of the result of any indexing or arithmetic expression.
- Apply the broadcasting rules to standardize columns, normalize rows and compute pairwise quantities.
- Choose the right `axis` and use `keepdims` to avoid shape bugs.
- Rewrite Python loops as vectorized expressions with masks, `np.where`, `argpartition` and `bincount`, and measure the speedup.
- Generate reproducible random numbers with the `Generator` API, including a vectorized bootstrap.

## Core concepts

### The ndarray memory model

An array is a pointer to a buffer, a **dtype** (how to read each element and how many bytes it takes), a **shape**, and **strides** (how many bytes to step to reach the next element along each axis).
Element $(i, j)$ lives at byte offset $i \cdot s_0 + j \cdot s_1$.

For a C-ordered float64 feature matrix with 1,000 rows and 50 columns:

| Expression | Shape | Strides (bytes) | Memory |
| :--- | :--- | :--- | :--- |
| `X` | (1000, 50) | (400, 8) | 400,000 bytes |
| `X[0, :]` (a row) | (50,) | (8,) | view, contiguous |
| `X[:, 0]` (a column) | (1000,) | (400,) | view, not contiguous |
| `X[::2]` | (500, 50) | (800, 8) | view |
| `X.T` | (50, 1000) | (8, 400) | view: the transpose only swaps strides |
| `X[[0, 10, 20]]` | (3, 50) | (400, 8) | copy (fancy indexing) |
| `X[X[:, 0] > 25000]` | (k, 50) | (400, 8) | copy (boolean mask) |

Rows are contiguous and columns are strided in C order, so row-wise operations stream through memory and column-wise ones jump 400 bytes per step.
This is one reason pandas stores each column as its own array rather than as rows.

> [!info] Covered in depth elsewhere
> Strides, contiguity, floating-point error, stable summation and variance, integer overflow and Numba are covered in [QP: Numerical Python, NumPy and Numba](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/11-Numerical-Python-NumPy-and-Numba.md).
> This note keeps to what a data scientist does with arrays day to day.

### Views and copies

| Operation | Result |
| :--- | :--- |
| Basic slice `a[2:8]`, `a[::2]`, `a[:, 0]` | View: writes go through to `a` |
| Fancy index `a[[1, 3]]`, boolean mask `a[a > 0]` | Copy |
| `reshape` of a contiguous array, `.T`, `ravel()` when possible | View |
| `.copy()`, `flatten()`, arithmetic `a + 1` | New array |

`np.shares_memory(a, b)` settles any doubt.
A view is cheap and dangerous: writing to `first = Y[:5, 0]; first[:] = -1` changes `Y`.
pandas 3 removed this ambiguity for DataFrames with copy-on-write (see [pandas Data Model](03-pandas-Data-Model-Indexing-and-Selection.md)); NumPy did not, so be deliberate.

### dtypes a data scientist meets

| dtype | Bytes | Notes |
| :--- | :--- | :--- |
| `float64` | 8 | Default for real numbers; holds `nan` |
| `float32` | 4 | Halves memory; deep-learning default; about 7 significant digits |
| `int64`, `int32`, `int8` | 8, 4, 1 | No missing value; wraps silently on overflow in arrays |
| `bool` | 1 | Masks; `mask.mean()` is the share of `True` |
| `datetime64[ns]` | 8 | Timestamps; `NaT` for missing |
| `object` | 8 (pointer) | Python objects: slow, a sign something went wrong |

Two traps: putting `np.nan` into integers promotes to `float64`, and putting `None` into an array gives `object` dtype, which disables vectorization.
Arrays of `int8` wrap silently: `100 + 100` is `-56`, and `uint8` `200 - 250` is `206`.

### Axis semantics

A reduction along `axis=k` collapses axis $k$ and keeps the others.

```mermaid
flowchart LR
    X["X with shape (n_samples, n_features)"] -- "X.mean(axis=0)" --> C["shape (n_features,)<br/>one value per column"]
    X -- "X.mean(axis=1)" --> R["shape (n_samples,)<br/>one value per row"]
    X -- "X.mean(axis=1, keepdims=True)" --> K["shape (n_samples, 1)<br/>ready to broadcast back"]
```

> [!tip] Intuition
> Read `axis=0` as "go down the rows": the result has one entry per column.
> `keepdims=True` keeps the collapsed axis with length 1, so the result lines up with the original for the next operation.

### Broadcasting

Broadcasting lets arrays of different shapes combine without copying.
Compare shapes from the **right**; each pair of dimensions must be equal, or one of them must be 1 (a missing dimension counts as 1).
The result takes the larger size; size-1 axes are virtually repeated with stride 0.

| Left | Right | Result | Typical use |
| :--- | :--- | :--- | :--- |
| (500, 3) | (3,) | (500, 3) | Standardize each column: `(X - X.mean(0)) / X.std(0)` |
| (500, 3) | (500,) | error | Row-wise operation without `keepdims` |
| (500, 3) | (500, 1) | (500, 3) | Normalize each row: `X / X.sum(1, keepdims=True)` |
| (200, 1, 10) | (1, 200, 10) | (200, 200, 10) | Pairwise differences |
| (3, 1) | (1, 4) | (3, 4) | Outer sum or outer product |

The general rule for two arrays of shapes $(a_1, \dots, a_k)$ and $(b_1, \dots, b_k)$ after left-padding with ones:

$$
\text{result}_i = \max(a_i, b_i) \quad \text{valid only if } a_i = b_i \text{ or } \min(a_i, b_i) = 1 .
$$

> [!warning] Square matrices hide broadcasting bugs
> `X - X.mean(axis=1)` fails loudly on a `(500, 3)` matrix but runs silently and wrongly on a `(3, 3)` one, subtracting row means from columns.
> Always write `keepdims=True` for row-wise operations, and test on non-square data.

### Ufuncs and reductions

A **ufunc** (universal function) applies an elementwise operation in compiled code: `np.add`, `np.exp`, `np.maximum`, comparisons.
Every binary ufunc also has methods:

- `np.add.reduce(x)` is `x.sum()`; `np.maximum.accumulate(x)` is a running maximum (drawdowns, "best so far").
- `np.add.at(out, idx, vals)` scatter-adds with repeated indices, where `out[idx] += vals` would silently drop duplicates.
- `out=` writes into an existing array and avoids a temporary.

Reductions (`sum`, `mean`, `std`, `min`, `argmax`, `percentile`) accept `axis` and `keepdims`; the `nan` variants (`np.nanmean`) skip missing values.

### Indexing patterns that replace loops

| Loop you would write | Vectorized form |
| :--- | :--- |
| `[v for v in x if v > t]` | `x[x > t]` |
| `[min(v, cap) for v in x]` | `np.minimum(x, cap)` or `np.where(x > cap, cap, x)` |
| Sort everything and take the top k | `np.argpartition(x, -k)[-k:]`, then sort only those $k$: $O(n)$ instead of $O(n \log n)$ |
| Sum of values per group id | `np.bincount(group, weights=x)` |
| Count per category | `np.bincount(codes)` or `np.unique(x, return_counts=True)` |
| Bucket values into bins | `np.digitize(x, edges)` or `np.searchsorted(edges, x)` |
| Nested loops over pairs | Broadcasting or a matrix identity |

### Why vectorization is fast, and when it is not

A Python loop pays interpreter overhead for every element: boxing each float into a Python object, dynamic dispatch on `+`, reference counting.
A NumPy operation pays it once per call, then runs a tight C loop over contiguous memory that the compiler can turn into SIMD instructions.
The gap is typically two to three orders of magnitude on arithmetic over millions of elements.

Vectorization is not free:

- Each intermediate expression allocates a full-size temporary; `(x - x.mean()) / x.std()` creates two.
- Broadcasting can create enormous temporaries, as in pairwise distances; prefer a matrix identity or chunking.
- Sequential recurrences (exponential smoothing with state, path-dependent logic) do not vectorize cleanly; see the QP note above for `scipy.signal.lfilter` and Numba.

The squared distance identity avoids the $(n, n, p)$ temporary:

$$
\lVert a_i - a_j \rVert^2 = \lVert a_i \rVert^2 + \lVert a_j \rVert^2 - 2\, a_i^\top a_j ,
$$

so the full matrix is `sq[:, None] + sq[None, :] - 2 * A @ A.T`, which costs $O(n^2)$ memory and uses an optimized matrix multiply.
It can produce tiny negative values from rounding; clip at zero before a square root.
`scipy.spatial.distance.cdist` and `sklearn.metrics.pairwise_distances` wrap this for you.

### The random Generator API

```python
rng = np.random.default_rng(42)  # PCG64 bit generator
rng.normal(0, 1, size=(3, 2))
rng.integers(0, 10, size=5)  # high is exclusive
rng.choice(100, size=10, replace=False)  # sampling without replacement
rng.permutation(n)  # shuffled copy of arange(n)
child_rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(4)]
```

Pass the `Generator` into functions rather than using module-level state; spawn children for parallel workers so their streams are independent.
The legacy `np.random.seed` / `RandomState` API is frozen for backward compatibility (NEP 19) and produces different streams from `default_rng` for the same seed.

## Worked examples

All numbers below are computed in [code/numpy_arrays_broadcasting_and_vectorization.py](code/numpy_arrays_broadcasting_and_vectorization.py).

### Example 1: the memory model of a feature matrix

`X = np.arange(50000.0).reshape(1000, 50)` has strides `(400, 8)` and occupies 400,000 bytes; as `float32` it takes 200,000.
A column `X[:, 0]` is a view with stride 400 and is not contiguous; a row is contiguous with stride 8.
`X[::2]` and `X.T` share memory with `X`; `X[[0, 10, 20]]` and `X[X[:, 0] > 25000]` do not.
Writing `-1` into a 5-element slice of a copy changed that copy's `[0, 0]` entry and left `X` untouched.

### Example 2: broadcasting a standardization and a distance matrix

A `(500, 3)` matrix with columns on scales 1, 5 and 20 is standardized by `(X - X.mean(axis=0)) / X.std(axis=0)`: shape `(500, 3)` with `(3,)` broadcasts, and every column ends with mean 0 and standard deviation 1.
Dividing by `X.sum(axis=1)` raises `ValueError` because `(500, 3)` and `(500,)` do not align from the right; `keepdims=True` fixes it.

For 200 points in 10 dimensions, the broadcast difference `A[:, None, :] - A[None, :, :]` is a `(200, 200, 10)` temporary of 3,200,000 bytes.
The matrix identity gives the same distances without it: the largest absolute difference is about $2 \times 10^{-14}$ (floating-point noise that varies by platform), and the example asserts it is below $10^{-13}$.
At 100,000 points the broadcast temporary would need $8 \cdot 10^{10} \cdot 10 = 800$ GB.

### Example 3: axis semantics

Sales for 2 stores over 3 days, `[[3, 5, 2], [4, 0, 6]]`:
`sum(axis=0)` collapses stores and gives per-day totals `[7, 5, 8]`; `sum(axis=1)` gives per-store totals `[10, 10]`.
Each store's daily share is `sales / sales.sum(axis=1, keepdims=True)`, whose rows sum to 1.

### Example 4: measured vectorization speedup

On one million normal draws, a z-score written as Python loops and as `(x - x.mean()) / x.std()` agree to floating-point tolerance.
The NumPy version is typically hundreds to thousands of times faster, and `x @ x` beats a Python sum-of-squares loop by a similar margin.
Timings depend on the machine and its load, so the example prints them and asserts only a wide margin: each speedup must exceed 3x.

### Example 5: loops replaced by indexing

For 10,000 lognormal incomes in 4 regions:

- `(income > 100_000).mean()` gives the share above 100,000: 0.047.
- `np.where(income > 150_000, 150_000, income)` caps values; the capped maximum is exactly 150,000.
- `np.argpartition(income, -5)[-5:]` finds the top five without a full sort.
- `np.bincount(region, weights=income) / np.bincount(region)` gives per-region means identical to a loop over boolean masks.

### Example 6: a vectorized bootstrap

From 200 exponential draws with true mean 2 (sample mean 1.928), drawing a `(5000, 200)` index matrix with `rng.integers` and averaging along `axis=1` produces 5,000 bootstrap means in one expression.
The 2.5th and 97.5th percentiles give a 95 percent interval of (1.685, 2.184), which covers the true mean of 2.
The theory of the bootstrap is in [QP: Bootstrap and resampling](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/12-Bootstrap-and-Resampling.md); here the point is that one fancy-indexing expression replaces a 5,000-iteration loop.

## Pitfalls

- **Mistaking a view for a copy.**
  Modifying a slice modifies the parent; call `.copy()` when you need independence, and check with `np.shares_memory`.
- **Row operations without `keepdims`.**
  They fail on rectangular data and silently do the wrong thing on square data; always keep the dimension.
- **Accidental huge temporaries.**
  Estimate $\text{elements} \times \text{bytes}$ before broadcasting pairwise; use matrix identities, chunks or library functions.
- **Object dtype.**
  `None` or mixed types turn arrays into `object`; every operation then runs at Python speed.
  Use `np.nan` and a numeric dtype.
- **Integer overflow and unsigned subtraction.**
  Arrays of small integers wrap without warning; use `int64` for counts and never store differences in unsigned types.
- **`np.random.seed` at module level.**
  Any other caller shifts the stream; pass a `Generator`.
- **Comparing floats with `==`.**
  Use `np.isclose` or `np.allclose` with tolerances that match the units of the problem.
- **Growing arrays in a loop with `np.append`.**
  Each call copies the whole array, making the loop quadratic; collect in a list and convert once, or preallocate.

## Flashcards

#flashcards/ds/py

What four things define an ndarray?
?
A data buffer, a dtype, a shape and strides (bytes to step along each axis).

Which indexing operations return views and which return copies?
?
Basic slices (`a[1:5]`, `a[::2]`, `a[:, 0]`), transposes and most reshapes are views.
Fancy indexing with integer lists and boolean masks always copy.

On an `(n_samples, n_features)` matrix, what does `X.mean(axis=0)` return?
?
One mean per feature, shape `(n_features,)`: axis 0 (the rows) is collapsed.

State the broadcasting rule.
?
Align shapes from the right; each pair of dimensions must be equal or one of them 1.
The result takes the larger size along each axis.

Why does `X / X.sum(axis=1)` fail on a `(500, 3)` matrix, and how do you fix it?
?
`(500, 3)` and `(500,)` do not align from the right (3 vs 500).
Use `X.sum(axis=1, keepdims=True)`, shape `(500, 1)`.

How much memory does broadcasting `A[:, None, :] - A[None, :, :]` need for $n$ points in $p$ float64 dimensions?
?
$8 n^2 p$ bytes; for $n = 100{,}000$ and $p = 10$ that is 800 GB. Use the identity $\lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$.

Why is vectorized NumPy faster than a Python loop?
?
The interpreter overhead (boxing, dispatch, reference counting) is paid once per call instead of once per element, and the inner loop runs in compiled C over contiguous memory.

How do you find the top k values of a large array without a full sort?
?
`np.argpartition(x, -k)[-k:]` in linear time, then sort just those k indices.

What happens when you put `None` into a NumPy array of numbers?
?
The dtype becomes `object`, so every operation runs on Python objects at loop speed.
Use `np.nan` instead.

How should random numbers be generated in modern NumPy?
?
Create `rng = np.random.default_rng(seed)` and pass it to functions; use `SeedSequence(seed).spawn(k)` for independent parallel streams.

## Connections

- Before this: [Environments, Notebooks and Tooling](01-Environments-Notebooks-and-Tooling.md).
- Next: [pandas Data Model, Indexing and Selection](03-pandas-Data-Model-Indexing-and-Selection.md), which builds labeled columns on top of these arrays, and [Polars, DuckDB and Arrow](08-Polars-DuckDB-and-Arrow.md) for the columnar alternative.
- Uses: [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md) and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) are written in this array language; [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) uses the same broadcasting rules for tensors.
- In The-Quant-Prep: [Numerical Python, NumPy and Numba](https://github.com/shreejitverma/The-Quant-Prep/blob/main/12-Quant-Development/11-Numerical-Python-NumPy-and-Numba.md) for floating point, numerically stable summation and compiled loops, and [Vectors, Matrices and Linear Maps](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/01-Vectors-Matrices-and-Linear-Maps.md) for the linear algebra behind `@`.
- Labs: [NumPy notebooks from the Python Data Science Handbook](../90-Archive/03-Python/Numpy) (understanding dtypes, ufuncs, broadcasting, masks, fancy indexing, sorting, structured arrays).

## Further reading

- VanderPlas, *Python Data Science Handbook* (2nd ed.), Part I on NumPy ([free online](https://jakevdp.github.io/PythonDataScienceHandbook/)); the archive lab notebooks follow it chapter by chapter.
- McKinney, *Python for Data Analysis* (3rd ed.), chapter 4 and appendix A on advanced NumPy.
- Harris et al., "Array programming with NumPy", *Nature* 585 (2020): the design of the array model.
- van der Walt, Colbert and Varoquaux, "The NumPy array: a structure for efficient numerical computation", *Computing in Science and Engineering* (2011).
- NumPy user guide: [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [copies and views](https://numpy.org/doc/stable/user/basics.copies.html), [indexing](https://numpy.org/doc/stable/user/basics.indexing.html), [universal functions](https://numpy.org/doc/stable/reference/ufuncs.html).
- [NEP 19: random number generator policy](https://numpy.org/neps/nep-0019-rng-policy.html) and [parallel random number generation](https://numpy.org/doc/stable/reference/random/parallel.html).
