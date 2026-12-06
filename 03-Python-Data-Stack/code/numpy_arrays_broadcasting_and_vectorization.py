"""Numbers quoted in 02-NumPy-Arrays-Broadcasting-and-Vectorization.md.

Run from this folder: python numpy_arrays_broadcasting_and_vectorization.py

Timings are machine-dependent: the example prints them and asserts only conservative lower
bounds on the speedups.
"""

from __future__ import annotations

import math
import time

import numpy as np


def best_of(fn, repeat: int = 5) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def example_1_memory_model() -> None:
    """A feature matrix: shape, strides, views and copies."""
    X = np.arange(1000 * 50, dtype=np.float64).reshape(1000, 50)
    col = X[:, 0]
    row = X[0, :]
    every_other_row = X[::2]
    picked = X[[0, 10, 20]]
    masked = X[X[:, 0] > 25_000]
    print(f"ex1 shape={X.shape} strides={X.strides} nbytes={X.nbytes}")
    print(f"ex1 column stride={col.strides} row stride={row.strides}")
    print(f"ex1 contiguous: column={col.flags.c_contiguous} row={row.flags.c_contiguous}")
    assert X.strides == (400, 8) and X.nbytes == 400_000
    assert col.strides == (400,) and row.strides == (8,)
    assert not col.flags.c_contiguous and row.flags.c_contiguous
    assert np.shares_memory(X, col) and np.shares_memory(X, every_other_row)
    assert not np.shares_memory(X, picked) and not np.shares_memory(X, masked)
    assert X.T.strides == (8, 400) and np.shares_memory(X, X.T)

    # Writing through a view mutates the original.
    Y = X.copy()
    first = Y[:5, 0]
    first[:] = -1.0
    assert Y[0, 0] == -1.0 and X[0, 0] == 0.0

    # float32 halves memory.
    assert X.astype(np.float32).nbytes == 200_000


def example_2_broadcasting() -> None:
    """Standardize columns, normalize rows, and pairwise distances."""
    rng = np.random.default_rng(0)
    X = rng.normal(loc=[0.0, 10.0, 100.0], scale=[1.0, 5.0, 20.0], size=(500, 3))

    Z = (X - X.mean(axis=0)) / X.std(axis=0)  # (500, 3) op (3,) -> (500, 3)
    assert Z.shape == (500, 3)
    assert np.allclose(Z.mean(axis=0), 0.0) and np.allclose(Z.std(axis=0), 1.0)

    # Row normalization needs keepdims: (500, 3) op (500,) fails to broadcast.
    try:
        _ = X / X.sum(axis=1)
        broadcast_failed = False
    except ValueError:
        broadcast_failed = True
    P = np.abs(X) / np.abs(X).sum(axis=1, keepdims=True)
    assert broadcast_failed and np.allclose(P.sum(axis=1), 1.0)

    # Pairwise squared distances two ways.
    A = rng.normal(size=(200, 10))
    diff = A[:, None, :] - A[None, :, :]  # (200, 200, 10) temporary
    d_broadcast = (diff**2).sum(axis=-1)
    sq = (A**2).sum(axis=1)
    d_identity = sq[:, None] + sq[None, :] - 2 * A @ A.T
    print(f"ex2 broadcast temporary shape={diff.shape} bytes={diff.nbytes:,}")
    max_err = float(np.abs(d_broadcast - d_identity).max())
    print(f"ex2 max abs difference between methods={max_err:.2e}")
    assert diff.nbytes == 200 * 200 * 10 * 8 == 3_200_000
    assert np.allclose(d_broadcast, d_identity, atol=1e-9)
    assert max_err < 1e-13
    # At n=100,000 rows and 10 features the same temporary would be 800 GB.
    assert 100_000**2 * 10 * 8 == 800 * 10**9


def example_3_axis_semantics() -> None:
    """axis=k means: the reduction collapses axis k."""
    sales = np.array([[3, 5, 2], [4, 0, 6]])  # 2 stores x 3 days
    per_day = sales.sum(axis=0)
    per_store = sales.sum(axis=1)
    print(f"ex3 per_day={per_day.tolist()} per_store={per_store.tolist()}")
    assert per_day.tolist() == [7, 5, 8] and per_store.tolist() == [10, 10]
    assert sales.sum(axis=1, keepdims=True).shape == (2, 1)
    share = sales / sales.sum(axis=1, keepdims=True)
    assert np.allclose(share.sum(axis=1), 1.0)


def example_4_vectorization_speedup() -> None:
    """Python loop vs NumPy for a z-score and a sum of squares on one million floats."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=1_000_000)
    xs = x.tolist()

    def loop_zscore():
        m = sum(xs) / len(xs)
        s = math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))
        return [(v - m) / s for v in xs]

    def numpy_zscore():
        return (x - x.mean()) / x.std()

    t_loop = best_of(loop_zscore, repeat=3)
    t_np = best_of(numpy_zscore, repeat=5)
    assert np.allclose(np.array(loop_zscore()), numpy_zscore())

    def loop_ss():
        total = 0.0
        for v in xs:
            total += v * v
        return total

    t_loop_ss = best_of(loop_ss, repeat=3)
    t_dot = best_of(lambda: x @ x, repeat=5)
    print(f"ex4 z-score: loop={t_loop * 1e3:.0f} ms numpy={t_np * 1e3:.1f} ms")
    print(f"ex4 speedups: z-score={t_loop / t_np:.0f}x sum-of-squares={t_loop_ss / t_dot:.0f}x")
    assert math.isclose(loop_ss(), float(x @ x), rel_tol=1e-9)
    # A wide margin only: the true gap is hundreds of times, but timings on a loaded or
    # emulated machine are noisy, and a speed claim must not make the example flaky.
    assert t_loop / t_np > 3
    assert t_loop_ss / t_dot > 3


def example_5_indexing_patterns() -> None:
    """Boolean masks, np.where, top-k with argpartition, and a group sum with bincount."""
    rng = np.random.default_rng(2)
    income = rng.lognormal(mean=10.5, sigma=0.6, size=10_000)
    region = rng.integers(0, 4, size=10_000)

    high = income > 100_000
    capped = np.where(income > 150_000, 150_000, income)
    top5 = np.argpartition(income, -5)[-5:]
    top5 = top5[np.argsort(income[top5])[::-1]]
    sums = np.bincount(region, weights=income, minlength=4)
    counts = np.bincount(region, minlength=4)
    means = sums / counts

    loop_means = np.array([income[region == r].mean() for r in range(4)])
    print(f"ex5 share above 100k={high.mean():.3f} capped max={capped.max():.0f}")
    print(f"ex5 region means={np.round(means).astype(int).tolist()}")
    assert capped.max() == 150_000 and round(high.mean(), 3) == 0.047
    assert np.all(income[top5] >= np.sort(income)[-5])
    assert np.allclose(means, loop_means)
    assert counts.sum() == 10_000


def example_6_random_generator() -> None:
    """Generator API: reproducible draws and a vectorized bootstrap of a mean."""
    rng = np.random.default_rng(42)
    sample = rng.exponential(scale=2.0, size=200)
    boot_idx = rng.integers(0, sample.size, size=(5_000, sample.size))
    boot_means = sample[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    print(f"ex6 sample mean={sample.mean():.3f} bootstrap 95% CI=({lo:.3f}, {hi:.3f})")
    assert round(sample.mean(), 3) == 1.928 and (round(lo, 3), round(hi, 3)) == (1.685, 2.184)
    assert lo < sample.mean() < hi
    assert lo < 2.0 < hi

    a = np.random.default_rng(7).permutation(10)
    b = np.random.default_rng(7).permutation(10)
    assert np.array_equal(a, b)
    picks = np.random.default_rng(7).choice(100, size=10, replace=False)
    assert len(set(picks.tolist())) == 10


def example_7_dtype_traps() -> None:
    """Missing values and integers, object arrays, and silent integer wraparound."""
    with_nan = np.array([1, 2, np.nan])
    with_none = np.array([1, 2, None])
    small = np.array([100, 100], dtype=np.int8)
    wrapped = small + small
    print(f"ex7 dtypes: with nan={with_nan.dtype} with None={with_none.dtype}")
    print(f"ex7 int8 100+100={wrapped[0]}")
    assert with_nan.dtype == np.float64 and with_none.dtype == object
    assert wrapped[0] == -56
    before = np.array([200], dtype=np.uint8)
    after = np.array([250], dtype=np.uint8)
    change = before - after  # arrays wrap silently; NumPy scalars would warn
    print(f"ex7 uint8 200-250={change[0]}")
    assert change[0] == 206


if __name__ == "__main__":
    example_1_memory_model()
    example_2_broadcasting()
    example_3_axis_semantics()
    example_4_vectorization_speedup()
    example_5_indexing_patterns()
    example_6_random_generator()
    example_7_dtype_traps()
