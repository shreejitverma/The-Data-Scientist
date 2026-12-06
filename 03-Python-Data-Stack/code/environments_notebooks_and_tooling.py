"""Numbers quoted in 01-Environments-Notebooks-and-Tooling.md.

Run from this folder: python environments_notebooks_and_tooling.py

IPython is not installed in this repo's environment, so the magics are shown through the
standard-library modules they wrap: %timeit is timeit, %prun is cProfile, %debug is pdb.
"""

from __future__ import annotations

import cProfile
import hashlib
import importlib.metadata as md
import io
import json
import platform
import pstats
import timeit

import numpy as np


def example_1_hidden_state() -> None:
    """A notebook whose cells were run out of order gives a different answer than run-all."""
    cells = [
        "prices = [100.0, 250.0, 80.0]",
        "prices = [p * 1.10 for p in prices]  # add 10 percent tax",
        "total = round(sum(prices), 2)",
    ]

    def run(order: list[int]) -> float:
        ns: dict = {}
        for i in order:
            exec(cells[i], ns)
        return ns["total"]

    clean = run([0, 1, 2])
    # The author re-ran the tax cell while debugging, then the total cell.
    messy = run([0, 1, 1, 2])
    print(f"ex1 restart-and-run-all total={clean:.2f} out-of-order total={messy:.2f}")
    assert clean == 473.0
    assert messy == 520.3
    assert round(messy / clean - 1, 2) == 0.10


def slow_feature(values: list[float]) -> list[float]:
    """Deliberately slow: a Python-level loop that recomputes the mean every iteration."""
    out = []
    for i in range(len(values)):
        window = values[: i + 1]
        out.append(sum(window) / len(window))
    return out


def fast_part(values: list[float]) -> float:
    return max(values) - min(values)


def pipeline(values: list[float]) -> float:
    feat = slow_feature(values)
    return fast_part(values) + feat[-1]


def example_2_profile_finds_the_hotspot() -> None:
    """%prun equivalent: cProfile attributes nearly all the time to one function."""
    values = [float(i % 97) for i in range(3_000)]
    prof = cProfile.Profile()
    prof.enable()
    pipeline(values)
    prof.disable()
    stats = pstats.Stats(prof, stream=io.StringIO())
    cum = {fn[2]: row[3] for fn, row in stats.stats.items()}  # row[3] is cumulative time
    share = cum["slow_feature"] / cum["pipeline"]
    print(f"ex2 slow_feature share of pipeline cumulative time={share:.1%}")
    assert share > 0.80


def example_3_timeit_min_vs_mean() -> None:
    """%timeit equivalent: repeat several runs and read the minimum, not one run."""
    x = np.random.default_rng(0).normal(size=200_000)
    runs = timeit.repeat(lambda: np.sort(x), number=5, repeat=7)
    per_call = [r / 5 for r in runs]
    best, mean = min(per_call), float(np.mean(per_call))
    print(f"ex3 np.sort 200k: best={best * 1e3:.2f} ms mean={mean * 1e3:.2f} ms over 7 repeats")
    assert x.size == 200_000 and len(per_call) == 7
    assert best == min(per_call) and best > 0.0
    assert np.all(np.diff(np.sort(x)) >= 0)


def example_4_global_seed_is_fragile() -> None:
    """A hidden draw from the global RNG changes every later number; a Generator does not."""
    np.random.seed(42)
    a = np.random.normal(size=3)

    np.random.seed(42)
    _ = np.random.random()  # an innocent-looking cell, or a library, consumes one draw
    b = np.random.normal(size=3)

    rng_split, rng_model = (np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2))
    c = rng_model.normal(size=3)
    rng_split2, rng_model2 = (np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2))
    _ = rng_split2.random()  # consuming the split stream leaves the model stream untouched
    d = rng_model2.normal(size=3)

    print(f"ex4 global seed first draw: {a[0]:.4f} vs after a hidden draw: {b[0]:.4f}")
    print(f"ex4 independent Generator streams equal: {np.array_equal(c, d)}")
    assert round(a[0], 4) == 0.4967
    assert round(b[0], 4) == -1.1119
    assert not np.allclose(a, b)
    assert np.array_equal(c, d)


def example_5_environment_fingerprint() -> None:
    """Record what produced a result: interpreter, platform and pinned package versions."""
    pkgs = ["numpy", "pandas", "scikit-learn", "polars", "pyarrow", "duckdb"]
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "packages": {p: md.version(p) for p in pkgs},
    }
    digest = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:12]
    print(f"ex5 env fingerprint {digest} pandas={env['packages']['pandas']}")
    assert int(env["packages"]["pandas"].split(".")[0]) >= 3
    assert len(digest) == 12


if __name__ == "__main__":
    example_1_hidden_state()
    example_2_profile_finds_the_hotspot()
    example_3_timeit_min_vs_mean()
    example_4_global_seed_is_fragile()
    example_5_environment_fingerprint()
