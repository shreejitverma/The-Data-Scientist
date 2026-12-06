"""Numbers quoted in 07-pandas-Performance-and-Memory.md.

Run from this folder: python pandas_performance_and_memory.py

Memory numbers are deterministic and asserted exactly. Timings are machine-dependent: the example
prints them and asserts only conservative ratios.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

N = 1_000_000


def best_of(fn, repeat: int = 3) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.process_time()
        fn()
        times.append(time.process_time() - t0)
    return min(times)


def make_frame(n: int = N, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": rng.integers(0, 50_000, size=n),
            "country": rng.choice(["US", "DE", "IN", "BR", "JP"], size=n),
            "price": rng.gamma(2.0, 20.0, size=n),
            "qty": rng.integers(1, 10, size=n),
        }
    )


def mb(nbytes: float) -> float:
    return round(nbytes / 1e6, 1)


def example_1_memory() -> None:
    df = make_frame()
    shallow = df.memory_usage(index=False)
    deep = df.memory_usage(deep=True, index=False)
    as_object = df["country"].astype(object).memory_usage(deep=True, index=False)
    as_str = deep["country"]
    as_cat = df["country"].astype("category").memory_usage(deep=True, index=False)
    print(f"ex1 country column: object={mb(as_object)} MB str={mb(as_str)} MB cat={mb(as_cat)} MB")
    assert str(df["country"].dtype) == "str"
    assert mb(as_object) == 51.0 and mb(as_str) == 10.0 and mb(as_cat) == 1.0
    assert shallow["country"] <= deep["country"]

    slim = df.assign(
        user_id=pd.to_numeric(df["user_id"], downcast="unsigned"),
        qty=pd.to_numeric(df["qty"], downcast="integer"),
        price=df["price"].astype("float32"),
        country=df["country"].astype("category"),
    )
    before = df.memory_usage(deep=True, index=False).sum()
    after = slim.memory_usage(deep=True, index=False).sum()
    print(f"ex1 frame: {mb(before)} MB -> {mb(after)} MB ({before / after:.1f}x smaller)")
    print(f"ex1 slim dtypes: {slim.dtypes.astype(str).to_dict()}")
    assert slim["user_id"].dtype == np.uint16 and slim["qty"].dtype == np.int8
    assert mb(before) == 34.0 and mb(after) == 8.0
    rel_err = np.abs(slim["price"].to_numpy(np.float64) - df["price"].to_numpy()) / df["price"]
    assert rel_err.max() < 1e-7  # float32 keeps about 7 significant digits


def example_2_avoid_row_loops() -> None:
    df = make_frame(n=20_000)

    def iterrows():
        return [r["price"] * r["qty"] for _, r in df.iterrows()]

    def apply_rows():
        return df.apply(lambda r: r["price"] * r["qty"], axis=1)

    def itertuples():
        return [r.price * r.qty for r in df.itertuples(index=False)]

    def vectorized():
        return df["price"] * df["qty"]

    t = {
        "iterrows": best_of(iterrows, 1),
        "apply_axis1": best_of(apply_rows, 1),
        "itertuples": best_of(itertuples),
        "vectorized": best_of(vectorized),
    }
    print("ex2 revenue on 20k rows: " + ", ".join(f"{k}={v * 1e3:.1f} ms" for k, v in t.items()))
    assert np.allclose(apply_rows(), vectorized()) and np.allclose(itertuples(), vectorized())
    assert t["vectorized"] * 100 < t["apply_axis1"]
    assert t["vectorized"] * 100 < t["iterrows"]
    assert t["itertuples"] < t["iterrows"]

    big = make_frame()

    def conditional_apply():
        return big["price"].apply(lambda p: p * 0.9 if p > 60 else p)

    def conditional_where():
        price = big["price"]
        return pd.Series(np.where(price > 60, price * 0.9, price), index=big.index)

    t_apply, t_where = best_of(conditional_apply, 1), best_of(conditional_where)
    print(f"ex2 conditional discount: apply={t_apply * 1e3:.1f} ms np.where={t_where * 1e3:.2f} ms")
    assert np.allclose(conditional_apply(), conditional_where())
    assert t_where * 10 < t_apply


def example_3_string_ops() -> None:
    """Arrow-backed .str kernels vs a Python map, on one million email addresses."""
    rng = np.random.default_rng(1)
    domains = rng.choice(["Gmail", "Corp"], N)
    emails = pd.Series([f"User{i}@{d}.com" for i, d in zip(range(N), domains, strict=True)])
    assert str(emails.dtype) == "str"
    cases = {
        "lower": (lambda: emails.str.lower(), lambda: emails.map(str.lower)),
        "endswith": (
            lambda: emails.str.endswith(".com"),
            lambda: emails.map(lambda s: s.endswith(".com")),
        ),
        "len": (lambda: emails.str.len(), lambda: emails.map(len)),
        "split_get": (
            lambda: emails.str.split("@").str[1],
            lambda: emails.map(lambda s: s.split("@")[1]),
        ),
    }
    ratios = {}
    for name, (vec, py) in cases.items():
        t_vec, t_py = best_of(vec, 2), best_of(py, 2)
        ratios[name] = t_py / t_vec
        print(f"ex3 {name}: .str={t_vec * 1e3:.0f} ms python map={t_py * 1e3:.0f} ms")
    assert emails.str.lower().equals(emails.map(str.lower).astype("str"))
    assert (emails.str.len() == emails.map(len)).all()
    assert ratios["endswith"] > 5 and ratios["len"] > 5 and ratios["lower"] > 1.5


def example_4_groupby_on_category() -> None:
    df = make_frame()
    cat = df.assign(country=df["country"].astype("category"))
    t_str = best_of(lambda: df.groupby("country")["price"].mean())
    t_cat = best_of(lambda: cat.groupby("country", observed=True)["price"].mean())
    print(f"ex4 groupby mean: str key={t_str * 1e3:.1f} ms category key={t_cat * 1e3:.1f} ms")
    assert t_cat < t_str
    assert np.allclose(
        df.groupby("country")["price"].mean().sort_index(),
        cat.groupby("country", observed=True)["price"].mean().sort_index().to_numpy(),
    )


def example_5_eval_query_equivalence() -> None:
    df = make_frame(n=100_000)
    plain = df[(df["price"] > 30) & (df["qty"] >= 5)]
    q = df.query("price > 30 and qty >= 5")
    e = df.eval("revenue = price * qty")
    assert plain.equals(q)
    assert np.allclose(e["revenue"], df["price"] * df["qty"])
    print(f"ex5 query rows={len(q)}; eval added revenue column")


def example_6_chunked_read() -> None:
    df = make_frame(n=300_000)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "orders.csv"
        df.to_csv(path, index=False)
        full = pd.read_csv(path).groupby("country")["qty"].sum()
        partial = []
        for chunk in pd.read_csv(path, chunksize=50_000, usecols=["country", "qty"]):
            partial.append(chunk.groupby("country")["qty"].sum())
        chunked = pd.concat(partial).groupby(level=0).sum()
        n_chunks = len(partial)
    print(f"ex6 {n_chunks} chunks; chunked totals equal full read: {full.equals(chunked)}")
    assert n_chunks == 6 and full.equals(chunked)


if __name__ == "__main__":
    example_1_memory()
    example_2_avoid_row_loops()
    example_3_string_ops()
    example_4_groupby_on_category()
    example_5_eval_query_equivalence()
    example_6_chunked_read()
