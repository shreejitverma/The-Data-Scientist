"""Numbers quoted in 01-Reading-and-Writing-Data-Files.md.

Run from this folder: python reading_and_writing_data_files.py
"""

from __future__ import annotations

import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CSV = (
    "zip,country,amount,signup\n"
    '02139,NA,"1,234.50",03/04/2024\n'
    "10001,US,99.00,12/25/2024\n"
    '94105,GB,"12,000.00",01/02/2024\n'
)


def example_1_csv_pitfalls() -> None:
    """Default read_csv silently changes three of four columns."""
    naive = pd.read_csv(io.StringIO(RAW_CSV))
    print(f"ex1 naive dtypes={dict(naive.dtypes.astype(str))}")
    print(f"ex1 naive zip[0]={naive['zip'].iloc[0]} country[0]={naive['country'].iloc[0]!r}")
    assert naive["zip"].dtype == "int64" and naive["zip"].iloc[0] == 2139  # leading zero lost
    assert pd.isna(naive["country"].iloc[0])  # Namibia "NA" became missing
    assert naive["amount"].dtype == "str"  # thousands separator kept it as text
    assert naive["signup"].dtype == "str"  # dates stay strings unless asked

    careful = pd.read_csv(
        io.StringIO(RAW_CSV),
        dtype={"zip": "str", "country": "str"},
        keep_default_na=False,
        na_values=[""],
        thousands=",",
        parse_dates=["signup"],
        date_format="%m/%d/%Y",
    )
    print(f"ex1 careful dtypes={dict(careful.dtypes.astype(str))}")
    print(f"ex1 careful amount sum={careful['amount'].sum():.2f}")
    assert careful["zip"].iloc[0] == "02139" and careful["country"].iloc[0] == "NA"
    assert careful["amount"].sum() == 13333.5
    assert str(careful["signup"].dtype).startswith("datetime64")
    assert careful["signup"].iloc[0] == pd.Timestamp("2024-03-04")  # March 4, not April 3

    # Day-first data read month-first: 03/04 is ambiguous, 25/12 would fail loudly.
    dayfirst = pd.to_datetime("03/04/2024", format="%d/%m/%Y")
    assert dayfirst == pd.Timestamp("2024-04-03")

    # European CSV: semicolon delimiter, comma decimal mark.
    euro = "city;temp\nParis;12,5\nBerlin;-3,25\n"
    wrong = pd.read_csv(io.StringIO(euro))
    right = pd.read_csv(io.StringIO(euro), sep=";", decimal=",")
    print(f"ex1 euro wrong shape={wrong.shape} right mean temp={right['temp'].mean():.3f}")
    assert wrong.shape == (2, 1)  # one mangled column
    assert right["temp"].dtype == "float64" and right["temp"].mean() == 4.625

    # Quoting: an embedded comma inside quotes is one field; without quotes it shifts columns.
    quoted = pd.read_csv(io.StringIO('name,city\n"Smith, J",Boston\n'))
    assert quoted.shape == (1, 2) and quoted["name"].iloc[0] == "Smith, J"
    unquoted = pd.read_csv(io.StringIO("name,city\nSmith, J,Boston\n"))
    assert unquoted.shape == (1, 2) and unquoted.index[0] == "Smith"  # silent shift


def example_2_encodings() -> None:
    """Latin-1 bytes are not valid UTF-8; decoding with the wrong codec garbles silently."""
    text = "name,city\nJosé,São Paulo\nMüller,Köln\n"
    latin1_bytes = text.encode("latin-1")
    utf8_bytes = text.encode("utf-8")
    try:
        pd.read_csv(io.BytesIO(latin1_bytes), encoding="utf-8")
        raised = False
    except UnicodeDecodeError:
        raised = True
    good = pd.read_csv(io.BytesIO(latin1_bytes), encoding="latin-1")
    mojibake = pd.read_csv(io.BytesIO(utf8_bytes), encoding="latin-1")
    bom = pd.read_csv(io.BytesIO(text.encode("utf-8-sig")))
    print(f"ex2 utf8-on-latin1 raised={raised} good={good['name'].tolist()}")
    print(f"ex2 latin1-on-utf8 mojibake={mojibake['name'].tolist()}")
    print(f"ex2 bom first column={bom.columns[0]!r}")
    print(f"ex2 bytes latin-1={len(latin1_bytes)} utf-8={len(utf8_bytes)}")
    assert raised
    assert good["name"].tolist() == ["José", "Müller"]
    assert mojibake["name"].tolist() == ["JosÃ©", "MÃ¼ller"]  # no error, wrong text
    assert bom.columns[0] == "name"  # pandas strips a UTF-8 BOM by default
    # Four accented letters, each one byte in Latin-1 and two in UTF-8.
    assert (len(latin1_bytes), len(utf8_bytes)) == (37, 41)


def example_3_nested_json() -> None:
    """json_normalize flattens one level of records and repeats parent fields as meta."""
    payload = json.loads(
        """
        {"orders": [
          {"id": 1, "customer": {"name": "Ana", "tier": "gold"},
           "items": [{"sku": "A", "qty": 2, "price": 3.5}, {"sku": "B", "qty": 1, "price": 10.0}]},
          {"id": 2, "customer": {"name": "Bo", "tier": null},
           "items": [{"sku": "A", "qty": 5, "price": 3.5}]},
          {"id": 3, "customer": {"name": "Cy"}, "items": []}
        ]}
        """
    )
    orders = pd.json_normalize(payload["orders"])
    items = pd.json_normalize(
        payload["orders"],
        record_path="items",
        meta=["id", ["customer", "name"]],
        meta_prefix="order.",
    )
    items["revenue"] = items["qty"] * items["price"]
    print(f"ex3 orders shape={orders.shape} columns={sorted(orders.columns)}")
    print(f"ex3 items shape={items.shape} total revenue={items['revenue'].sum():.2f}")
    assert orders.shape == (3, 4)
    assert sorted(orders.columns) == ["customer.name", "customer.tier", "id", "items"]
    assert orders["customer.tier"].isna().sum() == 2  # null and missing key both become NaN
    assert items.shape == (3, 6)  # order 3 has no items, so it vanishes from the item table
    assert set(items["order.id"]) == {1, 2}
    assert items["revenue"].sum() == 34.5


def benchmark_frame(n: int = 1_000_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": rng.integers(0, 50_000, n),
            "ts": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 365 * 86_400, n), unit="s"),
            "country": pd.Categorical(rng.choice(["US", "GB", "DE", "IN", "BR"], n)),
            "amount": np.round(rng.lognormal(3, 1, n), 2),
            "clicked": rng.random(n) < 0.1,
        }
    )


def best_of(fn, repeats: int = 5) -> float:
    """Minimum wall time over repeats: the least noisy estimate on a busy machine."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


TYPED_CSV = {"parse_dates": ["ts"], "dtype": {"country": "category"}}


def example_4_csv_vs_parquet() -> None:
    """Size and read time of the same 1M-row table in five formats."""
    df = benchmark_frame()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        paths = {
            "csv": d / "t.csv",
            "csv.gz": d / "t.csv.gz",
            "parquet-snappy": d / "t.snappy.parquet",
            "parquet-zstd": d / "t.zstd.parquet",
            "feather": d / "t.feather",
        }
        df.to_csv(paths["csv"], index=False)
        df.to_csv(paths["csv.gz"], index=False, compression="gzip")
        df.to_parquet(paths["parquet-snappy"], compression="snappy", index=False)
        df.to_parquet(paths["parquet-zstd"], compression="zstd", index=False)
        df.to_feather(paths["feather"])
        sizes = {k: p.stat().st_size / 1e6 for k, p in paths.items()}

        readers = {
            "csv (types guessed)": lambda: pd.read_csv(paths["csv"]),
            "csv (types restored)": lambda: pd.read_csv(paths["csv"], **TYPED_CSV),
            "csv.gz (types restored)": lambda: pd.read_csv(paths["csv.gz"], **TYPED_CSV),
            "parquet-snappy": lambda: pd.read_parquet(paths["parquet-snappy"]),
            "parquet-zstd": lambda: pd.read_parquet(paths["parquet-zstd"]),
            "feather": lambda: pd.read_feather(paths["feather"]),
            "parquet, 1 column": lambda: pd.read_parquet(
                paths["parquet-snappy"], columns=["amount"]
            ),
        }
        times = {k: best_of(f) for k, f in readers.items()}
        back_csv = pd.read_csv(paths["csv"])
        back_pq = pd.read_parquet(paths["parquet-snappy"])

    for k, v in sizes.items():
        print(f"ex4 size {k:15s} {v:5.1f} MB ({sizes['csv'] / v:.1f}x smaller than csv)")
    for k, v in times.items():
        print(f"ex4 read {k:24s} {v:.3f} s")
    typed_speedup = times["csv (types restored)"] / times["parquet-snappy"]
    print(f"ex4 typed csv read / parquet read = {typed_speedup:.1f}x")
    csv_types = dict(back_csv.dtypes.astype(str))
    pq_types = dict(back_pq.dtypes.astype(str))
    print(f"ex4 csv round-trip dtypes={csv_types}")
    print(f"ex4 parquet round-trip dtypes={pq_types}")

    # Sizes are deterministic for a given pandas and pyarrow version.
    assert round(sizes["csv"], 1) == 40.4
    assert round(sizes["csv.gz"], 1) == 12.5
    assert round(sizes["parquet-snappy"], 1) == 12.4
    assert round(sizes["parquet-zstd"], 1) == 11.2
    assert round(sizes["feather"], 1) == 17.4
    # Timings vary by machine and load; assert only robust orderings.
    assert typed_speedup > 2, "restoring types while parsing text is the expensive part"
    assert times["csv (types restored)"] > times["csv (types guessed)"]
    assert times["parquet, 1 column"] < times["parquet-snappy"]
    # Round trip: CSV loses timestamp and category types, Parquet keeps them.
    assert csv_types["ts"] == "str" and csv_types["country"] == "str"
    assert pq_types["ts"] == "datetime64[us]" and pq_types["country"] == "category"


if __name__ == "__main__":
    example_1_csv_pitfalls()
    example_2_encodings()
    example_3_nested_json()
    example_4_csv_vs_parquet()
