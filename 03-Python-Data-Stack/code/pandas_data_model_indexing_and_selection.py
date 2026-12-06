"""Numbers quoted in 03-pandas-Data-Model-Indexing-and-Selection.md.

Run from this folder: python pandas_data_model_indexing_and_selection.py

Written for pandas 3.x: copy-on-write is always on and the default string dtype is "str".
"""

from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd


def example_1_alignment() -> None:
    """Arithmetic aligns on labels, not positions."""
    q1 = pd.Series({"north": 100, "south": 80, "east": 50})
    q2 = pd.Series({"south": 90, "east": 55, "west": 40})
    total = q1 + q2
    total_filled = q1.add(q2, fill_value=0)
    positional = q1.to_numpy() + q2.to_numpy()
    print(f"ex1 aligned sum:\n{total.to_string()}")
    print(f"ex1 with fill_value=0: {total_filled.to_dict()}")
    assert total.index.tolist() == ["east", "north", "south", "west"]
    assert total.isna().sum() == 2 and total["south"] == 170
    assert total_filled.to_dict() == {"east": 105, "north": 100, "south": 170, "west": 40}
    # Positional addition pairs north with south and east with west: silently wrong.
    assert positional.tolist() == [190, 135, 90]


def example_2_dtypes() -> None:
    """Default dtypes from CSV, nullable dtypes and the pandas 3 string dtype."""
    csv = "id,visits,name,signup\n1,3,ann,2024-01-05\n2,,bob,2024-02-11\n3,7,,2024-03-02\n"
    default = pd.read_csv(io.StringIO(csv), parse_dates=["signup"])
    nullable = pd.read_csv(io.StringIO(csv), parse_dates=["signup"]).convert_dtypes()
    arrow = pd.read_csv(io.StringIO(csv), dtype_backend="pyarrow")
    print(f"ex2 default dtypes: {default.dtypes.astype(str).to_dict()}")
    print(f"ex2 convert_dtypes: {nullable.dtypes.astype(str).to_dict()}")
    print(f"ex2 pyarrow backend: {arrow.dtypes.astype(str).to_dict()}")
    assert str(default["visits"].dtype) == "float64"  # one missing value turns ints into floats
    assert str(default["name"].dtype) == "str"
    assert str(default["signup"].dtype) == "datetime64[us]"  # pandas 3 infers the resolution
    assert str(nullable["visits"].dtype) == "Int64" and nullable["visits"].isna().sum() == 1
    assert str(arrow["visits"].dtype) == "int64[pyarrow]"

    names = pd.Series([f"customer_{i}" for i in range(100_000)])
    as_object = names.astype(object)
    mem_str = names.memory_usage(deep=True, index=False)
    mem_obj = as_object.memory_usage(deep=True, index=False)
    print(f"ex2 100k strings: str dtype={mem_str / 1e6:.1f} MB object={mem_obj / 1e6:.1f} MB")
    assert str(names.dtype) == "str"
    assert mem_obj > 2 * mem_str
    assert (round(mem_str / 1e6, 1), round(mem_obj / 1e6, 1)) == (2.2, 6.3)

    v = pd.Series([1, 2, None], dtype="Int64")
    assert v.sum() == 3 and v.mean() == 1.5
    mask = v > 1
    assert mask.tolist()[2] is pd.NA
    assert v[mask].tolist() == [2]  # NA in a boolean mask selects nothing


def example_3_loc_iloc() -> None:
    """Label slices include the end; positional slices exclude it."""
    s = pd.Series([10, 20, 30, 40, 50], index=list("abcde"))
    by_label = s.loc["b":"d"]
    by_position = s.iloc[1:3]
    print(f"ex3 loc['b':'d']={by_label.tolist()} iloc[1:3]={by_position.tolist()}")
    assert by_label.tolist() == [20, 30, 40] and by_position.tolist() == [20, 30]

    try:
        s[1]
        raised = False
    except KeyError:
        raised = True
    assert raised  # pandas 3: [] with an integer on a string index is a label lookup

    ids = pd.Series(["x", "y", "z"], index=[2, 1, 0])
    assert ids[0] == "z" and ids.iloc[0] == "x"  # integer index: [] means label


def example_4_boolean_selection() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "region": rng.choice(["north", "south", "east"], size=1_000),
            "spend": rng.gamma(2.0, 50.0, size=1_000).round(2),
            "orders": rng.poisson(3, size=1_000),
        }
    )
    m1 = df.loc[(df["region"] == "north") & (df["spend"] > 100), ["spend", "orders"]]
    m2 = df.query("region == 'north' and spend > 100")[["spend", "orders"]]
    m3 = df.loc[df["region"].isin(["north", "south"]) & df["orders"].between(2, 4)]
    print(f"ex4 north and spend>100: {len(m1)} rows; north or south with 2-4 orders: {len(m3)}")
    assert m1.equals(m2) and (len(m1), len(m3)) == (136, 390)
    try:
        df[df["region"] == "north" & (df["spend"] > 100)]
        precedence_bug = False
    except TypeError:
        precedence_bug = True
    assert precedence_bug  # & binds tighter than ==: always parenthesize comparisons


def example_5_multiindex() -> None:
    sales = pd.DataFrame(
        {
            "store": ["A", "A", "A", "B", "B", "B"],
            "year": [2023, 2024, 2025, 2023, 2024, 2025],
            "revenue": [100, 120, 150, 80, 85, 95],
        }
    ).set_index(["store", "year"])
    one = sales.loc[("A", 2024), "revenue"]
    store_b = sales.loc["B"]
    y2024 = sales.xs(2024, level="year")
    idx = pd.IndexSlice
    late = sales.loc[idx[:, 2024:2025], :]
    wide = sales["revenue"].unstack("year")
    print(f"ex5 A 2024={one}; B rows={len(store_b)}; 2024={y2024['revenue'].tolist()}")
    print(f"ex5 unstacked:\n{wide}")
    assert one == 120 and len(store_b) == 3
    assert y2024["revenue"].tolist() == [120, 85]
    assert len(late) == 4 and wide.shape == (2, 3)


def example_6_copy_on_write() -> None:
    """Chained assignment never writes; derived objects behave as copies."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df[df["a"] > 1]["b"] = 0
    names = [w.category.__name__ for w in caught]
    print(f"ex6 chained assignment warnings: {names}; b is still {df['b'].tolist()}")
    assert "ChainedAssignmentError" in names and df["b"].tolist() == [4, 5, 6]

    df.loc[df["a"] > 1, "b"] = 0
    assert df["b"].tolist() == [4, 0, 0]

    col = df["a"]
    shared_before = np.shares_memory(col.to_numpy(), df["a"].to_numpy())
    col.iloc[0] = 100  # triggers the lazy copy
    print(f"ex6 selection shared memory before write: {shared_before}; df.a={df['a'].tolist()}")
    assert shared_before and df["a"].tolist() == [1, 2, 3] and col.tolist() == [100, 2, 3]


def example_7_method_chain() -> None:
    raw = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "price": [20.0, 35.0, None, 12.5, 50.0],
            "qty": [2, 1, 3, 4, 1],
            "country": ["us", "US", "de", "de", "us"],
        }
    )

    def drop_missing_price(d: pd.DataFrame) -> pd.DataFrame:
        return d.dropna(subset=["price"])

    out = (
        raw.pipe(drop_missing_price)
        .assign(
            country=lambda d: d["country"].str.upper(),
            revenue=lambda d: d["price"] * d["qty"],
        )
        .query("revenue >= 30")
        .sort_values(["revenue", "order_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    print(f"ex7 chained result:\n{out}")
    assert out["order_id"].tolist() == [4, 5, 1, 2]
    assert out["country"].tolist() == ["DE", "US", "US", "US"]
    assert out["revenue"].sum() == 175.0
    assert raw["country"].tolist() == ["us", "US", "de", "de", "us"]  # input untouched


if __name__ == "__main__":
    example_1_alignment()
    example_2_dtypes()
    example_3_loc_iloc()
    example_4_boolean_selection()
    example_5_multiindex()
    example_6_copy_on_write()
    example_7_method_chain()
