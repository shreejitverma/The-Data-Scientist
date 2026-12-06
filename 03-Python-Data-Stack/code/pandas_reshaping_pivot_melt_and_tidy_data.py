"""Numbers quoted in 05-pandas-Reshaping-Pivot-Melt-and-Tidy-Data.md.

Run from this folder: python pandas_reshaping_pivot_melt_and_tidy_data.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wide_table() -> pd.DataFrame:
    """Column headers are values: one column per year."""
    return pd.DataFrame(
        {
            "country": ["Brazil", "China", "India"],
            "2023": [212.0, 1410.0, 1428.0],
            "2024": [213.0, 1409.0, 1441.0],
            "2025": [214.0, np.nan, 1454.0],
        }
    )


def example_1_melt_and_pivot_round_trip() -> None:
    wide = wide_table()
    long = wide.melt(id_vars="country", var_name="year", value_name="population")
    long = long.assign(year=lambda d: d["year"].astype(int))
    back = long.pivot(index="country", columns="year", values="population")
    print(f"ex1 wide shape={wide.shape} long shape={long.shape} back shape={back.shape}")
    assert wide.shape == (3, 4) and long.shape == (9, 3) and back.shape == (3, 3)
    assert long["population"].isna().sum() == 1
    restored = back.rename(columns=str).reset_index().rename_axis(columns=None)
    assert restored.equals(wide)

    growth = (
        long.sort_values(["country", "year"])
        .assign(growth=lambda d: d.groupby("country")["population"].pct_change())
        .dropna(subset=["growth"])
    )
    india = growth.loc[growth["country"] == "India", "growth"].round(4).tolist()
    print(f"ex1 India year-on-year growth={india}")
    assert india == [0.0091, 0.009]


def example_2_pivot_vs_pivot_table() -> None:
    sales = pd.DataFrame(
        {
            "store": ["A", "A", "A", "B", "B", "B"],
            "month": ["Jan", "Jan", "Feb", "Jan", "Feb", "Feb"],
            "revenue": [100, 50, 80, 70, 60, 40],
        }
    )
    try:
        sales.pivot(index="store", columns="month", values="revenue")
        raised = False
    except ValueError:
        raised = True
    table = sales.pivot_table(
        index="store", columns="month", values="revenue", aggfunc="sum", margins=True
    )
    mean_table = sales.pivot_table(index="store", columns="month", values="revenue")
    print(f"ex2 pivot raised on duplicates: {raised}")
    print(f"ex2 pivot_table sum with margins:\n{table}")
    assert raised
    assert table.loc["A", "Jan"] == 150 and table.loc["B", "Feb"] == 100
    assert table.loc["All", "All"] == 400
    assert mean_table.loc["A", "Jan"] == 75.0  # the default aggfunc is mean


def example_3_stack_unstack() -> None:
    idx = pd.MultiIndex.from_tuples(
        [("A", "Jan"), ("A", "Feb"), ("B", "Jan")], names=["store", "month"]
    )
    s = pd.Series([150, 80, 70], index=idx, name="revenue")
    wide = s.unstack("month")
    filled = s.unstack("month", fill_value=0)
    restacked = wide.stack()
    print(f"ex3 unstacked:\n{wide}")
    assert wide.isna().sum().sum() == 1 and filled.loc["B", "Feb"] == 0
    # pandas 3 stack keeps missing combinations (the old implementation dropped them).
    assert len(restacked) == 4 and restacked.isna().sum() == 1
    assert len(restacked.dropna()) == 3
    assert wide.columns.tolist() == ["Feb", "Jan"]  # labels sort alphabetically, not by calendar


def example_4_explode() -> None:
    posts = pd.DataFrame(
        {
            "post": [1, 2, 3],
            "tags": [["python", "pandas"], ["sql"], ["python", "sql", "duckdb"]],
        }
    )
    long = posts.explode("tags", ignore_index=True)
    counts = long["tags"].value_counts()
    print(f"ex4 exploded rows={len(long)} tag counts={counts.to_dict()}")
    assert len(long) == 6
    assert counts["python"] == 2 and counts["sql"] == 2

    csv_style = pd.DataFrame({"user": ["u1", "u2"], "skills": ["sql;python", "r"]})
    split = csv_style.assign(skills=lambda d: d["skills"].str.split(";")).explode("skills")
    assert split["skills"].tolist() == ["sql", "python", "r"]


def example_5_crosstab() -> None:
    rng = np.random.default_rng(3)
    n = 2_000
    plan = rng.choice(["free", "pro"], size=n, p=[0.8, 0.2])
    churn_p = np.where(plan == "free", 0.30, 0.10)
    churned = rng.random(n) < churn_p
    df = pd.DataFrame({"plan": plan, "churned": churned})
    counts = pd.crosstab(df["plan"], df["churned"], margins=True)
    rates = pd.crosstab(df["plan"], df["churned"], normalize="index")
    same = df.groupby(["plan", "churned"]).size().unstack()
    print(f"ex5 counts:\n{counts}")
    print(f"ex5 churn rate free={rates.loc['free', True]:.3f} pro={rates.loc['pro', True]:.3f}")
    assert counts.loc["All", "All"] == n and counts.loc["free", "All"] == 1602
    assert same.equals(pd.crosstab(df["plan"], df["churned"]).rename_axis(columns="churned"))
    assert round(rates.loc["free", True], 3) == 0.311 and round(rates.loc["pro", True], 3) == 0.098


PATTERN = r"(?P<sex>[mf])_(?P<age_lo>\d+)_(?P<age_hi>\d+)"


def example_6_variables_in_column_names() -> None:
    """Several variables encoded in headers, as in the WHO tuberculosis example (Wickham 2014)."""
    messy = pd.DataFrame(
        {
            "country": ["X", "Y"],
            "year": [2024, 2024],
            "m_0_14": [5, 3],
            "m_15_24": [12, 9],
            "f_0_14": [4, 2],
            "f_15_24": [10, 11],
        }
    )
    tidy = (
        messy.melt(id_vars=["country", "year"], var_name="key", value_name="cases")
        .pipe(lambda d: d.join(d["key"].str.extract(PATTERN)))
        .drop(columns="key")
        .astype({"age_lo": int, "age_hi": int})
        .sort_values(["country", "sex", "age_lo"])
        .reset_index(drop=True)
    )
    print(f"ex6 tidy:\n{tidy}")
    assert tidy.shape == (8, 6)
    by_sex = tidy.groupby("sex")["cases"].sum()
    assert by_sex.to_dict() == {"f": 27, "m": 29}
    assert set(tidy.columns) == {"country", "year", "cases", "sex", "age_lo", "age_hi"}


if __name__ == "__main__":
    example_1_melt_and_pivot_round_trip()
    example_2_pivot_vs_pivot_table()
    example_3_stack_unstack()
    example_4_explode()
    example_5_crosstab()
    example_6_variables_in_column_names()
