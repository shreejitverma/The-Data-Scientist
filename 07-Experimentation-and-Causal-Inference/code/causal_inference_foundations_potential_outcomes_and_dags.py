"""Numbers quoted in 08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md.

Run from this folder: python causal_inference_foundations_potential_outcomes_and_dags.py
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def ols(y: np.ndarray, *xs: np.ndarray) -> np.ndarray:
    """Coefficients of y on an intercept and the given regressors."""
    X = np.column_stack([np.ones_like(y), *xs])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def example_1_potential_outcomes() -> None:
    """Eight customers whose both potential outcomes we (impossibly) know."""
    df = pd.DataFrame(
        {
            "y0": [10, 12, 8, 15, 9, 11, 14, 7],
            "y1": [14, 13, 8, 21, 10, 12, 20, 7],
            "t": [1, 0, 0, 1, 0, 0, 1, 0],  # the coupon went to those who gain most
        }
    )
    df["effect"] = df["y1"] - df["y0"]
    df["y"] = np.where(df["t"] == 1, df["y1"], df["y0"])
    ate = df["effect"].mean()
    att = df.loc[df["t"] == 1, "effect"].mean()
    atc = df.loc[df["t"] == 0, "effect"].mean()
    naive = df.loc[df["t"] == 1, "y"].mean() - df.loc[df["t"] == 0, "y"].mean()
    selection = df.loc[df["t"] == 1, "y0"].mean() - df.loc[df["t"] == 0, "y0"].mean()
    print(f"ex1 ATE={ate:.3f} ATT={att:.3f} ATC={atc:.3f}")
    print(f"ex1 naive difference={naive:.3f} = ATT {att:.3f} + selection bias {selection:.3f}")
    assert ate == 2.375 and att == 16 / 3 and atc == 0.6
    assert np.isclose(naive, att + selection)
    assert round(naive, 3) == 8.933 and round(selection, 3) == 3.6


def example_2_confounding(n: int = 200_000) -> None:
    """Age drives both treatment uptake and the outcome. True effect of T on Y is 2."""
    rng = np.random.default_rng(80)
    age = rng.normal(0, 1, n)
    t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * age))).astype(float)
    y = 2.0 * t + 3.0 * age + rng.normal(0, 1, n)
    naive = ols(y, t)[1]
    adjusted = ols(y, t, age)[1]
    print(f"ex2 true effect=2.000 naive={naive:.3f} adjusted for age={adjusted:.3f}")
    assert abs(naive - 5.19) < 0.005 and abs(adjusted - 2.003) < 5e-4


def example_3_collider(n: int = 200_000) -> None:
    """Talent and looks are independent; the selected (hired) are those with a high sum."""
    rng = np.random.default_rng(81)
    talent, looks = rng.normal(size=n), rng.normal(size=n)
    hired = talent + looks > 1.0
    r_all = np.corrcoef(talent, looks)[0, 1]
    r_hired = np.corrcoef(talent[hired], looks[hired])[0, 1]
    print(f"ex3 corr(talent, looks): everyone={r_all:.3f} hired only={r_hired:.3f}")
    assert abs(r_all - 0.004) < 5e-4 and abs(r_hired + 0.61) < 0.005

    # Collider in a regression: T has no effect on Y, but both raise C.
    t = rng.normal(size=n)
    y = rng.normal(size=n)
    c = t + y + rng.normal(size=n)
    b_plain = ols(y, t)[1]
    b_collider = ols(y, t, c)[1]
    print(f"ex3 true effect=0 plain={b_plain:.3f} adjusting for collider={b_collider:.3f}")
    assert abs(b_plain + 0.002) < 5e-4 and abs(b_collider + 0.500) < 5e-4


def example_4_mediator(n: int = 200_000) -> None:
    """T -> M -> Y plus a direct path. Total effect = 1.0 + 0.8 * 1.5 = 2.2."""
    rng = np.random.default_rng(82)
    t = rng.integers(0, 2, n).astype(float)  # randomized
    m = 0.8 * t + rng.normal(size=n)
    y = 1.0 * t + 1.5 * m + rng.normal(size=n)
    total = ols(y, t)[1]
    direct = ols(y, t, m)[1]
    print(f"ex4 total effect={total:.3f} (truth 2.2)")
    print(f"ex4 controlling for the mediator={direct:.3f} (direct effect 1.0)")
    assert abs(total - 2.2) < 0.02 and abs(direct - 1.0) < 0.02
    assert abs(total - 2.204) < 5e-4 and abs(direct - 0.996) < 5e-4


def backdoor_ok(g: nx.DiGraph, t: str, y: str, z: set[str]) -> bool:
    """Backdoor criterion: no descendant of t in z, and z d-separates t and y once t's
    outgoing edges are removed."""
    if z & nx.descendants(g, t):
        return False
    g2 = g.copy()
    g2.remove_edges_from(list(g.out_edges(t)))
    return nx.is_d_separator(g2, {t}, {y}, z)


def example_5_backdoor() -> None:
    g = nx.DiGraph(
        [
            ("season", "promo"),
            ("season", "sales"),
            ("promo", "traffic"),
            ("traffic", "sales"),
            ("promo", "sales"),
            ("brand_budget", "promo"),
            ("competitor", "sales"),
            ("promo", "press"),
            ("sales", "press"),
        ]
    )
    cases = {
        "{}": set(),
        "{season}": {"season"},
        "{season, competitor}": {"season", "competitor"},
        "{season, traffic}": {"season", "traffic"},
        "{season, press}": {"season", "press"},
    }
    results = {k: backdoor_ok(g, "promo", "sales", z) for k, z in cases.items()}
    print(
        "ex5 backdoor criterion for promo -> sales: "
        + ", ".join(f"{k}={v}" for k, v in results.items())
    )
    assert results == {
        "{}": False,
        "{season}": True,
        "{season, competitor}": True,
        "{season, traffic}": False,
        "{season, press}": False,
    }
    minimal = nx.find_minimal_d_separator(
        _no_out(g, "promo"),
        {"promo"},
        {"sales"},
    )
    print(f"ex5 a minimal adjustment set: {sorted(minimal)}")
    assert minimal == {"season"}


def _no_out(g: nx.DiGraph, t: str) -> nx.DiGraph:
    g2 = g.copy()
    g2.remove_edges_from(list(g.out_edges(t)))
    return g2


def example_6_m_bias(n: int = 200_000) -> None:
    """Pre-treatment collider: U1 -> T, U1 -> Z <- U2, U2 -> Y. T has effect 1 on Y."""
    rng = np.random.default_rng(83)
    u1, u2 = rng.normal(size=n), rng.normal(size=n)
    z = u1 + u2 + rng.normal(size=n)
    t = u1 + rng.normal(size=n)
    y = 1.0 * t + 2.0 * u2 + rng.normal(size=n)
    plain = ols(y, t)[1]
    with_z = ols(y, t, z)[1]
    g = nx.DiGraph([("U1", "T"), ("U1", "Z"), ("U2", "Z"), ("U2", "Y"), ("T", "Y")])
    print(f"ex6 true effect=1 unadjusted={plain:.3f} adjusted for pre-treatment Z={with_z:.3f}")
    print(
        f"ex6 backdoor: {{}} ok={backdoor_ok(g, 'T', 'Y', set())} "
        f"{{Z}} ok={backdoor_ok(g, 'T', 'Y', {'Z'})}"
    )
    assert abs(plain - 1.001) < 5e-4 and abs(with_z - 0.603) < 5e-4
    assert backdoor_ok(g, "T", "Y", set()) and not backdoor_ok(g, "T", "Y", {"Z"})


if __name__ == "__main__":
    example_1_potential_outcomes()
    example_2_confounding()
    example_3_collider()
    example_4_mediator()
    example_5_backdoor()
    example_6_m_bias()
