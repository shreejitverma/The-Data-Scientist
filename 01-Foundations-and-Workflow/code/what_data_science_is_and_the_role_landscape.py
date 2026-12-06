"""Numbers quoted in 01-What-Data-Science-Is-and-the-Role-Landscape.md.

The skills matrix is the note's own rubric (0 none, 1 working knowledge, 2 strong, 3 expert).
Everything derived from it (role similarities, nearest roles, transition gaps) is computed here.

Run from this folder: python what_data_science_is_and_the_role_landscape.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SKILLS = [
    "sql",
    "statistics",
    "experimentation",
    "ml_modeling",
    "software_eng",
    "data_infra",
    "quant_finance",
    "communication",
]

ROLES = {
    "data_analyst": [3, 2, 1, 0, 1, 1, 0, 3],
    "product_ds": [3, 3, 3, 1, 1, 1, 0, 3],
    "ml_ds": [2, 2, 1, 3, 2, 1, 0, 2],
    "ml_engineer": [1, 1, 1, 2, 3, 3, 0, 1],
    "data_engineer": [3, 0, 0, 0, 3, 3, 0, 1],
    "quant_researcher": [1, 3, 1, 2, 2, 1, 3, 1],
}


def skills_matrix() -> pd.DataFrame:
    return pd.DataFrame(ROLES, index=SKILLS).T


def cosine_similarity_matrix(m: pd.DataFrame) -> pd.DataFrame:
    x = m.to_numpy(dtype=float)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    return pd.DataFrame(unit @ unit.T, index=m.index, columns=m.index)


def gap(m: pd.DataFrame, current: str, target: str) -> pd.Series:
    """Levels to gain on each skill to move from `current` to `target` (never negative)."""
    d = (m.loc[target] - m.loc[current]).clip(lower=0)
    return d[d > 0]


def example_1_matrix_and_similarity() -> None:
    m = skills_matrix()
    print(m.to_string())
    sim = cosine_similarity_matrix(m)
    print(sim.round(3).to_string())

    nearest = {}
    for role in sim.index:
        others = sim.loc[role].drop(role)
        nearest[role] = (others.idxmax(), round(float(others.max()), 3))
        print(f"ex1 nearest to {role}: {nearest[role][0]} cos={nearest[role][1]:.3f}")

    assert nearest["data_analyst"] == ("product_ds", 0.929)
    assert nearest["product_ds"] == ("data_analyst", 0.929)
    assert nearest["ml_ds"] == ("product_ds", 0.832)
    assert nearest["ml_engineer"] == ("ml_ds", 0.83)
    assert round(float(sim.loc["ml_engineer", "data_engineer"]), 3) == 0.815
    assert nearest["data_engineer"] == ("ml_engineer", 0.815)
    assert nearest["quant_researcher"] == ("ml_ds", 0.773)

    far = sim.where(~np.eye(len(sim), dtype=bool)).stack().idxmin()
    print(f"ex1 least similar pair: {far} cos={sim.loc[far]:.3f}")
    assert set(far) == {"data_engineer", "quant_researcher"}
    assert round(float(sim.loc[far]), 3) == 0.449


def example_2_transition_gaps() -> None:
    m = skills_matrix()
    for current, target in [
        ("data_analyst", "product_ds"),
        ("data_analyst", "ml_ds"),
        ("ml_ds", "ml_engineer"),
        ("data_engineer", "ml_engineer"),
        ("ml_ds", "quant_researcher"),
    ]:
        g = gap(m, current, target)
        print(f"ex2 {current} -> {target}: total={int(g.sum())} {g.to_dict()}")

    assert gap(m, "data_analyst", "product_ds").to_dict() == {
        "statistics": 1,
        "experimentation": 2,
        "ml_modeling": 1,
    }
    assert gap(m, "data_analyst", "ml_ds").to_dict() == {"ml_modeling": 3, "software_eng": 1}
    assert gap(m, "ml_ds", "ml_engineer").to_dict() == {"software_eng": 1, "data_infra": 2}
    assert int(gap(m, "data_engineer", "ml_engineer").sum()) == 4
    assert gap(m, "ml_ds", "quant_researcher").to_dict() == {"statistics": 1, "quant_finance": 3}


def example_3_shared_core() -> None:
    """Which skills every data role needs at least at working level (1)."""
    m = skills_matrix().drop(index=["data_engineer", "quant_researcher"])
    core = [s for s in SKILLS if (m[s] >= 1).all()]
    print(f"ex3 shared core across analyst, product DS, ML DS, MLE: {core}")
    assert core == [
        "sql",
        "statistics",
        "experimentation",
        "software_eng",
        "data_infra",
        "communication",
    ]


if __name__ == "__main__":
    example_1_matrix_and_similarity()
    example_2_transition_gaps()
    example_3_shared_core()
