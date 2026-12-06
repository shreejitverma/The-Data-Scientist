"""Numbers quoted in 02-The-Data-Science-Lifecycle.md.

A stage-gate model of a data-science project portfolio. Stage costs (person-weeks) and pass
probabilities are illustrative inputs stated in the note; everything else is computed.

Run from this folder: python the_data_science_lifecycle.py
"""

from __future__ import annotations

import numpy as np

STAGES = ["framing", "data", "modeling", "evaluation", "deployment"]
COST = np.array([1.0, 3.0, 4.0, 1.0, 5.0])
PASS = np.array([0.7, 0.6, 0.7, 0.8, 0.5])


def expected_cost_gated(cost: np.ndarray, p: np.ndarray) -> float:
    """A project pays for stage k only if it passed stages 0..k-1."""
    reach = np.concatenate([[1.0], np.cumprod(p)[:-1]])
    return float(cost @ reach)


def cost_per_shipped(cost: np.ndarray, p: np.ndarray, gated: bool = True) -> float:
    total = expected_cost_gated(cost, p) if gated else float(cost.sum())
    return total / float(np.prod(p))


def example_1_gates() -> None:
    p_ship = float(np.prod(PASS))
    gated = expected_cost_gated(COST, PASS)
    per_ship_gated = cost_per_shipped(COST, PASS, gated=True)
    per_ship_ungated = cost_per_shipped(COST, PASS, gated=False)
    saving = 1 - per_ship_gated / per_ship_ungated
    reach = np.concatenate([[1.0], np.cumprod(PASS)[:-1]])
    print(f"ex1 reach per stage={np.round(reach, 4).tolist()}")
    print(f"ex1 p_ship={p_ship:.4f} expected cost per started project={gated:.2f} weeks")
    print(f"ex1 cost per shipped model gated={per_ship_gated:.1f} ungated={per_ship_ungated:.1f}")
    print(f"ex1 saving from gates={saving:.0%}")
    assert round(p_ship, 4) == 0.1176
    assert round(gated, 2) == 6.25
    assert round(per_ship_gated, 1) == 53.1
    assert COST.sum() == 14 and round(per_ship_ungated, 1) == 119.0
    assert round(saving, 2) == 0.55
    # Late stages are rarely reached: deployment is paid for by under a quarter of projects.
    assert np.round(reach, 4).tolist() == [1.0, 0.7, 0.42, 0.294, 0.2352]


def example_2_where_to_invest() -> None:
    """Raise one stage's pass rate by 0.1 and see which lowers the cost per shipped model most."""
    base = cost_per_shipped(COST, PASS)
    effects = {}
    for k, name in enumerate(STAGES):
        p = PASS.copy()
        p[k] += 0.1
        effects[name] = cost_per_shipped(COST, p)
        print(f"ex2 {name} pass {PASS[k]:.1f}->{p[k]:.1f}: cost per ship={effects[name]:.1f}")
    best = min(effects, key=effects.get)
    worst = max(effects, key=effects.get)
    print(f"ex2 base={base:.1f} best lever={best} worst lever={worst}")
    assert best == "deployment" and round(effects["deployment"], 1) == 44.3
    assert worst == "framing" and round(effects["framing"], 1) == 52.1
    assert {k: round(v, 1) for k, v in effects.items()} == {
        "framing": 52.1,
        "data": 49.4,
        "modeling": 48.1,
        "evaluation": 48.4,
        "deployment": 44.3,
    }


def example_3_kill_early() -> None:
    """Insert a data audit before modeling that catches half of the eventual deployment failures
    caused by data problems (assume 40 percent of deployment failures are data issues)."""
    catch = 0.5 * 0.4 * (1 - PASS[-1])
    # The audit removes doomed projects only, so deployment succeeds more often among survivors
    # and the overall ship rate is unchanged.
    p_deploy_cond = PASS[-1] / (1 - catch)
    p = np.array([0.7, 0.6, 1 - catch, 0.7, 0.8, p_deploy_cond])
    base = cost_per_shipped(COST, PASS)
    # Expected downstream cost of a project entering modeling: what a caught project saves.
    downstream = expected_cost_gated(COST[2:], PASS[2:])
    break_even = catch * downstream
    print(f"ex3 audit catches {catch:.2f} of projects; deploy pass becomes {p_deploy_cond:.3f}")
    print(f"ex3 downstream cost saved per caught project={downstream:.2f} break-even={break_even}")
    results = {}
    for audit_cost in [1.0, 0.25]:
        cost = np.array([1.0, 3.0, audit_cost, 4.0, 1.0, 5.0])
        results[audit_cost] = cost_per_shipped(cost, p)
        print(f"ex3 audit cost {audit_cost}: cost per ship {base:.1f} -> {results[audit_cost]:.1f}")
    assert np.isclose(np.prod(p), np.prod(PASS))
    assert round(catch, 2) == 0.10 and round(p_deploy_cond, 3) == 0.556
    assert round(downstream, 2) == 7.5 and round(break_even, 2) == 0.75
    assert round(results[1.0], 1) == 54.0 and round(results[0.25], 1) == 51.4


if __name__ == "__main__":
    example_1_gates()
    example_2_where_to_invest()
    example_3_kill_early()
