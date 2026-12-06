"""Numbers quoted in 01-Data-Science-Interview-Loop-and-Preparation-Plan.md.

Run from this folder: python data_science_interview_loop_and_preparation_plan.py

The stage pass rates are illustrative assumptions for the arithmetic, not measured industry data.
"""

from __future__ import annotations

import math

PLAN_6_WEEKS = {  # week: (focus, hours)
    1: ("SQL and pandas drills", 15),
    2: ("Statistics, probability and A/B testing", 15),
    3: ("ML fundamentals and evaluation", 15),
    4: ("Product cases and metrics", 15),
    5: ("ML system design or take-home practice", 15),
    6: ("Mock interviews, behavioral stories, review flashcards", 15),
}

PLAN_12_WEEKS = {
    1: ("Python data stack and SQL foundations", 10),
    2: ("SQL and pandas drills", 10),
    3: ("Descriptive statistics, distributions, sampling", 10),
    4: ("Testing, effect sizes, power", 10),
    5: ("Experimentation pitfalls, causal inference basics", 10),
    6: ("ML foundations: splits, leakage, metrics", 10),
    7: ("Supervised models: linear, trees, boosting", 10),
    8: ("Unsupervised, feature engineering, interpretability", 10),
    9: ("Product sense, metrics design, root cause cases", 10),
    10: ("ML in production and system design", 10),
    11: ("Take-home project and presentation", 10),
    12: ("Mock loops, behavioral, weak-spot review", 10),
}

TRACK_SPLIT = {  # share of prep hours by round type, per role
    "analyst": {"sql_pandas": 0.35, "stats": 0.25, "product": 0.25, "ml": 0.05, "behavioral": 0.10},
    "product": {"sql_pandas": 0.25, "stats": 0.25, "product": 0.30, "ml": 0.10, "behavioral": 0.10},
    "ml": {"sql_pandas": 0.15, "stats": 0.15, "product": 0.10, "ml": 0.50, "behavioral": 0.10},
}


def plan_totals() -> None:
    h6 = sum(h for _, h in PLAN_6_WEEKS.values())
    h12 = sum(h for _, h in PLAN_12_WEEKS.values())
    print(f"plan hours: 6-week={h6}, 12-week={h12}")
    assert h6 == 90 and h12 == 120
    table = {}
    for role, split in TRACK_SPLIT.items():
        assert math.isclose(sum(split.values()), 1.0), role
        hours = {k: round(v * h12) for k, v in split.items()}
        table[role] = list(hours.values())
        print(f"plan 12-week hours for {role}: {hours}")
        assert sum(hours.values()) == h12, role
    assert table == {
        "analyst": [42, 30, 30, 6, 12],
        "product": [30, 30, 36, 12, 12],
        "ml": [18, 18, 12, 60, 12],
    }


def funnel(response: float, screen: float, tech: float, onsite: float) -> tuple[float, int]:
    p = response * screen * tech * onsite
    needed = math.ceil(math.log(0.1) / math.log(1 - p))  # applications for 90% chance of an offer
    return p, needed


def application_funnel() -> None:
    base_p, base_n = funnel(0.15, 0.5, 0.4, 0.3)
    better_onsite_p, better_onsite_n = funnel(0.15, 0.5, 0.4, 0.45)
    referral_p, referral_n = funnel(0.45, 0.5, 0.4, 0.3)
    print(f"funnel P(offer per application)={base_p:.4f}; for 90% chance apply to {base_n}")
    print(f"funnel onsite 0.30 -> 0.45: P={better_onsite_p:.4f}, applications={better_onsite_n}")
    print(f"funnel response 0.15 -> 0.45: P={referral_p:.4f}, applications={referral_n}")
    assert round(base_p, 4) == 0.009 and base_n == 255
    assert better_onsite_n == 170 and referral_n == 85
    assert (round(better_onsite_p, 4), round(referral_p, 4)) == (0.0135, 0.027)
    assert round(1 / base_p) == 111


def observed_funnel() -> None:
    """30 applications, 5 recruiter screens, 2 technical screens passed, 2 onsites, 0 offers."""
    stages = {"response": (5, 30), "technical screen": (2, 5), "onsite": (0, 2)}
    rates = {k: a / b for k, (a, b) in stages.items()}
    weakest = min(rates, key=rates.get)
    print(f"observed stage rates={ {k: round(v, 3) for k, v in rates.items()} } weakest={weakest}")
    assert weakest == "onsite"
    p_zero = (1 - 0.30) ** 2
    print(f"observed P(0 offers from 2 onsites | onsite pass rate 0.30)={p_zero:.2f}")
    assert round(p_zero, 2) == 0.49


if __name__ == "__main__":
    plan_totals()
    application_funnel()
    observed_funnel()
