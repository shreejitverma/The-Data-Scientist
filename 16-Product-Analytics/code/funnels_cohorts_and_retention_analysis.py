"""Numbers quoted in 02-Funnels-Cohorts-and-Retention-Analysis.md.

Run from this folder: python funnels_cohorts_and_retention_analysis.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS = 182  # 26 weeks
LAUNCH_DAY = 91  # an onboarding improvement ships at week 13


def example_1_funnel() -> pd.DataFrame:
    """Ordered funnel with a time window, from a small event log."""
    t0 = pd.Timestamp("2026-05-04 09:00")
    rows = []
    # (user, step, minutes after t0)
    plan = {
        "u1": [("visit", 0), ("signup", 5), ("activate", 30), ("purchase", 60)],
        "u2": [("visit", 0), ("signup", 3), ("activate", 20)],
        "u3": [("visit", 0), ("signup", 10)],
        "u4": [("visit", 0)],
        "u5": [("visit", 0), ("signup", 2), ("activate", 15), ("purchase", 9_000)],  # 6 days later
        "u6": [("visit", 0), ("purchase", 1)],  # bought as a guest: skipped signup
        "u7": [("visit", 0), ("signup", 4), ("activate", 8), ("purchase", 25)],
        "u8": [("visit", 0), ("signup", 1)],
    }
    for user, events in plan.items():
        for step, minutes in events:
            rows.append((user, step, t0 + pd.Timedelta(minutes=minutes)))
    ev = pd.DataFrame(rows, columns=["user", "step", "ts"])
    steps = ["visit", "signup", "activate", "purchase"]
    window = pd.Timedelta(days=3)

    first = ev.pivot_table(index="user", columns="step", values="ts", aggfunc="min")[steps]
    reached = pd.Series(True, index=first.index)
    counts = []
    prev = first["visit"]
    for s in steps:
        if s != "visit":
            ok = first[s].notna() & (first[s] >= prev) & (first[s] - first["visit"] <= window)
            reached &= ok
            prev = first[s].where(reached)
        counts.append(int(reached.sum()))
    funnel = pd.DataFrame({"step": steps, "users": counts})
    funnel["step_conversion"] = funnel["users"] / funnel["users"].shift(1)
    funnel["overall"] = funnel["users"] / funnel["users"].iloc[0]
    print("ex1 ordered 3-day funnel:")
    for r in funnel.itertuples():
        print(f"ex1   {r.step:9s} users={r.users} step conv={r.step_conversion:.2f} "
              f"overall={r.overall:.3f}")  # fmt: skip
    assert counts == [8, 6, 4, 2]
    naive_purchasers = ev.loc[ev["step"] == "purchase", "user"].nunique()
    print(f"ex1 users with any purchase event={naive_purchasers} vs ordered funnel={counts[-1]}")
    assert naive_purchasers == 4
    return funnel


def simulate_users(seed: int = 0) -> pd.DataFrame:
    """Daily activity log: one row per (user, active day).

    A share of each cohort becomes a "core" user, active on 30 percent of days forever; the rest
    fade out, with daily activity 0.5 * exp(-age / 5). The onboarding launch raises the core share
    from 25 to 35 percent for users who sign up after it.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(N_DAYS)
    signups = rng.poisson(40 * 1.008**days)
    signup_day = np.repeat(days, signups)
    n_users = signup_day.size
    core_share = np.where(signup_day >= LAUNCH_DAY, 0.35, 0.25)
    core = rng.random(n_users) < core_share
    age = days[None, :] - signup_day[:, None]  # users x days
    fading = 0.5 * np.exp(-np.maximum(age, 0) / 5)
    p = np.where(core[:, None], np.maximum(0.3, fading), fading)
    p = np.where(age == 0, 1.0, p)
    active = (age >= 0) & (rng.random((n_users, N_DAYS)) < p)
    user_idx, day_idx = np.nonzero(active)
    return pd.DataFrame({"user": user_idx, "day": day_idx, "signup_day": signup_day[user_idx]})


def example_2_cohorts(log: pd.DataFrame) -> pd.DataFrame:
    """Weekly signup cohorts by weeks since signup: share of the cohort active that week."""
    age_w = (log["day"] - log["signup_day"]) // 7
    log = log.assign(cohort=log["signup_day"] // 7, week=log["day"] // 7, age_w=age_w)
    sizes = log.groupby("cohort")["user"].nunique()
    active = log.groupby(["cohort", "age_w"])["user"].nunique().unstack()
    raw = active.div(sizes, axis=0)
    # A cell is complete only if every user in the cohort has had that whole week observed.
    last_signup = raw.index.to_numpy()[:, None] * 7 + 6
    complete = last_signup + 7 * raw.columns.to_numpy()[None, :] + 6 <= N_DAYS - 1
    table = raw.where(complete)
    print(f"ex2 cohort 0 week 25: raw cell={raw.loc[0, 25]:.3f} (incomplete, masked)")
    print(f"ex2 cohort 0 week 24 (complete)={table.loc[0, 24]:.3f}")
    assert np.isnan(table.loc[0, 25]) and raw.loc[0, 25] < table.loc[0, 24] - 0.05
    assert (round(raw.loc[0, 25], 3), round(table.loc[0, 24], 3)) == (0.149, 0.236)
    n_users = log["user"].nunique()
    print(f"ex2 users={n_users:,} cohorts={len(sizes)} first cohort size={sizes.iloc[0]}")
    assert n_users == 16_575
    for c in (0, 6, 14, 20):
        print(f"ex2 cohort {c:2d}: week-1 retention={table.loc[c, 1]:.3f} "
              f"week-4={table.loc[c, 4]:.3f}")  # fmt: skip
    early = table.loc[0:11, 4].mean()
    late = table.loc[14:20, 4].mean()
    print(f"ex2 mean week-4 retention cohorts 0-11={early:.3f} cohorts 14-20={late:.3f}")
    assert (round(early, 3), round(late, 3)) == (0.24, 0.318)
    plateau_lift = late / early - 1
    print(f"ex2 week-4 plateau lift after launch={plateau_lift:.1%}")
    assert 0.30 < plateau_lift < 0.36
    assert [round(table.loc[c, 1], 3) for c in (0, 6, 14, 20)] == [0.537, 0.522, 0.573, 0.582]
    assert [round(table.loc[c, 4], 3) for c in (0, 6, 14, 20)] == [0.216, 0.21, 0.323, 0.32]
    assert raw[0].eq(1.0).all()  # everyone is active in their signup week
    assert late > early + 0.03
    # Plateau: averaged over the first six cohorts, retention stops falling after week 4.
    curve = table.loc[0:5].mean()
    print(f"ex2 cohorts 0-5 mean retention weeks 1-12={np.round(curve.loc[1:12].to_numpy(), 3)}")
    assert curve.loc[8:12].max() - curve.loc[8:12].min() < 0.03
    assert np.round(curve.loc[1:4].to_numpy(), 3).tolist() == [0.544, 0.333, 0.259, 0.246]
    later = np.round(curve.loc[5:12].to_numpy(), 3)
    assert later.min() == 0.237 and later.max() == 0.243
    plateau_truth = 0.25 * (1 - 0.7**7)  # core share x chance of activity in a week
    print(f"ex2 simulated plateau 0.25 * (1 - 0.7**7)={plateau_truth:.2f}")
    assert round(plateau_truth, 2) == 0.23
    assert abs(curve.loc[12] - plateau_truth) < 0.03
    return table


def example_3_retention_definitions(log: pd.DataFrame) -> None:
    """Classic day-N retention versus unbounded (on-or-after) retention."""
    cohort = log[log["signup_day"] < 60]
    users = cohort["user"].unique()
    age = cohort["day"] - cohort["signup_day"]
    classic = cohort.loc[age == 7, "user"].nunique() / users.size
    unbounded = cohort.loc[age >= 7, "user"].nunique() / users.size
    window = cohort.loc[age.between(7, 13), "user"].nunique() / users.size
    print(f"ex3 users signed up before day 60={users.size:,}")
    assert users.size == 3_158
    print(f"ex3 day-7 retention classic={classic:.3f} week-2 window={window:.3f} "
          f"unbounded={unbounded:.3f}")  # fmt: skip
    assert classic < window < unbounded
    assert (round(classic, 3), round(window, 3), round(unbounded, 3)) == (0.169, 0.545, 0.635)
    spread = unbounded / classic
    print(f"ex3 unbounded / classic={spread:.2f}")
    assert 3.5 < spread < 4


def example_4_stickiness(log: pd.DataFrame) -> None:
    day = N_DAYS - 1
    dau = log.loc[log["day"] == day, "user"].nunique()
    mau = log.loc[log["day"].between(day - 27, day), "user"].nunique()
    wau = log.loc[log["day"].between(day - 6, day), "user"].nunique()
    avg_dau = log[log["day"].between(day - 27, day)].groupby("day")["user"].nunique().mean()
    print(f"ex4 last day DAU={dau:,} WAU={wau:,} MAU (28d)={mau:,}")
    print(f"ex4 DAU/MAU={dau / mau:.3f} average DAU over 28d / MAU={avg_dau / mau:.3f}")
    assert (dau, wau, mau) == (1953, 6206, 8679)
    assert round(dau / mau, 3) == 0.225 and round(avg_dau / mau, 3) == 0.197


def example_5_growth_accounting(log: pd.DataFrame) -> pd.DataFrame:
    """Weekly actives = retained + new + resurrected; churned leave."""
    weekly = log.assign(week=log["day"] // 7)[["user", "week"]].drop_duplicates()
    signup_week = log.groupby("user")["signup_day"].first() // 7
    active_sets = weekly.groupby("week")["user"].apply(set)
    rows = []
    for w in range(1, active_sets.index.max() + 1):
        cur, prev = active_sets[w], active_sets[w - 1]
        new = {u for u in cur if signup_week[u] == w}
        retained = cur & prev
        resurrected = cur - prev - new
        churned = prev - cur
        rows.append(dict(week=w, active=len(cur), new=len(new), retained=len(retained),
                         resurrected=len(resurrected), churned=len(churned)))  # fmt: skip
    ga = pd.DataFrame(rows).set_index("week")
    ga["quick_ratio"] = (ga["new"] + ga["resurrected"]) / ga["churned"]
    prev_active = ga["active"].shift(1)
    identity = ga["active"] - (prev_active + ga["new"] + ga["resurrected"] - ga["churned"])
    assert (identity.dropna() == 0).all()
    assert (ga["active"] == ga["new"] + ga["retained"] + ga["resurrected"]).all()
    for w in (4, 12, 24):
        r = ga.loc[w].astype(object)
        r[["active", "new", "retained", "resurrected", "churned"]] = r[
            ["active", "new", "retained", "resurrected", "churned"]
        ].astype(int)
        print(f"ex5 week {w}: active={r.active:,} new={r.new:,} retained={r.retained:,}")
        print(f"ex5   resurrected={r.resurrected:,} churned={r.churned:,} "
              f"quick ratio={r.quick_ratio:.2f}")  # fmt: skip
    share_res = ga.loc[20:25, "resurrected"].sum() / ga.loc[20:25, "active"].sum()
    print(f"ex5 resurrected share of weekly actives, weeks 20-25={share_res:.1%}")
    assert ga.loc[24, "quick_ratio"] > ga.loc[4, "quick_ratio"] > 1
    cols = ["active", "new", "retained", "resurrected", "churned"]
    assert ga.loc[4, cols].tolist() == [875, 361, 467, 47, 315]
    assert ga.loc[12, cols].tolist() == [2087, 544, 1405, 138, 507]
    assert ga.loc[24, cols].tolist() == [5832, 1096, 4367, 369, 1056]
    assert [round(ga.loc[w, "quick_ratio"], 2) for w in (4, 12, 24)] == [1.3, 1.35, 1.39]
    assert round(share_res, 3) == 0.066
    return ga


def figure(table: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for c, color in [(0, "C0"), (6, "C1"), (14, "C2"), (20, "C3")]:
        s = table.loc[c].dropna().iloc[1:]
        ax.plot(s.index, s.to_numpy(), marker="o", ms=3, color=color, label=f"cohort week {c}")
    ax.axhline(0, color="black", lw=0.5)
    ax.set(xlabel="weeks since signup", ylabel="share of cohort active",
           title="Weekly retention curves flatten; post-launch cohorts settle higher")  # fmt: skip
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_funnel()
    log = simulate_users()
    table = example_2_cohorts(log)
    example_3_retention_definitions(log)
    example_4_stickiness(log)
    example_5_growth_accounting(log)
    if "--figures" in sys.argv:
        assets = Path(__file__).resolve().parents[1] / "assets"
        figure(table, assets / "cohort-retention-curves.png")
