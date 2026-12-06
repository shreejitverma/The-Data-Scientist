"""Numbers quoted in 08-Dashboards-and-Data-Apps.md.

Streamlit, Dash and Panel are not installed, so the note shows them as snippets. This file
computes the numbers behind the design advice: metric definitions that disagree, what a cache
buys a dashboard, and when a pre-aggregated rollup gives the same answer as the raw table.

Run from this folder: python dashboards_and_data_apps.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parents[1] / "assets"
N_USERS, N_DAYS = 20_000, 30


def make_events(seed: int = 8) -> pd.DataFrame:
    """One row per (user, day) with activity: users differ a lot in how often they return."""
    rng = np.random.default_rng(seed)
    p_daily = rng.beta(0.6, 4.0, N_USERS)  # most users rarely active, a few nearly daily
    platform = rng.choice(["ios", "android", "web"], size=N_USERS, p=[0.35, 0.40, 0.25])
    active = rng.random((N_USERS, N_DAYS)) < p_daily[:, None]
    user_idx, day_idx = np.nonzero(active)
    # Some users also use the web app on the days they are active.
    df = pd.DataFrame({"user_id": user_idx, "day": day_idx, "platform": platform[user_idx]})
    extra = df[(df["platform"] != "web") & (rng.random(len(df)) < 0.15)].assign(platform="web")
    events = pd.concat([df, extra], ignore_index=True)
    events["revenue"] = np.round(
        rng.gamma(1.2, 2.0, len(events)) * (rng.random(len(events)) < 0.1), 2
    )
    return events


def example_1_metric_definitions() -> None:
    ev = make_events()
    dau = ev.groupby("day")["user_id"].nunique()
    mau = ev["user_id"].nunique()
    summed_dau = int(dau.sum())
    per_platform_mau = ev.groupby("platform")["user_id"].nunique()
    stickiness = dau.mean() / mau
    print(f"ex1 average DAU={dau.mean():.0f} MAU (distinct over 30 days)={mau}")
    print(f"ex1 sum of daily DAU={summed_dau} ({summed_dau / mau:.1f}x the true MAU)")
    print(f"ex1 per-platform MAU={per_platform_mau.to_dict()} sum={per_platform_mau.sum()}")
    print(f"ex1 stickiness DAU/MAU={stickiness:.3f}")
    assert mau < summed_dau and per_platform_mau.sum() > mau
    assert round(dau.mean()) == 2_604 and mau == 14_668
    assert round(summed_dau / mau, 1) == 5.3
    assert round((per_platform_mau.sum() - mau) / mau, 2) == 0.36
    assert round(stickiness, 3) == 0.178
    assert summed_dau == 78_127
    assert per_platform_mau.to_dict() == {"android": 5_868, "ios": 5_085, "web": 9_002}
    assert per_platform_mau.sum() == 19_955
    assert round(1 / stickiness) == 6


def example_2_caching() -> None:
    """2,000 dashboard loads over a working day; 40 filter combinations with Zipf popularity."""
    rng = np.random.default_rng(9)
    n_loads, n_combos, query_s, ttl_s = 2_000, 40, 2.0, 15 * 60
    weights = 1 / np.arange(1, n_combos + 1)
    assert weights[0] / weights[1] == 2
    combos = rng.choice(n_combos, size=n_loads, p=weights / weights.sum())
    times = np.sort(rng.uniform(0, 8 * 3600, n_loads))
    cached_at: dict[int, float] = {}
    misses = 0
    for t, c in zip(times, combos, strict=True):
        if c not in cached_at or t - cached_at[c] > ttl_s:
            misses += 1
            cached_at[c] = t
    hit_rate = 1 - misses / n_loads
    mean_latency = misses * query_s / n_loads
    print(f"ex2 loads={n_loads} warehouse queries with 15-min TTL cache={misses}")
    print(f"ex2 hit rate={hit_rate:.3f} mean wait={mean_latency:.2f}s vs {query_s:.1f}s uncached")
    print("ex2 worst-case staleness=15 min")
    assert misses == 592 and round(hit_rate, 2) == 0.70
    assert round(mean_latency, 2) == 0.59


def example_3_rollups() -> None:
    ev = make_events()
    con = duckdb.connect()
    con.register("events", ev)
    con.execute(
        """
        create table daily as
        select day, platform, count(*) as active_rows,
               count(distinct user_id) as dau, sum(revenue) as revenue
        from events group by day, platform
        """
    )
    raw_rows = con.execute("select count(*) from events").fetchone()[0]
    rollup_rows = con.execute("select count(*) from daily").fetchone()[0]
    rev_raw = con.execute("select round(sum(revenue), 2) from events").fetchone()[0]
    rev_rollup = con.execute("select round(sum(revenue), 2) from daily").fetchone()[0]
    mau_raw = con.execute("select count(distinct user_id) from events").fetchone()[0]
    mau_rollup = con.execute("select sum(dau) from daily").fetchone()[0]
    print(
        f"ex3 raw rows={raw_rows:,} rollup rows={rollup_rows} ({raw_rows / rollup_rows:.0f}x fewer)"
    )
    print(f"ex3 revenue raw={rev_raw} rollup={rev_rollup} (additive: identical)")
    print(f"ex3 MAU raw={mau_raw} vs summing the rollup's distinct counts={mau_rollup}")
    assert rollup_rows == N_DAYS * 3
    assert abs(rev_raw - rev_rollup) < 0.01 and round(rev_raw, 2) == 20_175.65
    assert mau_rollup > 4 * mau_raw, "distinct counts are not additive across days or platforms"
    assert raw_rows == 86_737 and round(raw_rows / rollup_rows) == 964
    assert rollup_rows == 90 and rev_raw == rev_rollup
    assert mau_raw == 14_668 and mau_rollup == 86_737


def figure() -> None:
    import matplotlib.pyplot as plt

    ev = make_events()
    dau = ev.groupby("day")["user_id"].nunique()
    mau = ev["user_id"].nunique()
    by_platform = ev.groupby("platform")["user_id"].nunique().sort_values()
    revenue = ev.groupby("day")["revenue"].sum()

    fig = plt.figure(figsize=(9, 5.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 2, 2], hspace=0.7, wspace=0.35)
    kpis = [
        ("Monthly active users", f"{mau:,}", "distinct users, last 30 days"),
        ("Average daily active", f"{dau.mean():,.0f}", f"stickiness {dau.mean() / mau:.1%}"),
        ("Revenue, 30 days", f"${revenue.sum():,.0f}", f"${revenue.sum() / mau:.2f} per MAU"),
    ]
    for i, (label, value, note) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.axis("off")
        ax.text(0, 1.05, label, fontsize=10, color="0.35", va="top")
        ax.text(0, 0.45, value, fontsize=18, weight="bold", va="center", color="#0072B2")
        ax.text(0, -0.15, note, fontsize=8.5, color="0.45", va="bottom")
    ax = fig.add_subplot(gs[1:, :2])
    ax.plot(dau.index + 1, dau.to_numpy(), color="#0072B2", lw=2)
    ax.set(title="Daily active users", xlabel="day of month", ylim=(0, dau.max() * 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax = fig.add_subplot(gs[1:, 2])
    ax.barh(by_platform.index, by_platform.to_numpy(), color="#999999")
    ax.set(title="MAU by platform\n(overlapping users)", xlabel="users")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Layout: KPIs on top, trend in the largest panel, breakdown at the side", x=0.02,
                 ha="left", fontsize=11)  # fmt: skip
    fig.savefig(ASSETS / "dashboard-layout-example.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote figure")


if __name__ == "__main__":
    example_1_metric_definitions()
    example_2_caching()
    example_3_rollups()
    if "--figures" in sys.argv:
        figure()
