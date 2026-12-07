"""Numbers quoted in 04-Root-Cause-Analysis-of-Metric-Changes.md.

Run from this folder: python root_cause_analysis_of_metric_changes.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mix_rate(w0, r0, w1, r1) -> tuple[float, float]:
    """Symmetric decomposition of a change in a weighted average sum(w * r).

    mix  = sum((w1 - w0) * (r0 + r1) / 2)   change from segment shares
    rate = sum((r1 - r0) * (w0 + w1) / 2)   change from within-segment rates
    mix + rate equals the total change exactly, with no interaction term.
    """
    w0, r0, w1, r1 = map(np.asarray, (w0, r0, w1, r1))
    mix = float(np.sum((w1 - w0) * (r0 + r1) / 2))
    rate = float(np.sum((r1 - r0) * (w0 + w1) / 2))
    return mix, rate


def example_1_mix_shift() -> None:
    """Conversion falls although it rose on every platform: a traffic mix shift."""
    seg = pd.DataFrame(
        {
            "platform": ["desktop", "mobile web", "app"],
            "sessions_0": [400_000, 400_000, 200_000],
            "orders_0": [20_000, 8_000, 12_000],
            "sessions_1": [380_000, 720_000, 200_000],
            "orders_1": [19_380, 15_120, 12_200],
        }
    )
    for p in ("0", "1"):
        seg[f"w_{p}"] = seg[f"sessions_{p}"] / seg[f"sessions_{p}"].sum()
        seg[f"r_{p}"] = seg[f"orders_{p}"] / seg[f"sessions_{p}"]
    c0 = seg["orders_0"].sum() / seg["sessions_0"].sum()
    c1 = seg["orders_1"].sum() / seg["sessions_1"].sum()
    for r in seg.itertuples():
        print(f"ex1 {r.platform:10s} share {r.w_0:.3f} -> {r.w_1:.3f}", end="  ")
        print(f"conv {r.r_0:.4f} -> {r.r_1:.4f}")
    print(f"ex1 overall conversion {c0:.4f} -> {c1:.4f} ({c1 / c0 - 1:+.1%})")
    mix, rate = mix_rate(seg["w_0"], seg["r_0"], seg["w_1"], seg["r_1"])
    print(f"ex1 total change={c1 - c0:+.5f} mix={mix:+.5f} rate={rate:+.5f}")
    assert np.isclose(mix + rate, c1 - c0)
    assert (seg["r_1"] > seg["r_0"]).all() and c1 < c0
    assert round(c0, 4) == 0.04 and round(c1, 4) == 0.0359
    assert round(mix, 5) == -0.00508 and round(rate, 5) == 0.001
    assert round(c1 - c0, 5) == -0.00408 and round(c1 / c0 - 1, 3) == -0.102
    assert seg["w_1"].round(3).tolist() == [0.292, 0.554, 0.154]
    assert seg["w_0"].round(3).tolist() == [0.4, 0.4, 0.2]
    assert seg["r_0"].round(4).tolist() == [0.05, 0.02, 0.06]
    assert seg["r_1"].round(4).tolist() == [0.051, 0.021, 0.061]
    assert ((seg["r_1"] - seg["r_0"]).round(4) == 0.001).all()


def daily_metric(seed: int = 0, holiday_lift: float = 1.25, noise: bool = True) -> pd.Series:
    """Two years of daily orders with weekly and yearly seasonality and holiday spikes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    t = np.arange(len(idx))
    weekly = np.array([0.95, 0.93, 0.95, 1.0, 1.1, 1.08, 0.99])[idx.day_of_week]
    yearly = 1 + 0.12 * np.cos(2 * np.pi * (idx.day_of_year - 350) / 365.25)
    holiday = np.where((idx.month == 12) & (idx.day >= 14) & (idx.day <= 24), holiday_lift, 1.0)
    shock = rng.lognormal(0, 0.03, t.size) if noise else 1.0
    y = 10_000 * (1 + 0.15 * t / 365) * weekly * yearly * holiday * shock
    return pd.Series(y, index=idx)


def example_2_seasonality() -> None:
    """Is a 'big drop' week-over-week unusual, given the calendar?"""
    y = daily_metric()
    weekly = y.resample("W-SUN").sum()
    wow = weekly.pct_change()
    yoy = weekly / weekly.shift(52) - 1
    target = pd.Timestamp("2025-12-28")  # the week after the holiday peak
    print(f"ex2 week ending {target.date()}: WoW={wow[target]:+.1%} YoY={yoy[target]:+.1%}")
    last_year = pd.Timestamp("2024-12-29")
    print(f"ex2 same week last year: WoW={wow[last_year]:+.1%}")
    hist = wow[: target - pd.Timedelta(days=7)].dropna()
    z = (wow[target] - hist.mean()) / hist.std()
    print(f"ex2 naive z-score of the WoW change against all past weeks={z:.1f}")
    assert wow[target] < -0.10 and abs(yoy[target] - 0.15) < 0.04
    assert z < -2.5
    assert abs(wow[target] - wow[last_year]) < 0.03
    got = [round(v, 3) for v in (wow[target], yoy[target], wow[last_year])] + [round(z, 1)]
    assert got == [-0.12, 0.153, -0.135, -3.4]

    def noise_free_yoy(holiday_lift: float) -> float:
        w = daily_metric(holiday_lift=holiday_lift, noise=False).resample("W-SUN").sum()
        return w[target] / w[last_year] - 1

    def surge_days(week_end: pd.Timestamp) -> int:
        days = pd.date_range(week_end - pd.Timedelta(days=6), week_end)
        return int(((days.month == 12) & (days.day >= 14) & (days.day <= 24)).sum())

    calendar_only, expected = noise_free_yoy(1.0), noise_free_yoy(1.25)
    print(
        f"ex2 surge days in the week: {surge_days(target)} this year, "
        f"{surge_days(last_year)} last year"
    )
    print(
        f"ex2 noise-free YoY without the surge={calendar_only:+.1%}, "
        f"with it={expected:+.1%}, observed={yoy[target]:+.1%}"
    )
    assert (surge_days(target), surge_days(last_year)) == (3, 2)
    assert round(calendar_only, 3) == 0.131 and round(expected, 3) == 0.167
    assert abs(yoy[target] - expected) < 0.02


def drill_down(df: pd.DataFrame, dims: list[str], metric: str) -> pd.DataFrame:
    """Contribution of each segment value to the total change in an additive metric."""
    total = df[f"{metric}_1"].sum() - df[f"{metric}_0"].sum()
    rows = []
    for d in dims:
        g = df.groupby(d)[[f"{metric}_0", f"{metric}_1"]].sum()
        delta = g[f"{metric}_1"] - g[f"{metric}_0"]
        for value, change in delta.items():
            rows.append(dict(dimension=d, value=value, change=change, share=change / total))
    out = pd.DataFrame(rows)
    return out.reindex(out["share"].abs().sort_values(ascending=False).index)


def example_3_drill_down() -> None:
    """A logging bug on one app version, found by ranking segment contributions."""
    rng = np.random.default_rng(1)
    rows = []
    for platform in ("ios", "android", "web"):
        for country in ("US", "IN", "BR", "DE"):
            for version in ("5.1", "5.2", "n/a"):
                if (platform == "web") != (version == "n/a"):
                    continue
                base = rng.uniform(5_000, 20_000)
                after = base * rng.normal(1.0, 0.02)
                if platform == "android" and version == "5.2":
                    after *= 0.45  # checkout events stop firing for most sessions
                rows.append(dict(platform=platform, country=country, version=version,
                                 orders_0=base, orders_1=after))  # fmt: skip
    df = pd.DataFrame(rows)
    change = df["orders_1"].sum() / df["orders_0"].sum() - 1
    print(f"ex3 total orders change={change:+.1%}")
    ranked = drill_down(df, ["platform", "country", "version"], "orders")
    for r in ranked.head(4).itertuples():
        print(f"ex3 {r.dimension:9s} {r.value:8s} share of the drop={r.share:.0%}")
    top4 = list(zip(ranked["dimension"].head(4), ranked["value"].head(4), strict=True))
    assert top4 == [
        ("platform", "android"),
        ("version", "5.2"),
        ("country", "BR"),
        ("country", "IN"),
    ]
    df["platform_version"] = df["platform"] + " " + df["version"]
    combo = drill_down(df, ["platform_version"], "orders").iloc[0]
    print(f"ex3 platform x version: {combo['value']} explains {combo['share']:.0%}")
    assert combo["value"] == "android 5.2" and combo["share"] > 0.9
    top_country_share = ranked[ranked["dimension"] == "country"]["share"].max()
    print(f"ex3 largest single-country share={top_country_share:.0%}")
    assert top_country_share < 0.45  # the drop is spread across countries: not a market event
    assert round(change, 3) == -0.091 and round(combo["share"], 2) == 1.02
    shares = ranked.set_index(["dimension", "value"])["share"].round(2)
    assert shares[("platform", "android")] == 1.05 and shares[("version", "5.2")] == 1.0
    assert shares[("country", "BR")] == 0.37 and shares[("country", "IN")] == 0.28
    assert round(top_country_share, 2) == 0.37


if __name__ == "__main__":
    example_1_mix_shift()
    example_2_seasonality()
    example_3_drill_down()
