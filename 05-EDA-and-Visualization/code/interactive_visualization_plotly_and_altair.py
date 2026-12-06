"""Numbers quoted in 07-Interactive-Visualization-Plotly-and-Altair.md.

plotly and altair are not installed in this environment, so the note shows their code as
non-executed snippets. This file computes only the numbers that do not need them: how big the
data payload of a browser chart gets, what a Vega-Lite specification looks like as JSON, and how
much server-side aggregation shrinks it.

Run from this folder: python interactive_visualization_plotly_and_altair.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd


def points(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": 0.5 * x + rng.normal(size=n)})


def kb(obj: object) -> float:
    return len(json.dumps(obj, separators=(",", ":"))) / 1024


def example_1_payload_size() -> None:
    """Interactive charts ship their data to the browser, usually as JSON."""
    rows = {}
    for n in [1_000, 100_000, 1_000_000]:
        df = points(n)
        full = kb({"x": df["x"].tolist(), "y": df["y"].tolist()})
        rounded = kb({"x": df["x"].round(3).tolist(), "y": df["y"].round(3).tolist()})
        binary = df[["x", "y"]].to_numpy(np.float32).nbytes / 1024
        rows[n] = (full, rounded, binary)
        print(f"ex1 n={n:>9,}: JSON {full:.0f} KB, 3 dp {rounded:.0f} KB, float32 {binary:.0f} KB")
    full_1m, rounded_1m, binary_1m = rows[1_000_000]
    per_point = full_1m * 1024 / 1_000_000
    print(f"ex1 full-precision JSON costs {per_point:.1f} bytes per point")
    assert 35 < per_point < 45, "about 40 bytes per (x, y) pair at full precision"
    assert round(full_1m / 1024, 1) == 37.4
    assert round(rounded_1m / 1024, 1) == 12.2
    assert round(binary_1m / 1024, 1) == 7.6


def example_2_vega_lite_spec() -> None:
    """The JSON an Altair chart compiles to, written by hand (Vega-Lite v5 schema)."""
    df = points(5_000).round(3).assign(group=lambda d: np.where(d["x"] > 0, "a", "b"))
    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": df.to_dict(orient="records")},
        "mark": {"type": "point", "opacity": 0.4},
        "encoding": {
            "x": {"field": "x", "type": "quantitative"},
            "y": {"field": "y", "type": "quantitative"},
            "color": {"field": "group", "type": "nominal"},
            "tooltip": [{"field": "x"}, {"field": "y"}, {"field": "group"}],
        },
        "params": [{"name": "brush", "select": "interval"}],
    }
    inline = kb(spec)
    by_url = kb({**spec, "data": {"url": "data/points.json"}})
    print(f"ex2 spec with 5,000 inline rows: {inline:.0f} KB; with a data URL: {by_url:.2f} KB")
    print(f"ex2 encodings: {sorted(spec['encoding'])}")
    assert len(spec["data"]["values"]) == 5_000
    assert round(inline) == 170 and by_url < 1


def example_3_aggregate_before_plotting() -> None:
    """Bin a million points server-side and ship the bins instead of the points."""
    df = points(1_000_000)
    counts, xe, ye = np.histogram2d(df["x"], df["y"], bins=200, range=[[-5, 5], [-6, 6]])
    nonzero = int((counts > 0).sum())
    ii, jj = np.nonzero(counts)
    payload = kb({"i": ii.tolist(), "j": jj.tolist(), "n": counts[ii, jj].astype(int).tolist()})
    raw = kb({"x": df["x"].tolist(), "y": df["y"].tolist()})
    kept = counts.sum() / len(df)
    print(f"ex3 1,000,000 points -> {nonzero:,} non-empty of 40,000 bins, kept {kept:.5f}")
    print(f"ex3 payload: raw {raw / 1024:.1f} MB vs binned {payload:.0f} KB")
    print(f"ex3 binned payload is {raw / payload:.0f}x smaller")
    assert counts.sum() == len(df)
    assert nonzero == 14_117
    assert round(raw / payload) == 283 and round(payload) == 135


if __name__ == "__main__":
    example_1_payload_size()
    example_2_vega_lite_spec()
    example_3_aggregate_before_plotting()
