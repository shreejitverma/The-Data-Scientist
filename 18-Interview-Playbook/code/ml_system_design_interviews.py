"""Numbers quoted in 07-ML-System-Design-Interviews.md.

Run from this folder: python ml_system_design_interviews.py

Back-of-envelope arithmetic for the two worked designs, plus a simulation of the fraud model's
operating point under a review-capacity constraint.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def r(x: float, d: int) -> float:
    return round(float(x), d)


def feed_capacity() -> None:
    dau, sessions, peak_factor = 100_000_000, 10, 3
    avg_qps = dau * sessions / 86_400
    peak_qps = avg_qps * peak_factor
    heavy_candidates = 500
    scorings = peak_qps * heavy_candidates
    impressions = dau * sessions * 20
    print(f"feed avg QPS={avg_qps:,.0f} peak={peak_qps:,.0f}")
    print(f"feed heavy-ranker item scorings per second at peak={scorings / 1e6:.1f}M")
    print(f"feed impressions per day={impressions / 1e9:.0f}B")
    assert round(avg_qps) == 11_574 and round(peak_qps) == 34_722
    assert r(scorings / 1e6, 1) == 17.4 and impressions == 20_000_000_000


def feed_latency_budget() -> None:
    budget = {
        "candidate retrieval (ANN + sources)": 30,
        "feature fetch": 40,
        "light ranker (2,000 items)": 15,
        "heavy ranker (500 items)": 60,
        "re-rank and business rules": 10,
        "network and serialization": 25,
        "headroom": 20,
    }
    total = sum(budget.values())
    print(f"feed p99 budget total={total} ms: {budget}")
    assert total == 200


def negative_downsampling_correction() -> None:
    """Training keeps 10 percent of negatives; predicted 0.20 maps back to the true scale."""
    w, p_trained = 0.10, 0.20
    p_true = p_trained / (p_trained + (1 - p_trained) / w)
    print(f"feed downsampled p=0.20 corresponds to true p={p_true:.4f}")
    assert r(p_true, 4) == 0.0244


def ndcg_example() -> None:
    rel = np.array([3, 2, 0, 1, 0])  # graded relevance of the shown top 5, in shown order
    disc = 1 / np.log2(np.arange(2, 7))
    dcg = np.sum((2.0**rel - 1) * disc)
    ideal = np.sum((2.0 ** np.sort(rel)[::-1] - 1) * disc)
    print(f"feed NDCG@5={dcg / ideal:.4f} (DCG={dcg:.3f}, ideal={ideal:.3f})")
    assert r(dcg / ideal, 4) == 0.9926


def fraud_volume() -> None:
    tx, fraud_rate, loss, review_capacity = 50_000_000, 0.001, 150.0, 5_000
    frauds = tx * fraud_rate
    exposure = frauds * loss
    flag_share = review_capacity / tx
    tps_peak = tx / 86_400 * 4
    print(f"fraud frauds/day={frauds:,.0f} exposure=${exposure:,.0f}/day")
    print(f"fraud review capacity is {flag_share:.4%} of traffic; peak TPS={tps_peak:,.0f}")
    assert frauds == 50_000 and exposure == 7_500_000 and r(flag_share, 6) == 0.0001
    assert round(tps_peak) == 2_315


def fraud_operating_point(seed: int = 0) -> None:
    """Binormal scores with AUC about 0.96; compare capacity-limited and cost-optimal policies."""
    rng = np.random.default_rng(seed)
    n, rate, d_prime = 2_000_000, 0.001, 2.5
    y = rng.random(n) < rate
    s = rng.normal(0, 1, n) + d_prime * y
    auc_theory = stats.norm.cdf(d_prime / np.sqrt(2))
    # Exact posterior probability of fraud given the score under the binormal model.
    lr = stats.norm.pdf(s, d_prime, 1) / stats.norm.pdf(s, 0, 1)
    p = rate * lr / (rate * lr + 1 - rate)
    scale = 50_000_000 / n
    loss, review_cost = 150.0, 5.0

    k = int(5_000 / scale)  # capacity: 5,000 reviews a day at full scale
    top = np.argsort(-s)[:k]
    caught_cap = int(y[top].sum())
    recall_cap, precision_cap = caught_cap / y.sum(), caught_cap / k
    value_cap = (caught_cap * loss - k * review_cost) * scale

    flag = p > review_cost / loss
    caught_cost = int(y[flag].sum())
    flagged_cost = int(flag.sum())
    value_cost = (caught_cost * loss - flagged_cost * review_cost) * scale
    print(f"fraud AUC theory={auc_theory:.3f}; frauds in sample={int(y.sum())}")
    print(
        f"fraud capacity policy: flag {k * scale:,.0f}/day, precision={precision_cap:.3f}, "
        f"recall={recall_cap:.3f}, net value=${value_cap:,.0f}/day"
    )
    print(
        f"fraud cost-optimal policy (p > {review_cost / loss:.4f}): "
        f"flag {flagged_cost * scale:,.0f}/day, recall={caught_cost / y.sum():.3f}, "
        f"net value=${value_cost:,.0f}/day"
    )
    assert r(auc_theory, 3) == 0.961 and int(y.sum()) == 2005
    assert k == 200 and r(precision_cap, 3) == 0.740 and r(recall_cap, 3) == 0.074
    assert round(value_cap) == 530_000
    assert flagged_cost * scale == 214_300 and r(caught_cost / y.sum(), 3) == 0.446
    assert round(value_cost) == 2_281_000
    print(f"fraud cost-optimal flags / capacity = {flagged_cost * scale / 5_000:.1f}")
    assert round(flagged_cost * scale / 5_000) == 43


def fraud_label_delay() -> None:
    """Chargebacks arrive over 60 days; how much of last week's fraud is labeled today?"""
    # Assume chargeback delay is exponential with mean 20 days.
    mean_delay, age = 20.0, 7.0
    labeled = 1 - math.exp(-age / mean_delay)
    p60 = 1 - math.exp(-60 / mean_delay)
    print(f"fraud share of 7-day-old fraud already labeled={labeled:.3f}; by day 60={p60:.3f}")
    assert r(labeled, 3) == 0.295 and r(p60, 3) == 0.950


if __name__ == "__main__":
    feed_capacity()
    feed_latency_budget()
    negative_downsampling_correction()
    ndcg_example()
    fraud_volume()
    fraud_operating_point()
    fraud_label_delay()
