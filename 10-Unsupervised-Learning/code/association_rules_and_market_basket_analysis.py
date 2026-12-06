"""Numbers quoted in 10-Association-Rules-and-Market-Basket-Analysis.md.

Run from this folder: python association_rules_and_market_basket_analysis.py
Apriori is implemented in pure Python; mlxtend is not installed and appears only as a snippet.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
from scipy.stats import false_discovery_control, fisher_exact

TOY = [
    {"bread", "milk"},
    {"bread", "diapers", "beer", "eggs"},
    {"milk", "diapers", "beer", "cola"},
    {"bread", "milk", "diapers", "beer"},
    {"bread", "milk", "diapers", "cola"},
]


def support(itemset: frozenset, baskets: list[set]) -> float:
    return sum(itemset <= b for b in baskets) / len(baskets)


def rule_metrics(lhs: set, rhs: set, baskets: list[set]) -> dict[str, float]:
    s_xy = support(frozenset(lhs | rhs), baskets)
    s_x = support(frozenset(lhs), baskets)
    s_y = support(frozenset(rhs), baskets)
    conf = s_xy / s_x
    return {
        "support": s_xy,
        "confidence": conf,
        "lift": conf / s_y,
        "leverage": s_xy - s_x * s_y,
        "conviction": (1 - s_y) / (1 - conf) if conf < 1 else float("inf"),
    }


def apriori(baskets: list[set], min_support: float):
    """Level-wise frequent itemset mining; returns {itemset: support} and per-level counts."""
    n = len(baskets)
    min_count = min_support * n
    counts = Counter(item for b in baskets for item in b)
    level = {frozenset([i]): c for i, c in counts.items() if c >= min_count}
    frequent = dict(level)
    stats = [(1, len(counts), len(level))]
    k = 2
    while level:
        prev = sorted(level, key=sorted)
        candidates = set()
        for a, b in combinations(prev, 2):
            union = a | b
            if len(union) != k:
                continue
            # Apriori property: every (k-1)-subset of a frequent k-itemset is frequent.
            if all(frozenset(sub) in level for sub in combinations(union, k - 1)):
                candidates.add(union)
        cand_counts = Counter()
        for basket in baskets:
            for c in candidates:
                if c <= basket:
                    cand_counts[c] += 1
        level = {c: cnt for c, cnt in cand_counts.items() if cnt >= min_count}
        frequent.update(level)
        stats.append((k, len(candidates), len(level)))
        k += 1
    return {s: c / n for s, c in frequent.items()}, stats


def brute_force(baskets: list[set], min_support: float, max_len: int) -> dict[frozenset, float]:
    items = sorted(set().union(*baskets))
    out = {}
    for k in range(1, max_len + 1):
        for combo in combinations(items, k):
            s = support(frozenset(combo), baskets)
            if s >= min_support:
                out[frozenset(combo)] = s
    return out


def synthetic_baskets(seed: int = 0) -> list[set]:
    """2,000 baskets over 30 items with skewed popularity and two planted bundles."""
    rng = np.random.default_rng(seed)
    items = [f"i{j:02d}" for j in range(30)]
    popularity = 0.3 / (1 + np.arange(30)) ** 0.8
    baskets = []
    for _ in range(2000):
        b = {items[j] for j in np.flatnonzero(rng.random(30) < popularity)}
        if rng.random() < 0.08:
            b |= {"i20", "i21", "i22"}
        if rng.random() < 0.05:
            b |= {"i25", "i26"}
        baskets.append(b)
    return baskets


def example_1_rule_metrics() -> None:
    m = rule_metrics({"diapers"}, {"beer"}, TOY)
    m2 = rule_metrics({"milk", "diapers"}, {"beer"}, TOY)
    print("ex1 {diapers}->{beer}: " + ", ".join(f"{k}={v:.2f}" for k, v in m.items()))
    print("ex1 {milk,diapers}->{beer}: " + ", ".join(f"{k}={v:.2f}" for k, v in m2.items()))
    assert [round(v, 2) for v in m.values()] == [0.6, 0.75, 1.25, 0.12, 1.6]
    assert [round(v, 2) for v in m2.values()] == [0.4, 0.67, 1.11, 0.04, 1.2]


def example_2_confidence_trap() -> None:
    """A variant of Brin, Motwani and Silverstein's tea and coffee: 1,000 customers."""
    tea, both, coffee, n = 200, 150, 900, 1000
    conf = both / tea
    lift = conf / (coffee / n)
    p_coffee_no_tea = (coffee - both) / (n - tea)
    print(f"ex2 tea->coffee: confidence={conf:.2f}, lift={lift:.2f}")
    print(f"ex2 P(coffee | no tea)={p_coffee_no_tea:.4f}")
    assert conf == 0.75 and round(lift, 2) == 0.83 and round(p_coffee_no_tea, 4) == 0.9375


def example_3_apriori() -> None:
    toy_freq, _ = apriori(TOY, 0.6)
    assert toy_freq == brute_force(TOY, 0.6, 3)
    print(f"ex3 toy at min support 0.6: {sorted(map(sorted, toy_freq))}")
    toy_sizes = [sum(len(s) == k for s in toy_freq) for k in (1, 2)]
    print(f"ex3 toy frequent itemsets: {toy_sizes[0]} items and {toy_sizes[1]} pairs")
    assert len(toy_freq) == 8 and toy_sizes == [4, 4]

    baskets = synthetic_baskets()
    freq, stats = apriori(baskets, 0.02)
    assert freq == brute_force(baskets, 0.02, 4)
    print("ex3 synthetic (level, candidates counted, frequent): " + str(stats))
    counted = sum(c for _, c, _ in stats)
    all_up_to_4 = sum(comb(30, k) for k in (1, 2, 3, 4))
    print(f"ex3 Apriori counted {counted} candidates; all itemsets up to size 4: {all_up_to_4}")
    assert stats == [(1, 30, 27), (2, 351, 16), (3, 6, 4), (4, 1, 1), (5, 0, 0)]
    assert len(freq) == 48 and counted == 388 and all_up_to_4 == 31930

    rules = []
    for itemset in freq:
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for lhs in combinations(sorted(itemset), r):
                m = rule_metrics(set(lhs), set(itemset) - set(lhs), baskets)
                if m["confidence"] >= 0.5:
                    rules.append((lhs, tuple(sorted(itemset - set(lhs))), m))
    planted = {"i20", "i21", "i22", "i25", "i26"}
    every_rule_planted = all(set(rhs) <= planted for _, rhs, _ in rules)
    hitchhikers = [r for r in rules if "i00" in r[0]]
    base = {(lhs, rhs): m["confidence"] for lhs, rhs, m in rules if "i00" not in lhs}
    gains = [
        m["confidence"] - base[tuple(x for x in lhs if x != "i00"), rhs]
        for lhs, rhs, m in hitchhikers
        if (tuple(x for x in lhs if x != "i00"), rhs) in base
    ]
    min_lift = min(m["lift"] for *_, m in rules)
    i00_support = support(frozenset(["i00"]), baskets)
    print(f"ex3 rules with confidence>=0.5: {len(rules)}, min lift {min_lift:.1f}")
    print(f"ex3 {len(hitchhikers)} rules add the most popular item i00 (support {i00_support:.2f})")
    print(f"ex3 confidence change from adding i00: {min(gains):+.2f} to {max(gains):+.2f}")
    assert len(rules) == 26 and every_rule_planted and round(min_lift, 1) == 6.7
    assert len(hitchhikers) == 12 and len(gains) == 12 and round(i00_support, 2) == 0.32
    assert round(min(gains), 2) == -0.06 and round(max(gains), 2) == 0.05


def example_4_spurious_rules() -> None:
    """50 independent items: every rule found is noise."""
    rng = np.random.default_rng(0)
    n, n_items = 500, 50
    M = rng.random((n, n_items)) < 0.05
    baskets = [set(np.flatnonzero(row).tolist()) for row in M]
    freq, _ = apriori(baskets, 0.01)
    frequent_pairs = {s for s in freq if len(s) == 2}
    pvals, is_frequent, lifts = [], [], []
    for a, b in combinations(range(n_items), 2):
        both = int((M[:, a] & M[:, b]).sum())
        only_a = int(M[:, a].sum()) - both
        only_b = int(M[:, b].sum()) - both
        table = [[both, only_a], [only_b, n - both - only_a - only_b]]
        pvals.append(fisher_exact(table, alternative="greater")[1])
        is_frequent.append(frozenset((a, b)) in frequent_pairs)
        if is_frequent[-1]:
            lifts.append(rule_metrics({a}, {b}, baskets)["lift"])
    pvals, is_frequent = np.array(pvals), np.array(is_frequent)
    bh_frequent = int((false_discovery_control(pvals[is_frequent]) < 0.05).sum())
    bh_all = int((false_discovery_control(pvals) < 0.05).sum())
    raw_all = int((pvals < 0.05).sum())
    print(f"ex4 {is_frequent.sum()} frequent pairs of {len(pvals)}; min lift {min(lifts):.1f}")
    print(f"ex4 BH over the frequent pairs only: {bh_frequent} significant")
    print(f"ex4 raw p<0.05 over all pairs: {raw_all}; BH over all {len(pvals)} pairs: {bh_all}")
    assert is_frequent.sum() == 9 and len(pvals) == 1225 and round(min(lifts), 1) == 2.8
    assert bh_frequent == 9 and bh_all == 0 and raw_all == 33


if __name__ == "__main__":
    example_1_rule_metrics()
    example_2_confidence_trap()
    example_3_apriori()
    example_4_spurious_rules()
