"""Numbers quoted in 02-Search-Ranking-and-Learning-to-Rank.md.

Run from this folder: python search_ranking_and_learning_to_rank.py
"""

from __future__ import annotations

import math

import lightgbm as lgb
import numpy as np
from sklearn.metrics import ndcg_score

DOCS = [
    "cheap flights to paris",
    "paris travel guide museums and food",
    "cheap hotels in paris and cheap flights from london to paris",
    "flights delayed at london airport",
    "a history of paris",
]


def bm25_scores(query: str, docs: list[str], k1: float = 1.2, b: float = 0.75):
    toks = [d.split() for d in docs]
    n = len(toks)
    avgdl = sum(len(t) for t in toks) / n
    scores = np.zeros(n)
    idfs = {}
    for term in query.split():
        df = sum(term in t for t in toks)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        idfs[term] = idf
        for j, t in enumerate(toks):
            tf = t.count(term)
            scores[j] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avgdl))
    return scores, idfs, avgdl


def example_1_bm25() -> None:
    scores, idfs, avgdl = bm25_scores("cheap flights", DOCS)
    order = np.argsort(-scores)
    print(f"ex1 avgdl={avgdl:.1f} idf cheap={idfs['cheap']:.3f} flights={idfs['flights']:.3f}")
    print("ex1 bm25 " + " ".join(f"d{j + 1}={s:.3f}" for j, s in enumerate(scores)))
    print(f"ex1 ranking={[int(j) + 1 for j in order]}")
    assert avgdl == 6.0
    assert round(idfs["cheap"], 3) == 0.875 and round(idfs["flights"], 3) == 0.539
    assert [round(float(v), 3) for v in scores] == [1.638, 0.0, 1.377, 0.578, 0.0]
    assert [int(j) + 1 for j in order[:3]] == [1, 3, 4]
    assert scores[1] == 0 and scores[4] == 0

    # Term-frequency saturation: the contribution of tf copies of a term at average length.
    k1 = 1.2
    sat = [tf * (k1 + 1) / (tf + k1) for tf in (1, 2, 5, 100)]
    print("ex1 tf saturation at avg length " + " ".join(f"{v:.2f}" for v in sat))
    assert [round(v, 2) for v in sat] == [1.0, 1.38, 1.77, 2.17]
    assert sat[-1] < k1 + 1


def ltr_data(n_queries: int, docs_per_query: int, seed: int):
    """Grades follow within-query relative utility; text match has a per-query scale."""
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for _ in range(n_queries):
        m = docs_per_query
        text = rng.gamma(2.0, 1.0, m)
        quality = rng.normal(0, 1, m)
        fresh = rng.uniform(0, 1, m)
        clicks = rng.poisson(np.exp(0.5 * quality))
        noise = rng.normal(0, 1, (m, 3))
        utility = 1.2 * np.log1p(text) + 0.8 * quality + 0.6 * fresh * (quality > 0) + noise[:, 0]
        ranks = np.argsort(np.argsort(-utility))
        grade = np.select([ranks < 2, ranks < 5, ranks < 10, ranks < 15], [4, 3, 2, 1], 0)
        scale = rng.lognormal(0, 0.8)  # long queries score higher on every document
        X.append(np.column_stack([text * scale, quality, fresh, np.log1p(clicks), noise[:, 1:]]))
        y.append(grade)
        groups.append(m)
    return np.vstack(X), np.concatenate(y), np.array(groups)


def mean_ndcg(y: np.ndarray, s: np.ndarray, groups: np.ndarray, k: int = 10) -> float:
    out, start = [], 0
    for g in groups:
        out.append(ndcg_score([y[start : start + g]], [s[start : start + g]], k=k))
        start += g
    return float(np.mean(out))


def example_2_lambdamart() -> None:
    X_tr, y_tr, g_tr = ltr_data(400, 30, seed=0)
    X_te, y_te, g_te = ltr_data(300, 30, seed=2)
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=0, verbose=-1)

    pointwise = lgb.LGBMRegressor(**params).fit(X_tr, y_tr)
    ranker = lgb.LGBMRanker(objective="lambdarank", **params).fit(X_tr, y_tr, group=g_tr)
    base = mean_ndcg(y_te, X_te[:, 0], g_te)
    point = mean_ndcg(y_te, pointwise.predict(X_te), g_te)
    lam = mean_ndcg(y_te, ranker.predict(X_te), g_te)
    rand = mean_ndcg(y_te, np.random.default_rng(3).random(len(y_te)), g_te)
    print(f"ex2 test nDCG@10 random={rand:.3f} text-match only={base:.3f}")
    print(f"ex2 test nDCG@10 pointwise regression={point:.3f} lambdarank={lam:.3f}")
    assert round(rand, 3) == 0.366 and round(base, 3) == 0.546
    assert abs(point - 0.751) < 0.002 and abs(lam - 0.771) < 0.002
    assert lam > point > base > rand
    print(f"ex2 lambdarank gain over pointwise={lam - point:.3f}")
    assert abs(lam - point - 0.02) < 0.005


def example_3_position_bias() -> None:
    """Two documents with click probability 0.30 (A) and 0.40 (B); the old ranker put A first."""
    rng = np.random.default_rng(0)
    examine = np.array([1.0, 0.5])  # probability a user looks at position 1 and 2
    rel = {"A": 0.30, "B": 0.40}
    n = 100_000
    swap = rng.random(n) < 0.1  # 10 percent exploration traffic shows B first
    pos_a = np.where(swap, 1, 0)
    pos_b = 1 - pos_a
    click_a = rng.random(n) < examine[pos_a] * rel["A"]
    click_b = rng.random(n) < examine[pos_b] * rel["B"]
    naive_a, naive_b = click_a.mean(), click_b.mean()
    ips_a = np.mean(click_a / examine[pos_a])
    ips_b = np.mean(click_b / examine[pos_b])
    print(f"ex3 naive CTR A={naive_a:.3f} B={naive_b:.3f} (A looks better)")
    print(f"ex3 IPS relevance A={ips_a:.3f} B={ips_b:.3f} (truth 0.300, 0.400)")
    assert naive_a > naive_b
    assert round(naive_a, 3) == 0.285 and round(naive_b, 3) == 0.221
    assert round(ips_a, 3) == 0.301 and round(ips_b, 3) == 0.402
    assert abs(ips_a - 0.30) < 0.01 and abs(ips_b - 0.40) < 0.01
    expect_a = 0.9 * 0.30 + 0.1 * 0.5 * 0.30
    expect_b = 0.9 * 0.5 * 0.40 + 0.1 * 0.40
    print(f"ex3 expected CTR A={expect_a:.3f} B={expect_b:.2f}")
    assert round(expect_a, 3) == 0.285 and round(expect_b, 2) == 0.22


if __name__ == "__main__":
    example_1_bm25()
    example_2_lambdamart()
    example_3_position_bias()
