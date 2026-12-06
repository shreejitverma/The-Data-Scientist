"""Numbers quoted in 01-Recommender-Systems.md.

Run from this folder: python recommender_systems.py
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import ndcg_score


def example_1_user_knn_by_hand() -> None:
    """User-based kNN on a 4-user x 5-item rating matrix (0 = unrated)."""
    R = np.array(
        [
            [5, 4, 0, 1, 0],  # Ana: target user, has not rated item 2
            [4, 5, 4, 1, 1],  # Ben: similar taste
            [1, 1, 2, 5, 4],  # Cat: opposite taste
            [5, 4, 5, 2, 0],  # Dan: similar taste
        ],
        dtype=float,
    )
    target, item = 0, 2
    rated = R > 0

    def mean_centered_cosine(a: int, b: int) -> float:
        both = rated[a] & rated[b]
        ra = R[a, both] - R[a, rated[a]].mean()
        rb = R[b, both] - R[b, rated[b]].mean()
        return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb)))

    sims = {u: mean_centered_cosine(target, u) for u in (1, 2, 3)}
    neighbors = [u for u in (1, 2, 3) if rated[u, item]]
    k_best = sorted(neighbors, key=lambda u: sims[u], reverse=True)[:2]
    mean_t = R[target, rated[target]].mean()
    num = sum(sims[u] * (R[u, item] - R[u, rated[u]].mean()) for u in k_best)
    den = sum(abs(sims[u]) for u in k_best)
    pred = mean_t + num / den
    print(f"ex1 sims ben={sims[1]:.3f} cat={sims[2]:.3f} dan={sims[3]:.3f}")
    print(f"ex1 neighbors={k_best} ana mean={mean_t:.3f} prediction={pred:.2f}")
    assert round(sims[1], 3) == 0.868 and round(sims[2], 3) == -0.961
    assert round(sims[3], 3) == 0.962
    assert k_best == [3, 1]
    assert round(mean_t, 3) == 3.333 and round(pred, 2) == 4.33
    both = rated[0] & rated[1]
    ana_c = R[0, both] - mean_t
    ben_c = R[1, both] - R[1].mean()
    print(f"ex1 ana centered={np.round(ana_c, 3)} ben centered={ben_c}")
    print(
        f"ex1 dot={ana_c @ ben_c:.3f} norms={np.linalg.norm(ana_c):.3f} {np.linalg.norm(ben_c):.0f}"
    )
    assert np.allclose(np.round(ana_c, 3), [1.667, 0.667, -2.333]) and list(ben_c) == [1, 2, -2]
    assert round(ana_c @ ben_c, 3) == 7.667 and round(float(np.linalg.norm(ana_c)), 3) == 2.944
    assert np.linalg.norm(ben_c) == 3


def explicit_data(seed: int = 0):
    """Ratings = global mean + user bias + item bias + rank-4 interaction + noise, 8% observed."""
    rng = np.random.default_rng(seed)
    n_u, n_i, rank = 600, 400, 4
    mu = 3.6
    bu = rng.normal(0, 0.4, n_u)
    bi = rng.normal(0, 0.5, n_i)
    P = rng.normal(0, 0.55, (n_u, rank))
    Q = rng.normal(0, 0.55, (n_i, rank))
    full = mu + bu[:, None] + bi[None, :] + P @ Q.T + rng.normal(0, 0.5, (n_u, n_i))
    mask = rng.random((n_u, n_i)) < 0.08
    u, i = np.nonzero(mask)
    r = full[u, i]
    test = rng.random(len(r)) < 0.2
    return n_u, n_i, (u[~test], i[~test], r[~test]), (u[test], i[test], r[test])


def fit_biases(u, i, r, n_u, n_i, lam: float = 5.0, iters: int = 10):
    mu = r.mean()
    bu, bi = np.zeros(n_u), np.zeros(n_i)
    for _ in range(iters):
        res = r - mu - bi[i]
        bu = np.bincount(u, res, n_u) / (np.bincount(u, minlength=n_u) + lam)
        res = r - mu - bu[u]
        bi = np.bincount(i, res, n_i) / (np.bincount(i, minlength=n_i) + lam)
    return mu, bu, bi


def als(u, i, r, n_u, n_i, rank: int, lam: float, iters: int = 15, seed: int = 0):
    """Alternating least squares on observed entries: each step is a ridge regression per row."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.1, (n_u, rank))
    Q = rng.normal(0, 0.1, (n_i, rank))
    by_user = [np.nonzero(u == k)[0] for k in range(n_u)]
    by_item = [np.nonzero(i == k)[0] for k in range(n_i)]
    eye = lam * np.eye(rank)
    for _ in range(iters):
        for k, idx in enumerate(by_user):
            Qk = Q[i[idx]]
            P[k] = np.linalg.solve(Qk.T @ Qk + eye, Qk.T @ r[idx])
        for k, idx in enumerate(by_item):
            Pk = P[u[idx]]
            Q[k] = np.linalg.solve(Pk.T @ Pk + eye, Pk.T @ r[idx])
    return P, Q


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def example_2_als_matrix_factorization() -> None:
    n_u, n_i, (u, i, r), (ut, it, rt) = explicit_data()
    mu, bu, bi = fit_biases(u, i, r, n_u, n_i)
    pred_mean = np.full(len(rt), mu)
    pred_bias = mu + bu[ut] + bi[it]
    resid = r - (mu + bu[u] + bi[i])
    results = {}
    for rank, lam in [(4, 5.0), (4, 50.0), (20, 0.1), (20, 5.0)]:
        P, Q = als(u, i, resid, n_u, n_i, rank=rank, lam=lam)
        train_rmse = rmse(r, mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], axis=1))
        test_rmse = rmse(rt, pred_bias + np.sum(P[ut] * Q[it], axis=1))
        results[(rank, lam)] = (train_rmse, test_rmse)
        print(f"ex2 als rank={rank:2d} lam={lam:4.1f} train={train_rmse:.3f} test={test_rmse:.3f}")
    print(f"ex2 train={len(r)} test={len(rt)} density={(len(r) + len(rt)) / (n_u * n_i):.3f}")
    print(f"ex2 rmse global mean={rmse(rt, pred_mean):.3f} biases={rmse(rt, pred_bias):.3f}")
    assert (len(r), len(rt)) == (15226, 3830)
    assert round(len(r) / n_u) == 25
    assert round(rmse(rt, pred_mean), 3) == 0.998
    assert round(rmse(rt, pred_bias), 3) == 0.811
    expected = {
        (4, 5.0): (0.539, 0.681),
        (4, 50.0): (0.757, 0.811),
        (20, 0.1): (0.034, 1.105),
        (20, 5.0): (0.501, 0.697),
    }
    for key, (train_want, test_want) in expected.items():
        assert abs(results[key][0] - train_want) < 0.001, key
        assert abs(results[key][1] - test_want) < 0.001, key
    assert abs(results[(4, 50.0)][1] - rmse(rt, pred_bias)) < 0.001, (
        "heavy shrinkage collapses to the bias model"
    )
    assert min(v[1] for v in results.values()) == results[(4, 5.0)][1]
    bias_gain = 1 - rmse(rt, pred_bias) / rmse(rt, pred_mean)
    als_gain = 1 - results[(4, 5.0)][1] / rmse(rt, pred_bias)
    print(f"ex2 bias model cuts rmse by {bias_gain:.0%}; als cuts a further {als_gain:.0%}")
    assert round(bias_gain, 2) == 0.19 and abs(als_gain - 0.16) < 0.01


def example_3_ranking_metrics() -> None:
    """A top-5 list [A,B,C,D,E] for a user whose relevant items are {A,C,F}."""
    ranked = ["A", "B", "C", "D", "E"]
    relevant = {"A", "C", "F"}
    k = 5
    hits = [x in relevant for x in ranked[:k]]
    p_at_k = sum(hits) / k
    r_at_k = sum(hits) / len(relevant)
    precisions = [sum(hits[: j + 1]) / (j + 1) for j in range(k) if hits[j]]
    ap = sum(precisions) / min(len(relevant), k)
    dcg = sum(h / np.log2(j + 2) for j, h in enumerate(hits))
    idcg = sum(1 / np.log2(j + 2) for j in range(min(len(relevant), k)))
    ndcg = dcg / idcg
    rr = 1 / (hits.index(True) + 1)
    print(f"ex3 P@5={p_at_k:.2f} R@5={r_at_k:.3f} AP@5={ap:.3f} RR={rr:.0f}")
    print(f"ex3 DCG={dcg:.3f} IDCG={idcg:.3f} nDCG@5={ndcg:.3f}")
    assert p_at_k == 0.4 and round(r_at_k, 3) == 0.667
    assert round(ap, 3) == 0.556 and rr == 1.0
    assert round(dcg, 3) == 1.5 and round(idcg, 3) == 2.131 and round(ndcg, 3) == 0.704

    items = ranked + ["F"]
    y_true = np.array([[1.0 if x in relevant else 0.0 for x in items]])
    y_score = np.array([[6, 5, 4, 3, 2, 1]], dtype=float)
    assert np.isclose(ndcg_score(y_true, y_score, k=5), ndcg)

    # Graded relevance: A is a 3 (loved), C is a 1 (fine), F is a 2 (liked, but not shown).
    gains = {"A": 3, "C": 1, "F": 2}
    g = [2 ** gains.get(x, 0) - 1 for x in ranked]
    dcg_g = sum(gj / np.log2(j + 2) for j, gj in enumerate(g))
    ideal = sorted([2**v - 1 for v in gains.values()], reverse=True)
    idcg_g = sum(gj / np.log2(j + 2) for j, gj in enumerate(ideal))
    print(f"ex3 graded nDCG@5={dcg_g / idcg_g:.3f}")
    discounts = [1 / np.log2(j + 1) for j in (1, 3, 7)]
    print(f"ex3 graded DCG={dcg_g:.3f} IDCG={idcg_g:.3f} discounts={np.round(discounts, 2)}")
    assert dcg_g == 7.5 and round(idcg_g, 3) == 9.393 and round(float(np.log2(3)), 3) == 1.585
    assert [round(float(d), 2) for d in discounts] == [1.0, 0.5, 0.33]
    assert round(dcg_g / idcg_g, 3) == 0.798


def implicit_data(seed: int = 1):
    """Implicit clicks: users prefer one of 8 genres (20x affinity); popularity is Zipf-like."""
    rng = np.random.default_rng(seed)
    n_u, n_i, n_g = 2000, 500, 8
    genre = rng.integers(0, n_g, n_i)
    pop = 1 / np.arange(1, n_i + 1) ** 0.8
    rng.shuffle(pop)
    fav = rng.integers(0, n_g, n_u)
    affinity = np.where(genre[None, :] == fav[:, None], 20.0, 1.0)
    prob = affinity * pop[None, :]
    prob = prob / prob.sum(axis=1, keepdims=True)
    X = np.zeros((n_u, n_i), dtype=bool)
    for k in range(n_u):
        X[k, rng.choice(n_i, size=20, replace=False, p=prob[k])] = True
    # Leave-some-out: hide 5 clicks per user as the test set.
    test = np.zeros_like(X)
    for k in range(n_u):
        hide = rng.choice(np.nonzero(X[k])[0], size=5, replace=False)
        test[k, hide] = True
    return X & ~test, test, pop


def recall_at_k(scores: np.ndarray, train: np.ndarray, test: np.ndarray, k: int):
    s = np.where(train, -np.inf, scores)
    top = np.argsort(-s, axis=1)[:, :k]
    hit = np.take_along_axis(test, top, axis=1).sum(axis=1)
    return float(np.mean(hit / test.sum(axis=1))), top


def example_4_implicit_and_popularity_bias() -> None:
    train, test, pop = implicit_data()
    n_u, n_i = train.shape
    k = 10
    popularity = np.tile(train.sum(axis=0).astype(float), (n_u, 1))
    Xf = train.astype(float)
    norms = np.sqrt(Xf.sum(axis=0)) + 1e-9
    S = (Xf.T @ Xf) / norms[:, None] / norms[None, :]
    np.fill_diagonal(S, 0)
    item_knn = Xf @ S
    rec_pop, top_pop = recall_at_k(popularity, train, test, k)
    rec_knn, top_knn = recall_at_k(item_knn, train, test, k)
    head = np.argsort(-pop)[: n_i // 10]
    head_share_knn = float(np.isin(top_knn, head).mean())
    coverage_pop = len(np.unique(top_pop)) / n_i
    coverage_knn = len(np.unique(top_knn)) / n_i
    print(f"ex4 recall@10 popularity={rec_pop:.3f} item-knn={rec_knn:.3f}")
    print(f"ex4 coverage popularity={coverage_pop:.3f} item-knn={coverage_knn:.3f}")
    head_share_clicks = float(test[:, head].sum() / test.sum())
    print(f"ex4 share of item-knn recs from top-10% items={head_share_knn:.2f}")
    print(f"ex4 share of held-out clicks on top-10% items={head_share_clicks:.2f}")
    assert round(rec_pop, 3) == 0.170 and round(rec_knn, 3) == 0.344
    assert len(np.unique(top_pop)) == 17
    assert round(coverage_pop, 3) == 0.034 and round(coverage_knn, 3) == 0.452
    assert round(head_share_knn, 2) == 0.48
    assert round(head_share_clicks, 2) == 0.38
    assert head_share_knn > head_share_clicks, "recommender over-serves the head"


if __name__ == "__main__":
    example_1_user_knn_by_hand()
    example_2_als_matrix_factorization()
    example_3_ranking_metrics()
    example_4_implicit_and_popularity_bias()
