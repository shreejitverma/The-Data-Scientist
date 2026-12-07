"""Numbers quoted in 03-Graph-Analytics-and-Network-Science.md.

Run from this folder: python graph_analytics_and_network_science.py
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score, roc_auc_score


def pagerank_power(G: nx.DiGraph, alpha: float = 0.85, tol: float = 1e-12):
    """PageRank by power iteration; dangling nodes spread their mass uniformly."""
    nodes = list(G.nodes)
    n = len(nodes)
    A = nx.to_numpy_array(G, nodelist=nodes)
    out = A.sum(axis=1)
    P = np.where(out[:, None] > 0, A / np.where(out[:, None] > 0, out[:, None], 1), 1 / n)
    r = np.full(n, 1 / n)
    for it in range(1000):
        new = alpha * r @ P + (1 - alpha) / n
        if np.abs(new - r).sum() < tol:
            return dict(zip(nodes, new, strict=True)), it + 1
        r = new
    raise RuntimeError("did not converge")


def example_1_pagerank_by_hand() -> None:
    """Four pages: A->B, A->C, B->C, C->A, D->C. D has no in-links."""
    G = nx.DiGraph([("A", "B"), ("A", "C"), ("B", "C"), ("C", "A"), ("D", "C")])
    pr, iters = pagerank_power(G)
    ref = nx.pagerank(G, alpha=0.85, tol=1e-12)
    print("ex1 pagerank " + " ".join(f"{k}={v:.3f}" for k, v in sorted(pr.items())))
    print(f"ex1 power iterations={iters} in-degree C={G.in_degree('C')}")
    assert all(abs(pr[k] - ref[k]) < 1e-8 for k in pr)
    assert abs(iters - 56) <= 2
    assert [round(pr[k], 3) for k in "ABCD"] == [0.373, 0.196, 0.394, 0.038]
    assert round(pr["D"], 4) == round(0.15 / 4, 4), "no in-links: only the teleport mass"
    assert pr["A"] > pr["B"], "one in-link from the top page beats one from a weaker page"


def karate() -> nx.Graph:
    """Zachary's karate club, unweighted (networkx 3 adds interaction-count weights)."""
    G = nx.karate_club_graph()
    for _, _, d in G.edges(data=True):
        d.pop("weight", None)
    return G


def example_2_karate_centrality() -> None:
    G = karate()
    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G)
    pr = nx.pagerank(G)
    clo = nx.closeness_centrality(G)

    def top(c: dict, k: int = 3) -> list[int]:
        return sorted(c, key=c.get, reverse=True)[:k]

    print(f"ex2 n={G.number_of_nodes()} m={G.number_of_edges()} density={nx.density(G):.3f}")
    print(f"ex2 top degree={top(deg)} betweenness={top(btw)} pagerank={top(pr)}")
    print(f"ex2 top closeness={top(clo)}")
    print(f"ex2 node 33: degree={G.degree(33)} betweenness={btw[33]:.3f} pagerank={pr[33]:.3f}")
    print(f"ex2 node 0: degree={G.degree(0)} betweenness={btw[0]:.3f} pagerank={pr[0]:.3f}")
    btw_rank = sorted(btw, key=btw.get, reverse=True).index(31) + 1
    deg_rank = sorted(G, key=G.degree, reverse=True).index(31) + 1
    print(f"ex2 node 31: degree={G.degree(31)} (rank {deg_rank}) betweenness={btw[31]:.3f}")
    print(f"ex2 node 31 betweenness rank={btw_rank}")
    print(f"ex2 clustering={nx.average_clustering(G):.3f} diameter={nx.diameter(G)}")
    assert (G.number_of_nodes(), G.number_of_edges()) == (34, 78)
    assert round(nx.density(G), 3) == 0.139
    assert top(deg) == [33, 0, 32] and top(btw) == [0, 33, 32] and top(pr) == [33, 0, 32]
    assert G.degree(33) == 17 and G.degree(0) == 16
    assert round(btw[0], 3) == 0.438 and round(btw[33], 3) == 0.304
    assert round(pr[33], 3) == 0.101 and round(pr[0], 3) == 0.097
    assert G.degree(31) == 6 and round(btw[31], 3) == 0.138 and btw_rank == 5
    degrees = [d for _, d in G.degree]
    assert sum(d > 6 for d in degrees) == 5 and sum(d == 6 for d in degrees) > 1, "tied for sixth"
    assert top(clo) == [0, 2, 33]
    assert round(nx.average_clustering(G), 3) == 0.571 and nx.diameter(G) == 5


def example_3_communities() -> None:
    G = karate()
    truth = [0 if G.nodes[v]["club"] == "Mr. Hi" else 1 for v in G]
    louvain = nx.community.louvain_communities(G, seed=0)
    greedy = nx.community.greedy_modularity_communities(G)
    split = [{v for v in G if truth[v] == 0}, {v for v in G if truth[v] == 1}]

    def labels(parts) -> list[int]:
        lab = {v: k for k, part in enumerate(parts) for v in part}
        return [lab[v] for v in G]

    q_l = nx.community.modularity(G, louvain)
    q_g = nx.community.modularity(G, greedy)
    q_t = nx.community.modularity(G, split)
    ari_l = adjusted_rand_score(truth, labels(louvain))
    two = nx.community.kernighan_lin_bisection(G, seed=0)
    ari_kl = adjusted_rand_score(truth, labels(two))
    print(f"ex3 louvain k={len(louvain)} Q={q_l:.3f} ARI vs real split={ari_l:.3f}")
    print(f"ex3 greedy k={len(greedy)} Q={q_g:.3f}; real 2-way split Q={q_t:.3f}")
    print(f"ex3 kernighan-lin bisection ARI={ari_kl:.3f}")
    assert len(louvain) == 4 and round(q_l, 3) == 0.420
    assert len(greedy) == 3 and round(q_g, 3) == 0.381
    assert round(q_t, 3) == 0.358
    assert round(ari_l, 3) == 0.465 and round(ari_kl, 3) == 0.772
    assert q_l > q_t, "the real social split is not the modularity optimum"
    mixed = sum(len({truth[v] for v in part}) > 1 for part in louvain)
    print(f"ex3 louvain groups mixing both factions: {mixed}")
    assert mixed == 1


def example_4_link_prediction() -> None:
    """Hide 10 percent of edges of a clustered random graph, score them against non-edges."""
    rng = np.random.default_rng(0)
    G = nx.powerlaw_cluster_graph(1000, 4, 0.5, seed=0)
    edges = list(G.edges)
    hidden_idx = rng.choice(len(edges), size=len(edges) // 10, replace=False)
    hidden = [edges[k] for k in hidden_idx]
    G_train = G.copy()
    G_train.remove_edges_from(hidden)
    negatives = set()
    nodes = np.array(G.nodes)
    while len(negatives) < len(hidden):
        u, v = rng.choice(nodes, 2, replace=False)
        if not G.has_edge(u, v):
            negatives.add((int(min(u, v)), int(max(u, v))))
    pairs = hidden + sorted(negatives)
    y = np.r_[np.ones(len(hidden)), np.zeros(len(negatives))]
    cn = [len(list(nx.common_neighbors(G_train, u, v))) for u, v in pairs]
    scores = {
        "common neighbors": cn,
        "jaccard": [s for _, _, s in nx.jaccard_coefficient(G_train, pairs)],
        "adamic-adar": [s for _, _, s in nx.adamic_adar_index(G_train, pairs)],
        "preferential attachment": [s for _, _, s in nx.preferential_attachment(G_train, pairs)],
    }
    aucs = {k: roc_auc_score(y, v) for k, v in scores.items()}
    zero_cn = float(np.mean(np.array(cn)[y == 1] == 0))
    print(f"ex4 n={G.number_of_nodes()} m={G.number_of_edges()} hidden={len(hidden)}")
    print("ex4 AUC " + " ".join(f"{k}={v:.3f}" for k, v in aucs.items()))
    print(f"ex4 share of hidden edges with zero common neighbors={zero_cn:.2f}")
    assert (G.number_of_nodes(), G.number_of_edges(), len(hidden)) == (1000, 3977, 397)
    assert {k: round(v, 3) for k, v in aucs.items()} == {
        "common neighbors": 0.798,
        "jaccard": 0.786,
        "adamic-adar": 0.806,
        "preferential attachment": 0.701,
    }
    assert round(zero_cn, 2) == 0.32


if __name__ == "__main__":
    example_1_pagerank_by_hand()
    example_2_karate_centrality()
    example_3_communities()
    example_4_link_prediction()
