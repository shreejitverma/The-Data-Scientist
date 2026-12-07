"""Numbers quoted in 07-Sentence-Embeddings-and-Semantic-Search.md.

Run from this folder: python sentence_embeddings_and_semantic_search.py

Retrieval task built from the archive's movie plots: for each plot, one sentence is held out as
the query and the rest of the plot is the document; the only relevant document for a query is
the plot it came from. No pretrained encoder is available offline, so the dense "bi-encoder"
here is LSA (TF-IDF then truncated SVD); the evaluation code is the same for any encoder.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/DataSets/movies_plot.csv"


# ---------------------------------------------------------------- metrics


def dcg(rels: list[float]) -> float:
    return float(sum((2**r - 1) / np.log2(i + 2) for i, r in enumerate(rels)))


def ndcg_at_k(ranked_rels: list[float], all_rels: list[float], k: int) -> float:
    ideal = dcg(sorted(all_rels, reverse=True)[:k])
    return dcg(ranked_rels[:k]) / ideal if ideal > 0 else 0.0


def example_1_metrics_by_hand() -> None:
    ranked = [3, 2, 0, 1, 0]  # graded relevance of the top 5 results
    pool = [3, 2, 0, 1, 0, 2]  # every judged document for the query (one relevant one missed)
    n5 = ndcg_at_k(ranked, pool, 5)
    first_hits = [1, 3, None]  # rank of the first relevant result for three queries
    mrr = np.mean([1 / r if r else 0.0 for r in first_hits])
    relevant, retrieved_top5 = {"a", "b", "c", "d"}, ["a", "x", "b", "y", "z"]
    recall5 = len(relevant & set(retrieved_top5)) / len(relevant)
    print(f"ex1 DCG@5={dcg(ranked):.3f} IDCG@5={dcg(sorted(pool, reverse=True)[:5]):.3f}")
    print(f"ex1 nDCG@5={n5:.3f} MRR={mrr:.3f} recall@5={recall5:.2f}")
    assert round(dcg(ranked), 3) == 9.323 and round(n5, 3) == 0.861
    assert round(mrr, 3) == 0.444 and recall5 == 0.5
    assert round(dcg(sorted(pool, reverse=True)[:5]), 3) == 10.823


# ---------------------------------------------------------------- data and retrievers


def build_task(seed: int = 0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    queries, docs = [], []
    for plot in pd.read_csv(PLOTS)["Plot"]:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", plot) if len(s.split()) >= 8]
        if len(sents) < 4:
            continue
        i = int(rng.integers(len(sents)))
        queries.append(sents[i])
        docs.append(" ".join(sents[:i] + sents[i + 1 :]))
    return queries, docs


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.vec = CountVectorizer(stop_words="english")
        tf = self.vec.fit_transform(docs).tocsc().astype(float)
        n = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        dl = np.asarray(tf.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        tf = tf.tocoo()
        data = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        from scipy.sparse import csr_matrix

        self.W = csr_matrix((data * self.idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, queries):
        q = (self.vec.transform(queries) > 0).astype(float)
        return (q @ self.W.T).toarray()


def ranks_of_truth(S: np.ndarray) -> np.ndarray:
    """1-based rank of the true document (query i's document is document i)."""
    truth = S[np.arange(len(S)), np.arange(len(S))]
    return 1 + (S > truth[:, None]).sum(1)


def summarize(name: str, ranks: np.ndarray) -> dict[str, float]:
    m = {
        "R@1": float((ranks <= 1).mean()),
        "R@10": float((ranks <= 10).mean()),
        "MRR": float((1 / ranks).mean()),
        "nDCG@10": float(np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0).mean()),
    }
    print(f"ex2 {name:22s} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return m


def rrf(*score_mats: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion (Cormack et al. 2009)."""
    out = np.zeros_like(score_mats[0])
    for S in score_mats:
        r = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
        out += 1 / (k + r)
    return out


def example_2_retrieval() -> np.ndarray:
    queries, docs = build_task()
    n = len(queries)
    qlen = np.mean([len(q.split()) for q in queries])
    print(f"ex2 queries={n} documents={n} mean query words={qlen:.1f}")
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(docs)
    D, Q = tfidf.transform(docs), tfidf.transform(queries)
    S_tfidf = (Q @ D.T).toarray()
    S_bm25 = BM25().fit(docs).scores(queries)
    svd = TruncatedSVD(256, random_state=0).fit(D)
    Dd, Qd = normalize(svd.transform(D)), normalize(svd.transform(Q))
    S_lsa = Qd @ Dd.T
    S_hyb = rrf(S_bm25, S_lsa)
    res = {
        "TF-IDF cosine": summarize("TF-IDF cosine", ranks_of_truth(S_tfidf)),
        "BM25": summarize("BM25", ranks_of_truth(S_bm25)),
        "LSA dense (256-d)": summarize("LSA dense (256-d)", ranks_of_truth(S_lsa)),
        "RRF(BM25, LSA)": summarize("RRF(BM25, LSA)", ranks_of_truth(S_hyb)),
    }

    # Rerank the top 50 of the hybrid list with a pairwise scorer that sees query and document
    # together (the role a cross-encoder plays). Trained on the first half of queries.
    half = n // 2
    top = np.argsort(-S_hyb, axis=1)[:, :50]
    qtok = [set(re.findall(r"[a-z]+", q.lower())) for q in queries]
    dtok = [set(re.findall(r"[a-z]+", d.lower())) for d in docs]
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_, strict=True))

    qcap = [set(re.findall(r"\b[A-Z][a-z]+", q)) for q in queries]
    dcap = [set(re.findall(r"\b[A-Z][a-z]+", d)) for d in docs]

    def feats(i, j):
        shared = qtok[i] & dtok[j]
        rare = sum(idf.get(w, 0) for w in shared if idf.get(w, 0) > 4)
        names = len(qcap[i] & dcap[j]) / max(1, len(qcap[i]))  # share of query names in doc
        return [S_bm25[i, j], S_lsa[i, j], S_tfidf[i, j], len(shared), rare, names]

    Xtr, ytr = [], []
    for i in range(half):
        cands = set(top[i].tolist()) | {i}
        for j in cands:
            Xtr.append(feats(i, j))
            ytr.append(int(i == j))
    scorer = LogisticRegression(max_iter=2000, C=1.0).fit(np.array(Xtr), ytr)
    rr_ranks, base_ranks = [], []
    for i in range(half, n):
        cands = top[i]
        s = scorer.decision_function(np.array([feats(i, j) for j in cands]))
        order = cands[np.argsort(-s)]
        hit = np.where(order == i)[0]
        rr_ranks.append(hit[0] + 1 if len(hit) else 10_000)
        hit_b = np.where(cands == i)[0]
        base_ranks.append(hit_b[0] + 1 if len(hit_b) else 10_000)
    res["hybrid, test half"] = summarize("hybrid, test half", np.array(base_ranks))
    res["hybrid + rerank top 50"] = summarize("hybrid + rerank top 50", np.array(rr_ranks))

    # Complementarity: queries that only one retriever ranks first.
    r_bm25, r_lsa = ranks_of_truth(S_bm25), ranks_of_truth(S_lsa)
    only_lsa = float(((r_lsa == 1) & (r_bm25 > 1)).mean())
    only_bm25 = float(((r_bm25 == 1) & (r_lsa > 1)).mean())
    print(f"ex2 top-1 only by LSA={only_lsa:.3f} only by BM25={only_bm25:.3f}")
    assert abs(only_lsa - 0.06) < 0.01 and abs(only_bm25 - 0.04) < 0.01

    r = {k: {m: round(v, 3) for m, v in d.items()} for k, d in res.items()}
    assert n == 863 and round(qlen, 1) == 21.7
    assert r["TF-IDF cosine"] == {"R@1": 0.783, "R@10": 0.893, "MRR": 0.826, "nDCG@10": 0.840}
    assert r["BM25"] == {"R@1": 0.761, "R@10": 0.886, "MRR": 0.807, "nDCG@10": 0.824}
    dense = {
        "LSA dense (256-d)": [0.78, 0.89, 0.82, 0.83],
        "RRF(BM25, LSA)": [0.80, 0.90, 0.83, 0.85],
    }
    for k, ref in dense.items():
        assert np.allclose(list(res[k].values()), ref, rtol=0, atol=0.01), (k, res[k])
    for m in ("R@1", "MRR"):
        assert res["RRF(BM25, LSA)"][m] > max(res["BM25"][m], res["LSA dense (256-d)"][m]) + 0.005
    base, rr = res["hybrid, test half"], res["hybrid + rerank top 50"]
    assert abs(base["MRR"] - 0.80) < 0.01 and abs(base["R@1"] - 0.76) < 0.01
    assert abs(rr["MRR"] - base["MRR"]) < 0.02 and abs(rr["R@1"] - base["R@1"]) < 0.02
    return Dd


def example_3_ivf(Dd: np.ndarray) -> None:
    """Inverted-file ANN: cluster the vectors, search only the nprobe closest clusters."""
    km = KMeans(32, n_init=4, random_state=0).fit(Dd)
    lists = [np.where(km.labels_ == c)[0] for c in range(32)]
    exact = np.argsort(-(Dd @ Dd.T), axis=1)[:, 1:11]
    out = {}
    for nprobe in (1, 2, 4, 8, 32):
        rec, scanned = [], []
        for i, q in enumerate(Dd):
            probe = np.argsort(-(km.cluster_centers_ @ q))[:nprobe]
            cand = np.concatenate([lists[c] for c in probe])
            cand = cand[cand != i]
            got = cand[np.argsort(-(Dd[cand] @ q))[:10]]
            rec.append(len(set(got) & set(exact[i])) / 10)
            scanned.append(len(cand) / (len(Dd) - 1))
        out[nprobe] = (float(np.mean(rec)), float(np.mean(scanned)))
        r, f = out[nprobe]
        print(f"ex3 IVF nprobe={nprobe:2d} recall@10 vs exact={r:.3f} share scanned={f:.3f}")
    ref = {1: (0.22, 0.03), 2: (0.33, 0.07), 4: (0.48, 0.14), 8: (0.66, 0.28), 32: (1.0, 1.0)}
    assert np.allclose([out[k] for k in ref], list(ref.values()), rtol=0, atol=0.03), out


if __name__ == "__main__":
    example_1_metrics_by_hand()
    dense_docs = example_2_retrieval()
    example_3_ivf(dense_docs)
