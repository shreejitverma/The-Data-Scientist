"""Numbers quoted in 04-Topic-Modeling.md.

Run from this folder: python topic_modeling.py

Two corpora:
- documents sampled from the LDA generative model with known topics, to measure recovery;
- the archive's 1,000 movie plot summaries, to interpret topics and score their coherence.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/DataSets/movies_plot.csv"


def lda_corpus(n_docs=1500, k=5, v=400, doc_len=80, alpha=0.1, eta=0.05, seed=0):
    """Sample documents from the LDA generative story."""
    rng = np.random.default_rng(seed)
    beta = rng.dirichlet(np.full(v, eta), size=k)  # topic-word distributions
    theta = rng.dirichlet(np.full(k, alpha), size=n_docs)  # document-topic proportions
    X = np.zeros((n_docs, v), dtype=int)
    for d in range(n_docs):
        z = rng.choice(k, size=doc_len, p=theta[d])  # a topic for every token
        for t in range(k):
            m = int((z == t).sum())
            if m:
                X[d] += rng.multinomial(m, beta[t])
    return X, beta, theta


def match(true: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian matching of estimated to true topics by cosine similarity."""
    a = true / np.linalg.norm(true, axis=1, keepdims=True)
    b = est / np.linalg.norm(est, axis=1, keepdims=True)
    sim = a @ b.T
    r, c = linear_sum_assignment(-sim)
    return c, sim[r, c]


def example_1_recovery() -> None:
    X, beta, theta = lda_corpus()
    lda = LatentDirichletAllocation(n_components=5, learning_method="batch", random_state=0)
    doc_topic = lda.fit_transform(X)
    topic_word = lda.components_ / lda.components_.sum(1, keepdims=True)
    perm, cos = match(beta, topic_word)
    acc = (perm[theta.argmax(1)] == doc_topic.argmax(1)).mean()
    print(f"ex1 LDA matched topic cosines={np.round(cos, 3).tolist()} mean={cos.mean():.3f}")
    print(f"ex1 LDA dominant-topic agreement={acc:.3f}")

    nmf = NMF(n_components=5, init="nndsvda", random_state=0, max_iter=500)
    W = nmf.fit_transform(X.astype(float))
    perm_n, cos_n = match(beta, nmf.components_)
    acc_n = (perm_n[theta.argmax(1)] == W.argmax(1)).mean()
    print(f"ex1 NMF matched topic cosines={np.round(cos_n, 3).tolist()} mean={cos_n.mean():.3f}")
    print(f"ex1 NMF dominant-topic agreement={acc_n:.3f}")
    assert cos.mean() > 0.99 and cos_n.mean() > 0.99
    assert abs(acc - 0.97) < 0.02 and abs(acc_n - 0.90) < 0.02 and acc > acc_n + 0.03


def plots_matrix():
    import pandas as pd

    plots = pd.read_csv(PLOTS)["Plot"].tolist()
    # Drop proper nouns: keep words written in lower case at least 80 percent of the time.
    raw = Counter(re.findall(r"[A-Za-z]+", " ".join(plots)))
    lower = Counter()
    for w, c in raw.items():
        lower[w.lower()] += c if w.islower() else 0
    total = Counter()
    for w, c in raw.items():
        total[w.lower()] += c
    keep = {w for w in total if lower[w] / total[w] >= 0.8 and len(w) > 2}
    keep -= set(ENGLISH_STOP_WORDS)
    vec = CountVectorizer(min_df=10, max_df=0.5, token_pattern=r"[a-z]{3,}")
    docs = [" ".join(w for w in re.findall(r"[a-z]+", p.lower()) if w in keep) for p in plots]
    X = vec.fit_transform(docs)
    return docs, X, vec.get_feature_names_out()


def npmi_coherence(top: list[int], Xb) -> float:
    """Mean NPMI over pairs of top words, from document co-occurrence (Bouma 2009)."""
    vals = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            pa, pb = Xb[:, a].mean(), Xb[:, b].mean()
            pab = (Xb[:, a] & Xb[:, b]).mean()
            if pab == 0:
                vals.append(-1.0)
                continue
            pmi = np.log(pab / (pa * pb))
            vals.append(pmi / -np.log(pab))
    return float(np.mean(vals))


def example_2_movie_topics() -> None:
    docs, X, vocab = plots_matrix()
    Xb = (X > 0).toarray()
    print(f"ex2 docs={X.shape[0]} vocab={X.shape[1]} nnz={X.nnz}")
    tf = TfidfVectorizer(vocabulary=vocab, token_pattern=r"[a-z]{3,}").fit_transform(docs)
    res, per_topic, nmf_top, gaps = {}, {}, [], []
    for name, model, M in [
        ("NMF", NMF(n_components=8, init="nndsvda", random_state=0, max_iter=800), tf),
        (
            "LDA",
            LatentDirichletAllocation(n_components=8, learning_method="batch", random_state=0),
            X,
        ),
    ]:
        model.fit(M)
        cohs = []
        for t, row in enumerate(model.components_):
            top = np.argsort(-row)[:10].tolist()
            cohs.append(npmi_coherence(top, Xb))
            if name == "NMF":
                w = np.sort(row)[::-1]
                nmf_top.append(vocab[top].tolist())
                gaps.append((float(w[2] - w[3]), float(w[7] - w[10]), float(w[0] / w[1])))
            print(f"ex2 {name} topic {t} npmi={cohs[-1]:+.3f}: {' '.join(vocab[top[:8]])}")
        res[name] = float(np.mean(cohs))
        per_topic[name] = sorted(cohs, reverse=True)
        if name == "NMF":
            nmf_coh = {frozenset(t[:3]): c for t, c in zip(nmf_top, cohs, strict=True)}
        print(f"ex2 {name} mean NPMI={res[name]:.3f}")

    by_k = {}
    for k in (4, 8, 16, 32):
        m = NMF(n_components=k, init="nndsvda", random_state=0, max_iter=800).fit(tf)
        c = np.mean([npmi_coherence(np.argsort(-r)[:10].tolist(), Xb) for r in m.components_])
        print(f"ex2 NMF k={k:2d} mean NPMI={c:.3f}")
        by_k[k] = float(c)
    assert X.shape == (1000, 2640) and X.nnz == 91663
    nmf_ref = [0.21, 0.20, 0.18, 0.18, 0.16, 0.12, 0.06, 0.05]
    assert np.allclose(per_topic["NMF"], nmf_ref, rtol=0, atol=0.02), per_topic["NMF"]
    assert abs(res["NMF"] - 0.14) < 0.01 and abs(res["LDA"] - 0.15) < 0.01
    assert np.allclose(list(by_k.values()), [0.17, 0.14, 0.13, 0.13], rtol=0, atol=0.01), by_k
    assert by_k[4] > max(by_k[8], by_k[16], by_k[32]) + 0.02
    nmf_words = [
        "school students high student team college teacher game",
        "ship men crew mission group orders attack base",
        "police car man kill murder house killer body",
        "father family son boy mother children daughter life",
        "love tells home husband mother wife woman night",
        "town money horse bank ranch train cattle small",
        "film director life early story plot man studio",
        "gang gold outlaw prison saloon leader men undercover",
    ]
    assert min(g[0] for g in gaps) > 0.01 and min(g[1] for g in gaps) > 0.005, gaps
    by_top3 = {frozenset(t[:3]): t for t in nmf_top}
    for words, ref in zip(map(str.split, nmf_words), nmf_ref, strict=True):
        key = frozenset(words[:3])
        top10 = by_top3[key]
        assert set(words) <= set(top10), (words, top10)
        assert abs(nmf_coh[key] - ref) < 0.02, (words, nmf_coh[key], ref)
    film = next(i for i, t in enumerate(nmf_top) if t[0] == "film")
    assert gaps[film][2] > 5, gaps[film]
    assert frozenset(nmf_top[film][:3]) in sorted(nmf_coh, key=nmf_coh.get)[:2], nmf_coh


if __name__ == "__main__":
    example_1_recovery()
    example_2_movie_topics()
