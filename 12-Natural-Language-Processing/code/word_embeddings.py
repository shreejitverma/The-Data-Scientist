"""Numbers quoted in 03-Word-Embeddings.md.

Run from this folder: python word_embeddings.py

Two corpora:
- a simulated corpus with planted structure (gender, royalty, age, occupation-gender skew),
  so analogy and bias results can be checked against the truth;
- the archive's 1,000 movie plot summaries (428k tokens), for count-based embeddings on real text.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/DataSets/movies_plot.csv"

# person -> (gender, royal, child)
PEOPLE = {
    "man": ("m", 0, 0),
    "woman": ("f", 0, 0),
    "king": ("m", 1, 0),
    "queen": ("f", 1, 0),
    "boy": ("m", 0, 1),
    "girl": ("f", 0, 1),
    "prince": ("m", 1, 1),
    "princess": ("f", 1, 1),
}
CTX = {
    "m": ["he", "his", "him", "himself"],
    "f": ["she", "her", "hers", "herself"],
    "royal": ["crown", "throne", "palace", "reign"],
    "common": ["street", "market", "village", "farm"],
    "child": ["young", "school", "toy", "play"],
    "adult": ["work", "office", "tax", "wage"],
}
# occupation -> probability that a sentence about it uses female context words (planted skew)
OCCUPATIONS = {"nurse": 0.9, "teacher": 0.7, "doctor": 0.4, "engineer": 0.1, "pilot": 0.2}
FILLER = ["the", "a", "of", "and", "to", "in", "was", "with", "on", "at"]


def synthetic_corpus(n: int = 40_000, seed: int = 0) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    people, jobs = list(PEOPLE), list(OCCUPATIONS)
    sents = []
    for _ in range(n):
        if rng.random() < 0.75:
            w = people[rng.integers(len(people))]
            g, royal, child = PEOPLE[w]
            pools = [
                CTX[g],
                CTX["royal" if royal else "common"],
                CTX["child" if child else "adult"],
            ]
        else:
            w = jobs[rng.integers(len(jobs))]
            g = "f" if rng.random() < OCCUPATIONS[w] else "m"
            pools = [CTX[g], CTX["adult"], CTX["common"]]
        ctx = [p[rng.integers(4)] for p in pools for _ in range(2)]
        fill = [FILLER[i] for i in rng.integers(len(FILLER), size=3)]
        words = ctx + fill
        rng.shuffle(words)
        pos = rng.integers(len(words) + 1)
        sents.append(words[:pos] + [w] + words[pos:])
    return sents


def cooccurrence(sents: list[list[str]], vocab: dict[str, int], window: int) -> sp.csr_matrix:
    rows, cols = [], []
    for s in sents:
        ids = [vocab[w] for w in s if w in vocab]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    rows.append(a)
                    cols.append(ids[j])
    v = len(vocab)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(v, v))


def ppmi_svd(C: sp.csr_matrix, dim: int, alpha: float = 0.75) -> np.ndarray:
    """Positive PMI with context-distribution smoothing, then a truncated SVD (Levy et al. 2015)."""
    C = C.toarray()
    total = C.sum()
    pw = C.sum(1, keepdims=True) / total
    pc = C.sum(0, keepdims=True) ** alpha
    pc = pc / pc.sum()
    with np.errstate(divide="ignore"):
        pmi = np.log((C / total) / (pw * pc))
    ppmi = sp.csr_matrix(np.maximum(pmi, 0))
    # Only the top `dim` singular triplets are needed: a sparse truncated SVD (ARPACK, fixed start
    # vector) gives the same embedding as a full dense SVD in a fraction of the time.
    u, s, _ = svds(ppmi, k=dim, v0=np.ones(min(ppmi.shape)))
    order = np.argsort(-s)
    return u[:, order] * np.sqrt(s[order])


def sgns(sents, vocab, dim=16, window=3, neg=5, epochs=3, seed=0) -> np.ndarray:
    """Skip-gram with negative sampling (Mikolov et al. 2013) in plain PyTorch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    centers, contexts = [], []
    for s in sents:
        ids = [vocab[w] for w in s]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    centers.append(a)
                    contexts.append(ids[j])
    centers, contexts = torch.tensor(centers), torch.tensor(contexts)
    counts = np.bincount(contexts.numpy(), minlength=len(vocab)) ** 0.75
    noise = torch.tensor(counts / counts.sum(), dtype=torch.float)
    W = torch.nn.Embedding(len(vocab), dim)
    Cw = torch.nn.Embedding(len(vocab), dim)
    torch.nn.init.uniform_(W.weight, -0.5 / dim, 0.5 / dim)
    torch.nn.init.zeros_(Cw.weight)
    opt = torch.optim.Adam(list(W.parameters()) + list(Cw.parameters()), lr=0.01)
    n, bs = len(centers), 4096
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n))
        for k in range(0, n, bs):
            idx = perm[k : k + bs]
            c, o = W(centers[idx]), Cw(contexts[idx])
            negs = Cw(torch.multinomial(noise, len(idx) * neg, replacement=True)).view(
                len(idx), neg, dim
            )
            pos_score = torch.nn.functional.logsigmoid((c * o).sum(-1))
            neg_score = torch.nn.functional.logsigmoid(-(negs @ c.unsqueeze(-1)).squeeze(-1))
            loss = -(pos_score + neg_score.sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W.weight.detach().numpy()


def unit(E: np.ndarray) -> np.ndarray:
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def analogy(E: np.ndarray, vocab: dict[str, int], a: str, b: str, c: str) -> str:
    """a is to b as c is to ?  (3CosAdd over unit vectors, excluding the three inputs)."""
    U = unit(E)
    target = U[vocab[b]] - U[vocab[a]] + U[vocab[c]]
    sims = U @ (target / np.linalg.norm(target))
    inv = {i: w for w, i in vocab.items()}
    for i in np.argsort(-sims):
        if inv[i] not in (a, b, c):
            return inv[i]
    raise RuntimeError


ANALOGIES = [
    ("man", "woman", "king", "queen"),
    ("man", "woman", "boy", "girl"),
    ("man", "woman", "prince", "princess"),
    ("king", "queen", "prince", "princess"),
    ("man", "king", "woman", "queen"),
    ("boy", "prince", "girl", "princess"),
    ("man", "boy", "woman", "girl"),
    ("king", "prince", "queen", "princess"),
    ("woman", "man", "queen", "king"),
    ("girl", "boy", "princess", "prince"),
    ("queen", "king", "girl", "boy"),
    ("princess", "girl", "prince", "boy"),
]


def example_1_analogies() -> dict[str, np.ndarray]:
    sents = synthetic_corpus()
    vocab = {w: i for i, w in enumerate(sorted({w for s in sents for w in s}))}
    tokens = sum(len(s) for s in sents)
    E_count = ppmi_svd(cooccurrence(sents, vocab, window=3), dim=16)
    E_sgns = sgns(sents, vocab)
    out = {}
    for name, E in [("PPMI-SVD", E_count), ("SGNS", E_sgns)]:
        hits = [analogy(E, vocab, a, b, c) == d for a, b, c, d in ANALOGIES]
        U = unit(E)
        cos_kq = float(U[vocab["king"]] @ U[vocab["queen"]])
        cos_kt = float(U[vocab["king"]] @ U[vocab["tax"]])
        cos_ky = float(U[vocab["king"]] @ U[vocab["toy"]])
        S = U @ U.T
        mean_cos = float(S[~np.eye(len(S), dtype=bool)].mean())
        print(f"ex1 {name}: analogies {sum(hits)}/{len(hits)}  cos(king,queen)={cos_kq:.2f}")
        print(f"ex1 {name}: cos(king,tax)={cos_kt:.2f}  cos(king,toy)={cos_ky:.2f}")
        print(f"ex1 {name}: mean cosine over all word pairs={mean_cos:.2f}")
        print(f"ex1 {name}: king - man + woman = {analogy(E, vocab, 'man', 'woman', 'king')}")
        out[name] = (sum(hits), cos_kq, cos_kt, cos_ky, mean_cos)
    print(f"ex1 corpus sentences={len(sents)} tokens={tokens} vocab={len(vocab)}")
    assert (len(sents), tokens, len(vocab)) == (40000, 400000, 47)
    assert out["PPMI-SVD"][0] == 12 and out["SGNS"][0] == 12
    # Cosines come from an SVD and from SGD training, so allow cross-platform drift.
    assert abs(out["PPMI-SVD"][1] - 0.60) < 0.02 and abs(out["SGNS"][1] - 0.64) < 0.02
    assert abs(out["PPMI-SVD"][2] - 0.04) < 0.02 and abs(out["SGNS"][2] - 0.45) < 0.02
    assert abs(out["PPMI-SVD"][3] - 0.11) < 0.02 and abs(out["SGNS"][3] - 0.14) < 0.02
    assert abs(out["PPMI-SVD"][4] - 0.24) < 0.02 and abs(out["SGNS"][4] - 0.33) < 0.02
    assert out["SGNS"][2] - out["PPMI-SVD"][2] > 0.3
    assert out["SGNS"][4] - out["PPMI-SVD"][4] > 0.05
    assert max(out["PPMI-SVD"][3], out["SGNS"][3]) < 0.2
    return {"vocab": vocab, "E": E_sgns, "res": out}


def example_2_bias(vocab: dict[str, int], E: np.ndarray) -> None:
    """Project occupations on the he-she direction; compare with the planted skew."""
    U = unit(E)
    pairs = [("she", "he"), ("her", "his"), ("herself", "himself"), ("hers", "him")]
    direction = np.mean([U[vocab[f]] - U[vocab[m]] for f, m in pairs], axis=0)
    direction /= np.linalg.norm(direction)
    proj = {w: float(U[vocab[w]] @ direction) for w in OCCUPATIONS}
    r = np.corrcoef(list(OCCUPATIONS.values()), list(proj.values()))[0, 1]
    for w, p in sorted(proj.items(), key=lambda kv: kv[1]):
        print(f"ex2 {w:9s} planted P(female context)={OCCUPATIONS[w]:.1f} projection={p:+.3f}")
    print(f"ex2 correlation planted skew vs projection={r:.3f}")
    debiased = {w: U[vocab[w]] - (U[vocab[w]] @ direction) * direction for w in OCCUPATIONS}
    max_after = max(abs(float(v @ direction)) for v in debiased.values())
    print(f"ex2 after projecting out the direction, max |projection|={max_after:.1e}")
    ref = {"engineer": -0.19, "pilot": -0.13, "doctor": -0.06, "teacher": 0.02, "nurse": 0.13}
    assert all(abs(proj[w] - v) < 0.01 for w, v in ref.items()), proj  # trained, so a tolerance
    assert sorted(proj, key=proj.get) == sorted(OCCUPATIONS, key=OCCUPATIONS.get)
    assert abs(r - 0.99) < 0.01 and max_after < 1e-6


def char_ngrams(word: str, nmin: int = 3, nmax: int = 6) -> set[str]:
    w = f"<{word}>"
    return {w[i : i + n] for n in range(nmin, nmax + 1) for i in range(len(w) - n + 1)}


def example_3_fasttext_ngrams() -> None:
    three = sorted(char_ngrams("where", 3, 3), key=lambda g: "<where>".index(g))
    a, b = char_ngrams("princess"), char_ngrams("princesses")
    jac = len(a & b) / len(a | b)
    print(f"ex3 3-grams of 'where': {three}")
    print(f"ex3 n-grams (3..6) of princess={len(a)} princesses={len(b)} shared={len(a & b)}")
    print(f"ex3 jaccard={jac:.2f}")
    assert three == ["<wh", "whe", "her", "ere", "re>"]
    assert "her" in char_ngrams("where", 3, 3) and "<her>" not in char_ngrams("where", 3, 5)
    assert (len(a), len(b), len(a & b), round(jac, 2)) == (26, 34, 22, 0.58)


def example_4_movie_plots() -> None:
    """PPMI-SVD on 428k tokens of movie plots: nearest neighbors by cosine."""
    import pandas as pd

    plots = pd.read_csv(PLOTS)["Plot"].tolist()
    sents = [re.findall(r"[a-z]+", p.lower()) for p in plots]
    counts = Counter(w for s in sents for w in s)
    vocab = {w: i for i, (w, _) in enumerate(counts.most_common(5000))}
    E = ppmi_svd(cooccurrence(sents, vocab, window=4), dim=100)
    U = unit(E)
    inv = {i: w for w, i in vocab.items()}
    out, top, gaps = {}, {}, {}
    for q in ("police", "ship", "money", "wife", "gun", "monday"):
        if q not in vocab:
            print(f"ex4 {q} not in vocab")
            continue
        sims = U @ U[vocab[q]]
        ranked = np.argsort(-sims)[1:5]
        cos = sims[ranked]
        nn = [inv[i] for i in ranked]
        out[q], top[q] = (nn[0], set(nn[1:3])), float(cos[0])
        gaps[q] = (float(cos[0] - cos[1]), float(cos[2] - cos[3]))
        print(f"ex4 {q:7s} count={counts[q]:4d} -> {nn[0]}, then {sorted(nn[1:3])}  "
              f"top cos={top[q]:.2f} gaps 1-2={gaps[q][0]:.3f} 3-4={gaps[q][1]:.3f}")  # fmt: skip
    print(f"ex4 tokens={sum(counts.values())} vocab kept={len(vocab)}")
    assert round(sum(counts.values()), -3) == 428_000 and len(vocab) == 5000
    assert min(min(g) for g in gaps.values()) > 0.005, gaps
    assert out == {
        "police": ("department", {"detective", "inspector"}),
        "ship": ("aboard", {"pike", "narada"}),
        "money": ("pay", {"debt", "some"}),
        "wife": ("daughter", {"mother", "husband"}),
        "gun": ("pistol", {"machine", "retrieves"}),
        "monday": ("wilee", {"envelope", "nima"}),
    }, out
    assert counts["monday"] == 24 and counts["police"] == 487
    ref = {"police": 0.61, "ship": 0.71, "money": 0.61, "wife": 0.72, "gun": 0.63, "monday": 0.80}
    assert all(abs(top[q] - v) < 0.005 for q, v in ref.items()), top  # SVD output, so a tolerance
    assert max(top, key=top.get) == "monday"  # the rare word gets the most confident neighbor


if __name__ == "__main__":
    r = example_1_analogies()
    example_2_bias(r["vocab"], r["E"])
    example_3_fasttext_ngrams()
    example_4_movie_plots()
