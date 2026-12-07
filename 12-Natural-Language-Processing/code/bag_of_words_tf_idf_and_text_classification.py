"""Numbers quoted in 02-Bag-of-Words-TF-IDF-and-Text-Classification.md.

Run from this folder: python bag_of_words_tf_idf_and_text_classification.py

The review corpus is simulated so the ground truth is known: each review holds one to three
opinion phrases, a phrase can be negated ("not good"), the label is the sign of the summed
polarity, and filler words are drawn from the word frequencies of the archive's movie plots.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/DataSets/movies_plot.csv"

POS = ["good", "great", "excellent", "funny", "moving", "clever", "gripping", "charming"]
NEG = ["bad", "dull", "awful", "boring", "weak", "clumsy", "tedious", "forgettable"]
ASPECTS = ["plot", "acting", "script", "ending", "soundtrack", "pacing", "cast", "dialogue"]


def filler_sampler(seed: int):
    import pandas as pd

    text = " ".join(pd.read_csv(PLOTS)["Plot"]).lower()
    counts = Counter(re.findall(r"[a-z]+", text))
    for w in POS + NEG + ["not", "never"]:
        counts.pop(w, None)  # keep the sentiment words under the simulation's control
    vocab = np.array(list(counts))
    p = np.array(list(counts.values()), dtype=float)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    return lambda k: list(rng.choice(vocab, size=k, p=p))


def reviews(n: int = 6000, seed: int = 0, label_noise: float = 0.05):
    rng = np.random.default_rng(seed)
    filler = filler_sampler(seed + 1)
    docs, y = [], []
    while len(docs) < n:
        score, parts = 0, []
        for _ in range(rng.integers(1, 4)):
            polarity = 1 if rng.random() < 0.5 else -1
            word = rng.choice(POS if polarity > 0 else NEG)
            negated = rng.random() < 0.3
            phrase = ["the", rng.choice(ASPECTS), "was"] + (["not"] if negated else []) + [word]
            score += -polarity if negated else polarity
            parts += filler(int(rng.integers(3, 12))) + phrase
        if score == 0:
            continue
        label = int(score > 0)
        if rng.random() < label_noise:
            label = 1 - label
        docs.append(" ".join(parts))
        y.append(label)
    return docs, np.array(y)


def example_1_tfidf_by_hand() -> None:
    """TF-IDF with scikit-learn's defaults: raw counts, smoothed idf, then L2 normalization."""
    docs = ["the cat sat", "the cat ate the fish", "a dog ate"]
    vec = TfidfVectorizer()
    X = vec.fit_transform(docs).toarray()
    vocab = vec.get_feature_names_out().tolist()
    n = len(docs)
    df = {w: sum(w in d.split() for d in docs) for w in vocab}
    idf = {w: np.log((1 + n) / (1 + df[w])) + 1 for w in vocab}
    tf = Counter("the cat ate the fish".split())
    raw = np.array([tf[w] * idf[w] for w in vocab])
    by_hand = raw / np.linalg.norm(raw)
    print(f"ex1 vocab={vocab}")
    print(f"ex1 idf(the)={idf['the']:.3f} idf(fish)={idf['fish']:.3f}")
    print(f"ex1 doc2 raw tf-idf the={tf['the'] * idf['the']:.3f} fish={idf['fish']:.3f}")
    print(f"ex1 doc2 normalized: {dict(zip(vocab, by_hand.round(3).tolist(), strict=True))}")
    assert vocab == [
        "ate",
        "cat",
        "dog",
        "fish",
        "sat",
        "the",
    ]  # "a" dropped: default token_pattern
    assert round(idf["the"], 3) == 1.288 and round(idf["fish"], 3) == 1.693
    assert np.allclose(by_hand, X[1])
    assert round(by_hand[vocab.index("the")], 3) == 0.719
    assert round(by_hand[vocab.index("fish")], 3) == 0.473
    assert round(tf["the"] * idf["the"], 3) == 2.575
    assert [round(by_hand[vocab.index(w)], 3) for w in ("ate", "cat")] == [0.36, 0.36]


def example_2_models() -> None:
    """Five standard text classifiers on the same split."""
    docs, y = reviews()
    d_tr, d_te, y_tr, y_te = train_test_split(docs, y, test_size=2000, random_state=0, stratify=y)
    models = {
        "NB counts 1-gram": make_pipeline(CountVectorizer(), MultinomialNB()),
        "LR counts 1-gram": make_pipeline(CountVectorizer(), LogisticRegression(max_iter=2000)),
        "LR tfidf 1-gram": make_pipeline(
            TfidfVectorizer(), LogisticRegression(C=10, max_iter=2000)
        ),
        "LR tfidf 1-2gram": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=10, max_iter=2000)
        ),
        "SVM tfidf 1-2gram": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2), LinearSVC(C=1.0)
        ),
    }
    acc, f1 = {}, {}
    for name, m in models.items():
        pred = m.fit(d_tr, y_tr).predict(d_te)
        acc[name] = accuracy_score(y_te, pred)
        f1[name] = f1_score(y_te, pred, average="macro")
        print(f"ex2 {name:18s} acc={acc[name]:.3f} macroF1={f1[name]:.3f}")
    print(f"ex2 n_train={len(d_tr)} n_test={len(d_te)} positive rate={y.mean():.3f}")

    lr = models["LR tfidf 1-2gram"]
    names = lr[0].get_feature_names_out()
    coef = lr[1].coef_[0]
    order = np.argsort(coef)
    print(f"ex2 most negative features: {names[order[:6]].tolist()}")
    print(f"ex2 most positive features: {names[order[::-1][:6]].tolist()}")
    neg6, pos6 = names[order[:6]].tolist(), names[order[::-1][:6]].tolist()
    c = dict(zip(names, coef, strict=True))
    print(f"ex2 coef good={c['good']:.2f} 'not good'={c['not good']:.2f} not={c['not']:.2f}")

    X = lr[0].transform(d_tr)
    dense_mb = X.shape[0] * X.shape[1] * 8 / 1e6
    sparse_mb = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6
    print(f"ex2 X shape={X.shape} nnz={X.nnz} density={X.nnz / np.prod(X.shape):.5f}")
    print(f"ex2 memory dense={dense_mb:.0f} MB sparse CSR={sparse_mb:.2f} MB")
    big_docs, big_vocab, terms_per_doc = 100_000, 200_000, 400
    big_cells = big_docs * big_vocab
    big_dense_gb = big_cells * 8 / 1e9
    big_zero_pct = 100 * (1 - terms_per_doc / big_vocab)
    print(f"ex2 {big_docs} docs x {big_vocab} terms: cells={big_cells:.0e}")
    print(f"ex2 dense float64={big_dense_gb:.0f} GB")
    print(f"ex2 zero cells at {terms_per_doc} terms per document={big_zero_pct:.1f}%")

    ref = {
        "NB counts 1-gram": (0.58, 0.58),
        "LR counts 1-gram": (0.62, 0.61),
        "LR tfidf 1-gram": (0.60, 0.60),
        "LR tfidf 1-2gram": (0.93, 0.93),
        "SVM tfidf 1-2gram": (0.93, 0.93),
    }
    for name, (a, f) in ref.items():
        assert abs(acc[name] - a) < 0.02 and abs(f1[name] - f) < 0.02, (name, acc[name], f1[name])
    unigram = [acc[k] for k in ref if "1-gram" in k]
    bigram = [acc["LR tfidf 1-2gram"], acc["SVM tfidf 1-2gram"]]
    assert min(bigram) > max(unigram) + 0.25
    assert abs(c["good"] - 1.8) < 0.1 and abs(c["not"] - 0.1) < 0.1
    assert abs(c["not good"] + 10.7) < 0.2
    assert all(" " in w and abs(c[w]) > 10 for w in neg6 + pos6), (neg6, pos6)
    assert {"was bad", "not good"} <= set(neg6) and {"was funny", "not bad"} <= set(pos6)
    assert X.shape == (4000, 8641) and X.nnz == 111827
    assert round(100 * X.nnz / np.prod(X.shape), 2) == 0.32
    assert (len(d_tr), len(d_te), y.mean()) == (4000, 2000, 0.5)
    assert round(dense_mb) == 277 and round(sparse_mb, 2) == 1.36
    assert big_cells == 2 * 10**10 and big_dense_gb == 160
    assert round(big_zero_pct, 1) == 99.8


def example_3_learning_curve() -> None:
    """Naive Bayes reaches its plateau with less data; logistic regression overtakes it."""
    docs, y = reviews()
    d_tr, d_te, y_tr, y_te = train_test_split(docs, y, test_size=2000, random_state=0, stratify=y)
    rows = []
    for n in (50, 200, 1000, 4000):
        nb = make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB())
        lr = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10, max_iter=2000)
        )
        a_nb = accuracy_score(y_te, nb.fit(d_tr[:n], y_tr[:n]).predict(d_te))
        a_lr = accuracy_score(y_te, lr.fit(d_tr[:n], y_tr[:n]).predict(d_te))
        rows.append((n, a_nb, a_lr))
        print(f"ex3 n={n:5d} NB 1-2gram acc={a_nb:.3f} LR tfidf 1-2gram acc={a_lr:.3f}")
    ref = {50: (0.53, 0.55), 200: (0.70, 0.78), 1000: (0.79, 0.90), 4000: (0.81, 0.93)}
    for n, a_nb, a_lr in rows:
        assert abs(a_nb - ref[n][0]) < 0.02 and abs(a_lr - ref[n][1]) < 0.02, (n, a_nb, a_lr)
        if n >= 200:
            assert a_lr > a_nb + 0.05


def example_4_hashing() -> None:
    """The hashing trick: fixed memory, no vocabulary to store, but collisions."""
    docs, _ = reviews(n=2000)
    vocab = CountVectorizer().fit(docs).get_feature_names_out()
    shared, formula = {}, {}
    for bits in (10, 14, 18):
        hv = HashingVectorizer(n_features=2**bits, alternate_sign=False, norm=None)
        cols = hv.transform(vocab).indices  # one column per vocabulary word
        load = Counter(cols.tolist())
        shared[bits] = sum(load[c] > 1 for c in cols) / len(vocab)
        expected = 1 - (1 - 2.0**-bits) ** (len(vocab) - 1)
        formula[bits] = round(expected, 3)
        print(f"ex4 2^{bits} columns: share of {len(vocab)} words colliding={shared[bits]:.3f}")
        print(f"ex4 2^{bits} columns: uniform-hash expectation={expected:.3f}")
    assert len(vocab) == 6499
    assert round(shared[10], 3) == 0.998 and round(shared[14], 3) == 0.319
    assert round(shared[18], 3) == 0.023
    assert formula == {10: 0.998, 14: 0.327, 18: 0.024}


if __name__ == "__main__":
    example_1_tfidf_by_hand()
    example_2_models()
    example_3_learning_curve()
    example_4_hashing()
