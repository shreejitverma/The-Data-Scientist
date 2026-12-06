"""Numbers quoted in 04-Naive-Bayes.md.

Run from this folder: python naive_bayes.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linprog
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB

SPAM = ["win money now", "win prize money", "claim prize now"]
HAM = ["meeting at noon", "project meeting now", "lunch at noon"]
QUERY = "win meeting now"


def example_1_by_hand() -> None:
    """Multinomial NB with Laplace smoothing on a six-document corpus, by hand and by sklearn."""
    vocab = sorted({w for d in SPAM + HAM for w in d.split()})
    V = len(vocab)

    def word_probs(docs: list[str]) -> dict[str, float]:
        words = [w for d in docs for w in d.split()]
        return {w: (words.count(w) + 1) / (len(words) + V) for w in vocab}

    p_spam, p_ham = word_probs(SPAM), word_probs(HAM)
    q = QUERY.split()
    log_s = np.log(0.5) + sum(np.log(p_spam[w]) for w in q)
    log_h = np.log(0.5) + sum(np.log(p_ham[w]) for w in q)
    post_spam = 1 / (1 + np.exp(log_h - log_s))
    print(f"ex1 vocabulary size V={V}; each class has 9 tokens, denominator 9 + {V} = {9 + V}")
    for w in q:
        print(f"ex1 P({w}|spam)={p_spam[w]:.4f}  P({w}|ham)={p_ham[w]:.4f}")
    print(f"ex1 P(spam | '{QUERY}') = {post_spam:.3f}")

    cv = CountVectorizer()
    X = cv.fit_transform(SPAM + HAM)
    y = np.array([1, 1, 1, 0, 0, 0])
    sk = MultinomialNB(alpha=1.0).fit(X, y).predict_proba(cv.transform([QUERY]))[0, 1]
    unsmoothed = (
        MultinomialNB(alpha=1e-10, force_alpha=True)
        .fit(X, y)
        .predict_proba(cv.transform([QUERY]))[0, 1]
    )
    print(f"ex1 sklearn alpha=1: {sk:.3f}; alpha=1e-10 (no smoothing): {unsmoothed:.3f}")
    counts = {
        c: Counter(w for d in docs for w in d.split()) for c, docs in (("spam", SPAM), ("ham", HAM))
    }
    zeros = {c: [w for w in q if counts[c][w] == 0] for c in counts}
    rest = {c: int(np.prod([counts[c][w] for w in q if counts[c][w] > 0])) for c in counts}
    print(f"ex1 zero-count query words: {zeros}; product of the other counts: {rest}")
    assert V == 10 and len(cv.vocabulary_) == V
    assert np.isclose(p_spam["win"], 3 / 19) and np.isclose(p_ham["win"], 1 / 19)
    assert np.isclose(p_spam["meeting"], 1 / 19) and np.isclose(p_ham["meeting"], 3 / 19)
    assert np.isclose(p_spam["now"], 3 / 19) and np.isclose(p_ham["now"], 2 / 19)
    assert np.isclose(post_spam, 9 / 15) and np.isclose(sk, post_spam)
    assert round(unsmoothed, 3) == 0.667
    assert zeros == {"spam": ["meeting"], "ham": ["win"]} and rest == {"spam": 4, "ham": 2}
    assert np.isclose(unsmoothed, rest["spam"] / (rest["spam"] + rest["ham"]))


def example_2_double_counting(n: int = 4000) -> None:
    """Duplicate one informative feature m times: ranking survives, probabilities do not."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2 * n)
    x = rng.normal(size=2 * n) + (2 * y - 1) * 0.75
    rows, decisions, priors = [], {}, set()
    for m in (1, 3, 10):
        X = np.repeat(x[:, None], m, axis=1)
        nb = GaussianNB().fit(X[:n], y[:n])
        p = nb.predict_proba(X[n:])[:, 1]
        decisions[m] = p > 0.5
        priors.add(tuple(round(float(v), 3) for v in nb.class_prior_))
        rows.append(
            (m, accuracy_score(y[n:], p > 0.5), roc_auc_score(y[n:], p), log_loss(y[n:], p))
        )
    lr = LogisticRegression().fit(np.repeat(x[:n, None], 10, axis=1), y[:n])
    p_lr = lr.predict_proba(np.repeat(x[n:, None], 10, axis=1))[:, 1]
    ll_lr = log_loss(y[n:], p_lr)
    for m, acc, auc, ll in rows:
        print(f"ex2 copies={m:2d} NB accuracy={acc:.3f} auc={auc:.3f} log loss={ll:.3f}")
    print(f"ex2 logistic regression on 10 copies: log loss={ll_lr:.3f}")
    acc, auc, ll = np.array([r[1:] for r in rows]).T
    assert np.allclose(acc, 0.775, rtol=0, atol=0.01) and np.allclose(auc, 0.863, rtol=0, atol=0.01)
    assert np.allclose(ll, [0.464, 0.666, 1.873], rtol=0, atol=0.001) and 3.8 < ll[2] / ll[0] < 4.2
    assert abs(ll_lr - 0.463) < 0.001
    flips = [int((decisions[m] != decisions[1]).sum()) for m in (3, 10)]
    print(f"ex2 priors={priors} decisions flipped vs one copy: m=3 {flips[0]}, m=10 {flips[1]}")
    assert priors == {(0.493, 0.507)} and abs(flips[0] - 25) <= 3 and abs(flips[1] - 26) <= 3


def corpus(n: int, seed: int, priors=(0.7, 0.15, 0.1, 0.05), V: int = 2000):
    """Bag-of-words documents: each class boosts 40 of its own words fivefold over a shared base."""
    gen = np.random.default_rng(123)  # fixed class-conditional word distributions
    base = gen.dirichlet(np.full(V, 0.5))
    dists = []
    for _ in priors:
        w = base.copy()
        w[gen.choice(V, 40, replace=False)] *= 5
        dists.append(w / w.sum())
    rng = np.random.default_rng(seed)
    y = rng.choice(len(priors), n, p=priors)
    lengths = rng.poisson(40, n) + 5
    X = np.vstack([rng.multinomial(lengths[i], dists[y[i]]) for i in range(n)])
    return X, y


def example_3_text_variants() -> None:
    """Multinomial, complement and Bernoulli NB against logistic regression on imbalanced text."""
    X_tr, y_tr = corpus(2000, seed=1)
    X_te, y_te = corpus(5000, seed=2)
    models = {
        "multinomial": MultinomialNB(),
        "complement": ComplementNB(),
        "bernoulli": BernoulliNB(),
        "logistic": LogisticRegression(C=0.1, max_iter=2000),
    }
    res = {}
    for name, m in models.items():
        pred = m.fit(X_tr, y_tr).predict(X_te)
        res[name] = (accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro"))
        print(f"ex3 {name:11s} accuracy={res[name][0]:.3f} macro-F1={res[name][1]:.3f}")
    acc, f1 = np.array([res[k] for k in models]).T
    assert np.allclose(f1, [0.656, 0.774, 0.553, 0.764], rtol=0, atol=0.01)
    assert np.allclose(acc, [0.843, 0.878, 0.816, 0.876], rtol=0, atol=0.01)
    assert abs(res["complement"][1] - res["multinomial"][1] - 0.12) < 0.02


def gaussian_data(n: int, seed: int, rho: float, p: int = 20):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    cov = np.full((p, p), rho) + np.eye(p) * (1 - rho)
    X = rng.normal(size=(n, p)) @ np.linalg.cholesky(cov).T
    return X + np.outer(2 * y - 1, np.linspace(0.05, 0.4, p)), y


def separable(X: np.ndarray, y: np.ndarray) -> bool:
    """LP feasibility: some (w, b) has s_i (w.x_i + b) >= 1 for every row."""
    s = 2 * y - 1
    A = -s[:, None] * np.column_stack([X, np.ones(len(y))])
    k = X.shape[1] + 1
    res = linprog(np.zeros(k), A_ub=A, b_ub=-np.ones(len(y)), bounds=[(None, None)] * k)
    assert res.status in (0, 2)
    return res.status == 0


def example_4_learning_curves(reps: int = 20) -> None:
    """Ng and Jordan: NB converges faster; with dependent features LR has the lower asymptote."""
    table = {}
    for rho in (0.0, 0.5):
        X_te, y_te = gaussian_data(20_000, seed=99, rho=rho)
        for n in (50, 200, 1000, 5000):
            acc = np.zeros(2)
            for s in range(reps):
                X, y = gaussian_data(n, seed=s, rho=rho)
                acc[0] += accuracy_score(y_te, GaussianNB().fit(X, y).predict(X_te))
                lr = LogisticRegression(C=100.0, max_iter=5000).fit(X, y)
                acc[1] += accuracy_score(y_te, lr.predict(X_te))
            table[(rho, n)] = acc / reps
            print(f"ex4 rho={rho} n={n:5d} NB={table[(rho, n)][0]:.3f} LR={table[(rho, n)][1]:.3f}")
    X_te, y_te = gaussian_data(20_000, seed=99, rho=0.0)
    lr_c1 = np.mean(
        [
            accuracy_score(
                y_te,
                LogisticRegression(C=1.0).fit(*gaussian_data(50, seed=s, rho=0.0)).predict(X_te),
            )
            for s in range(reps)
        ]
    )
    print(f"ex4 rho=0.0 n=   50 LR with C=1: {lr_c1:.3f}")
    n_sep = {
        rho: sum(separable(*gaussian_data(50, seed=s, rho=rho)) for s in range(reps))
        for rho in (0.0, 0.5)
    }
    print(f"ex4 separable 50-row samples of {reps}: {n_sep}")
    assert n_sep == {0.0: 20, 0.5: 17}
    ref = {
        (0.0, 50): [0.782, 0.750],
        (0.0, 200): [0.848, 0.841],
        (0.0, 1000): [0.865, 0.863],
        (0.0, 5000): [0.868, 0.868],
        (0.5, 50): [0.644, 0.649],
        (0.5, 200): [0.645, 0.744],
        (0.5, 1000): [0.646, 0.767],
        (0.5, 5000): [0.647, 0.772],
    }
    assert all(np.allclose(table[k], v, rtol=0, atol=0.01) for k, v in ref.items())
    assert table[(0.0, 50)][0] > table[(0.0, 50)][1] + 0.02
    assert abs(lr_c1 - 0.782) < 0.01 and abs(lr_c1 - table[(0.0, 50)][0]) < 0.01
    assert abs(table[(0.0, 5000)][0] - table[(0.0, 5000)][1]) < 0.005


if __name__ == "__main__":
    example_1_by_hand()
    example_2_double_counting()
    example_3_text_variants()
    example_4_learning_curves()
