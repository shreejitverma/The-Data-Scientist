"""Numbers quoted in 04-Naive-Bayes.md.

Run from this folder: python naive_bayes.py
"""

from __future__ import annotations

import numpy as np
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
    assert V == 10 and len(cv.vocabulary_) == V
    assert np.isclose(p_spam["win"], 3 / 19) and np.isclose(p_ham["win"], 1 / 19)
    assert np.isclose(p_spam["meeting"], 1 / 19) and np.isclose(p_ham["meeting"], 3 / 19)
    assert np.isclose(p_spam["now"], 3 / 19) and np.isclose(p_ham["now"], 2 / 19)
    assert np.isclose(post_spam, 9 / 15) and np.isclose(sk, post_spam)
    assert round(unsmoothed, 3) == 0.667


def example_2_double_counting(n: int = 4000) -> None:
    """Duplicate one informative feature m times: ranking survives, probabilities do not."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2 * n)
    x = rng.normal(size=2 * n) + (2 * y - 1) * 0.75
    rows = []
    for m in (1, 3, 10):
        X = np.repeat(x[:, None], m, axis=1)
        nb = GaussianNB().fit(X[:n], y[:n])
        p = nb.predict_proba(X[n:])[:, 1]
        rows.append(
            (m, accuracy_score(y[n:], p > 0.5), roc_auc_score(y[n:], p), log_loss(y[n:], p))
        )
    lr = LogisticRegression().fit(np.repeat(x[:n, None], 10, axis=1), y[:n])
    p_lr = lr.predict_proba(np.repeat(x[n:, None], 10, axis=1))[:, 1]
    ll_lr = log_loss(y[n:], p_lr)
    for m, acc, auc, ll in rows:
        print(f"ex2 copies={m:2d} NB accuracy={acc:.3f} auc={auc:.3f} log loss={ll:.3f}")
    print(f"ex2 logistic regression on 10 copies: log loss={ll_lr:.3f}")
    assert {round(r[1], 2) for r in rows} == {0.78} and {round(r[2], 3) for r in rows} == {0.863}
    assert [round(r[3], 3) for r in rows] == [0.464, 0.666, 1.873]
    assert round(ll_lr, 3) == 0.463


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
    assert [round(res[k][1], 3) for k in models] == [0.656, 0.774, 0.553, 0.764]
    assert [round(res[k][0], 3) for k in models] == [0.843, 0.878, 0.816, 0.876]


def gaussian_data(n: int, seed: int, rho: float, p: int = 20):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    cov = np.full((p, p), rho) + np.eye(p) * (1 - rho)
    X = rng.normal(size=(n, p)) @ np.linalg.cholesky(cov).T
    return X + np.outer(2 * y - 1, np.linspace(0.05, 0.4, p)), y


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
                lr = LogisticRegression(C=np.inf, max_iter=5000).fit(X, y)
                acc[1] += accuracy_score(y_te, lr.predict(X_te))
            table[(rho, n)] = np.round(acc / reps, 3)
            print(f"ex4 rho={rho} n={n:5d} NB={table[(rho, n)][0]:.3f} LR={table[(rho, n)][1]:.3f}")
    assert list(table[(0.0, 50)]) == [0.782, 0.747]
    assert list(table[(0.0, 5000)]) == [0.868, 0.868]
    assert list(table[(0.5, 50)]) == [0.644, 0.648]
    assert list(table[(0.5, 5000)]) == [0.647, 0.772]


if __name__ == "__main__":
    example_1_by_hand()
    example_2_double_counting()
    example_3_text_variants()
    example_4_learning_curves()
