"""Numbers quoted in 02-Information-Theory-for-ML.md.

Run from this folder: python information_theory_for_ml.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import entropy as scipy_entropy
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import log_loss, mutual_info_score
from sklearn.tree import DecisionTreeClassifier


def H(p, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(base))


def cross_entropy(p, q, base: float = 2.0) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float(-(p[m] * np.log(q[m])).sum() / np.log(base))


def kl(p, q, base: float = 2.0) -> float:
    return cross_entropy(p, q, base) - H(p, base)


def example_1_entropy() -> None:
    vals = {
        "fair coin": H([0.5, 0.5]),
        "coin p=0.9": H([0.9, 0.1]),
        "fair die": H([1 / 6] * 6),
        "loaded die": H([0.5] + [0.1] * 5),
    }
    print("ex1 entropy in bits:", {k: round(v, 4) for k, v in vals.items()})
    assert vals["fair coin"] == 1.0
    assert round(vals["coin p=0.9"], 4) == 0.469
    assert round(vals["fair die"], 4) == 2.585
    assert round(vals["loaded die"], 4) == 2.161
    assert np.isclose(H([0.9, 0.1]), scipy_entropy([0.9, 0.1], base=2))


def example_2_cross_entropy_and_kl() -> None:
    p = [0.8, 0.15, 0.05]
    q = [1 / 3, 1 / 3, 1 / 3]
    hp, hpq, klpq, klqp = H(p), cross_entropy(p, q), kl(p, q), kl(q, p)
    print(f"ex2 H(p)={hp:.4f} H(p,q)={hpq:.4f} KL(p||q)={klpq:.4f} KL(q||p)={klqp:.4f} bits")
    assert round(hp, 4) == 0.8842 and round(hpq, 4) == 1.585
    assert np.isclose(hpq, hp + klpq)
    assert round(klpq, 4) == 0.7008 and round(klqp, 4) == 0.8753
    assert np.isclose(klpq, scipy_entropy(p, q, base=2))
    # A model that assigns zero probability to something that happens pays infinite loss.
    assert kl([0.5, 0.5], [1.0, 0.0]) == float("inf")


def example_3_log_loss_baselines() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(100_000) < 0.05).astype(int)
    pi = y.mean()
    base_rate_loss = log_loss(y, np.full(len(y), pi))
    half_loss = log_loss(y, np.full(len(y), 0.5))
    h_nats = H([pi, 1 - pi], base=np.e)
    print(f"ex3 positive rate={pi:.4f} log loss of constant base rate={base_rate_loss:.4f}")
    print(f"ex3 entropy of base rate (nats)={h_nats:.4f} log loss of constant 0.5={half_loss:.4f}")
    assert np.isclose(base_rate_loss, h_nats)
    assert round(pi, 4) == 0.05 and round(base_rate_loss, 4) == 0.1985
    assert round(H([0.05, 0.95], base=np.e), 4) == 0.1985
    assert round(half_loss, 4) == round(np.log(2), 4) == 0.6931


def example_4_why_not_mse() -> None:
    """Gradient with respect to the logit for a confidently wrong prediction (y=1, z=-6)."""
    z, y = -6.0, 1.0
    p = 1 / (1 + np.exp(-z))
    g_ce = p - y
    g_mse = 2 * (p - y) * p * (1 - p)
    print(f"ex4 p={p:.5f} dCE/dz={g_ce:.4f} dMSE/dz={g_mse:.5f} ratio={g_ce / g_mse:.0f}")
    assert round(p, 5) == 0.00247
    assert round(g_ce, 4) == -0.9975 and round(g_mse, 5) == -0.00492
    assert round(g_ce / g_mse) == 203


def example_5_mutual_information() -> None:
    # Contingency table: rows = device (mobile, desktop), columns = converted (no, yes).
    counts = np.array([[700, 50], [150, 100]])
    pxy = counts / counts.sum()
    px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
    mi = float(np.sum(pxy * np.log2(pxy / (px * py))))
    labels_x = np.repeat([0, 0, 1, 1], counts.ravel())
    labels_y = np.repeat([0, 1, 0, 1], counts.ravel())
    mi_sk = mutual_info_score(labels_x, labels_y) / np.log(2)
    hy = H(py.ravel())
    print(f"ex5 MI(device; converted)={mi:.4f} bits, H(converted)={hy:.4f} bits")
    assert np.isclose(mi, mi_sk)
    assert round(mi, 4) == 0.1021 and round(mi / hy, 3) == 0.167 and round(hy, 4) == 0.6098

    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, 2000)
    yq = x**2 + 0.05 * rng.normal(size=2000)
    r = np.corrcoef(x, yq)[0, 1]
    mi_est = mutual_info_regression(x[:, None], yq, random_state=0)[0]
    print(f"ex5 y = x^2: Pearson r={r:.3f} estimated MI={mi_est:.3f} nats")
    assert round(r, 3) == 0.019 and round(mi_est, 1) == 1.6


def example_6_information_gain() -> None:
    parent = H([0.5, 0.5])  # 10 positives, 10 negatives
    left, right = H([0.8, 0.2]), H([0.2, 0.8])  # (8+,2-) and (2+,8-)
    ig = parent - 0.5 * left - 0.5 * right
    print(f"ex6 parent H={parent:.3f} child H={left:.4f} information gain={ig:.4f} bits")
    assert round(left, 4) == 0.7219 and round(ig, 4) == 0.2781

    X = np.r_[np.zeros(10), np.ones(10)][:, None]
    y = np.r_[np.ones(8), np.zeros(2), np.ones(2), np.zeros(8)]
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=1).fit(X, y)
    imp = tree.tree_.impurity
    sk_gain = imp[0] - 0.5 * imp[1] - 0.5 * imp[2]
    print(f"ex6 sklearn node entropies={np.round(imp, 4).tolist()} gain={sk_gain:.4f}")
    assert np.isclose(sk_gain, ig)  # sklearn's entropy criterion is in bits
    assert np.round(imp, 4).tolist() == [1.0, 0.7219, 0.7219]


def example_7_perplexity() -> None:
    train = (
        "the cat sat on the mat . the dog sat on the log . the cat saw the dog . "
        "a dog sat on a mat . the cat sat on a log ."
    ).split()
    test = "the dog sat on the mat . a cat sat on the log .".split()
    vocab = sorted(set(train) | set(test))
    v = len(vocab)
    uni = Counter(train)
    bi = Counter(zip(train[:-1], train[1:], strict=True))
    starts = Counter(train[:-1])

    def p_uni(w: str) -> float:
        return (uni[w] + 1) / (len(train) + v)

    def p_bi(prev: str, w: str) -> float:
        return (bi[(prev, w)] + 1) / (starts[prev] + v)

    ce_uni = -np.mean([np.log(p_uni(w)) for w in test])
    ce_bi = -np.mean([np.log(p_bi(a, b)) for a, b in zip(test[:-1], test[1:], strict=True)])
    ppl_uniform, ppl_uni, ppl_bi = v, np.exp(ce_uni), np.exp(ce_bi)
    print(f"ex7 vocab={v} perplexity uniform={ppl_uniform}", end=" ")
    print(f"unigram={ppl_uni:.2f} bigram={ppl_bi:.2f}")
    assert v == 10 and len(train) == 34 and len(test) == 14
    assert all(np.isclose(sum(p_bi(a, w) for w in vocab), 1.0) for a in vocab)
    assert round(ppl_uni, 2) == 8.75 and round(ppl_bi, 2) == 5.18
    assert np.isclose(2 ** (ce_bi / np.log(2)), ppl_bi)  # same number in bits or nats


if __name__ == "__main__":
    example_1_entropy()
    example_2_cross_entropy_and_kl()
    example_3_log_loss_baselines()
    example_4_why_not_mse()
    example_5_mutual_information()
    example_6_information_gain()
    example_7_perplexity()
