"""Numbers quoted in 08-LLMs-for-Data-Scientists.md.

Run from this folder: python llms_for_data_scientists.py

No LLM is called. An "LLM labeler" is simulated with a stated error profile so that every
statistical procedure (agreement, confidence intervals, prevalence correction, training on
noisy labels) can be checked against the known truth. The procedures are exactly the ones you
would run on real LLM output.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline


def example_1_kappa() -> None:
    """Agreement between an LLM and a human on 200 items with 10 percent positives."""
    # Confusion counts: rows human (pos, neg), columns LLM (pos, neg).
    a, b, c, d = 12, 8, 6, 174
    n = a + b + c + d
    p_o = (a + d) / n
    p_human_pos, p_llm_pos = (a + b) / n, (a + c) / n
    p_e = p_human_pos * p_llm_pos + (1 - p_human_pos) * (1 - p_llm_pos)
    kappa = (p_o - p_e) / (1 - p_e)
    human = np.r_[np.ones(a + b), np.zeros(c + d)]
    llm = np.r_[np.ones(a), np.zeros(b), np.ones(c), np.zeros(d)]
    always_neg = cohen_kappa_score(human, np.zeros(n))
    print(f"ex1 observed agreement={p_o:.3f} chance agreement={p_e:.3f} kappa={kappa:.3f}")
    print(f"ex1 always-negative labeler: agreement={(c + d) / n:.3f} kappa={always_neg:.3f}")
    assert n == 200 and round(p_o, 3) == 0.930 and round(p_e, 3) == 0.828
    assert round(kappa, 3) == 0.593 and np.isclose(kappa, cohen_kappa_score(human, llm))
    assert (c + d) / n == 0.9 and always_neg == 0.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def example_2_accuracy_ci() -> None:
    """How precisely does a gold sample pin down the labeler's accuracy?"""
    for k, n in [(88, 100), (264, 300), (880, 1000)]:
        lo, hi = wilson(k, n)
        print(f"ex2 {k}/{n} correct: accuracy={k / n:.2f} 95% Wilson CI=({lo:.3f}, {hi:.3f})")
    lo, hi = wilson(88, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.802, 0.930)
    assert tuple(round(x, 3) for x in wilson(264, 300)) == (0.838, 0.912)
    lo3, hi3 = wilson(880, 1000)
    assert (round(lo3, 3), round(hi3, 3), round(hi3 - lo3, 3)) == (0.858, 0.899, 0.040)
    # Comparing two prompts on the same 300 items: McNemar on the discordant pairs.
    only_a, only_b = 31, 15
    p = stats.binomtest(only_b, only_a + only_b, 0.5).pvalue
    print(f"ex2 McNemar exact: A right only={only_a}, B right only={only_b}, p={p:.3f}")
    assert round(p, 3) == 0.026


def example_3_prevalence() -> None:
    """Counting LLM labels biases prevalence; correct with sensitivity and specificity."""
    rng = np.random.default_rng(0)
    n, prevalence, sens, spec = 50_000, 0.10, 0.85, 0.95
    truth = rng.random(n) < prevalence
    llm = np.where(truth, rng.random(n) < sens, rng.random(n) > spec)
    # Estimate sensitivity and specificity on a gold sample of 1,000 items.
    gold = rng.choice(n, size=1000, replace=False)
    t, p = truth[gold], llm[gold]
    sens_hat, spec_hat = p[t].mean(), (~p[~t]).mean()
    raw = llm.mean()
    corrected = (raw + spec_hat - 1) / (sens_hat + spec_hat - 1)  # Rogan-Gladen
    print(f"ex3 true prevalence={truth.mean():.4f} raw LLM rate={raw:.4f}")
    print(f"ex3 gold sample sens={sens_hat:.3f} spec={spec_hat:.3f} corrected={corrected:.4f}")
    # Uncertainty of the correction comes mostly from the small gold sample: bootstrap it.
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(gold), len(gold))
        tb, pb = t[i], p[i]
        se, sp = pb[tb].mean(), (~pb[~tb]).mean()
        boot.append((raw + sp - 1) / (se + sp - 1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"ex3 bootstrap 95% interval for corrected prevalence=({lo:.3f}, {hi:.3f})")
    print(f"ex3 raw rate overstates prevalence by {raw / truth.mean() - 1:.2f}")
    assert round(truth.mean(), 4) == 0.1019 and round(raw, 4) == 0.1307
    assert round(raw / truth.mean() - 1, 2) == 0.28
    assert round(sens_hat, 3) == 0.804 and round(spec_hat, 3) == 0.942
    assert round(corrected, 4) == 0.0970 and lo < truth.mean() < hi
    assert (round(lo, 3), round(hi, 3)) == (0.077, 0.118)


POS = ["good", "great", "fun", "moving", "clever", "sharp"]
NEG = ["bad", "dull", "awful", "boring", "clumsy", "flat"]


def reviews(n: int, seed: int):
    """Two-phrase reviews; label is the sign of summed polarity, negation flips a phrase."""
    rng = np.random.default_rng(seed)
    docs, y, hard = [], [], []
    while len(docs) < n:
        score, parts, n_neg = 0, [], 0
        for _ in range(2):
            pol = 1 if rng.random() < 0.5 else -1
            negated = rng.random() < 0.3
            n_neg += negated
            word = rng.choice(POS if pol > 0 else NEG)
            parts += ["the", "film", "was"] + (["not"] if negated else []) + [word]
            score += -pol if negated else pol
        if score == 0:
            continue
        docs.append(" ".join(parts))
        y.append(int(score > 0))
        hard.append(n_neg > 0)
    return docs, np.array(y), np.array(hard)


def example_4_training_on_llm_labels() -> None:
    """Random label noise washes out; systematic noise is learned."""
    docs, y, hard = reviews(6000, seed=1)
    te_docs, te_y, te_hard = reviews(3000, seed=2)
    rng = np.random.default_rng(3)
    # Systematic: the labeler gets every review with a negation wrong half the time.
    sys_flip = hard & (rng.random(len(y)) < 0.5)
    rate = sys_flip.mean()
    rand_flip = rng.random(len(y)) < rate  # random noise at the same overall rate
    variants = {
        "gold labels, n=500": (docs[:500], y[:500]),
        "gold labels, n=6000": (docs, y),
        "LLM random noise, n=6000": (docs, np.where(rand_flip, 1 - y, y)),
        "LLM systematic noise, n=6000": (docs, np.where(sys_flip, 1 - y, y)),
    }
    acc = {}
    for name, (d, lab) in variants.items():
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10, max_iter=2000)
        )
        pred = model.fit(d, lab).predict(te_docs)
        acc[name] = (pred == te_y).mean()
        acc_hard = (pred == te_y)[te_hard].mean()
        print(f"ex4 {name:30s} test acc={acc[name]:.3f} on reviews with negation={acc_hard:.3f}")
        acc[name + " hard"] = acc_hard
    print(f"ex4 label error rate of both noisy variants={rate:.3f}")
    print(f"ex4 share of reviews containing a negation={hard.mean():.3f}")
    assert round(rate, 3) == 0.260 and round(hard.mean(), 3) == 0.511
    for name in ("gold labels, n=500", "gold labels, n=6000", "LLM random noise, n=6000"):
        assert acc[name] > 0.99 and acc[name + " hard"] > 0.99, (name, acc[name])
    assert abs(acc["LLM systematic noise, n=6000"] - 0.91) < 0.02
    assert abs(acc["LLM systematic noise, n=6000 hard"] - 0.82) < 0.02


def example_5_cost() -> None:
    """Back-of-envelope cost with assumed prices (replace with your provider's current ones)."""
    docs, tok_in, tok_out = 200_000, 600, 30
    price_in, price_out = 1.00, 5.00  # assumed dollars per million tokens, for illustration
    llm = docs * (tok_in * price_in + tok_out * price_out) / 1e6
    gold_labels, cost_per_label = 2_000, 0.50  # assumed human labeling cost
    print(f"ex5 LLM labeling {docs:,} docs: ${llm:,.0f}")
    print(f"ex5 human gold set of {gold_labels:,}: ${gold_labels * cost_per_label:,.0f}")
    assert llm == 150.0 and gold_labels * cost_per_label == 1000.0


if __name__ == "__main__":
    example_1_kappa()
    example_2_accuracy_ci()
    example_3_prevalence()
    example_4_training_on_llm_labels()
    example_5_cost()
