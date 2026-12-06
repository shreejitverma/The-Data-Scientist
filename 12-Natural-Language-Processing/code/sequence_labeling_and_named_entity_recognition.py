"""Numbers quoted in 05-Sequence-Labeling-and-Named-Entity-Recognition.md.

Run from this folder: python sequence_labeling_and_named_entity_recognition.py

The NER corpus is simulated from templates so the gold entities are known.
Test sentences use a mix of seen and unseen names, and some tokens are ambiguous
("Jordan" and "Paris" are both people and places), as in real data.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


# ---------------------------------------------------------------- BIO encoding and evaluation


def spans_to_bio(n: int, spans: list[tuple[int, int, str]]) -> list[str]:
    """Spans are (start, end_exclusive, type)."""
    tags = ["O"] * n
    for s, e, t in spans:
        tags[s] = f"B-{t}"
        for i in range(s + 1, e):
            tags[i] = f"I-{t}"
    return tags


def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Strict decoding: an entity starts only at B-; a stray I- is ignored."""
    spans, start, typ = set(), None, None
    for i, tag in enumerate([*tags, "O"]):
        if start is not None and tag != f"I-{typ}":
            spans.add((start, i, typ))
            start = None
        if tag.startswith("B-"):
            start, typ = i, tag[2:]
    return spans


def entity_prf(gold: list[list[str]], pred: list[list[str]]) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for g, p in zip(gold, pred, strict=True):
        gs, ps = bio_to_spans(g), bio_to_spans(p)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def token_accuracy(gold, pred) -> float:
    pairs = [(a, b) for g, p in zip(gold, pred, strict=True) for a, b in zip(g, p, strict=True)]
    return sum(a == b for a, b in pairs) / len(pairs)


def example_1_token_vs_entity() -> None:
    toks = "Barack Obama visited the Bank of New York in New York City yesterday".split()
    gold = spans_to_bio(len(toks), [(0, 2, "PER"), (4, 8, "ORG"), (9, 12, "LOC")])
    pred = list(gold)
    pred[7] = "I-LOC"  # Bank of New York: last token gets the wrong type
    pred[11] = "O"  # New York City: boundary cut short
    acc = token_accuracy([gold], [pred])
    p, r, f = entity_prf([gold], [pred])
    print(f"ex1 tokens={len(toks)} gold={gold}")
    print(f"ex1 pred={pred}")
    print(f"ex1 token accuracy={acc:.3f} entity P={p:.3f} R={r:.3f} F1={f:.3f}")
    print(f"ex1 predicted spans={sorted(bio_to_spans(pred))}")
    assert len(toks) == 13 and round(acc, 3) == 0.846
    assert (round(p, 3), round(r, 3), round(f, 3)) == (0.333, 0.333, 0.333)
    assert bio_to_spans(["O", "I-PER", "I-PER"]) == set()  # strict: no B-, no entity


# ---------------------------------------------------------------- simulated corpus

FIRST = ["Maria", "John", "Aisha", "Wei", "Carlos", "Olga", "Ravi", "Emma", "Kenji", "Fatima"]
LAST = ["Garcia", "Smith", "Khan", "Chen", "Silva", "Ivanova", "Patel", "Brown", "Sato", "Ali"]
FIRST_NEW = ["Lucia", "Omar", "Ingrid", "Tunde", "Mei", "Pavel"]
LAST_NEW = ["Novak", "Okafor", "Lindqvist", "Haddad", "Moreau", "Kowalski"]
AMBIG = ["Jordan", "Paris", "Florence"]  # first names that are also places
LOCS = ["London", "Berlin", "Lagos", "Tokyo", "Lima", "New York", "San Diego", "Cape Town"]
LOCS_NEW = ["Oslo", "Nairobi", "Buenos Aires", "Hanoi"]
ORG_HEAD = ["Acme", "Globex", "Initech", "Umbrella", "Stark", "Wayne", "Hooli", "Vandelay"]
ORG_HEAD_NEW = ["Cyberdyne", "Tyrell", "Soylent"]
ORG_TAIL = ["Corp", "Inc", "Labs", "Group", "Bank"]

TEMPLATES = [
    "{PER} joined {ORG} in {LOC} .",
    "{PER} met {PER} at the {ORG} office .",
    "the {ORG} team flew to {LOC} on Monday .",
    "{PER} said {LOC} is lovely in spring .",
    "yesterday {PER} visited {LOC} with {PER} .",
    "shares of {ORG} rose in {LOC} trading .",
    "{LOC} police questioned {PER} about {ORG} .",
    "a spokesperson for {ORG} declined to comment .",
]


def make_sentence(rng, new: bool) -> tuple[list[str], list[str]]:
    def pick(seen, unseen):
        pool = unseen if (new and rng.random() < 0.5) else seen
        return pool[rng.integers(len(pool))]

    def person():
        if rng.random() < 0.15:
            first = AMBIG[rng.integers(len(AMBIG))]
        else:
            first = pick(FIRST, FIRST_NEW)
        return [first] if rng.random() < 0.3 else [first, pick(LAST, LAST_NEW)]

    def place():
        if rng.random() < 0.15:
            return [AMBIG[rng.integers(len(AMBIG))]]
        return pick(LOCS, LOCS_NEW).split()

    def org():
        r = rng.random()
        if r < 0.2:
            return ["Bank", "of", *place()]
        if r < 0.4:
            return [pick(ORG_HEAD, ORG_HEAD_NEW)]
        return [pick(ORG_HEAD, ORG_HEAD_NEW), ORG_TAIL[rng.integers(len(ORG_TAIL))]]

    makers = {"PER": person, "LOC": place, "ORG": org}
    toks, spans = [], []
    for piece in TEMPLATES[rng.integers(len(TEMPLATES))].split():
        if piece.startswith("{"):
            typ = piece[1:4]
            ent = makers[typ]()
            spans.append((len(toks), len(toks) + len(ent), typ))
            toks += ent
        else:
            toks.append(piece)
    return toks, spans_to_bio(len(toks), spans)


def corpus(n: int, seed: int, new: bool, p_lower: float):
    """p_lower: share of sentences typed in all lower case, as in chat or social media text."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        toks, tags = make_sentence(rng, new)
        if rng.random() < p_lower:
            toks = [w.lower() for w in toks]
        out.append((toks, tags))
    return out


# ---------------------------------------------------------------- taggers


def shape(w: str) -> str:
    if w[0].isupper():
        return "<Cap>"
    if w.isdigit():
        return "<num>"
    return "<low>"


class HMM:
    """First-order HMM, supervised MLE with add-one smoothing; rare words map to shape classes."""

    def fit(self, data):
        wc = Counter(w for toks, _ in data for w in toks)
        self.known = {w for w, c in wc.items() if c > 1}
        k = len(TAGS)
        self.ix = {t: i for i, t in enumerate(TAGS)}
        start, trans = np.ones(k), np.ones((k, k))
        emit = defaultdict(lambda: np.ones(k))
        for toks, tags in data:
            ids = [self.ix[t] for t in tags]
            start[ids[0]] += 1
            for a, b in zip(ids, ids[1:], strict=False):
                trans[a, b] += 1
            for w, t in zip(toks, ids, strict=True):
                emit[self._key(w)][t] += 1
        self.log_start = np.log(start / start.sum())
        self.log_trans = np.log(trans / trans.sum(1, keepdims=True))
        totals = sum(emit.values())
        self.log_emit = {w: np.log(v / totals) for w, v in emit.items()}
        self.unk = np.log(np.ones(k) / totals)
        return self

    def _key(self, w: str) -> str:
        return w if w in self.known else shape(w)

    def emissions(self, toks) -> np.ndarray:
        return np.array([self.log_emit.get(self._key(w), self.unk) for w in toks])

    def predict(self, toks) -> list[str]:
        return [TAGS[i] for i in viterbi(self.log_start, self.log_trans, self.emissions(toks))]


def viterbi(log_start, log_trans, log_emit) -> list[int]:
    n, k = log_emit.shape
    score = log_start + log_emit[0]
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        cand = score[:, None] + log_trans  # previous tag x current tag
        back[i] = cand.argmax(0)
        score = cand.max(0) + log_emit[i]
    path = [int(score.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


def token_features(toks, i) -> dict[str, object]:
    w = toks[i]
    f = {
        "w": w.lower(),
        "shape": shape(w),
        "suf3": w[-3:].lower(),
        "first": i == 0,
        "prev": toks[i - 1].lower() if i else "<s>",
        "next": toks[i + 1].lower() if i + 1 < len(toks) else "</s>",
        "prev_shape": shape(toks[i - 1]) if i else "<s>",
        "next_shape": shape(toks[i + 1]) if i + 1 < len(toks) else "</s>",
        "prev2": toks[i - 2].lower() if i > 1 else "<s>",
    }
    return f


def valid_transitions() -> np.ndarray:
    """log 0 for allowed BIO moves, -inf for I-X not preceded by B-X or I-X."""
    k = len(TAGS)
    m = np.zeros((k, k))
    for a, ta in enumerate(TAGS):
        for b, tb in enumerate(TAGS):
            if tb.startswith("I-") and ta[2:] != tb[2:]:
                m[a, b] = -np.inf
    start = np.array([-np.inf if t.startswith("I-") else 0.0 for t in TAGS])
    return start, m


def invalid_count(seqs) -> int:
    bad = 0
    for tags in seqs:
        prev = "O"
        for t in tags:
            if t.startswith("I-") and prev[2:] != t[2:]:
                bad += 1
            prev = t
    return bad


def example_2_taggers() -> None:
    train = corpus(400, seed=1, new=False, p_lower=0.1)
    test = corpus(1000, seed=2, new=True, p_lower=0.3)
    gold = [tags for _, tags in test]
    n_ent = sum(len(bio_to_spans(g)) for g in gold)
    print(f"ex2 train sentences={len(train)} test sentences={len(test)} test entities={n_ent}")

    # Baseline: most frequent tag of each word in training, O for unseen words.
    by_word = defaultdict(Counter)
    for toks, tags in train:
        for w, t in zip(toks, tags, strict=True):
            by_word[w][t] += 1
    base = [
        [by_word[w].most_common(1)[0][0] if w in by_word else "O" for w in toks] for toks, _ in test
    ]

    hmm = HMM().fit(train)
    hmm_pred = [hmm.predict(toks) for toks, _ in test]

    dv = DictVectorizer()
    Xtr = dv.fit_transform([token_features(t, i) for t, _ in train for i in range(len(t))])
    ytr = [tag for _, tags in train for tag in tags]
    clf = LogisticRegression(C=5.0, max_iter=3000).fit(Xtr, ytr)
    order = [list(clf.classes_).index(t) for t in TAGS]
    lr_pred, crf_like = [], []
    start, trans = valid_transitions()
    for toks, _ in test:
        P = clf.predict_proba(dv.transform([token_features(toks, i) for i in range(len(toks))]))
        P = P[:, order]
        lr_pred.append([TAGS[i] for i in P.argmax(1)])
        with np.errstate(divide="ignore"):
            crf_like.append([TAGS[i] for i in viterbi(start, trans, np.log(P))])

    res = {}
    for name, pred in [
        ("most-frequent-tag", base),
        ("HMM + Viterbi", hmm_pred),
        ("LR window features", lr_pred),
        ("LR + constrained Viterbi", crf_like),
    ]:
        p, r, f = entity_prf(gold, pred)
        acc = token_accuracy(gold, pred)
        bad = invalid_count(pred)
        res[name] = (acc, p, r, f, bad)
        print(f"ex2 {name:25s} tokacc={acc:.3f} P={p:.3f} R={r:.3f} F1={f:.3f} invalid={bad}")
    r = {k: tuple(round(x, 3) for x in v[:4]) + (v[4],) for k, v in res.items()}
    assert n_ent == 2401
    assert r["most-frequent-tag"] == (0.788, 0.565, 0.358, 0.438, 432)
    assert r["HMM + Viterbi"] == (0.935, 0.816, 0.820, 0.818, 0)
    lr, crf = res["LR window features"], res["LR + constrained Viterbi"]
    assert np.allclose(lr[:4], [0.97, 0.97, 0.92, 0.94], rtol=0, atol=0.01), lr
    assert abs(lr[4] - 20) < 8 and crf[4] == 0
    assert np.allclose(crf[:4], lr[:4], rtol=0, atol=0.01), crf
    assert np.allclose(crf[:4], [0.97, 0.97, 0.93, 0.95], rtol=0, atol=0.01), crf


if __name__ == "__main__":
    example_1_token_vs_entity()
    example_2_taggers()
