"""Numbers quoted in 01-Text-Preprocessing-and-Tokenization.md.

Run from this folder: python text_preprocessing_and_tokenization.py

Corpus: 1,000 English movie plot summaries from the archive (Cluster-Analysis-in-Python lab).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/DataSets/movies_plot.csv"
WORD_RE = re.compile(r"[a-z]+")


def load_plots() -> list[str]:
    import pandas as pd

    return pd.read_csv(PLOTS)["Plot"].tolist()


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def example_1_unicode() -> None:
    """Two strings that render identically but compare unequal until normalized."""
    composed = "café"  # e-acute as one code point
    decomposed = "café"  # e followed by a combining acute accent
    print(f"ex1 len composed={len(composed)} decomposed={len(decomposed)}")
    print(f"ex1 equal raw={composed == decomposed}")
    nfc_equal = unicodedata.normalize("NFC", composed) == unicodedata.normalize("NFC", decomposed)
    print(f"ex1 equal after NFC={nfc_equal}")
    assert (len(composed), len(decomposed)) == (4, 5)
    assert composed != decomposed and nfc_equal
    assert "Straße".lower() == "straße" and "Straße".casefold() == "strasse"
    # NFKC folds compatibility characters: the ligature "fi" and full-width digits.
    assert unicodedata.normalize("NFKC", "ﬁle ２０２６") == "file 2026"
    # Stripping accents: decompose, then drop combining marks.
    stripped = "".join(
        c for c in unicodedata.normalize("NFD", "naïve résumé") if not unicodedata.combining(c)
    )
    assert stripped == "naive resume"


def example_2_word_tokenizers() -> None:
    """The same sentence under three word tokenizers."""
    s = "Dr. O'Neil didn't pay $12.50 for the e-mail service, did she?"
    split = s.split()
    letters = re.findall(r"[A-Za-z]+", s)
    pattern = re.compile(r"\$?\d+(?:\.\d+)?|[A-Za-z]+(?:[-'][A-Za-z]+)*\.?|[^\sA-Za-z\d]")
    rich = pattern.findall(s)
    print(f"ex2 split={len(split)} letters-only={len(letters)} rule-based={len(rich)}")
    print(f"ex2 split tokens: {split}")
    print(f"ex2 letters-only tokens: {letters}")
    print(f"ex2 rule-based tokens: {rich}")
    assert len(split) == 11 and "service," in split and "she?" in split
    assert len(letters) == 13 and "t" in letters and "O" in letters
    assert len(rich) == 13 and "$12.50" in rich and "didn't" in rich and "e-mail" in rich
    shared = sorted(set(letters) & set(rich))
    print(f"ex2 tokens shared by letters-only and rule-based: {len(shared)} {shared}")
    assert shared == ["did", "for", "pay", "service", "she", "the"]


def example_3_zipf_heaps(plots: list[str]) -> None:
    """Word frequencies are Zipfian and vocabulary keeps growing with corpus size."""
    toks = [t for p in plots for t in words(p)]
    counts = Counter(toks)
    n, v = len(toks), len(counts)
    top10 = sum(c for _, c in counts.most_common(10)) / n
    hapax = sum(1 for c in counts.values() if c == 1) / v
    stop_share = sum(c for w, c in counts.items() if w in ENGLISH_STOP_WORDS) / n
    print(f"ex3 tokens={n} types={v} top10 share={top10:.3f} hapax share of types={hapax:.3f}")
    print(f"ex3 top10 words: {[w for w, _ in counts.most_common(10)]}")
    print(f"ex3 stopword share of tokens={stop_share:.3f}")

    # Zipf: log frequency against log rank over ranks 10..1000 has slope close to -1.
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1)
    sl = slice(9, 1000)
    zipf_slope = np.polyfit(np.log(ranks[sl]), np.log(freqs[sl]), 1)[0]

    # Heaps: V(n) = K n^beta, fit on growing prefixes of the corpus.
    sizes = np.unique(np.geomspace(1_000, n, 20).astype(int))
    vocab = [len(set(toks[:k])) for k in sizes]
    beta = np.polyfit(np.log(sizes), np.log(vocab), 1)[0]
    half_vocab = len(set(toks[: n // 2]))
    print(f"ex3 zipf slope={zipf_slope:.2f} heaps beta={beta:.2f}")
    print(f"ex3 vocab at half corpus={half_vocab} at full={v} growth={v / half_vocab - 1:.2f}")
    local_beta = np.log2(v / half_vocab)
    print(f"ex3 fitted growth on doubling 2^beta - 1={2**beta - 1:.3f} local beta={local_beta:.2f}")
    assert (n, v) == (427995, 24413)
    assert round(top10, 3) == 0.246 and round(hapax, 3) == 0.379 and round(stop_share, 3) == 0.472
    assert counts.most_common(1)[0][0] == "the"
    assert -1.15 < zipf_slope < -0.85 and abs(zipf_slope + 0.91) < 0.01
    assert 0.55 < beta < 0.75 and abs(beta - 0.65) < 0.01
    assert round(v / half_vocab - 1, 2) == 0.39
    assert abs(2**beta - 1 - 0.57) < 0.015
    assert round(local_beta, 2) == 0.48 and local_beta < beta - 0.1


class BPE:
    """Byte-pair encoding over a word-frequency table, with end-of-word marker '_'."""

    def __init__(self, word_freq: dict[str, int]):
        self.word_freq = word_freq
        self.merges: list[tuple[str, str]] = []

    def fit(self, n_merges: int) -> BPE:
        self._order = {w: i for i, w in enumerate(self.word_freq)}
        segs = {w: tuple(w) + ("_",) for w in self.word_freq}
        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: dict[tuple[str, str], set[str]] = {}
        for w, seg in segs.items():
            for pair in zip(seg, seg[1:], strict=False):
                pair_counts[pair] += self.word_freq[w]
                pair_words.setdefault(pair, set()).add(w)
        for _ in range(n_merges):
            if not pair_counts:
                break
            best = self._best_pair(pair_counts, pair_words, segs)
            if pair_counts[best] < 2:
                break
            self.merges.append(best)
            for w in list(pair_words.get(best, ())):
                old, f = segs[w], self.word_freq[w]
                new = self._apply(old, best)
                for pair in zip(old, old[1:], strict=False):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_words.get(pair, set()).discard(w)
                for pair in zip(new, new[1:], strict=False):
                    pair_counts[pair] += f
                    pair_words.setdefault(pair, set()).add(w)
                segs[w] = new
        return self

    def _best_pair(self, pair_counts, pair_words, segs) -> tuple[str, str]:
        """Most frequent pair; ties go to the pair seen first when scanning the corpus in order.

        That is the tie rule of the reference implementation (Sennrich et al. 2016), which
        recounts pairs word by word each iteration.
        """
        top = max(pair_counts.values())
        tied = [p for p, c in pair_counts.items() if c == top]
        if len(tied) == 1:
            return tied[0]
        order = self._order

        def first_seen(pair: tuple[str, str]) -> tuple[int, int]:
            w = min(pair_words[pair], key=order.__getitem__)
            seg = segs[w]
            pos = next(i for i in range(len(seg) - 1) if (seg[i], seg[i + 1]) == pair)
            return order[w], pos

        return min(tied, key=first_seen)

    @staticmethod
    def _apply(seg: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
        out, i = [], 0
        while i < len(seg):
            if i + 1 < len(seg) and (seg[i], seg[i + 1]) == pair:
                out.append(seg[i] + seg[i + 1])
                i += 2
            else:
                out.append(seg[i])
                i += 1
        return tuple(out)

    def encode_word(self, word: str) -> list[str]:
        """Apply the earliest-learned merge present, repeatedly (same result as replaying all)."""
        rank = self._rank if hasattr(self, "_rank") else None
        if rank is None or len(rank) != len(self.merges):
            rank = self._rank = {pair: i for i, pair in enumerate(self.merges)}
        seg = tuple(word) + ("_",)
        while len(seg) > 1:
            pairs = [(rank.get(p, len(rank)), p) for p in zip(seg, seg[1:], strict=False)]
            r, pair = min(pairs)
            if r == len(rank):
                break
            seg = self._apply(seg, pair)
        return list(seg)


def example_4_bpe(plots: list[str]) -> None:
    """BPE on the classic toy corpus, then on real plots: fertility and OOV versus a word vocab."""
    toy = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    bpe = BPE(toy).fit(5)
    print(f"ex4 toy merges={bpe.merges}")
    print(f"ex4 'lowest' -> {bpe.encode_word('lowest')}  'widest' -> {bpe.encode_word('widest')}")
    assert bpe.merges == [("e", "s"), ("es", "t"), ("est", "_"), ("l", "o"), ("lo", "w")]
    assert bpe.encode_word("lowest") == ["low", "est_"]
    assert bpe.encode_word("widest") == ["w", "i", "d", "est_"]

    train, test = plots[:800], plots[800:]
    train_freq = Counter(t for p in train for t in words(p))
    test_toks = [t for p in test for t in words(p)]
    rows = []
    for n_merges in (0, 300, 1000, 3000):
        model = BPE(dict(train_freq)).fit(n_merges)
        cache: dict[str, int] = {}
        pieces = 0
        for t in test_toks:
            if t not in cache:
                cache[t] = len(model.encode_word(t))
            pieces += cache[t]
        rows.append((n_merges, pieces / len(test_toks)))
        print(f"ex4 merges={n_merges:5d} held-out pieces per word={pieces / len(test_toks):.2f}")

    # A word-level vocabulary of the same size as 3000 merges plus 26 letters and '_'.
    vocab = {w for w, _ in train_freq.most_common(3000 + 27)}
    oov = sum(t not in vocab for t in test_toks) / len(test_toks)
    oov_types = len({t for t in test_toks if t not in vocab})
    print(
        f"ex4 word vocab of {len(vocab)}: held-out OOV token rate={oov:.3f} OOV types={oov_types}"
    )

    big = BPE(dict(train_freq)).fit(3000)
    for w in ("unbelievably", "spaceships", "zombified"):
        print(f"ex4 3000 merges: {w} -> {big.encode_word(w)}")
    fert = dict(rows)
    print(f"ex4 fertility={fert}")
    assert round(fert[0], 2) == 5.54 and round(fert[300], 2) == 2.38
    assert round(fert[1000], 2) == 1.83 and round(fert[3000], 2) == 1.45
    assert round(oov, 3) == 0.190 and len(vocab) == 3027 and oov_types == 7516
    assert big.encode_word("unbelievably") == ["un", "believ", "ably_"]
    assert big.encode_word("spaceships") == ["sp", "ac", "es", "hi", "ps_"]


def toy_stem(w: str) -> str:
    """A deliberately crude suffix stripper, to show what stemming does (not Porter)."""
    for suf in ("ational", "ization", "iveness", "fulness", "ing", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def example_5_stemming(plots: list[str]) -> None:
    """A stemmer shrinks the vocabulary but merges unrelated words and splits related ones."""
    vocab = {t for p in plots for t in words(p)}
    stems = {toy_stem(w) for w in vocab}
    reduction = 1 - len(stems) / len(vocab)
    print(f"ex5 types={len(vocab)} stems={len(stems)} reduction={reduction:.3f}")
    for a, b in [("news", "new"), ("running", "run"), ("ran", "run")]:
        print(f"ex5 toy_stem({a})={toy_stem(a)}  toy_stem({b})={toy_stem(b)}")
    lemma = {"ran": "run", "running": "run", "runs": "run", "better": "good", "mice": "mouse"}
    print(f"ex5 a lemmatizer maps by dictionary and part of speech: {lemma}")
    assert len(stems) == 19350 and round(reduction, 3) == 0.207
    assert toy_stem("news") == toy_stem("new") == "new"  # over-stemming: unrelated words merge
    assert toy_stem("running") == "runn" != toy_stem("run")  # under-stemming: related words split
    assert toy_stem("ran") != toy_stem("run")  # irregular forms need a lemmatizer


def sentiment_corpus(n: int = 2000, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """Short reviews where negation flips the label: 'not good' is negative."""
    rng = np.random.default_rng(seed)
    pos, neg = ["good", "great", "fun", "moving"], ["bad", "dull", "awful", "boring"]
    subjects = ["the movie", "this film", "the plot", "the acting", "the ending"]
    docs, y = [], []
    for _ in range(n):
        polarity = rng.integers(2)
        word = rng.choice(pos if polarity else neg)
        negated = rng.random() < 0.5
        label = polarity ^ negated
        verb = rng.choice(["was", "is"])
        neg_word = rng.choice(["not", "never"]) if negated else ""
        docs.append(" ".join(x for x in [rng.choice(subjects), verb, neg_word, word] if x))
        y.append(label)
    return docs, np.array(y)


def example_6_stopwords() -> None:
    """Removing stop words deletes 'not', which carries the label in sentiment tasks."""
    docs, y = sentiment_corpus()
    scores = {}
    for name, stop in [("keep", None), ("remove", "english")]:
        pipe = make_pipeline(
            CountVectorizer(ngram_range=(1, 2), stop_words=stop), LogisticRegression(max_iter=1000)
        )
        scores[name] = cross_val_score(pipe, docs, y, cv=5).mean()
    print(f"ex6 'not' in sklearn stop list={'not' in ENGLISH_STOP_WORDS}")
    print(f"ex6 5-fold accuracy keep stopwords={scores['keep']:.3f} remove={scores['remove']:.3f}")
    print(f"ex6 sklearn English stop list size={len(ENGLISH_STOP_WORDS)}")
    assert len(ENGLISH_STOP_WORDS) == 318
    assert {"not", "no", "never", "nor", "against", "without"} <= ENGLISH_STOP_WORDS
    assert scores["keep"] > 0.99
    assert 0.45 < scores["remove"] < 0.56 and abs(scores["remove"] - 0.54) < 0.02


if __name__ == "__main__":
    example_1_unicode()
    example_2_word_tokenizers()
    plots = load_plots()
    example_3_zipf_heaps(plots)
    example_4_bpe(plots)
    example_5_stemming(plots)
    example_6_stopwords()
