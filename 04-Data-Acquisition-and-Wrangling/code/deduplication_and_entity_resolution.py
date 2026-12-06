"""Numbers quoted in 09-Deduplication-and-Entity-Resolution.md.

String similarities are implemented from scratch (no rapidfuzz or jellyfish needed).
Run from this folder: python deduplication_and_entity_resolution.py
"""

from __future__ import annotations

import math
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd


def levenshtein(a: str, b: str) -> int:
    """Minimum number of single-character insertions, deletions and substitutions."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lev_similarity(a: str, b: str) -> float:
    return 1 - levenshtein(a, b) / max(len(a), len(b), 1)


def jaro(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(len(a), len(b)) // 2 - 1
    a_flags, b_flags = [False] * len(a), [False] * len(b)
    matches = 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not b_flags[j] and b[j] == ca:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    a_m = [c for c, f in zip(a, a_flags, strict=True) if f]
    b_m = [c for c, f in zip(b, b_flags, strict=True) if f]
    transpositions = sum(x != y for x, y in zip(a_m, b_m, strict=True)) / 2
    return (matches / len(a) + matches / len(b) + (matches - transpositions) / matches) / 3


def jaro_winkler(a: str, b: str, p: float = 0.1) -> float:
    j = jaro(a, b)
    prefix = 0
    for x, y in zip(a[:4], b[:4], strict=False):
        if x != y:
            break
        prefix += 1
    return j + prefix * p * (1 - j)


def token_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.lower().replace(",", " ").split()), set(b.lower().replace(",", " ").split())
    return len(ta & tb) / len(ta | tb)


def example_1_similarity_measures() -> None:
    assert levenshtein("kitten", "sitting") == 3
    pairs = [("MARTHA", "MARHTA"), ("DWAYNE", "DUANE"), ("DIXON", "DICKSONX")]
    rows = []
    for a, b in pairs:
        rows.append((a, b, levenshtein(a, b), lev_similarity(a, b), jaro(a, b), jaro_winkler(a, b)))
        print(
            f"ex1 {a:7s} {b:8s} lev={rows[-1][2]} lev_sim={rows[-1][3]:.3f} "
            f"jaro={rows[-1][4]:.3f} jw={rows[-1][5]:.3f}"
        )
    assert [round(r[4], 3) for r in rows] == [0.944, 0.822, 0.767]
    assert [round(r[5], 3) for r in rows] == [0.961, 0.840, 0.813]
    assert [r[2] for r in rows] == [2, 2, 4]  # a transposition costs Levenshtein 2 edits

    word_order = ("John Smith", "Smith, John")
    print(
        f"ex1 '{word_order[0]}' vs '{word_order[1]}': jw={jaro_winkler(*word_order):.3f} "
        f"token jaccard={token_jaccard(*word_order):.1f}"
    )
    assert jaro_winkler(*word_order) < 0.7 and token_jaccard(*word_order) == 1.0


FIRST = [
    "james",
    "mary",
    "robert",
    "patricia",
    "john",
    "jennifer",
    "michael",
    "linda",
    "william",
    "elizabeth",
    "david",
    "barbara",
    "richard",
    "susan",
    "joseph",
    "jessica",
    "thomas",
    "sarah",
    "charles",
    "karen",
    "daniel",
    "nancy",
    "matthew",
    "lisa",
]
LAST = [
    "smith",
    "johnson",
    "williams",
    "brown",
    "jones",
    "garcia",
    "miller",
    "davis",
    "rodriguez",
    "martinez",
    "hernandez",
    "lopez",
    "gonzalez",
    "wilson",
    "anderson",
    "thomas",
    "taylor",
    "moore",
    "jackson",
    "martin",
    "lee",
    "perez",
    "thompson",
    "white",
]
NICK = {
    "robert": "bob",
    "william": "bill",
    "elizabeth": "liz",
    "richard": "rick",
    "michael": "mike",
    "jennifer": "jen",
    "joseph": "joe",
    "thomas": "tom",
}


def typo(s: str, rng: np.random.Generator) -> str:
    i = int(rng.integers(0, len(s) - 1))
    kind = rng.integers(0, 3)
    if kind == 0:  # transpose two adjacent letters
        return s[:i] + s[i + 1] + s[i] + s[i + 2 :]
    if kind == 1:  # drop a letter
        return s[:i] + s[i + 1 :]
    return s[:i] + "aeiou"[int(rng.integers(0, 5))] + s[i + 1 :]  # substitute a vowel


def make_records(n_entities: int = 1_000, n_dupes: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    zips = [f"{z:05d}" for z in rng.choice(range(10_000, 99_999), 60, replace=False)]
    base = pd.DataFrame(
        {
            "entity": np.arange(n_entities),
            "first": rng.choice(FIRST, n_entities),
            "last": rng.choice(LAST, n_entities),
            "zip": rng.choice(zips, n_entities),
            "dob": pd.Timestamp("1950-01-01")
            + pd.to_timedelta(rng.integers(0, 55 * 365, n_entities), unit="D"),
        }
    )
    dupes = base.sample(n_dupes, random_state=seed).copy()
    for idx in dupes.index:
        r = rng.random()
        if r < 0.35:
            dupes.at[idx, "last"] = typo(dupes.at[idx, "last"], rng)
        elif r < 0.6:
            dupes.at[idx, "first"] = typo(dupes.at[idx, "first"], rng)
        elif r < 0.75 and dupes.at[idx, "first"] in NICK:
            dupes.at[idx, "first"] = NICK[dupes.at[idx, "first"]]
        if rng.random() < 0.05:  # day and month swapped, or a wrong day
            d = dupes.at[idx, "dob"]
            dupes.at[idx, "dob"] = d + pd.Timedelta(days=int(rng.choice([-1, 1, 10])))
        if rng.random() < 0.1:  # a mistyped zip code
            z = dupes.at[idx, "zip"]
            dupes.at[idx, "zip"] = z[:4] + str((int(z[4]) + 1) % 10)
    recs = pd.concat([base, dupes], ignore_index=True)
    recs["first"] = recs["first"].str.title()
    recs["last"] = recs["last"].str.upper().where(rng.random(len(recs)) < 0.3, recs["last"])
    return recs.sample(frac=1, random_state=1).reset_index(drop=True)


def true_pairs(recs: pd.DataFrame) -> set[tuple[int, int]]:
    out = set()
    for _, g in recs.groupby("entity"):
        out |= {tuple(sorted(p)) for p in combinations(g.index, 2)}
    return out


def block_pairs(recs: pd.DataFrame, keys: list[list[str]]) -> set[tuple[int, int]]:
    """Union of candidate pairs that share all columns of at least one blocking key."""
    out = set()
    for cols in keys:
        for _, g in recs.groupby(cols):
            out |= {tuple(sorted(p)) for p in combinations(g.index, 2)}
    return out


def example_2_exact_vs_fuzzy_and_blocking() -> dict:
    recs = make_records()
    truth = true_pairs(recs)
    exact = recs.drop(columns="entity").duplicated().sum()
    norm = recs.assign(first=recs["first"].str.lower(), last=recs["last"].str.lower())
    exact_norm = norm.drop(columns="entity").duplicated().sum()
    n = len(recs)
    all_pairs = n * (n - 1) // 2
    norm["last1"] = norm["last"].str[0]
    by_zip = block_pairs(norm, [["zip"]])
    norm["birth_year"] = norm["dob"].dt.year
    by_two = block_pairs(norm, [["zip"], ["birth_year", "last1"]])
    rec_zip = len(by_zip & truth) / len(truth)
    rec_two = len(by_two & truth) / len(truth)
    print(
        f"ex2 records={n} true duplicate pairs={len(truth)} exact dupes found={exact} "
        f"after lowercasing={exact_norm}"
    )
    print(
        f"ex2 all pairs={all_pairs:,} block on zip={len(by_zip):,} (recall {rec_zip:.3f}) "
        f"zip OR (year, last initial)={len(by_two):,} (recall {rec_two:.3f})"
    )
    assert n == 1_300 and len(truth) == 300 and all_pairs == 844_350
    assert exact == 48 and exact_norm == 93
    assert (len(by_zip), round(rec_zip, 3)) == (13_854, 0.89)
    assert (len(by_two), rec_two) == (15_294, 1.0)
    assert round(all_pairs / len(by_two)) == 55
    return {"recs": norm, "cands": by_two, "truth": truth}


def agreement(recs: pd.DataFrame, pairs: list[tuple[int, int]]) -> pd.DataFrame:
    a = recs.loc[[p[0] for p in pairs]].reset_index(drop=True)
    b = recs.loc[[p[1] for p in pairs]].reset_index(drop=True)
    first_jw = [jaro_winkler(x, y) for x, y in zip(a["first"], b["first"], strict=True)]
    last_jw = [jaro_winkler(x, y) for x, y in zip(a["last"], b["last"], strict=True)]
    return pd.DataFrame(
        {
            "first": np.array(first_jw) >= 0.85,
            "last": np.array(last_jw) >= 0.9,
            "zip": (a["zip"] == b["zip"]).to_numpy(),
            "dob": (a["dob"] == b["dob"]).to_numpy(),
        }
    )


def example_3_fellegi_sunter(state: dict) -> None:
    recs, truth = state["recs"], state["truth"]
    cands = sorted(state["cands"])
    is_match = np.array([p in truth for p in cands])
    agree = agreement(recs, cands)
    # m = P(agree | match), u = P(agree | non-match); estimated here from labels, in practice
    # by EM (Splink) or from a clerical-review sample.
    m = (agree[is_match].sum() + 1) / (is_match.sum() + 2)  # Laplace smoothing keeps
    u = (agree[~is_match].sum() + 1) / ((~is_match).sum() + 2)  # weights finite
    w_agree = np.log2(m / u)
    w_disagree = np.log2((1 - m) / (1 - u))
    weights = pd.DataFrame({"m": m, "u": u, "agree": w_agree, "disagree": w_disagree})
    print(f"ex3 Fellegi-Sunter field weights (bits)\n{weights.round(3)}")
    score = np.where(agree, w_agree, w_disagree).sum(axis=1)
    prior = math.log2(is_match.mean() / (1 - is_match.mean()))
    results = {}
    for t in [0, 4, 15]:
        pred = score > t
        tp = int((pred & is_match).sum())
        results[t] = (tp / max(pred.sum(), 1), tp / is_match.sum())
        p, r = results[t]
        print(f"ex3 threshold {t:2d} bits: precision={p:.3f} recall={r:.3f}")
    print(f"ex3 prior log-odds of a candidate pair being a match={prior:.2f} bits")
    review = (score > 0) & (score <= 4)
    n_review, n_review_match = int(review.sum()), int((review & is_match).sum())
    print(f"ex3 clerical-review band (0, 4] bits: {n_review} pairs, {n_review_match} true matches")
    print(f"ex3 candidate pairs={len(cands):,} true matches among them={int(is_match.sum())}")
    assert round(weights.loc["dob", "agree"], 2) == 13.81
    assert abs(weights.loc["zip", "agree"]) < 0.1  # blocked on zip: agreement is uninformative
    assert [tuple(round(v, 3) for v in results[t]) for t in results] == [
        (0.838, 1.0),
        (1.0, 0.963),
        (1.0, 0.883),
    ]
    assert (n_review, n_review_match) == (69, 11)
    assert round(prior, 2) == -5.64


def example_4_transitivity() -> None:
    """Pairwise matches are clustered by connected components, which can chain."""
    names = ["Jon Smith", "John Smith", "John Smyth", "Joan Smyth", "Joanne Smythe"]
    edges = [
        (a, b) for a, b in combinations(names, 2) if jaro_winkler(a.lower(), b.lower()) >= 0.92
    ]
    g = nx.Graph()
    g.add_nodes_from(names)
    g.add_edges_from(edges)
    clusters = [sorted(c) for c in nx.connected_components(g)]
    print(f"ex4 matched pairs={edges}")
    print(f"ex4 clusters={clusters}")
    assert len(clusters) == 1  # one chain links all five names
    assert jaro_winkler("jon smith", "joanne smythe") < 0.92  # the ends do not match directly


CANON = ["California", "New York", "Texas", "Washington", "West Virginia", "Virginia"]


def example_5_category_labels() -> None:
    raw = [
        "california",
        "Calif",
        "CA ",
        "newyork",
        "New York City",
        "texas",
        "Tex.",
        "Washington DC",
        "W. Virginia",
        "virginia",
    ]

    def best(label: str) -> tuple[str, float]:
        key = label.strip().lower().replace(".", "")
        scored = [(c, jaro_winkler(key, c.lower())) for c in CANON]
        return max(scored, key=lambda x: x[1])

    out = pd.DataFrame([(r, *best(r)) for r in raw], columns=["raw", "match", "score"])
    print(out.round(3).to_string(index=False))
    auto = out[out["score"] >= 0.9]
    review = out[out["score"] < 0.9]
    assert [round(v, 3) for v in out["score"]] == [
        1.0,
        0.9,
        0.787,
        0.971,
        0.923,
        1.0,
        0.907,
        0.954,
        0.933,
        1.0,
    ]
    assert out.set_index("raw").loc["W. Virginia", "match"] == "Virginia"  # plausible, wrong
    assert out.set_index("raw").loc["Washington DC", "match"] == "Washington"  # wrong entity
    assert out.set_index("raw").loc["CA ", "score"] < 0.9  # abbreviations need an explicit map
    assert len(auto) == 9 and len(review) == 1


if __name__ == "__main__":
    example_1_similarity_measures()
    state = example_2_exact_vs_fuzzy_and_blocking()
    example_3_fellegi_sunter(state)
    example_4_transitivity()
    example_5_category_labels()
