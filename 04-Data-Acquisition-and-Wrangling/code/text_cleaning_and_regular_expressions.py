"""Numbers quoted in 08-Text-Cleaning-and-Regular-Expressions.md.

Run from this folder: python text_cleaning_and_regular_expressions.py
"""

from __future__ import annotations

import re
import time
import unicodedata

import pandas as pd


def example_1_unicode_normalization() -> None:
    nfc = unicodedata.normalize("NFC", "café")
    nfd = "café"  # 'e' followed by a combining acute accent
    print(f"ex1 '{nfc}' NFC len={len(nfc)}, '{nfd}' NFD len={len(nfd)}, equal={nfc == nfd}")
    assert (len(nfc), len(nfd), nfc == nfd) == (4, 5, False)
    assert unicodedata.normalize("NFC", nfd) == nfc

    fullwidth = "ＡＢＣ１２３"  # full-width "ABC123"
    assert unicodedata.normalize("NFC", fullwidth) == fullwidth  # NFC keeps compatibility forms
    assert unicodedata.normalize("NFKC", fullwidth) == "ABC123"
    assert unicodedata.normalize("NFKC", "ﬁle") == "file"  # the fi ligature
    assert unicodedata.normalize("NFKC", "x²") == "x2"  # superscript loses meaning

    assert "Straße".lower() != "STRASSE".lower()
    assert "Straße".casefold() == "STRASSE".casefold() == "strasse"


def normalize_label(s: pd.Series) -> pd.Series:
    """NFKC, drop zero-width characters, collapse all whitespace, casefold."""
    out = s.map(lambda x: unicodedata.normalize("NFKC", x), na_action="ignore")
    out = out.str.replace(r"[​‌‍﻿]", "", regex=True)
    out = out.str.replace(r"\s+", " ", regex=True).str.strip()
    return out.str.casefold()


def example_2_invisible_variants() -> None:
    cities = pd.Series(
        [
            "New York",
            "new york ",
            "New York",  # non-breaking space
            "New York​",  # zero-width space
            "NEW  YORK",
            "Ｎｅｗ Ｙｏｒｋ",  # full-width
            "Montréal",
            "Montréal",
        ]
    )
    before = cities.nunique()
    after = normalize_label(cities).nunique()
    print(f"ex2 distinct city labels before={before} after={after}")
    print(f"ex2 str.strip removes NBSP={' x'.strip() == 'x'} ZWSP={'​x'.strip() == 'x'}")
    assert (before, after) == (8, 2)
    assert " ".isspace() and not "​".isspace()  # strip() cannot remove ZWSP


LOG = pd.Series(
    [
        "2024-05-01 12:00:03 INFO user=ana id=123 took 35ms",
        "2024-05-01 12:00:04 WARN user=bo id=124 took 1200ms",
        "2024-05-01 12:00:09 ERROR user=cy id=125 took 87ms msg='timeout, retrying'",
        "garbage line",
    ]
)


def example_3_extract_fields() -> None:
    pattern = (
        r"^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>[\d:]{8}) (?P<level>[A-Z]+) "
        r"user=(?P<user>\w+) id=(?P<id>\d+) took (?P<ms>\d+)ms"
    )
    fields = LOG.str.extract(pattern)
    fields["ms"] = pd.to_numeric(fields["ms"])
    print(fields.to_string())
    assert fields["level"].tolist()[:3] == ["INFO", "WARN", "ERROR"]
    assert fields.iloc[3].isna().all()  # non-matching rows become missing, not errors
    assert fields["ms"].sum() == 1322 and fields["ms"].max() == 1200

    phones = pd.Series(["(415) 555-0132", "415.555.0198", "+1 415 555 0101", "555-0101"])
    digits = phones.str.replace(r"\D", "", regex=True)
    valid = digits.str.fullmatch(r"1?[0-9]{10}")
    e164 = "+1" + digits.str[-10:]
    print(f"ex3 phones digits={digits.tolist()} valid={valid.tolist()}")
    assert valid.tolist() == [True, True, True, False]
    assert e164[valid].tolist() == ["+14155550132", "+14155550198", "+14155550101"]


def example_4_regex_traps() -> None:
    html = "<b>bold</b> and <i>italic</i>"
    assert re.search(r"<.*>", html).group() == html  # greedy: first < to last >
    assert re.search(r"<.*?>", html).group() == "<b>"  # lazy: shortest match
    assert re.findall(r"<[^>]+>", html) == ["<b>", "</b>", "<i>", "</i>"]  # negated class

    # \d matches any Unicode decimal digit, not only 0-9.
    arabic_indic = "١٢٣"
    assert re.fullmatch(r"\d+", arabic_indic) and int(arabic_indic) == 123
    assert re.fullmatch(r"\d+", arabic_indic, flags=re.ASCII) is None
    assert re.fullmatch(r"[0-9]+", arabic_indic) is None

    # search versus fullmatch for validation.
    assert re.search(r"[0-9]{5}", "zip 941050") and not re.fullmatch(r"[0-9]{5}", "941050")

    # pandas str.replace treats the pattern literally unless regex=True.
    s = pd.Series(["a.b", "c"])
    assert s.str.replace(".", "-").tolist() == ["a-b", "c"]
    assert s.str.replace(".", "-", regex=True).tolist() == ["---", "-"]

    # Word boundaries: replace whole words only.
    text = "cat concatenate cat."
    assert re.sub(r"cat", "dog", text) == "dog condogenate dog."
    assert re.sub(r"\bcat\b", "dog", text) == "dog concatenate dog."


def best_time(pattern: re.Pattern, s: str, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        pattern.match(s)
        times.append(time.perf_counter() - t0)
    return min(times)


def example_5_catastrophic_backtracking() -> None:
    evil = re.compile(r"(a+)+$")
    safe = re.compile(r"a+$")
    sizes = [12, 14, 16, 18, 20]
    t_evil = {n: best_time(evil, "a" * n + "b") for n in sizes}
    t_safe = {n: best_time(safe, "a" * n + "b") for n in sizes}
    for n in sizes:
        print(f"ex5 n={n:2d} (a+)+$ {t_evil[n] * 1e3:9.2f} ms   a+$ {t_safe[n] * 1e6:6.1f} us")
    growth = t_evil[20] / t_evil[14]
    print(f"ex5 nested quantifier: n 14 -> 20 multiplied time by {growth:.0f} (2^6 = 64)")
    assert growth > 8, "exponential: each extra 'a' roughly doubles the work"
    assert t_safe[20] < t_evil[20] / 100
    assert t_evil[12] < 1e-3 and t_evil[20] > 0.02


if __name__ == "__main__":
    example_1_unicode_normalization()
    example_2_invisible_variants()
    example_3_extract_fields()
    example_4_regex_traps()
    example_5_catastrophic_backtracking()
