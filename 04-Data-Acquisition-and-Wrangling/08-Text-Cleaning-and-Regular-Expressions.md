---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [data-cleaning-workflow, pandas-data-model-indexing-and-selection]
est_hours: 3
sources: [Friedl - Mastering Regular Expressions 3rd ed 2006, Unicode Standard Annex 15 - Unicode Normalization Forms, Cox - Regular Expression Matching Can Be Simple And Fast 2007, https://docs.python.org/3/howto/regex.html, https://docs.python.org/3/library/unicodedata.html, https://pandas.pydata.org/docs/user_guide/text.html]
---

# Text Cleaning and Regular Expressions

Free text is where data entry meets human creativity: the same city is typed six ways, some of them with characters you cannot see.
Cleaning text means making equal things compare equal and pulling structured fields out of unstructured strings, without destroying information you will want later.

## TL;DR

- Normalize Unicode before comparing: `é` can be one code point (NFC) or two (NFD); NFKC also folds full-width letters, ligatures and superscripts into plain forms.
- Use `casefold()` rather than `lower()` for caseless matching (`Straße` matches `STRASSE`), and collapse all whitespace with a regex, because `strip()` removes non-breaking spaces but not zero-width spaces.
- One normalization function took 8 distinct spellings of two cities down to 2.
- Extract fields with named groups (`Series.str.extract(r"(?P<user>\w+)")`); rows that do not match become missing, so count them.
- Regex traps: greedy `.*` overshoots, `\d` matches non-ASCII digits, `search` is not validation (use `fullmatch`), and nested quantifiers such as `(a+)+$` backtrack exponentially.
- Keep the raw text column; write cleaned versions to new columns.

## Learning objectives

- Explain code points, encodings and the four Unicode normalization forms, and choose one.
- Build a text normalization function for matching and grouping.
- Write regular expressions with character classes, quantifiers, anchors, groups and lookarounds.
- Extract structured fields from text with pandas `.str` methods.
- Recognize and avoid greedy-matching, Unicode-class and catastrophic-backtracking traps.

## Core concepts

### Characters are not bytes, and not even code points

Decoding bytes to text is covered in [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md).
After decoding, a Python string is a sequence of Unicode **code points**, and one visible character (a grapheme) can be several code points:

- `é` is U+00E9 (precomposed) or `e` + U+0301 COMBINING ACUTE ACCENT (decomposed).
- They render identically but compare unequal and have lengths 4 and 5 in `café`.

**Unicode normalization** (UAX #15) defines canonical forms:

| Form | Composition | Compatibility folding | Use for |
| :--- | :--- | :--- | :--- |
| NFC | Composed | No | Storage and display; the web's default |
| NFD | Decomposed | No | Stripping accents (decompose, then drop combining marks) |
| NFKC | Composed | Yes: full-width to ASCII, ligatures split, superscripts flattened | Matching keys, search, deduplication |
| NFKD | Decomposed | Yes | Aggressive folding before accent stripping |

NFKC is lossy (`x²` becomes `x2`), so use it to build **match keys**, not to overwrite the original text.

### Case and whitespace

`str.lower()` is not enough for caseless comparison: German `ß` lowercases to itself but uppercases to `SS`.
`str.casefold()` applies Unicode case folding and makes `Straße` and `STRASSE` both `strasse`.

Whitespace has many faces: tabs, newlines, the non-breaking space U+00A0 (common in data copied from web pages and spreadsheets), and the zero-width space U+200B and byte-order mark U+FEFF, which are invisible and are not whitespace at all to `str.isspace()`.
A robust label cleaner removes zero-width characters explicitly, then collapses runs of whitespace with `\s+` and strips the ends.

```python
def normalize_label(s: pd.Series) -> pd.Series:
    out = s.map(lambda x: unicodedata.normalize("NFKC", x), na_action="ignore")
    out = out.str.replace(r"[​‌‍﻿]", "", regex=True)
    out = out.str.replace(r"\s+", " ", regex=True).str.strip()
    return out.str.casefold()
```

Whether to strip accents (`Montréal` to `montreal`), punctuation or stopwords depends on the use: for matching names, often yes; for NLP models, usually no (see [Text Preprocessing and Tokenization](../12-Natural-Language-Processing/01-Text-Preprocessing-and-Tokenization.md)).

> [!tip] Intuition
> Do not "clean" text in place; derive a **key**.
> Group and join on the key, display the original.

### pandas string methods in pandas 3

pandas 3 stores text in the dedicated `str` dtype (PyArrow-backed when available), with missing values as `NaN`, and the vectorized `.str` accessor works on it.
Key methods:

| Task | Method |
| :--- | :--- |
| Test | `.str.contains(pat)`, `.str.match(pat)` (anchored at start), `.str.fullmatch(pat)` |
| Replace | `.str.replace(pat, repl, regex=True)`; literal by default (`regex=False`) |
| Extract first match into columns | `.str.extract(r"(?P<name>...)")` |
| All matches | `.str.extractall(pat)`, `.str.findall(pat)` |
| Split | `.str.split(pat, expand=True)`, `.str.rsplit(n=1)` |
| Length, slicing, padding | `.str.len()`, `.str[:5]`, `.str.zfill(5)` |

Named groups in `extract` become column names; rows with no match become all-missing rows rather than errors, so always count them.

### Regular expressions in one table

| Syntax | Meaning | Note |
| :--- | :--- | :--- |
| `.` | Any character except newline | `re.DOTALL` includes newline |
| `[abc]`, `[^abc]`, `[a-z]` | Character class, negated class, range | |
| `\d`, `\w`, `\s` | Digit, word character, whitespace | Unicode-aware in Python 3 str patterns; `re.ASCII` restricts them |
| `*`, `+`, `?`, `{m,n}` | Quantifiers (greedy) | Append `?` for lazy: `*?`, `+?` |
| `^`, `$`, `\b` | Start, end, word boundary | `re.MULTILINE` makes `^` and `$` per line |
| `( )`, `(?: )`, `(?P<name> )` | Capturing, non-capturing, named group | |
| `a\|b` | Alternation | |
| `(?= )`, `(?! )`, `(?<= )`, `(?<! )` | Lookahead, negative lookahead, lookbehind, negative lookbehind | Zero-width assertions |

`re.search` finds a match anywhere, `re.match` only at the start, and `re.fullmatch` requires the whole string to match; validation needs `fullmatch` (or `^...$` with care about trailing newlines).
Compile patterns you reuse (`re.compile`) and write long ones with `re.VERBOSE` and comments.

> [!info] Covered in depth elsewhere
> How Python's backtracking regex engine compiles and executes patterns is in [TDE on regular expression engine internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_31_Regular_Expressions_Engine_Internals_re_sre_compil.md).

### Regex traps

- **Greedy matching**: `<.*>` on `<b>bold</b>` matches the whole string, from the first `<` to the last `>`.
  Use a lazy `<.*?>` or, better, a negated class `<[^>]+>`, which says exactly what may appear inside.
- **Unicode classes**: `\d` matches Arabic-Indic digits `١٢٣` (and Python's `int()` happily converts them to 123); validate ASCII input with `[0-9]` or `re.ASCII`.
- **Partial matches**: `re.search(r"[0-9]{5}", "941050")` succeeds on a six-digit string; use `fullmatch`.
- **Literal versus regex replace**: in pandas, `str.replace(".", "-")` is literal, `str.replace(".", "-", regex=True)` replaces every character.
- **Substring replacement**: `re.sub("cat", "dog", "concatenate")` gives `condogenate`; use `\bcat\b`.
- **Catastrophic backtracking**: nested quantifiers that can match the same text in many ways, like `(a+)+$`, `(\w+\s?)+$` or `(.*,)*`, make a backtracking engine try exponentially many splits when the overall match fails.
  Production outages at Stack Overflow (2016) and Cloudflare (2019) were caused by such patterns.
  Avoid nested quantifiers over overlapping classes, anchor patterns, cap input length, and for untrusted input consider a linear-time engine (RE2, or the `regex` module's timeouts).

```mermaid
flowchart TD
    A[Raw text column] --> B["Keep it unchanged"]
    A --> C["Key: NFKC, remove zero-width,<br/>collapse whitespace, casefold"]
    C --> D{Goal?}
    D -- "Group or join on labels" --> E["Map keys to canonical values<br/>(explicit dictionary)"]
    D -- "Extract fields" --> F["str.extract with named groups,<br/>count non-matches"]
    D -- "Validate format" --> G["str.fullmatch with ASCII classes"]
    D -- "Fuzzy duplicates remain" --> H[Entity resolution note]
```

## Worked examples

All numbers below are computed in [code/text_cleaning_and_regular_expressions.py](code/text_cleaning_and_regular_expressions.py).

### Example 1: four ways to write the same word

- `café` in NFC has 4 code points; in NFD, 5; they compare unequal until both are normalized.
- NFC leaves full-width `ＡＢＣ１２３` alone; NFKC turns it into `ABC123`, the ligature in `ﬁle` into `file`, and `x²` into `x2` (a meaning change, which is why NFKC is for keys only).
- `"Straße".lower() != "STRASSE".lower()`, but both casefold to `strasse`.

### Example 2: eight spellings, two cities

A city column holds `New York`, `new york ` (trailing space), `New York` with a non-breaking space, `New York` with a trailing zero-width space, `NEW  YORK` (two spaces), full-width `Ｎｅｗ Ｙｏｒｋ`, and `Montréal` in NFC and NFD.
That is 8 distinct values; after `normalize_label` there are 2.
`strip()` alone would have removed the non-breaking space at the ends but not the zero-width space, because U+200B is not whitespace to Python.

### Example 3: extracting fields

From log lines such as `2024-05-01 12:00:04 WARN user=bo id=124 took 1200ms`, a pattern with named groups (`date`, `time`, `level`, `user`, `id`, `ms`) yields a typed table.
The malformed fourth line becomes a row of missing values; the `ms` column sums to 1,322 with a maximum of 1,200.

Phone numbers in four formats are normalized by deleting non-digits and validated with `fullmatch(r"1?[0-9]{10}")`: three are valid and become `+14155550132`, `+14155550198` and `+14155550101`; the seven-digit `555-0101` is rejected rather than guessed.

### Example 4: the traps, demonstrated

| Pattern and input | Result |
| :--- | :--- |
| `<.*>` on `<b>bold</b> and <i>italic</i>` | The whole string |
| `<.*?>` | `<b>` |
| `<[^>]+>` with `findall` | `<b>`, `</b>`, `<i>`, `</i>` |
| `\d+` fullmatch on `١٢٣` | Matches (and `int` gives 123) |
| same with `re.ASCII`, or `[0-9]+` | No match |
| `search("[0-9]{5}", "zip 941050")` / `fullmatch` on `941050` | Match / no match |
| pandas `str.replace(".", "-")` on `a.b` / with `regex=True` | `a-b` / `---` |
| `sub("cat", "dog", ...)` / `sub(r"\bcat\b", ...)` on `cat concatenate cat.` | `dog condogenate dog.` / `dog concatenate dog.` |

### Example 5: catastrophic backtracking

Matching `(a+)+$` against `a` repeated $n$ times followed by `b` must fail, but the engine first tries every way of splitting the run of a's among the nested `+` groups, about $2^{n-1}$ of them.
Best-of-three timings on a loaded laptop grew from under a millisecond at $n = 12$ to more than 20 milliseconds at $n = 20$; the example asserts only those bounds and that going from $n = 14$ to $n = 20$ multiplies the time by more than 8 (theory: about $2^6 = 64$).
The equivalent `a+$` is at least a hundred times faster at $n = 20$ and does not grow with the number of splits.
Each extra character roughly doubles the work, so ten more characters cost about a thousand times more.

## Pitfalls

- **Comparing strings without normalizing.**
  NFC and NFD forms, full-width characters and invisible spaces create false distinct values; normalize to a key first.
- **Overwriting the raw text.**
  Normalization and accent stripping lose information; keep the original column.
- **`lower()` for caseless matching.**
  Use `casefold()`.
- **Trusting `strip()` to remove all invisible characters.**
  Remove zero-width characters explicitly and collapse `\s+`.
- **Regex-parsing HTML, JSON or CSV.**
  Use a parser; apply regex only to the extracted text values.
- **Validating with `search` or `match`.**
  Use `fullmatch`, and ASCII classes when the format is ASCII.
- **Ignoring non-matches from `extract`.**
  Count the all-missing rows and inspect a sample; a format change upstream shows up there first.
- **Nested quantifiers on untrusted input.**
  Rewrite them, limit input length, or use a linear-time engine.
- **Unreadable patterns.**
  Use `re.VERBOSE` with comments and test each pattern on positive and negative examples.

## Flashcards

#flashcards/ds/wr

Why can two strings that look identical compare unequal?
?
They can use different code-point sequences (precomposed versus decomposed accents, full-width forms) or contain invisible characters such as zero-width or non-breaking spaces.

What is the difference between NFC and NFKC?
?
Both compose characters; NFKC also applies compatibility folding (full-width to ASCII, ligatures split, superscripts flattened), which is lossy and suited to match keys.

Why prefer `casefold()` to `lower()`?
?
Case folding handles special cases such as German `ß`, so `Straße` and `STRASSE` both become `strasse`; `lower()` leaves them different.

Why does `strip()` not remove a zero-width space?
?
U+200B is not classified as whitespace (`isspace()` is False); remove it explicitly with a character class.

What is the difference between greedy and lazy quantifiers?
?
Greedy (`.*`) matches as much as possible and then backtracks; lazy (`.*?`) matches as little as possible.
A negated class such as `[^>]+` is usually clearer than either.

Why can `\d` be wrong for validating ASCII numbers?
?
In Python 3 str patterns it matches any Unicode decimal digit, such as Arabic-Indic digits; use `[0-9]` or the `re.ASCII` flag.

What causes catastrophic backtracking?
?
Nested or overlapping quantifiers, such as `(a+)+$`, that can match the same text in exponentially many ways, all of which a backtracking engine explores when the match fails.

What happens to non-matching rows in `Series.str.extract`?
?
They become rows of missing values rather than raising, so you must count them.

Which re function should you use to validate a whole string?
?
`re.fullmatch`, or `Series.str.fullmatch`; `search` and `match` accept partial matches.

## Connections

- Before this: [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md) and [Reading and Writing Data Files](01-Reading-and-Writing-Data-Files.md) for encodings.
- Next: [Deduplication and Entity Resolution](09-Deduplication-and-Entity-Resolution.md) for fuzzy matching after normalization, and [Text Preprocessing and Tokenization](../12-Natural-Language-Processing/01-Text-Preprocessing-and-Tokenization.md) for NLP-oriented cleaning.
- Related: [pandas Performance and Memory](../03-Python-Data-Stack/07-pandas-Performance-and-Memory.md) for vectorized string operations, and [APIs and Web Scraping](02-APIs-and-Web-Scraping.md) for text extracted from HTML.
- In The-Distinguished-Engineer: [regular expression engine internals](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_31_Regular_Expressions_Engine_Internals_re_sre_compil.md) and [string pitfalls](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/02-Programming-Languages/Python/Python_Zero_to_Godhood/Chapter_92_STRING_AND_PITFALLS.md).
- Labs: [the RegEx notebook](../90-Archive/04-Data-Wrangling/RegEx/regex.ipynb), [text and categorical data problems](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python/Text_and_categorical_data_problems.py) and [working with strings in pandas](../90-Archive/03-Python/Pandas/03.10-Working-With-Strings.ipynb).

## Further reading

- Friedl, *Mastering Regular Expressions*, 3rd edition (O'Reilly, 2006): how backtracking engines work and how to write efficient patterns.
- [Python Regular Expression HOWTO](https://docs.python.org/3/howto/regex.html) and the [`unicodedata` module](https://docs.python.org/3/library/unicodedata.html).
- Unicode Standard Annex #15, "Unicode Normalization Forms".
- Cox, "Regular Expression Matching Can Be Simple And Fast" (2007): why automata-based engines avoid exponential blowup.
- [pandas user guide: working with text data](https://pandas.pydata.org/docs/user_guide/text.html).
