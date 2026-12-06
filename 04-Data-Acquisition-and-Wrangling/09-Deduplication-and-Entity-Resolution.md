---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [text-cleaning-and-regular-expressions, data-cleaning-workflow]
est_hours: 4
sources: [Fellegi and Sunter - A Theory for Record Linkage - JASA 1969, Christen - Data Matching - Springer 2012, Winkler - String Comparator Metrics and Enhanced Decision Rules in the Fellegi-Sunter Model of Record Linkage - ASA Survey Research Methods 1990, Jaro - Advances in Record-Linkage Methodology as Applied to Matching the 1985 Census of Tampa Florida - JASA 1989, Levenshtein - Binary codes capable of correcting deletions insertions and reversals - Soviet Physics Doklady 1966, https://moj-analytical-services.github.io/splink/]
---

# Deduplication and Entity Resolution

Entity resolution answers "which records refer to the same real-world thing?" when there is no shared, trustworthy key.
It decides how many customers you have, who bought what, and whether a patient's records follow them, so its errors propagate into every downstream count.

## TL;DR

- Exact deduplication (`drop_duplicates`) only catches identical rows: in the example it found 48 of 300 duplicates, and 93 after lowercasing names.
- Fuzzy matching compares fields with similarity measures: Levenshtein (edit count), Jaro-Winkler (short strings and names, rewards a common prefix), and token-set measures (word order).
- Comparing all pairs is quadratic (844,350 pairs for 1,300 records); **blocking** restricts comparisons to records sharing a key, and a union of two blocking keys cut the work 55-fold while keeping every true pair.
- The Fellegi-Sunter model scores a pair by summing per-field log-likelihood ratios $\log_2(m/u)$, then auto-matches above an upper threshold, auto-rejects below a lower one, and sends the band in between to human review.
- Pairwise matches must be clustered (connected components), and chains can merge different entities: always inspect large clusters.
- Inconsistent category labels are a small entity-resolution problem: fuzzy matching proposes, an explicit mapping decides.

## Learning objectives

- Distinguish exact, normalized and fuzzy duplicates, and pick a similarity measure per field type.
- Compute Levenshtein, Jaro-Winkler and token-based similarities and explain their behavior.
- Design blocking keys and measure their pair reduction and recall.
- Build a Fellegi-Sunter match score from field agreements and choose match and review thresholds.
- Cluster pairwise matches and recognize chaining errors.
- Evaluate an entity-resolution pipeline with pairwise precision and recall.

## Core concepts

### The pipeline

```mermaid
flowchart LR
    A[Raw records] --> B["Standardize<br/>(normalize text, parse dates,<br/>split names, format phones)"]
    B --> C["Block<br/>(candidate pairs sharing a key)"]
    C --> D["Compare<br/>(per-field similarity or agreement)"]
    D --> E["Score and classify<br/>(match, review, non-match)"]
    E --> F["Cluster<br/>(connected components)"]
    F --> G["Merge to golden records<br/>(survivorship rules)"]
    E -.-> H[Clerical review] -.-> E
```

Standardization comes first because every later step compares fields: normalize Unicode, case and whitespace (see [Text Cleaning](08-Text-Cleaning-and-Regular-Expressions.md)), split full names into parts, parse dates, and format phone numbers and addresses consistently.
Many "fuzzy" duplicates become exact after standardization.

### Exact versus fuzzy duplicates

| Kind | Example | Tool |
| :--- | :--- | :--- |
| Exact | A batch sent twice | `df.duplicated()`, `drop_duplicates()` |
| Normalized | `John SMITH` vs `john smith ` | Standardize, then exact |
| Duplicate key, conflicting values | Same `customer_id`, two addresses | Survivorship rule (latest, most complete, trusted source) |
| Fuzzy | `Jon Smith, 1984-03-02, 94105` vs `John Smtih, 1984-03-02, 94105` | Similarity, blocking, scoring |

### String similarity

**Levenshtein distance** counts the minimum single-character insertions, deletions and substitutions to turn one string into the other, computed by dynamic programming in $O(|a|\,|b|)$ time.
Normalize it to a similarity with $1 - d/\max(|a|, |b|)$.
A transposition (`MARTHA`, `MARHTA`) costs 2; the Damerau variant counts it as 1.

**Jaro similarity** counts characters that match within a window of $\lfloor \max(|a|,|b|)/2 \rfloor - 1$ positions ($m$ matches, $t$ half-transpositions):

$$
\text{Jaro} = \frac{1}{3}\left(\frac{m}{|a|} + \frac{m}{|b|} + \frac{m - t}{m}\right),
$$

and **Jaro-Winkler** boosts pairs that share a prefix of length $\ell \le 4$, because typos are rarer at the start of names:

$$
\text{JW} = \text{Jaro} + \ell\, p\, (1 - \text{Jaro}), \qquad p = 0.1 .
$$

**Token-based measures** split strings into words (or character $n$-grams) and compare sets: Jaccard $|A \cap B| / |A \cup B|$, or "token set ratio" variants in RapidFuzz.
They ignore word order, so `John Smith` and `Smith, John` score 1.0 while their Jaro-Winkler similarity is only 0.52.

| Field | Good comparator |
| :--- | :--- |
| Person first and last names | Jaro-Winkler, plus nickname tables and phonetic codes (Soundex, Double Metaphone) |
| Company names, product titles | Token-set similarity after removing stop tokens (`inc`, `ltd`, `the`) |
| Addresses | Parse into components first, then compare components |
| Dates of birth | Exact, plus "one day off" and "day and month swapped" levels |
| Emails, phones, ids | Exact after normalization |
| Free text | TF-IDF or embedding cosine similarity |

> [!info] Covered in depth elsewhere
> The dynamic-programming algorithm for edit distance is a standard interview problem; see [TDE LeetCode 72, Edit Distance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/02-Practice-Platforms/LeetCode/Problems/0072-Edit-Distance.md).
> Distance and similarity measures in general are in [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md).

### Blocking

With $n$ records there are $n(n-1)/2$ pairs, which is about $5 \times 10^{11}$ for a million records.
**Blocking** compares only records that share a blocking key (same postcode, same birth year and last-name initial, same phonetic code).
It trades recall for speed: a true pair whose key fields disagree (a mistyped postcode) is never compared.
The fix is several independent blocking passes, unioned, so a pair missed by one key is caught by another.
Measure blocking on labeled data by **pair reduction** (candidate pairs / all pairs) and **pair recall** (true pairs among candidates / all true pairs).
More advanced schemes include sorted neighborhoods and locality-sensitive hashing on $n$-gram sets (MinHash).

### Fellegi-Sunter scoring

For each field $k$, define

$$
m_k = P(\text{field } k \text{ agrees} \mid \text{match}), \qquad u_k = P(\text{field } k \text{ agrees} \mid \text{non-match}).
$$

Assuming fields are conditionally independent given match status, the log-likelihood ratio of a comparison vector is a sum of field weights:

$$
W = \sum_k \begin{cases} \log_2 (m_k / u_k) & \text{if field } k \text{ agrees} \\ \log_2 \big((1 - m_k)/(1 - u_k)\big) & \text{if it disagrees.} \end{cases}
$$

Adding the prior log-odds $\log_2\frac{P(\text{match})}{P(\text{non-match})}$ turns $W$ into posterior log-odds, which is naive Bayes in disguise.

- $m_k$ is below 1 because of typos and changes (people move, so the postcode $m$ is lower than the birth date $m$).
- $u_k$ is the chance coincidence rate: about 1/365 for birthday, larger for a common surname, and close to 1 for any field you blocked on, because every candidate pair already agrees on it.
- Fellegi and Sunter showed that the optimal rule uses two thresholds: match above the upper, non-match below the lower, and **clerical review** in between, which minimizes the review volume for given error rates.

The $m$ and $u$ values are learned from a labeled sample or, without labels, by EM on the comparison vectors; [Splink](https://moj-analytical-services.github.io/splink/) implements the unsupervised version at scale with DuckDB or Spark.
With enough labels, any classifier (logistic regression, gradient boosting) on the similarity features also works and relaxes the independence assumption.

> [!tip] Intuition
> Agreeing on a rare value is strong evidence; agreeing on a common one is weak.
> Two people both called "John Smith" prove little; two people both born on 1984-03-02 in the same postcode prove a lot.

### Clustering and transitivity

Pairwise decisions are not transitive: A matches B and B matches C does not mean A matches C.
Grouping matches by **connected components** (union-find) merges the whole chain, which can glue different entities together through intermediate near-duplicates.
Defenses: higher thresholds for merging, requiring a minimum average within-cluster similarity, splitting large or low-density clusters, and reviewing every cluster above a size limit.

After clustering, **survivorship rules** pick each field's value for the golden record (most recent address, most complete name, value from the most trusted source), and the mapping from source ids to entity ids is stored so the decision is auditable and reversible.

### Inconsistent category labels

Free-text categories (`Calif`, `california`, `CA`) are entity resolution on a tiny scale: map each raw label to one of a known list of canonical values.
Fuzzy matching is good at proposing mappings and bad at deciding them: high scores happen for wrong entities (`Washington DC` to `Washington`), and correct abbreviations score low (`CA` to `California`).
Use fuzzy scores to draft an explicit mapping table, review it, and make the cleaning step fail on unmapped labels.

### Evaluation

Count pairwise precision (true matched pairs over predicted matched pairs) and recall (true matched pairs found over all true pairs) on a labeled sample, or cluster-level metrics (B-cubed precision and recall) when clusters matter.
Because non-matching pairs vastly outnumber matches, never quote accuracy (see [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md)).

## Worked examples

All numbers below are computed in [code/deduplication_and_entity_resolution.py](code/deduplication_and_entity_resolution.py), whose similarity functions are written from scratch.

### Example 1: similarity measures on classic pairs

| Pair | Levenshtein | Normalized Levenshtein | Jaro | Jaro-Winkler |
| :--- | ---: | ---: | ---: | ---: |
| MARTHA / MARHTA | 2 | 0.667 | 0.944 | 0.961 |
| DWAYNE / DUANE | 2 | 0.667 | 0.822 | 0.840 |
| DIXON / DICKSONX | 4 | 0.500 | 0.767 | 0.813 |

The Jaro and Jaro-Winkler values match the standard values usually quoted from Winkler's work.
Levenshtein treats the MARTHA transposition as two edits, while Jaro counts it as a half-transposition pair and stays high.
`John Smith` versus `Smith, John` scores 0.52 on Jaro-Winkler and 1.0 on token Jaccard.

### Example 2: exact deduplication and blocking

1,000 people (first name, last name, postcode, date of birth) plus 300 duplicates with typos, nicknames (`William` to `bill`), postcode slips (10 percent), date slips (5 percent) and random upper-casing of surnames: 1,300 records and 300 true duplicate pairs.

- `drop_duplicates` finds 48 duplicates; after lowercasing names, 93.
  More than two thirds of the duplicates are fuzzy.
- All pairs: 844,350.
- Blocking on postcode: 13,854 candidate pairs, but pair recall only 0.890, because postcode slips put duplicates in different blocks.
- Postcode OR (birth year and last-name initial): 15,294 pairs (55 times fewer than all pairs) with pair recall 1.000.

### Example 3: Fellegi-Sunter weights and thresholds

Over the 15,294 candidate pairs (300 of them true matches), with agreement defined as Jaro-Winkler at least 0.85 for first names and 0.9 for last names, and exact equality for postcode and birth date, the Laplace-smoothed estimates are:

| Field | $m$ | $u$ | Agree weight (bits) | Disagree weight (bits) |
| :--- | ---: | ---: | ---: | ---: |
| First name | 0.964 | 0.042 | 4.51 | -4.72 |
| Last name | 0.950 | 0.085 | 3.48 | -4.20 |
| Postcode | 0.887 | 0.906 | -0.03 | 0.26 |
| Date of birth | 0.960 | 0.000 | 13.81 | -4.65 |

Postcode carries no information here, because most candidate pairs were blocked on it, so they agree on it whether they match or not.
The birth date is decisive: two random people in the candidate set almost never share one.
The prior log-odds that a candidate pair is a match is -5.64 bits (300 in 15,294).

| Threshold (bits) | Precision | Recall |
| ---: | ---: | ---: |
| 0 | 0.838 | 1.000 |
| 4 | 1.000 | 0.963 |
| 15 | 1.000 | 0.883 |

The band between 0 and 4 bits holds 69 pairs, of which 11 are true matches: these are pairs whose names agree but whose birth dates differ, either a typo in the date (a true match) or two different people with the same name.
No automatic rule can separate them with these fields; this is exactly the band Fellegi and Sunter send to clerical review, and reviewing 69 pairs is cheap compared with 15,294.

### Example 4: chaining through transitivity

Five names, matched pairwise when Jaro-Winkler is at least 0.92: `Jon Smith` to `John Smith` to `John Smyth` to `Joan Smyth` to `Joanne Smythe`.
Each link is plausible, the two ends are not similar enough to match directly, and connected components merge all five into one cluster.

### Example 5: fuzzy matching category labels

Matching raw state labels to a canonical list by Jaro-Winkler:

| Raw | Best match | Score |
| :--- | :--- | ---: |
| california | California | 1.000 |
| Calif | California | 0.900 |
| CA | California | 0.787 |
| newyork | New York | 0.971 |
| New York City | New York | 0.923 |
| Tex. | Texas | 0.907 |
| Washington DC | Washington | 0.954 |
| W. Virginia | Virginia | 0.933 |

With a 0.9 cut-off, nine labels map automatically and one goes to review, but two of the automatic mappings are wrong (`Washington DC` is not the state, and `W. Virginia` is West Virginia), and the correct abbreviation `CA` scores lowest.
The scores drafted the mapping; a person has to finish it.

## Pitfalls

- **Matching before standardizing.**
  Case, Unicode, whitespace and format differences masquerade as fuzziness; normalize first.
- **One blocking key.**
  A single typo in the key loses the pair forever; union several independent keys and measure pair recall.
- **Treating similarity scores as probabilities.**
  A Jaro-Winkler of 0.9 is not a 90 percent chance of a match; calibrate scores against labeled pairs.
- **Weighting fields equally.**
  Agreement on rare values matters more than on common ones; use $m$ and $u$ weights or a trained classifier, and value-specific $u$ for very common names.
- **Using blocked fields as evidence.**
  Within blocks they agree by construction; their weight should come out near zero.
- **Trusting transitive closure.**
  Inspect large clusters and chains; add cluster-level checks.
- **Evaluating with accuracy, or on easy pairs only.**
  Use pairwise or B-cubed precision and recall on a labeled sample that includes hard cases.
- **Merging destructively.**
  Keep source records and a mapping table from source ids to entity ids so merges can be undone.

## Flashcards

#flashcards/ds/wr

What does Levenshtein distance count?
?
The minimum number of single-character insertions, deletions and substitutions that turn one string into the other.

Why does Jaro-Winkler suit person names?
?
It tolerates transposed and nearby characters and adds a bonus for a shared prefix of up to four characters, where typos are rarer.

When should you prefer a token-based similarity?
?
When word order varies, as in `John Smith` versus `Smith, John` or company names; token sets ignore order.

What problem does blocking solve, and what does it cost?
?
It avoids the quadratic number of pairwise comparisons by comparing only records that share a key, at the cost of missing true pairs whose key fields disagree.

How do you recover recall lost to blocking?
?
Union several independent blocking keys, so a pair missed by one key is caught by another, and measure pair recall on labeled data.

Define m and u in the Fellegi-Sunter model.
?
$m$ is the probability a field agrees for a true match; $u$ is the probability it agrees for a non-match (chance coincidence).
The agreement weight is $\log_2(m/u)$.

Why should a field you blocked on get almost no weight?
?
All candidate pairs agree on it by construction, so its $u$ is close to its $m$ and the likelihood ratio is near 1.

What are the three decisions in Fellegi-Sunter classification?
?
Match above an upper threshold, non-match below a lower threshold, and clerical review in between.

Why can connected-component clustering merge different entities?
?
Pairwise matches are not transitive; a chain of individually plausible links can connect records whose ends are clearly different.

How should fuzzy matching be used to clean category labels?
?
To propose a mapping table that a person reviews; high scores can still be wrong entities, and correct abbreviations can score low.

## Connections

- Before this: [Text Cleaning and Regular Expressions](08-Text-Cleaning-and-Regular-Expressions.md) and [Data Cleaning Workflow](04-Data-Cleaning-Workflow.md).
- Next: [Data Validation and Contracts](10-Data-Validation-and-Contracts.md) for uniqueness constraints, [Naive Bayes](../09-Supervised-Learning/04-Naive-Bayes.md) for the model behind Fellegi-Sunter, and [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) for matching free text.
- Related: [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for pairwise evaluation, and [pandas Joins, Merges and Concatenation](../03-Python-Data-Stack/06-pandas-Joins-Merges-and-Concatenation.md) for exact-key joins.
- In The-Distinguished-Engineer: [edit distance by dynamic programming](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/03-Data-Structures-Algorithms/02-Practice-Platforms/LeetCode/Problems/0072-Edit-Distance.md).
- In The-Data-Engineer: [master data management and identity pipelines](https://github.com/shreejitverma/The-Data-Engineer) for entity resolution as a production service.
- Labs: [record linkage in Cleaning Data in Python](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python/Record_linkage.py) and [text and categorical data problems](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python/Text_and_categorical_data_problems.py).

## Further reading

- Christen, *Data Matching* (Springer, 2012): the whole pipeline, from standardization and blocking to evaluation.
- Fellegi and Sunter, "A Theory for Record Linkage", *JASA* 64 (1969): the probabilistic model and the optimal three-way decision rule.
- Winkler, "String Comparator Metrics and Enhanced Decision Rules in the Fellegi-Sunter Model of Record Linkage", ASA Proceedings of the Section on Survey Research Methods (1990).
- Jaro, "Advances in Record-Linkage Methodology as Applied to Matching the 1985 Census of Tampa, Florida", *JASA* 84 (1989).
- [Splink documentation](https://moj-analytical-services.github.io/splink/): unsupervised Fellegi-Sunter at scale; also the [Python Record Linkage Toolkit](https://recordlinkage.readthedocs.io/en/latest/), [dedupe](https://docs.dedupe.io/en/latest/) and [RapidFuzz](https://rapidfuzz.github.io/RapidFuzz/).
