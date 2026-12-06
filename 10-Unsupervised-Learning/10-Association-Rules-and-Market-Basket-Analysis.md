---
type: concept
level: core
track: [analyst, product]
status: solid
prereqs: [correlation-association-and-contingency-tables]
est_hours: 2.5
sources: [Agrawal Imielinski and Swami - Mining association rules between sets of items in large databases - SIGMOD 1993, Agrawal and Srikant - Fast algorithms for mining association rules - VLDB 1994, Brin Motwani and Silverstein - Beyond market baskets generalizing association rules to correlations - SIGMOD 1997, Han Pei and Yin - Mining frequent patterns without candidate generation - SIGMOD 2000, Webb - Discovering significant patterns - Machine Learning 2007, Leskovec Rajaraman and Ullman - Mining of Massive Datasets ch 6]
---

# Association Rules and Market Basket Analysis

Association rules mine transaction data for statements like "baskets with diapers also contain beer 75 percent of the time".
The algorithms are simple and fast; the hard part is that most rules they produce are obvious, redundant or produced by chance, so the craft is in the metrics and the filtering.

## TL;DR

- Support is how often an itemset appears, confidence is $P(Y \mid X)$, and lift is confidence divided by $P(Y)$: lift above 1 means $X$ and $Y$ occur together more than independence predicts.
- High confidence alone is meaningless when $Y$ is popular: a rule can have 75 percent confidence and still mark a negative association (lift below 1).
- Apriori finds frequent itemsets level by level, using the fact that every subset of a frequent itemset is frequent to prune candidates; FP-growth avoids candidate generation altogether.
- Mining thousands of item pairs is thousands of implicit hypothesis tests: correct for all pairs you could have found, not just the ones that passed the support filter.
- Rules describe co-occurrence, not cause: test a cross-sell or layout change with an experiment before acting on it.

## Learning objectives

- Compute support, confidence, lift, leverage and conviction for a rule and explain what each one captures.
- Implement Apriori and explain the anti-monotone property that makes it efficient.
- Explain how FP-growth and Eclat differ from Apriori.
- Recognize spurious, redundant and popularity-driven rules, and filter them statistically.
- Turn rules into decisions responsibly: recommendations, bundles, layout, and experiments.

## Core concepts

### Transactions and itemsets

A dataset is a list of transactions (baskets), each a set of items.
An itemset $X$ is any set of items; its **support** is the fraction of baskets that contain all of it:

$$
\text{supp}(X) = \frac{|\{t : X \subseteq t\}|}{N}.
$$

A rule $X \Rightarrow Y$ with disjoint itemsets says "baskets containing $X$ tend to contain $Y$".
The same machinery works for any set-valued data: pages visited in a session, symptoms in a record, features used by an account, courses taken by a student.

### Rule metrics

| Metric | Formula | Meaning | Independence value |
| :--- | :--- | :--- | :--- |
| Support | $\text{supp}(X \cup Y)$ | How common the whole pattern is | $\text{supp}(X)\,\text{supp}(Y)$ |
| Confidence | $\frac{\text{supp}(X \cup Y)}{\text{supp}(X)} = \hat P(Y \mid X)$ | How often the rule holds when it applies | $\text{supp}(Y)$ |
| Lift | $\frac{\text{conf}(X \Rightarrow Y)}{\text{supp}(Y)}$ | How much $X$ raises the chance of $Y$; symmetric in $X$ and $Y$ | 1 |
| Leverage | $\text{supp}(X \cup Y) - \text{supp}(X)\,\text{supp}(Y)$ | Extra co-occurrence in absolute terms | 0 |
| Conviction | $\frac{1 - \text{supp}(Y)}{1 - \text{conf}(X \Rightarrow Y)}$ | How often the rule would be wrong under independence versus how often it is; infinite for exact rules | 1 |

Lift is the usual ranking metric, but it inflates for rare items (two items that each appear once, together, have huge lift), so combine it with a minimum support or with leverage.
Lift is a ratio of observed to expected co-occurrence, the same quantity behind pointwise mutual information; see [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md) for the $2 \times 2$-table view.

> [!warning] Confidence ignores the base rate
> If 90 percent of customers buy coffee, any rule ending in "coffee" will have high confidence.
> Always compare confidence with the consequent's support, which is what lift does.

### Apriori

Support is **anti-monotone**: adding an item can only keep or lower it.
So every subset of a frequent itemset is frequent, and any candidate with an infrequent subset can be discarded without counting it (Agrawal and Srikant 1994).

```mermaid
flowchart TD
    A[Count single items; keep those with support at least min_support] --> B[k = 2]
    B --> C[Join: merge frequent k-1 itemsets that share k-2 items]
    C --> D[Prune: drop candidates with any infrequent k-1 subset]
    D --> E[Scan baskets: count surviving candidates]
    E --> F[Keep frequent k-itemsets]
    F --> G{Any found?}
    G -- yes --> H[k = k + 1] --> C
    G -- no --> I[Generate rules from each frequent itemset; filter by confidence and lift]
```

Rules come from frequent itemsets: for each frequent $Z$ and each nonempty proper subset $X \subset Z$, test $X \Rightarrow Z \setminus X$.
All the supports needed are already counted.

Apriori needs one pass over the data per level and can generate huge candidate sets when `min_support` is low; the minimum support is the main dial between runtime and completeness.

### FP-growth and Eclat

- **FP-growth** (Han, Pei and Yin 2000) compresses the transactions into a prefix tree ordered by item frequency, then mines frequent itemsets recursively from conditional trees, with only two data passes and no candidate generation; it is usually much faster at low support.
- **Eclat** (Zaki 2000) stores, for each itemset, the list of transaction ids containing it, and computes supports by intersecting lists; it is efficient in memory-rich, moderately sized settings.

All three return the same frequent itemsets; they differ only in speed and memory.
In Python, `mlxtend` provides `apriori`, `fpgrowth` and `association_rules`, and Spark MLlib provides a distributed `FPGrowth`.
`mlxtend` is not installed in this environment, so this snippet is not executed and no number in this note comes from it:

```python
# Not executed here: requires `pip install mlxtend`.
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

te = TransactionEncoder()
onehot = pd.DataFrame(te.fit(baskets).transform(baskets), columns=te.columns_)
itemsets = fpgrowth(onehot, min_support=0.02, use_colnames=True)
rules = association_rules(itemsets, metric="lift", min_threshold=1.5)
```

### Why most rules are noise

1. **Multiple testing.**
   With $m$ items there are $m(m-1)/2$ pairs; with 1,000 items that is about half a million implicit hypotheses.
   Some pairs will co-occur far above expectation by chance, and the support threshold selects exactly those.
   Test each rule (Fisher's exact test on its $2 \times 2$ table) and control the false discovery rate over **every** pair you could have reported, not only the survivors of the support filter (Webb 2007).
2. **Redundancy.**
   If $\{A\} \Rightarrow \{B\}$ holds, then $\{A, C\} \Rightarrow \{B\}$ for a popular, unrelated $C$ usually holds too, with similar confidence.
   Keep a longer rule only if it improves confidence over all its sub-rules by a meaningful margin.
3. **Popularity and confounding.**
   Very popular items co-occur with everything; seasonal or promotional effects make items co-occur without any affinity.
   Stratify by time, store or promotion before trusting a rule.
4. **Direction and cause.**
   Lift is symmetric, so a rule says nothing about which item drives the other, and nothing about what happens if you intervene.

### From rules to decisions

- **Recommendations**: "frequently bought together" is a strong baseline for item-to-item recommendations and cold sessions; compare it with collaborative filtering in [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md).
- **Bundles, promotions and layout**: test them; a rule is a hypothesis about co-purchase, and the decision needs the causal effect, measured with an [A/B test](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md).
- **Features**: item co-occurrence counts or rule matches can feed a supervised model.
- **Segmentation**: rules within customer segments often differ from global rules (see [Customer Analytics and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md)).

## Worked examples

All numbers below are computed in [code/association_rules_and_market_basket_analysis.py](code/association_rules_and_market_basket_analysis.py).

### Example 1: rule metrics by hand

Five baskets (the classic textbook example):

| Basket | Items |
| :--- | :--- |
| 1 | bread, milk |
| 2 | bread, diapers, beer, eggs |
| 3 | milk, diapers, beer, cola |
| 4 | bread, milk, diapers, beer |
| 5 | bread, milk, diapers, cola |

For $\{\text{diapers}\} \Rightarrow \{\text{beer}\}$: diapers appear in 4 baskets, beer in 3, both in 3.

- Support $= 3/5 = 0.60$, confidence $= 3/4 = 0.75$, lift $= 0.75/0.6 = 1.25$.
- Leverage $= 0.6 - 0.8 \times 0.6 = 0.12$; conviction $= (1 - 0.6)/(1 - 0.75) = 1.60$.

For $\{\text{milk}, \text{diapers}\} \Rightarrow \{\text{beer}\}$: support 0.40, confidence 0.67, lift 1.11, leverage 0.04, conviction 1.20.
Adding milk to the antecedent makes the rule weaker on every metric.

### Example 2: high confidence, negative association

A variant of Brin, Motwani and Silverstein's tea and coffee example: of 1,000 customers, 200 drink tea, 900 drink coffee, and 150 drink both.

- $\text{conf}(\text{tea} \Rightarrow \text{coffee}) = 150/200 = 0.75$, which sounds like a strong rule.
- But $P(\text{coffee}) = 0.90$, so lift $= 0.75/0.90 \approx 0.83$: tea drinkers are less likely than average to drink coffee.
- Among non-tea drinkers, $P(\text{coffee}) = 750/800 = 0.9375$.

A confidence threshold alone would promote a rule pointing the wrong way.

### Example 3: Apriori on synthetic baskets

The example file implements Apriori in about 30 lines of pure Python and checks it against brute-force enumeration.
On the five-basket data at minimum support 0.6 it finds 8 frequent itemsets (4 items and 4 pairs), identical to brute force.

On 2,000 synthetic baskets over 30 items with skewed popularity and two planted bundles ($\{i20, i21, i22\}$ in 8 percent of baskets, $\{i25, i26\}$ in 5 percent), at minimum support 0.02:

| Level | Candidates counted | Frequent |
| :--- | :--- | :--- |
| 1 | 30 | 27 |
| 2 | 351 | 16 |
| 3 | 6 | 4 |
| 4 | 1 | 1 |
| 5 | 0 | 0 |

Apriori counted 388 candidates in total, against 31,930 possible itemsets of size up to 4, and returned exactly the 48 frequent itemsets brute force finds.
Pruning is why: only 6 of the possible 3-itemsets had all their pairs frequent.

At confidence at least 0.5 there are 26 rules, every one predicting part of a planted bundle, with lift at least 6.7.
But 12 of the 26 merely add i00, the most popular item (support 0.32), to the antecedent of a bundle rule, changing its confidence by between $-0.06$ and $+0.05$.
They are redundant: the bundle rule without i00 says the same thing.

### Example 4: rules from pure noise

500 baskets over 50 items, each item included independently with probability 0.05, so every true lift is 1.

- At minimum support 0.01 (5 baskets), Apriori finds 9 frequent pairs out of 1,225 possible, and every one has lift at least 2.8.
- Testing only those 9 pairs with Fisher's exact test and Benjamini-Hochberg correction declares all 9 significant: the support filter already selected the lucky pairs, so testing only the survivors is circular.
- Testing all 1,225 pairs, 33 have raw $p < 0.05$, and after Benjamini-Hochberg correction over all of them, none survives.

Correct over the full family of pairs you searched, or validate rules on a holdout set of baskets.

## Pitfalls

- **Ranking by confidence.**
  Popular consequents get high confidence for free; rank by lift or leverage with a support floor.
- **Setting min support too low or too high.**
  Too low explodes runtime and fills the output with chance co-occurrences of rare items; too high finds only the obvious; tune it so the output is reviewable, and handle rare-but-important items separately.
- **Testing only the rules that survived the filter.**
  The support threshold selects lucky pairs; correct over all candidate pairs or validate on held-out baskets.
- **Keeping redundant rules.**
  Prune rules whose confidence does not beat their simpler sub-rules.
- **Ignoring time and promotions.**
  A promotion that bundles two items creates a strong rule that disappears when it ends; mine within stable periods and compare.
- **Treating rules as causal.**
  Moving beer next to diapers is an intervention; test it.
- **Mining at the wrong item granularity.**
  SKUs are too fine (every size and color is its own item) and departments too coarse; roll items up to a level where patterns can recur.

## Flashcards

#flashcards/ds/unsup

Define support, confidence and lift for a rule $X \Rightarrow Y$.
?
Support: fraction of baskets containing $X \cup Y$.
Confidence: $\text{supp}(X \cup Y)/\text{supp}(X)$, an estimate of $P(Y \mid X)$.
Lift: confidence divided by $\text{supp}(Y)$; above 1 means positive association.

How can a rule have 75 percent confidence and a negative association?
?
When the consequent is even more common overall: tea implies coffee with confidence 0.75, but 90 percent of all customers drink coffee, so lift is 0.83.

What property makes Apriori efficient?
?
Support is anti-monotone: every subset of a frequent itemset is frequent, so candidates with an infrequent subset are pruned without counting.

How does FP-growth differ from Apriori?
?
It compresses transactions into a frequency-ordered prefix tree and mines it recursively, with two data passes and no candidate generation; the frequent itemsets are identical.

What is conviction, and when is it infinite?
?
$(1 - \text{supp}(Y))/(1 - \text{conf})$: the ratio of expected to observed rule failures; it is infinite for rules that never fail.

Why do mined rules need a multiple-testing correction over all pairs, not just frequent ones?
?
The support filter selects pairs that co-occurred unusually often by chance, so testing only them is circular; with 50 independent items, all 9 frequent pairs passed a correction over the survivors and none passed over all 1,225 pairs.

What is a redundant rule?
?
A rule whose antecedent adds items to a simpler rule without meaningfully improving confidence, often by including a very popular item.

Why is a strong association rule not enough to justify moving products together?
?
Rules measure co-occurrence, which can come from popularity, promotions, seasonality or confounding; the effect of an intervention needs an experiment.

## Connections

- Before this: [Correlation, Association and Contingency Tables](../06-Statistics-for-Data-Science/07-Correlation-Association-and-Contingency-Tables.md) for $2 \times 2$ tables and Fisher's exact test.
- Next: [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md), where co-occurrence becomes item-item similarity and matrix factorization, and [AB Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md) for testing a bundle or layout.
- Related: [Customer Analytics and Segmentation](../15-Applied-Domains/07-Customer-Analytics-Churn-CLV-and-Segmentation.md) for segment-level rules.
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for the theory of false discovery rate control.
- In The-Data-Engineer: [the vault](https://github.com/shreejitverma/The-Data-Engineer) for computing co-occurrence counts with SQL at warehouse scale.
- Labs: the archive has no market-basket lab, so [the example file](code/association_rules_and_market_basket_analysis.py) is the lab: rerun it with your own baskets and thresholds.

## Further reading

- Leskovec, Rajaraman and Ullman, *Mining of Massive Datasets*, chapter 6: frequent itemsets, Apriori and its scalable variants; free online.
- Agrawal, Imielinski and Swami, "Mining association rules between sets of items in large databases", SIGMOD (1993), and Agrawal and Srikant, "Fast algorithms for mining association rules", VLDB (1994).
- Brin, Motwani and Silverstein, "Beyond market baskets: generalizing association rules to correlations", SIGMOD (1997): the tea and coffee example and lift.
- Han, Pei and Yin, "Mining frequent patterns without candidate generation", SIGMOD (2000): FP-growth.
- Webb, "Discovering significant patterns", *Machine Learning* 68 (2007): statistical testing of rules.
- Tan, Steinbach, Karpatne and Kumar, *Introduction to Data Mining*, 2nd ed., chapters on association analysis: the source of the five-basket example.
