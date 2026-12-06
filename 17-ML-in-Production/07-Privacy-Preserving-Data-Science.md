---
type: concept
level: advanced
track: [analyst, product, ml]
status: solid
prereqs: [ethics-privacy-and-responsible-data-science, fairness-and-bias-in-machine-learning]
est_hours: 4
sources: [Dwork and Roth - The Algorithmic Foundations of Differential Privacy - 2014, Dwork McSherry Nissim and Smith - Calibrating Noise to Sensitivity in Private Data Analysis - TCC 2006, Sweeney - k-Anonymity - A Model for Protecting Privacy - IJUFKS 2002, Machanavajjhala et al - l-Diversity - Privacy Beyond k-Anonymity - ICDE 2006, Narayanan and Shmatikov - Robust De-anonymization of Large Sparse Datasets - IEEE S&P 2008, McMahan et al - Communication-Efficient Learning of Deep Networks from Decentralized Data - AISTATS 2017, Stadler Oprisanu and Troncoso - Synthetic Data - Anonymisation Groundhog Day - USENIX Security 2022]
---

# Privacy-Preserving Data Science

Removing names does not make data anonymous.
This note covers why de-identification fails, the mathematical alternative (differential privacy), and two architectural tools, federated learning and synthetic data, with the trade-offs a data scientist has to quantify.

## TL;DR

- Quasi-identifiers re-identify people: in a simulated city of 50,000 people across 40 ZIP codes, 97.3 percent are unique on (ZIP, birth date, sex) alone.
- k-anonymity generalizes quasi-identifiers until every record shares them with at least $k-1$ others, but it fails against homogeneity (everyone in a class has the same diagnosis), background knowledge and linkage with other releases.
- Differential privacy bounds how much any one person's data can change the output: the Laplace mechanism adds noise with scale $\Delta f / \varepsilon$, so a count at $\varepsilon = 0.1$ is off by 10 on average, and at $\varepsilon = 1$ by 1.
- Privacy loss adds up across queries (sequential composition), so $\varepsilon$ is a budget: ten counts under a total $\varepsilon = 1$ each get $\varepsilon = 0.1$ and ten times the noise.
- Federated learning moves the model to the data: federated averaging over five clients matched centralized training (both AUC about 0.93) while the smallest client alone reached about 0.85; it is not private by itself without secure aggregation and differential privacy.
- Synthetic data is a utility and privacy trade-off, not a free pass: a Gaussian copula kept the model-relevant structure (train-on-synthetic AUC about 0.76, matching training on real) where independent marginals destroyed it, and neither comes with a formal guarantee unless generated with differential privacy.

## Learning objectives

- Explain linkage and re-identification attacks and measure uniqueness on quasi-identifiers.
- Apply k-anonymity and l-diversity, and describe how each fails.
- State the definition of differential privacy, apply the Laplace mechanism, and compute sensitivity for counts and bounded means.
- Manage a privacy budget with sequential composition and use randomized response for local privacy.
- Describe federated averaging and what it does and does not protect.
- Evaluate synthetic data for utility (train on synthetic, test on real) and privacy risk.

## Core concepts

### Why de-identification fails

A **direct identifier** names a person (name, email, account number).
A **quasi-identifier** does not on its own, but combinations do: ZIP code, birth date, sex, job title, a few purchase timestamps.
Sweeney showed in the late 1990s that ZIP code, birth date and sex identify most of the US population, and re-identified a governor's medical record by linking "anonymized" hospital data with a voter roll.
Narayanan and Shmatikov (2008) re-identified Netflix Prize users from a handful of movie ratings and dates by linking with public IMDb reviews.

The lesson: in high-dimensional or sparse data almost every record is unique, and any external dataset sharing a few columns becomes a key.

> [!warning] Pseudonymization is not anonymization
> Replacing a name with a hash keeps every row linkable: the same person gets the same hash in every table.
> Under GDPR, pseudonymized data is still personal data; see [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md).

### k-anonymity and its failures

A release is **k-anonymous** (Sweeney, 2002) if every combination of quasi-identifier values appears in at least $k$ records.
It is achieved by **generalization** (ZIP 10237 to 102**, birth date to decade) and **suppression** (dropping rare rows).

| Attack | How it works | Patch | Patch's limit |
| :--- | :--- | :--- | :--- |
| Homogeneity | All $k$ records in a class share the sensitive value | l-diversity: at least $l$ distinct sensitive values per class (Machanavajjhala et al., 2006) | Values can be distinct but semantically similar |
| Background knowledge | The attacker knows the target is unlikely to have some values | l-diversity, t-closeness (class distribution close to the overall, Li et al., 2007) | Utility drops fast |
| Composition | Two k-anonymous releases of overlapping data are joined | None within the syntactic framework | Fundamental |
| High dimensionality | Many quasi-identifiers force so much generalization the data is useless | None | Fundamental (Aggarwal, 2005) |

These are **syntactic** definitions: properties of the released table, not of the process, and they assume you know which columns the attacker has.
Differential privacy replaces them with a guarantee about the process that holds whatever the attacker knows.

### Differential privacy

A randomized mechanism $M$ is **$\varepsilon$-differentially private** (Dwork, McSherry, Nissim and Smith, 2006) if for any two datasets $D$ and $D'$ differing in one person's record, and any set of outputs $S$,

$$
P(M(D) \in S) \le e^{\varepsilon} \, P(M(D') \in S).
$$

> [!tip] Intuition
> Whatever the analysis reveals, it would have revealed almost the same thing had you not been in the data.
> Small $\varepsilon$ means "almost the same"; $\varepsilon = 1$ allows the odds of any conclusion about you to change by a factor of at most $e \approx 2.72$.

The **sensitivity** $\Delta f$ of a query $f$ is the most one person can change its value.
This note uses the replace-one convention: neighboring datasets have the same public size $n$ and differ in one record's value.
Under the add-or-remove-one convention, $n$ is itself private, a disjoint histogram has sensitivity 1, and a mean needs a different treatment.
The **Laplace mechanism** releases $f(D) + \text{Laplace}(0, \Delta f / \varepsilon)$.

| Query | Sensitivity | Laplace scale at $\varepsilon$ | Expected absolute error |
| :--- | :--- | :--- | :--- |
| Count of rows matching a condition | 1 | $1/\varepsilon$ | $1/\varepsilon$ |
| Sum of values clipped to $[0, B]$ | $B$ | $B/\varepsilon$ | $B/\varepsilon$ |
| Mean of $n$ values clipped to $[0, B]$, $n$ public | $B/n$ | $B/(n\varepsilon)$ | $B/(n\varepsilon)$ |
| Histogram with disjoint bins | 2 (one person leaves one bin and enters another) | $2/\varepsilon$ per bin | $2/\varepsilon$ per bin |

Clipping is what makes sensitivity finite; it biases the answer, so choose bounds from domain knowledge, not from the private data.
Noise relative to the answer shrinks with $n$: DP is cheap for large aggregates and expensive for small groups and individual rows.

**Composition** is what makes $\varepsilon$ a budget:

- Sequential: running mechanisms with $\varepsilon_1, \dots, \varepsilon_k$ on the same data is $(\sum \varepsilon_i)$-DP.
- Parallel: mechanisms on disjoint subsets cost only $\max \varepsilon_i$.
- Post-processing: anything computed from a DP output stays DP at no extra cost.

Advanced composition and Renyi or zero-concentrated DP give tighter accounting for many queries; DP-SGD (Abadi et al., 2016) applies clipping and Gaussian noise to per-example gradients to train models with a DP guarantee.
The US Census Bureau used differential privacy for the 2020 Census disclosure avoidance system, the largest deployment to date.

**Local DP** adds the noise on the user's device, so the collector never sees true values.
The classic mechanism is randomized response (Warner, 1965): flip a coin; on heads answer truthfully, on tails flip again and answer "yes" on heads.
Then $P(\text{yes}) = \tfrac12 \pi + \tfrac14$, so $\hat\pi = 2\,\widehat{P}(\text{yes}) - \tfrac12$, and the protocol is $\ln 3$-DP because the likelihood ratio of a "yes" for a true yes versus a true no is $0.75 / 0.25 = 3$.
Local DP needs far more data than central DP for the same accuracy.

Libraries: OpenDP, Google's differential-privacy library, Tumult Analytics, and Opacus for DP-SGD in PyTorch.
Not executed here (OpenDP is not installed in this environment):

```python
import opendp.prelude as dp

dp.enable_features("contrib")
count = dp.t.make_count(
    dp.vector_domain(dp.atom_domain(T=str)), dp.symmetric_distance()
) >> dp.m.then_laplace(scale=10.0)  # epsilon = 1/10 for a count
noisy = count(list_of_rows)
```

### Federated learning

Federated learning trains one model across many data holders (phones, hospitals, banks) without pooling raw data.
In **federated averaging** (McMahan et al., 2017) each round:

```mermaid
sequenceDiagram
    participant S as Server
    participant C1 as Client 1
    participant C2 as Client 2
    S->>C1: global weights w
    S->>C2: global weights w
    C1->>C1: a few epochs of SGD on local data
    C2->>C2: a few epochs of SGD on local data
    C1->>S: updated weights w1 (n1 rows)
    C2->>S: updated weights w2 (n2 rows)
    S->>S: w = (n1 w1 + n2 w2) / (n1 + n2)
```

What it protects: raw rows never leave the client.
What it does not: model updates can leak training data (gradient inversion, membership inference, Shokri et al., 2017), so production systems add **secure aggregation** (the server sees only the sum of updates) and **differential privacy** on the updates.
Practical problems: non-identical data across clients slows convergence, clients drop out, and debugging is hard because you cannot look at the data.
Frameworks include Flower, TensorFlow Federated and NVIDIA FLARE.

### Synthetic data

Synthetic data is sampled from a model fitted to real data: from simple marginals, through Gaussian copulas and Bayesian networks, to GANs, VAEs and diffusion models.

| Use | Works when | Fails when |
| :--- | :--- | :--- |
| Sharing data for development and testing | Schema, types and rough distributions matter | Someone draws conclusions from it |
| Training models | The generator captures the feature-label structure | The structure lives in rare segments the generator smooths away |
| Privacy protection | Generated with differential privacy and checked for memorization | Generator overfits and reproduces real rows |

Evaluate on two axes:

- **Utility**: compare marginals and correlations, and train on synthetic, test on real (TSTR) against train on real, test on real (TRTR).
- **Privacy**: distance to the closest real record (near-copies are leaks), membership inference attacks.
  Stadler, Oprisanu and Troncoso (2022) showed that synthetic data without DP gives unpredictable protection, especially for outliers.

## Worked examples

All numbers below are computed in [code/privacy_preserving_data_science.py](code/privacy_preserving_data_science.py).

### Example 1: uniqueness and k-anonymity

A simulated city of 50,000 people: 40 ZIP codes, birth dates spread over 60 years, two sexes, and a diagnosis.

| Quasi-identifiers released | Share of people unique | Smallest class $k$ |
| :--- | ---: | ---: |
| ZIP, full birth date, sex | 0.973 | 1 |
| ZIP, birth year, sex | 2 people | 1 |
| 4-digit ZIP prefix, birth decade, sex | 0 | 993 |

With full birth dates 97.3 percent of people are unique, so a voter roll links almost every record to a name.
Generalizing to a 4-digit ZIP prefix (4 areas of 10 ZIP codes) and birth decade gives $k = 993$ and every class contains all 4 diagnoses ($l = 4$).

A small release shows the homogeneity attack: two classes of 3 records each ($k = 3$), but in one class all three have diabetes ($l = 1$).
Anyone who knows a 1970s-born woman in ZIP 100** is in the data learns her diagnosis.

### Example 2: the Laplace mechanism

A true count of 1,234, released 200,000 times at each privacy level:

| $\varepsilon$ | Laplace scale | Mean absolute error | Share within $\pm 10$ |
| ---: | ---: | ---: | ---: |
| 0.1 | 10 | 9.98 | 0.633 |
| 1 | 1 | 1.00 | 1.000 |
| 5 | 0.2 | 0.20 | 1.000 |

The share within one scale unit is $1 - e^{-1} \approx 0.632$, as theory says.
For neighboring datasets (1,234 versus 1,235) the ratio of output densities never exceeds $e^{1} = 2.7183$ at $\varepsilon = 1$, which is the definition at work.

A mean of 10,000 incomes clipped to $[0, 200{,}000]$ has sensitivity $200{,}000 / 10{,}000 = 20$; the true mean is 58,447 and the $\varepsilon = 1$ release has noise standard deviation $\sqrt2 \times 20 \approx 28.3$, negligible for this aggregate.

### Example 3: a budget, and randomized response

A dashboard of 10 counts under a total budget of $\varepsilon = 1$ gives each count $\varepsilon = 0.1$, so each carries Laplace noise of scale 10 instead of 1: the budget, not the mechanism, sets the accuracy.

Randomized response on 20,000 people with a true "cheated" rate of 12 percent: 6,225 answer yes, a share of 0.31125, so the estimate is $2 \times 0.31125 - 0.5 = 0.1225$ with standard error 0.0065, against 0.0023 without privacy.
Local privacy at $\varepsilon = \ln 3 \approx 1.10$ cost almost a factor of 3 in standard error, so about 8 times the sample size for the same precision.

### Example 4: federated averaging

Five clients with 60, 300, 500, 800 and 1,000 rows and shifted feature distributions train a 20-feature logistic model: 60 rounds, 5 local gradient epochs per round, size-weighted averaging.

| Training | Test AUC |
| :--- | ---: |
| Federated averaging | about 0.93 |
| Centralized (all rows pooled) | about 0.93 |
| Smallest client alone | about 0.85 |

Federation recovers almost all the value of pooling; going it alone costs the small client about 8 points of AUC.

### Example 5: synthetic data utility and risk

A 6,000-row credit table (age, income, debt, default) is split in half; two generators fit the training half and sample 3,000 rows.

| Training data | TSTR AUC on real test | Spearman(income, debt) | Median distance to closest real record |
| :--- | ---: | ---: | ---: |
| Real (TRTR) | about 0.76 | 0.385 | 0 |
| Independent marginals | about 0.63 | -0.009 | 0.130 |
| Gaussian copula | about 0.76 | about 0.38 | about 0.10 |

Marginals look right column by column but break every relationship: the model trained on them learned noise, so its AUC (about 0.63 here) only reflects which way the noise happened to point, and another seed can put it on either side of 0.5.
The copula keeps the rank correlations and the full predictive value while producing new rows; it is still not formally private, because it releases the empirical marginals and correlation matrix exactly.

## Pitfalls

- **Hashing identifiers and calling the data anonymous.**
  Hashes are stable pseudonyms; linkage still works.
- **Assuming the attacker's knowledge.**
  k-anonymity protects only against the quasi-identifiers you listed; differential privacy does not need that assumption.
- **Spending the budget without accounting.**
  Each new query adds to $\varepsilon$; track the cumulative budget per dataset and stop when it is spent.
- **Computing sensitivity from the private data.**
  Clipping bounds must be chosen independently of the data, or the bounds themselves leak.
- **Treating federated learning as private by default.**
  Updates leak; add secure aggregation and DP, and threat-model the server.
- **Releasing synthetic data without a privacy evaluation.**
  Check distance to closest record and membership inference; outliers are the most exposed.
- **Judging synthetic data by marginals.**
  Matching histograms says nothing about relationships; use TSTR and correlation checks.
- **Applying DP to tiny groups and trusting the numbers.**
  Noise of scale 10 on a count of 15 is mostly noise; aggregate or report intervals.

## Flashcards

#flashcards/ds/ops

What is a quasi-identifier?
?
An attribute that does not identify a person alone but does in combination with others, such as ZIP code, birth date and sex.

What does k-anonymity guarantee, and what is the homogeneity attack?
?
Every quasi-identifier combination appears in at least $k$ records; but if all records in a class share the sensitive value, the attacker learns it anyway.

State the definition of $\varepsilon$-differential privacy.
?
For datasets differing in one person and any output set $S$, $P(M(D) \in S) \le e^\varepsilon P(M(D') \in S)$.

What noise does the Laplace mechanism add?
?
Laplace noise with scale $\Delta f / \varepsilon$, where $\Delta f$ is the query's sensitivity; for a count the scale is $1/\varepsilon$.

What is the sensitivity of a mean of $n$ values clipped to $[0, B]$?
?
$B/n$, with $n$ treated as public; clipping is what makes it finite.

What does sequential composition say?
?
Running mechanisms with budgets $\varepsilon_1, \dots, \varepsilon_k$ on the same data gives $(\sum \varepsilon_i)$-DP, so $\varepsilon$ is a budget to allocate across queries.

How does randomized response estimate a rate, and what is its epsilon?
?
With a fair coin, $P(\text{yes}) = \pi/2 + 1/4$, so $\hat\pi = 2\hat P(\text{yes}) - 1/2$; the protocol is $\ln 3$-DP.

What does federated averaging protect, and what does it not?
?
Raw data never leaves the clients; model updates can still leak training data, so secure aggregation and DP are needed for real privacy.

How do you evaluate synthetic data?
?
Utility: compare distributions and correlations, and train on synthetic, test on real.
Privacy: distance to closest real record and membership inference attacks.

## Connections

- Before this: [Ethics, Privacy and Responsible Data Science](../01-Foundations-and-Workflow/06-Ethics-Privacy-and-Responsible-Data-Science.md) for consent, PII and regulation, and [Fairness and Bias](06-Fairness-and-Bias-in-Machine-Learning.md).
- Related: [Data Types, Measurement and Data Quality](../01-Foundations-and-Workflow/04-Data-Types-Measurement-and-Data-Quality.md), [Deduplication and Entity Resolution](../04-Data-Acquisition-and-Wrangling/09-Deduplication-and-Entity-Resolution.md) (the same linkage techniques power re-identification), and [Sampling and the CLT](../06-Statistics-for-Data-Science/03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) for the variance cost of noise.
- In The-Distinguished-Engineer: [AI Safety, Guardrails and Governance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_07_AI_Safety_Guardrails_and_Governance.md) for PII redaction and audit logging, [Cloud Security for AI Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_08_Cloud_Security_for_AI_Systems_Attacks_and_Defenses.md), and [Security and Cryptography](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/11-Security-And-Cryptography) for secure aggregation building blocks.
- Interview practice: [Machine Learning Interview Questions](../18-Interview-Playbook/03-Machine-Learning-Interview-Questions.md).

## Further reading

- Dwork and Roth, [*The Algorithmic Foundations of Differential Privacy*](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf), Foundations and Trends in Theoretical Computer Science, 2014.
- Dwork, McSherry, Nissim and Smith, "Calibrating Noise to Sensitivity in Private Data Analysis", TCC 2006.
- Sweeney, "k-Anonymity: A Model for Protecting Privacy", *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems* 10(5), 2002.
- Machanavajjhala, Gehrke, Kifer and Venkitasubramaniam, "l-Diversity: Privacy Beyond k-Anonymity", ICDE 2006.
- Narayanan and Shmatikov, "Robust De-anonymization of Large Sparse Datasets", IEEE Symposium on Security and Privacy, 2008.
- McMahan, Moore, Ramage, Hampson and Aguera y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017.
- Abadi et al., "Deep Learning with Differential Privacy", ACM CCS 2016.
- Shokri, Stronati, Song and Shmatikov, "Membership Inference Attacks Against Machine Learning Models", IEEE S&P 2017.
- Stadler, Oprisanu and Troncoso, "Synthetic Data: Anonymisation Groundhog Day", USENIX Security 2022.
- Warner, "Randomized Response: A Survey Technique for Eliminating Evasive Answer Bias", *JASA* 60, 1965.
- [OpenDP](https://opendp.org/) and [Flower](https://flower.ai/) documentation.
