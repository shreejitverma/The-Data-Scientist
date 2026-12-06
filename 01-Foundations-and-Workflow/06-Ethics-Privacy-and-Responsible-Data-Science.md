---
type: concept
level: foundation
track: [analyst, product, ml]
status: solid
prereqs: [data-types-measurement-and-data-quality]
est_hours: 2.5
sources: [Sweeney - Simple Demographics Often Identify People Uniquely - CMU Data Privacy Working Paper 3 2000, Sweeney - k-Anonymity - A Model for Protecting Privacy - IJUFKS 2002, Narayanan and Shmatikov - Robust De-anonymization of Large Sparse Datasets - IEEE S and P 2008, Gebru et al - Datasheets for Datasets - CACM 2021, Mitchell et al - Model Cards for Model Reporting - FAT* 2019, Regulation (EU) 2016/679 (GDPR), https://oag.ca.gov/privacy/ccpa]
---

# Ethics, Privacy and Responsible Data Science

Data science works on records about people, and its outputs make decisions about people.
Responsible practice means knowing what you may collect and use, how easily "anonymous" data is re-identified, who could be harmed by the work, and documenting all of it so others can check.

## TL;DR

- Collect and use personal data only for a stated purpose, with a lawful basis, and only as much as the purpose needs (purpose limitation and data minimization).
- Removing names is not anonymization: a few quasi-identifiers (ZIP code, birth date, sex) single out most people, and a join to a public dataset re-identifies them.
- Hashing an identifier from a small space is reversible by brute force; keyed hashing is pseudonymization, and pseudonymized data is still personal data under GDPR.
- Ask who could be harmed by the work, including by uses you did not intend (dual use), and keep a human path to contest automated decisions.
- Document datasets with datasheets and models with model cards: what they contain, how they were made, where they should not be used.

## Learning objectives

- Classify fields as direct identifiers, quasi-identifiers or sensitive attributes, and decide what a dataset may contain.
- Summarize the core GDPR principles and data-subject rights, and the main CCPA rights, at the level a data scientist needs.
- Measure re-identification risk with uniqueness and k-anonymity, and demonstrate a linkage attack.
- Explain why hashing and removing names fail, and what stronger techniques exist.
- Write a datasheet and a model card, and run an ethics checklist before a project ships.

## Core concepts

### Principles

The Belmont Report (1979), written for human-subjects research, gives three principles that still organize the questions:

| Principle | Meaning | Data-science question |
| :--- | :--- | :--- |
| Respect for persons | Autonomy and informed consent | Did people agree to this use of their data, and could they reasonably expect it? |
| Beneficence | Maximize benefits, minimize harms | Who is helped and who could be hurt, including by errors and misuse? |
| Justice | Fair distribution of burdens and benefits | Do errors or burdens fall disproportionately on some groups? |

Data protection law turns these into operational rules, and fairness metrics turn the justice principle into measurements ([fairness and bias](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md)).

### Personal data and identifiers

| Kind | Definition | Examples | Treatment |
| :--- | :--- | :--- | :--- |
| Direct identifier | Identifies a person on its own | Name, email, phone, government ID, account number | Remove or replace with a keyed pseudonym; restrict access |
| Quasi-identifier | Identifies in combination with others | ZIP code, birth date, sex, job title, rare events | Generalize, suppress, or measure risk before release |
| Sensitive attribute | The information whose disclosure harms | Health, religion, sexual orientation, finances, precise location | Extra legal protection; minimize; never release linkable to identity |

Under the GDPR, **personal data** is any information relating to an identified or identifiable natural person, which is much broader than "PII" lists: an IP address, a device ID or a combination of attributes counts if it can single someone out.
Data that has been **pseudonymized** (identifiers replaced, the key kept separately) is still personal data; only data that is truly **anonymous**, where no one can reasonably re-identify anyone, falls outside the law.

### GDPR and CCPA basics

> [!info] Not legal advice
> This is the working knowledge a data scientist needs to ask the right questions; your privacy or legal team decides.

GDPR (EU Regulation 2016/679) principles, Article 5:

- **Lawfulness, fairness and transparency**: a lawful basis (Article 6 lists six: consent, contract, legal obligation, vital interests, public task, legitimate interests), and people are told what happens to their data.
- **Purpose limitation**: data collected for one purpose is not reused for an incompatible one without a new basis.
- **Data minimization**: only what the purpose needs.
- **Accuracy**, **storage limitation** (delete when no longer needed), **integrity and confidentiality** (security), and **accountability** (be able to show compliance).

Rights that affect data-science systems: access, rectification, erasure (a deletion request must reach training data and derived tables), portability, objection, and Article 22, which restricts decisions based solely on automated processing that significantly affect a person.
High-risk processing needs a data protection impact assessment (Article 35); special categories such as health data (Article 9) need an additional condition.
Fines reach 20 million euros or 4 percent of worldwide annual turnover, whichever is higher.

The California Consumer Privacy Act, as amended by the CPRA, gives California residents the rights to know what is collected, to delete, to correct, to opt out of the sale or sharing of their personal information, and to limit the use of sensitive personal information; it applies to businesses above size and data-volume thresholds.

US health data has its own rule: HIPAA's de-identification standard allows either the Safe Harbor method (remove 18 listed identifier types) or Expert Determination (a qualified expert certifies very small re-identification risk).

### Why anonymization fails

> [!warning] Removing names is not anonymization
> Re-identification needs only a dataset with quasi-identifiers and an auxiliary dataset with the same quasi-identifiers and names.
> Voter rolls, social media, data brokers and earlier leaks supply the auxiliary data.

The famous failures:

- **Massachusetts hospital data (1997)**: Sweeney linked "anonymized" state-employee health records to the Cambridge voter roll on ZIP code, birth date and sex and identified the governor's records.
  Her later analysis of 1990 census data estimated that 87 percent of the US population is unique on those three fields.
- **AOL search logs (2006)**: user names were replaced by numbers, but the queries themselves identified people, and journalists found a searcher from her queries.
- **Netflix Prize (2008)**: Narayanan and Shmatikov showed that a handful of movie ratings with approximate dates, matched against public IMDb reviews, identify most subscribers in the released data.
- **New York taxi trips (2014)**: medallion and license numbers were released as unsalted MD5 hashes; the space of valid numbers was small enough to hash every one and reverse them all.

The lesson is general: high-dimensional, sparse records (purchases, locations, ratings, browsing) are almost all unique, so they act as fingerprints.
Rocher, Hendrickx and de Montjoye (2019) estimated that 15 demographic attributes suffice to re-identify almost all Americans in any dataset.

### Privacy techniques and their limits

| Technique | What it does | Limit |
| :--- | :--- | :--- |
| Suppression | Drop identifiers and rare records | Quasi-identifiers remain |
| Generalization | Coarsen values (birth date to year, ZIP to area) | Loses analytic detail; still vulnerable with many attributes |
| k-anonymity (Sweeney 2002) | Every record shares its quasi-identifiers with at least $k-1$ others | Homogeneous groups still leak the sensitive value (fixed by l-diversity and t-closeness); breaks under composition of releases |
| Keyed hashing (HMAC) | Replace IDs with a pseudonym only the key holder can link | Pseudonymization, not anonymization; joins on the pseudonym still link records |
| Aggregation | Release counts and means only | Small cells and differencing attacks leak individuals |
| Differential privacy | Add calibrated noise so any one person's presence changes outputs only slightly | Accuracy cost; needs a privacy budget; see [privacy-preserving data science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md) |
| Synthetic data | Release samples from a model of the data | Can memorize and leak rare records unless trained with privacy guarantees |

```mermaid
flowchart TD
    A[Need to use or share data about people] --> B{Is identifiable data needed for the purpose?}
    B -- no --> C[Aggregate or anonymize; measure re-identification risk first]
    B -- yes --> D{Lawful basis and compatible purpose?}
    D -- no --> STOP[Do not proceed; consult privacy team]
    D -- yes --> E[Minimize fields, pseudonymize IDs with a keyed hash, restrict access]
    C --> F{Releasing outside the organization?}
    E --> F
    F -- yes --> G[Formal guarantee: k-anonymity at minimum, differential privacy for statistics]
    F -- no --> H[Access controls, audit logs, retention limits]
    G --> I[Document in a datasheet; review before release]
    H --> I
```

### Dual use and harm

A model built for one purpose can serve another: a churn model can target vulnerable customers with retention pricing, a location model can track individuals, an emotion classifier can screen job applicants.
Before shipping, ask:

- Who is the subject of the predictions, and do they know?
- What happens to someone when the model is wrong in each direction, and who bears the cost?
- Could the output, the model or the data be repurposed for harm, and what limits that?
- Is there a human path to contest a decision?
- Would you be comfortable if the use were described on a newspaper's front page?

Checklists such as [Deon](https://deon.drivendata.org/) turn these questions into a review step attached to the project.

### Documentation: datasheets and model cards

- **Datasheets for datasets** (Gebru et al.): motivation, composition (what the rows are, what is missing, sensitive fields), collection process and consent, preprocessing, intended and inappropriate uses, distribution and maintenance.
- **Model cards** (Mitchell et al.): model details, intended use and out-of-scope uses, the factors and groups evaluated, metrics with disaggregated results by group, evaluation and training data, ethical considerations and caveats.

Both are short documents written while the work is fresh; they are the record that lets a reviewer, an auditor or a future colleague check what the dataset and the model are fit for.

## Worked examples

All numbers below are computed in [code/ethics_privacy_and_responsible_data_science.py](code/ethics_privacy_and_responsible_data_science.py) on a synthetic population of 100,000 people spread over 20 ZIP codes, with birth dates over 80 years.

### Example 1: how unique are quasi-identifiers?

| Quasi-identifiers | Share of people unique | Smallest class (k) |
| :--- | --: | --: |
| ZIP, full birth date, sex | 0.9174 | 1 |
| ZIP, birth year, sex | 0.0000 | 15 |
| Area (2 areas), 10-year age band, sex | 0.0000 | 905 |

With full birth dates there are $20 \times 29{,}200 \times 2$ cells for 100,000 people, an average of $\lambda = 0.0856$ people per cell.
The chance that nobody else shares your cell is about $e^{-\lambda} = 0.918$, matching the 91.7 percent observed: almost everyone is unique.
Generalizing the birth date to the year makes the release 15-anonymous; coarsening further reaches $k = 905$, at the cost of most of the detail an analyst might want.

### Example 2: a linkage attack

A hospital releases 5,000 patient records with names and IDs removed but ZIP, birth date and sex kept, plus a diagnosis.
A public voter roll covers 60 percent of the population with names and the same three fields.

- Joining on the three fields and keeping voter records that are unique on them links 2,950 patients (59.0 percent of the release).
- 97.3 percent of those links are correct; the rest are patients not on the roll who happen to match a unique voter.
- Net result: 57.4 percent of patients are re-identified together with their diagnosis.

No field in the release was a direct identifier, and no attacker skill beyond a join was needed.

### Example 3: hashing is not anonymization

An employee ID of six digits is "protected" with an unsalted SHA-256 hash.
Hashing all 1,000,000 possible IDs takes seconds in plain Python and gives a lookup table that reverses the leaked hash to the ID 482913.
A secret salt or a keyed hash (HMAC) stops this brute force for outsiders, but whoever holds the key can still link records, which is why such data counts as pseudonymized, not anonymous.

## Pitfalls

- **Calling data anonymous because names are gone.**
  Measure uniqueness on quasi-identifiers and assume an attacker has auxiliary data.
- **Hashing low-entropy identifiers.**
  Phone numbers, IDs, emails and birth dates are enumerable; use keyed hashes and treat the result as personal data.
- **Repurposing data without checking the purpose.**
  Data collected to provide a service is not automatically usable to train a model for a different purpose.
- **Forgetting deletion requests in derived data.**
  Erasure must reach feature tables, training snapshots and, where required, retrained models; design pipelines so it can.
- **Releasing small cells.**
  A table with a count of 1 or 2 in a cell discloses individuals; suppress or noise small counts.
- **Treating ethics as a final sign-off.**
  Harms are cheapest to avoid at framing; put the review at the start, and repeat it when the use changes.
- **No documentation.**
  Without a datasheet and a model card, nobody can tell later what a model is fit for, and it will be reused where it fails.

## Flashcards

#flashcards/ds/found

What are the three Belmont Report principles?
?
Respect for persons (autonomy and consent), beneficence (maximize benefit, minimize harm) and justice (fair distribution of burdens and benefits).

What is a quasi-identifier?
?
A field that does not identify a person alone but does in combination with others, such as ZIP code, birth date and sex.

Why is pseudonymized data still personal data under GDPR?
?
Whoever holds the key or can join on the pseudonym can re-link records to a person, so the person remains identifiable.

Name four GDPR principles from Article 5.
?
Lawfulness, fairness and transparency; purpose limitation; data minimization; accuracy; storage limitation; integrity and confidentiality; accountability (any four).

Why does an unsalted hash of a phone number not protect it?
?
The space of valid numbers is small enough to hash every candidate and build a reverse lookup table.

What does k-anonymity guarantee, and what does it not?
?
Each record shares its quasi-identifiers with at least $k-1$ others; it does not stop disclosure when everyone in a group has the same sensitive value, nor attacks combining several releases.

In the synthetic population, why were 92 percent of people unique on ZIP, birth date and sex?
?
There were far more cells than people (0.0856 people per cell on average), so the chance that nobody else shares your cell is about $e^{-0.0856} = 0.918$.

What goes in a model card?
?
Model details, intended and out-of-scope uses, evaluated factors and groups, metrics disaggregated by group, training and evaluation data, ethical considerations and caveats.

What does GDPR Article 22 restrict?
?
Decisions based solely on automated processing that produce legal or similarly significant effects on a person.

## Connections

- Before this: [Data Types, Measurement and Data Quality](04-Data-Types-Measurement-and-Data-Quality.md).
- Next: [Fairness and Bias in Machine Learning](../17-ML-in-Production/06-Fairness-and-Bias-in-Machine-Learning.md) for group fairness metrics, and [Privacy-Preserving Data Science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md) for differential privacy and federated learning.
- Related: [APIs and Web Scraping](../04-Data-Acquisition-and-Wrangling/02-APIs-and-Web-Scraping.md) for the legal and ethical limits of collecting data, and [LLMs for Data Scientists](../12-Natural-Language-Processing/08-LLMs-for-Data-Scientists.md) for sending data to third-party models.
- In The-Distinguished-Engineer: [AI safety, guardrails and governance](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_12_AI_Applications_MLOps_and_Data_Platforms/Chapter_07_AI_Safety_Guardrails_and_Governance.md) and [security and cryptography](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/11-Security-And-Cryptography/README.md) for hashing, keys and access control.
- In The-Quant-Prep: [regulatory capital](https://github.com/shreejitverma/The-Quant-Prep/blob/main/17-Regulatory-Capital-Basel-and-FRTB/README.md) for how a regulated industry documents and validates models.
- Labs: [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap) (fundamentals) and [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) (its web-scraping lesson is a good place to apply the collection questions).

## Further reading

- Sweeney, ["Simple Demographics Often Identify People Uniquely"](https://dataprivacylab.org/projects/identifiability/paper1.pdf), Carnegie Mellon Data Privacy Working Paper 3 (2000).
- Sweeney, "k-Anonymity: A Model for Protecting Privacy", *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems* 10 (2002).
- Narayanan and Shmatikov, ["Robust De-anonymization of Large Sparse Datasets"](https://arxiv.org/abs/cs/0610105), IEEE Symposium on Security and Privacy (2008).
- Rocher, Hendrickx and de Montjoye, ["Estimating the success of re-identifications in incomplete datasets using generative models"](https://doi.org/10.1038/s41467-019-10933-3), *Nature Communications* (2019).
- Gebru et al., ["Datasheets for Datasets"](https://arxiv.org/abs/1803.09010), *Communications of the ACM* (2021).
- Mitchell et al., ["Model Cards for Model Reporting"](https://arxiv.org/abs/1810.03993), FAT* (2019).
- [GDPR full text](https://eur-lex.europa.eu/eli/reg/2016/679/oj) and the [California Attorney General's CCPA page](https://oag.ca.gov/privacy/ccpa).
- Barocas, Hardt and Narayanan, [*Fairness and Machine Learning*](https://fairmlbook.org/) (MIT Press, 2023).
- [Deon](https://deon.drivendata.org/): an ethics checklist for data-science projects.
