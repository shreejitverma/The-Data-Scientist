---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [sampling-and-the-central-limit-theorem-in-practice]
est_hours: 4
sources: [Wasserman - All of Statistics 2004 ch 10, Agresti - Categorical Data Analysis 3rd ed 2013, Hollander Wolfe and Chicken - Nonparametric Statistical Methods 3rd ed 2014, Delacre Lakens and Leys - Why psychologists should by default use Welch's t-test instead of Student's t-test - International Review of Social Psychology 2017, https://docs.scipy.org/doc/scipy/reference/stats.html#hypothesis-tests-and-related-functions]
---

# Choosing and Running Statistical Tests

Most testing mistakes in practice are not about the theory of p-values; they are choosing a test whose assumptions the data break, or whose structure (paired, clustered, counts) the analysis ignores.
This note is the decision table and the code to run each test correctly.

## TL;DR

- Pick the test from three questions: what type is the outcome (continuous, binary, count, category), how many groups, and are the observations paired or independent.
- Use Welch's t-test, not Student's, by default: with a small noisy group and a large quiet one, Student's t falsely rejects 29 percent of the time at a nominal 5 percent.
- Paired designs are far more powerful when units differ a lot: the same 20 users give $p = 0.0025$ paired and $p = 0.23$ unpaired.
- Two proportions: the two-proportion z-test is the same test as the 2x2 chi-square ($z^2 = \chi^2$); with expected counts below 5 use Fisher's exact test.
- Rank tests (Mann-Whitney, Wilcoxon, Kruskal-Wallis) trade a little power on normal data for a lot on skewed or heavy-tailed data, but they test a different hypothesis than "the means are equal".
- After an omnibus test (ANOVA, chi-square) rejects, use a planned post-hoc procedure (Tukey HSD, residuals) and correct for multiplicity.

## Learning objectives

- Choose an appropriate test from the outcome type, number of groups and design.
- Run each test with scipy or statsmodels and read its output.
- State each test's assumptions and the consequence of violating them.
- Explain why Welch's t-test is the safer default and when pairing matters.
- Follow an omnibus test with post-hoc comparisons without inflating the error rate.

## Core concepts

### The framework, briefly

A test fixes a null hypothesis, a statistic, and a rejection rule with false positive rate $\alpha$ under the null.
The p-value is the probability, under the null, of a statistic at least as extreme as the one observed.
The full framework (type I and II errors, power, likelihood-ratio, Wald and score tests) and multiple-comparison corrections (Bonferroni, Holm, Benjamini-Hochberg) are in [QP Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md).
What a p-value does and does not tell you, and what to report alongside it, is in [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md).

### The decision flowchart

```mermaid
flowchart TD
    A[What is the outcome?] --> B{Continuous}
    A --> C{Binary}
    A --> D{Categorical, several levels}
    A --> E{Counts per unit of exposure}
    B --> B1{How many groups?}
    B1 -- one vs a value --> B2[One-sample t, or Wilcoxon signed-rank]
    B1 -- two --> B3{Paired?}
    B3 -- yes --> B4[Paired t on differences, or Wilcoxon signed-rank]
    B3 -- no --> B5[Welch t, or Mann-Whitney U]
    B1 -- three or more --> B6{Paired or repeated?}
    B6 -- no --> B7[One-way ANOVA or Welch ANOVA, or Kruskal-Wallis]
    B6 -- yes --> B8[Repeated-measures ANOVA or mixed model, or Friedman]
    C --> C1{Expected counts all at least 5?}
    C1 -- yes --> C2[Two-proportion z-test = 2x2 chi-square]
    C1 -- no --> C3[Fisher exact test]
    C --> C4{Paired binary, before and after?}
    C4 -- yes --> C5[McNemar test]
    D --> D1[Chi-square test of independence, Fisher-Freeman-Halton if sparse]
    E --> E1[Poisson or negative binomial GLM rate ratio]
```

### The test table

| Situation | Parametric test | Call | Rank or exact alternative | Call |
| :--- | :--- | :--- | :--- | :--- |
| One mean vs a value | One-sample t | `stats.ttest_1samp(x, mu0)` | Wilcoxon signed-rank | `stats.wilcoxon(x - mu0)` |
| Two independent means | Welch t | `stats.ttest_ind(a, b, equal_var=False)` | Mann-Whitney U | `stats.mannwhitneyu(a, b)` |
| Two paired means | Paired t | `stats.ttest_rel(after, before)` | Wilcoxon signed-rank | `stats.wilcoxon(after, before)` |
| Three or more means | One-way ANOVA | `stats.f_oneway(a, b, c)` | Kruskal-Wallis | `stats.kruskal(a, b, c)` |
| Three or more means, unequal variances | Welch ANOVA | `stats.f_oneway(a, b, c, equal_var=False)` | Kruskal-Wallis | `stats.kruskal(a, b, c)` |
| Repeated measures, three or more conditions | Repeated-measures ANOVA | `statsmodels AnovaRM` | Friedman | `stats.friedmanchisquare(x, y, z)` |
| Two proportions | Two-proportion z | `proportions_ztest(count, nobs)` | Fisher exact | `stats.fisher_exact(table)` |
| Paired proportions | - | - | McNemar | `statsmodels.stats.contingency_tables.mcnemar` |
| Association of two categoricals | Chi-square of independence | `stats.chi2_contingency(table)` | Fisher exact (2x2) | `stats.fisher_exact(table)` |
| Observed vs expected category counts | Chi-square goodness of fit | `stats.chisquare(obs, f_exp)` | Exact multinomial, or Monte Carlo from the null multinomial | enumerate outcomes with `stats.multinomial.pmf`, or `stats.monte_carlo_test` |
| Post-hoc pairwise after ANOVA | Tukey HSD | `stats.tukey_hsd(a, b, c)` | Pairwise Mann-Whitney with Holm | pairwise `mannwhitneyu` + `multipletests(method="holm")` |

`proportions_ztest`, `proportion_confint` and `multipletests` live in `statsmodels.stats`; everything else is `scipy.stats`.

### Assumptions and what breaks

| Test | Assumes | If violated |
| :--- | :--- | :--- |
| Any of the above | Independent observations (or correctly specified pairs) | Clustering makes p-values far too small; see [Sampling](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md) and [Mixed Effects Models](10-Mixed-Effects-and-Hierarchical-Models.md) |
| t-tests, ANOVA | Approximately normal means (CLT) | Fine for moderate $n$ unless heavily skewed; then transform, trim or use ranks |
| Student t, classic ANOVA | Equal variances | Badly wrong when the smaller group has the larger variance; use Welch |
| Chi-square, z for proportions | Expected counts at least about 5 | p-values inaccurate; use Fisher exact or a permutation test |
| Mann-Whitney | Independent samples; same shape if read as a median test | Tests $P(X > Y) \ne 1/2$, not equal medians |

> [!tip] Intuition: why Welch
> Student's t pools the two variances into one.
> If the small group is the noisy one, the pooled variance is dominated by the quiet large group, the SE is too small, and the test fires too often.
> Welch estimates each variance separately and adjusts the degrees of freedom; when variances are equal it loses almost nothing.

> [!warning] Do not pre-test for normality or equal variance
> Running Shapiro-Wilk or Levene first and then choosing the test changes the error rates of the whole two-step procedure, and with large $n$ these pre-tests reject trivial departures.
> Choose the test from the design and the known shape of the metric, and default to Welch.

### Paired versus independent

Pairing (the same user before and after, matched stores, the same model on the same test folds) removes the between-unit variance.
The paired t-test is a one-sample t-test on the differences $d_i$:

$$
t = \frac{\bar d}{s_d/\sqrt n}.
$$

When units differ a lot relative to the treatment effect, $s_d$ is far smaller than the pooled SD and power soars.
Treating paired data as independent is valid but wasteful; treating independent data as paired is simply wrong.

### Omnibus tests and post-hoc comparisons

ANOVA and the chi-square test of independence answer "is there any difference anywhere?".
When they reject, you want to know where.

- After ANOVA, Tukey's HSD compares all pairs while controlling the family-wise error rate; Games-Howell is the unequal-variance version.
- After a chi-square test, inspect adjusted standardized residuals $(O - E)/\sqrt{E(1 - r_i/n)(1 - c_j/n)}$, where $r_i$ and $c_j$ are the row and column totals; they are approximately standard normal under independence, so cells beyond about $\pm 2$ stand out.
  The plain Pearson residuals $(O - E)/\sqrt E$ have variance below 1, so the $\pm 2$ rule applied to them misses cells.
- After Kruskal-Wallis, Dunn's test compares pairs on the joint ranks with a pooled variance (`posthoc_dunn` in scikit-posthocs); pairwise Mann-Whitney tests with a Holm correction are the simple scipy alternative.
- If you only care about a few planned comparisons, skip the omnibus test and test them directly with a Holm or Bonferroni correction.

### Tests are special cases of models

Most of these tests are regression models in disguise: the two-sample t-test is OLS on a group dummy, ANOVA is OLS on a categorical factor, the chi-square test is a log-linear Poisson model, and rank tests are close to OLS on ranks.
Thinking in models makes it natural to add covariates, handle clustering and report effects with intervals; see [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md) and [Generalized Linear Models](09-Generalized-Linear-Models.md).

## Worked examples

All numbers below are computed in [code/choosing_and_running_statistical_tests.py](code/choosing_and_running_statistical_tests.py).

### Example 1: Student versus Welch under unequal variances

Two groups with equal means: 10 observations with SD 4 and 40 with SD 1.
Over 20,000 simulated datasets at $\alpha = 0.05$:

| Test | False positive rate |
| :--- | :--- |
| Student t (pooled variance) | 0.290 |
| Welch t | 0.048 |

Reverse the setup (the large group is the noisy one) and Student's t becomes absurdly conservative, rejecting 0.09 percent of the time, which means it has almost no power.
Welch is right in both cases.

### Example 2: pairing twenty users

Twenty users complete checkout on the old and new design; users differ by about 15 seconds in baseline speed, the new design saves about 3 seconds.

- Mean difference $-3.36$ s, SD of the differences 4.32.
- Paired t: $t = -3.48$, $p = 0.0025$.
- Welch t ignoring the pairing: $t = -1.22$, $p = 0.23$.
- Wilcoxon signed-rank on the pairs: $p = 0.0042$.

The data are identical; only the paired analysis removes the user-to-user variation.

### Example 3: two conversion rates

Treatment converts 250 of 4,000 users, control 200 of 4,000.

- Two-proportion z-test: $z = 2.426$, $p = 0.0153$.
- Chi-square on the 2x2 table without continuity correction: $\chi^2 = 5.887 = z^2$, same p-value.
- Wilson 95 percent intervals: treatment [0.0554, 0.0704], control [0.0437, 0.0572].

The two individual intervals overlap, yet the difference is significant.
Overlapping intervals do not imply "no significant difference"; test the difference itself (the design and power of this test are in [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md)).

### Example 4: a small table needs Fisher

| | Improved | Not improved |
| :--- | :--- | :--- |
| New onboarding | 7 | 1 |
| Old onboarding | 2 | 8 |

The smallest expected count is 4.00, below the rule-of-thumb 5.
Fisher's exact test gives $p = 0.0152$ (sample odds ratio 28); the uncorrected chi-square claims $p = 0.0044$, more than three times too optimistic.

### Example 5: plan choice by device

| | Basic | Pro | Team |
| :--- | :--- | :--- | :--- |
| Desktop | 320 | 140 | 40 |
| Mobile | 410 | 110 | 20 |
| Tablet | 150 | 70 | 30 |

`chi2_contingency` gives $\chi^2 = 33.93$ on 4 degrees of freedom, $p = 7.7 \times 10^{-7}$.
The largest Pearson residual, 3.01, is in the tablet-team cell, but the adjusted standardized residuals tell a fuller story: 7 of the 9 cells exceed 2 in absolute value.
The largest is 5.05 in the mobile-basic cell (mobile users pick the basic plan more than independence predicts), and tablet-team is 3.47.
How strong the association is (Cramer's V) is in [Correlation, Association and Contingency Tables](07-Correlation-Association-and-Contingency-Tables.md).

### Example 6: three page layouts

Time on page for three layouts, 40 users each (simulated means 30, 33 and 37 seconds, SD 8).

- One-way ANOVA: $F = 7.52$, $p = 0.00084$. Welch ANOVA: $p = 0.00061$. Kruskal-Wallis: $H = 11.41$, $p = 0.00332$.
- Tukey HSD: A vs C $p = 0.00051$, A vs B $p = 0.109$, B vs C $p = 0.159$.

Only A and C differ clearly; the omnibus rejection did not mean every pair differs.

### Example 7: power on skewed data

Lognormal data (log-SD 1), 200 per group, a true 20 percent multiplicative lift; 4,000 simulations at $\alpha = 0.05$.

| Test | Power |
| :--- | :--- |
| Welch t on raw values | 0.297 |
| Mann-Whitney U | 0.422 |
| t-test on log values | 0.434 |

On skewed data the rank test and the log-scale t-test have 42 and 46 percent more power than the raw t-test, but they answer different questions: the log-scale test is about the geometric mean (a multiplicative effect), the rank test about $P(X > Y)$, and only the raw t-test is about the arithmetic mean that revenue decisions usually need.

## Pitfalls

- **Using Student's t by default.**
  Default to Welch; it costs almost nothing when variances are equal.
- **Ignoring the pairing or the clustering.**
  Unpaired analysis of paired data wastes power; independent-sample tests on clustered data (sessions within users) give p-values far too small.
- **Pre-testing assumptions to choose the test.**
  It distorts error rates and is decided by sample size; choose from design and domain knowledge.
- **Reading Mann-Whitney as a test of medians.**
  It tests whether one group tends to be larger, $P(X > Y) \ne 1/2$; two groups with equal medians and different shapes can differ significantly.
- **Comparing confidence intervals by overlap.**
  Overlap does not mean non-significance; test the difference.
- **Chi-square on sparse tables.**
  Use Fisher's exact test or a permutation test when expected counts are small.
- **Running every pairwise test after ANOVA without correction.**
  Use Tukey HSD, or Holm on planned comparisons (see [QP Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md)).
- **Testing on percentages instead of counts.**
  A chi-square test needs the raw counts; feeding it percentages makes the result depend on an arbitrary scale.

## Flashcards

#flashcards/ds/stat

Why use Welch's t-test by default instead of Student's?
?
Student's pools variances and its false positive rate explodes when the smaller group has the larger variance (29 percent at nominal 5 percent in the example).
Welch is valid either way and loses almost nothing when variances are equal.

What is a paired t-test, mechanically?
?
A one-sample t-test on the within-pair differences, $t = \bar d/(s_d/\sqrt n)$.

How are the two-proportion z-test and the 2x2 chi-square test related?
?
They are the same test: without continuity correction, $\chi^2 = z^2$ and the p-values are equal.

When should you use Fisher's exact test instead of chi-square?
?
When some expected cell counts are below about 5, so the chi-square approximation is unreliable.

What hypothesis does the Mann-Whitney U test actually test?
?
That $P(X > Y) = 1/2$ (stochastic equality); it is a test of medians only if the two distributions have the same shape.

ANOVA rejects.
What next?
?
Run a post-hoc procedure that controls family-wise error, such as Tukey HSD (or Games-Howell for unequal variances), or test planned contrasts with Holm.

Why is pre-testing normality before choosing a t-test a bad idea?
?
The two-stage procedure has uncontrolled error rates, and normality tests reject trivial departures at large $n$ and miss big ones at small $n$.

Which test for paired binary outcomes (same users before and after)?
?
McNemar's test, which uses only the discordant pairs.

How do you find which cells drive a significant chi-square test of independence?
?
Adjusted standardized residuals $(O-E)/\sqrt{E(1-r_i/n)(1-c_j/n)}$, which are approximately standard normal under independence; cells beyond about $\pm 2$ stand out.
Plain Pearson residuals $(O-E)/\sqrt E$ have variance below 1, so the $\pm 2$ rule is too strict for them.

## Connections

- Before this: [Sampling and the CLT in Practice](03-Sampling-and-the-Central-Limit-Theorem-in-Practice.md).
- Next: [Effect Sizes and Practical Significance](05-Effect-Sizes-and-Practical-Significance.md) for what to report beyond p, and [Nonparametric Methods and Permutation Tests](06-Nonparametric-Methods-and-Permutation-Tests.md) for tests without distributional assumptions.
- Applied: [A/B Testing Fundamentals](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) (the SRM check is a chi-square goodness-of-fit test), and [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md) (chi-square and ANOVA F filters).
- In The-Quant-Prep: [Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) for the theory, power and FWER/FDR corrections.
- Labs: [SciPy hypothesis notebook](../90-Archive/06-Statistics/SciPy/hypothesis.ipynb) (Think Stats tests on the NSFG data) and [Statistical Thinking in Python, part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) (hypothesis test examples).

## Further reading

- Wasserman, *All of Statistics* (2004), chapter 10: the testing framework in compact form.
- Agresti, *Categorical Data Analysis*, 3rd ed. (2013): chi-square, Fisher, McNemar and their alternatives.
- Hollander, Wolfe and Chicken, *Nonparametric Statistical Methods*, 3rd ed. (2014): the rank tests in depth.
- Delacre, Lakens and Leys, "Why psychologists should by default use Welch's t-test instead of Student's t-test", *International Review of Social Psychology* 30 (2017).
- [scipy.stats hypothesis tests](https://docs.scipy.org/doc/scipy/reference/stats.html#hypothesis-tests-and-related-functions) and [statsmodels stats module](https://www.statsmodels.org/stable/stats.html).
