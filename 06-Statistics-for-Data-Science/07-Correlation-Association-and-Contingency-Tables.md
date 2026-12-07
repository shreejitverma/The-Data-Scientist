---
type: concept
level: core
track: [analyst, product, ml]
status: solid
prereqs: [descriptive-statistics-and-robust-summaries, choosing-and-running-statistical-tests]
est_hours: 3
sources: [Cohen Cohen West and Aiken - Applied Multiple Regression Correlation Analysis for the Behavioral Sciences 3rd ed 2003, Agresti - Categorical Data Analysis 3rd ed 2013, Szekely Rizzo and Bakirov - Measuring and testing dependence by correlation of distances - Annals of Statistics 2007, Kraskov Stogbauer and Grassberger - Estimating mutual information - Physical Review E 2004, Bergsma - A bias-correction for Cramer's V and Tschuprow's T - Journal of the Korean Statistical Society 2013]
---

# Correlation, Association and Contingency Tables

"Are these two things related?" is the most common question in exploratory work, and every association measure answers a narrower version of it.
Pick the measure that matches the variable types and the kind of relationship you expect, attach an interval, and never let it stand in for a causal claim.

## TL;DR

- Pearson $r$ measures linear association and is wrecked by one outlier (0.005 to 0.668 here); Spearman's $\rho$ and Kendall's $\tau$ measure monotone association and are robust.
- Every correlation needs an interval: with $n = 100$, $r = 0.197$ has a 95 percent CI of 0.001 to 0.379 (Fisher $z$).
- For categorical pairs use Cramer's V (bias-corrected), not the chi-square p-value, which only grows with $n$.
- Correlations of zero do not mean independence: $y = x^2$ has Pearson and Spearman near 0, while mutual information and distance correlation detect it.
- Partial correlation removes a measured confounder (ice cream and drownings: 0.585 raw, 0.037 given temperature); unmeasured confounders, selection on a variable (restriction of range) and searching many pairs all produce misleading correlations.

## Learning objectives

- Choose an association measure for any pair of variable types and compute it with scipy or scikit-learn.
- Compute and interpret a confidence interval for a correlation.
- Detect non-linear and non-monotone dependence with mutual information and distance correlation.
- Compute a partial correlation two ways and explain what it does and does not control.
- Recognize outliers, restriction of range, multiple comparisons and confounding as sources of misleading correlations.

## Core concepts

### Which measure for which pair

| Variable X | Variable Y | Measure | Call |
| :--- | :--- | :--- | :--- |
| Continuous | Continuous, linear | Pearson $r$ | `stats.pearsonr(x, y)` |
| Continuous or ordinal | Continuous or ordinal, monotone | Spearman $\rho$, Kendall $\tau$ | `stats.spearmanr`, `stats.kendalltau` |
| Binary | Continuous | Point-biserial $r$ (Pearson on 0/1) | `stats.pointbiserialr(g, y)` |
| Binary | Binary | Phi coefficient, odds ratio | `association(t, method="cramer")` on 2x2, `Table2x2` |
| Nominal | Nominal | Cramer's V (the function returns the uncorrected V; bias-correct it by hand) | `stats.contingency.association(table)` |
| Nominal | Continuous | Correlation ratio $\eta$, ANOVA $\eta^2$ | see [Effect Sizes](05-Effect-Sizes-and-Practical-Significance.md) |
| Any | Any, any shape | Mutual information, distance correlation | `mutual_info_regression`, `mutual_info_classif` |

The covariance and correlation themselves, $\rho = \operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$, and why zero covariance is weaker than independence, are in [QP Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md).

### Pearson, Spearman, Kendall

- **Pearson** $r = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum (x_i - \bar x)^2 \sum (y_i - \bar y)^2}}$: strength of the best straight line. $r^2$ is the share of variance a linear fit explains.
- **Spearman** $\rho$: Pearson on the ranks.
  Equal to 1 for any strictly increasing relationship.
- **Kendall** $\tau$: (concordant pairs minus discordant pairs) over the number of pairs.
  Usually smaller in magnitude than $\rho$ for the same data, with a direct reading: $(1 + \tau)/2$ is the probability that a random pair is ordered the same way on both variables.
  Better behaved with many ties and small samples.

> [!tip] Intuition
> Pearson asks "how well does a line fit?", Spearman asks "how well does any increasing curve fit?", Kendall asks "if I pick two points, how often do they agree on the order?".

### Uncertainty: the Fisher z interval

The sampling distribution of $r$ is skewed near $\pm 1$.
Fisher's transformation $z = \operatorname{artanh}(r)$ is approximately normal with SE $1/\sqrt{n - 3}$, so

$$
\text{CI} = \tanh\left(\operatorname{artanh}(r) \pm \frac{1.96}{\sqrt{n - 3}}\right).
$$

`stats.pearsonr(x, y).confidence_interval()` computes it.
The width is sobering: to pin $r$ down to plus or minus 0.1 you need a few hundred observations.

### Contingency tables: chi-square and Cramer's V

The chi-square test ([Choosing Tests](04-Choosing-and-Running-Statistical-Tests.md)) asks whether two categoricals are associated at all.
Its statistic grows linearly with $n$ at fixed proportions, so it says nothing about strength.
**Cramer's V** rescales it to $[0, 1]$:

$$
V = \sqrt{\frac{\chi^2}{n\,(\min(r, k) - 1)}},
$$

for an $r \times k$ table; for a 2x2 table it equals the absolute phi coefficient.
$V$ is biased upward in small samples and sparse tables; Bergsma's (2013) correction subtracts the expected value of $\chi^2/n$ under independence.
Rough guides, which depend on table size: about 0.1 is weak, 0.3 moderate, 0.5 strong.

### Beyond monotone: mutual information and distance correlation

Pearson and Spearman can be zero for perfectly dependent variables (a U shape, a circle).
Two measures detect any dependence:

- **Mutual information** $I(X;Y) = \sum p(x,y)\log\frac{p(x,y)}{p(x)p(y)}$, zero if and only if $X$ and $Y$ are independent.
  Its information-theoretic meaning is in [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
  For continuous data scikit-learn uses the Kraskov k-nearest-neighbor estimator; values are in nats and have no fixed upper bound, so compare them across features, not to a universal scale.
- **Distance correlation** (Szekely, Rizzo and Bakirov 2007): in $[0, 1]$, zero if and only if independent (for finite first moments), and computed from pairwise distance matrices in $O(n^2)$.

These are the right screening tools for non-linear feature relevance (see [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md)).

### Partial correlation and confounding

The partial correlation of $X$ and $Y$ given $Z$ is the correlation of the residuals after regressing each on $Z$.
Equivalently, from the precision matrix $P = \Sigma^{-1}$ of the correlation matrix,

$$
\rho_{XY \cdot Z} = -\frac{P_{XY}}{\sqrt{P_{XX} P_{YY}}}.
$$

It removes the linear effect of measured confounders.
It cannot remove unmeasured ones, and controlling for the wrong variable (a mediator or a collider) creates bias rather than removing it; the causal rules for what to control for are in [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md).

### Why correlations mislead

```mermaid
flowchart TD
    A[X and Y are correlated] --> B{Could chance explain it?}
    B -- searched many pairs --> B1[Multiple comparisons: expect false hits]
    A --> C{Could a third variable drive both?}
    C -- yes --> C1[Confounding: control for it or design around it]
    A --> D{Was the sample selected on X, Y or a consequence?}
    D -- yes --> D1[Restriction of range or collider bias]
    A --> E{Are a few points driving it?}
    E -- yes --> E1[Outliers: check Spearman and a scatter plot]
    A --> F{Aggregated over groups?}
    F -- yes --> F1[Simpson's paradox or ecological fallacy]
    A --> G{Does Y cause X?}
    G -- possibly --> G1[Reverse causation: use timing or an experiment]
```

Simpson's paradox, where a correlation reverses within every subgroup, is computed in [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md).
Always look at the scatter plot: Anscombe's quartet (in the same note) has four identical correlations and four completely different pictures.

## Worked examples

All numbers below are computed in [code/correlation_association_and_contingency_tables.py](code/correlation_association_and_contingency_tables.py).

### Example 1: curvature and an outlier

200 points with $y = e^x$ times lognormal noise, $x$ uniform on 0 to 5:

| Measure | Value |
| :--- | :--- |
| Pearson | 0.805 |
| Spearman | 0.976 |
| Kendall | 0.867 |

The relationship is almost perfectly monotone; Pearson undersells it because it is not linear.

Then 30 independent standard normal pairs, plus one point at (8, 8):

- Pearson goes from 0.005 to 0.668 because of a single point.
- Spearman with the outlier is 0.199: the point is only the largest rank on both axes.

### Example 2: how precise is a correlation?

100 draws from a bivariate normal with true $\rho = 0.3$: $r = 0.197$, $p = 0.0490$, Fisher 95 percent CI [0.001, 0.379].
"Significant at 5 percent" and "somewhere between zero and moderate" describe the same result, and the interval still covers the true 0.3.

### Example 3: point-biserial correlation is a t-test

Two groups of 200 with a true difference of half a standard deviation:

- Point-biserial $r = 0.224$, identical to Pearson on the 0/1 group indicator.
- Two-sample $t = 4.575$, and $r = t/\sqrt{t^2 + n - 2}$ exactly.
- Cohen's $d = 0.458$, and for equal groups $r \approx d/\sqrt{d^2 + 4}$.

Correlations, t-statistics and standardized differences are three views of one number.

### Example 4: strength of the plan-by-device association

The plan-by-device table from [Choosing Tests, example 5](04-Choosing-and-Running-Statistical-Tests.md#example-5-plan-choice-by-device) has $\chi^2 = 33.93$ on $n = 1{,}290$ customers.

- Cramer's $V = 0.115$; bias-corrected 0.108: a weak association.
- Multiply every cell by 100: $V$ is unchanged at 0.115, while the p-value underflows to 0.

The p-value measured the sample size; $V$ measures the association.

### Example 5: dependence that correlation cannot see

500 points with $y = x^2$ plus small noise, $x$ uniform on $-1$ to 1:

| Measure | Value |
| :--- | :--- |
| Pearson | $-0.070$ |
| Spearman | $-0.040$ |
| Mutual information (kNN estimate) | 1.53 nats (pure noise target: 0.00) |
| Distance correlation | 0.486 |

$y$ is almost a deterministic function of $x$, yet both correlations are near zero; mutual information and distance correlation flag it immediately.

### Example 6: partial correlation removes a measured confounder

A year of daily data where temperature drives both ice-cream sales and drownings, with no direct link:

- Raw correlation of sales and drownings: 0.585.
- Partial correlation given temperature: 0.037, by residual regression and by the precision matrix alike.

### Example 7: restriction of range

20,000 applicants with a 0.6 correlation between an admission test and first-year grades.

- All applicants: $r = 0.596$.
- Only the admitted top 20 percent by test score: $r = 0.323$.

A university that studies only its admitted students concludes the test predicts grades weakly; the selection, not the test, shrank the correlation.

### Example 8: searching many pairs

200 noise features against a noise target, 50 rows:

- The largest absolute correlation is 0.394.
- 6 features have $p < 0.05$ (about 10 expected).

Screening many features by correlation finds "significant" relationships in pure noise; correct for multiplicity ([QP Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md)) and validate on held-out data.

## Pitfalls

- **Reporting Pearson without a scatter plot.**
  One outlier or a curve can dominate it; plot, and report Spearman alongside.
- **Reading $r = 0$ as independence.**
  Only linear (Pearson) or monotone (Spearman) association is ruled out; use mutual information or distance correlation for other shapes.
- **Using the chi-square p-value as a strength measure.**
  It grows with $n$; report Cramer's V or an odds ratio.
- **Correlating rates or ratios that share a denominator.**
  Two ratios with a common noisy denominator are correlated even when the numerators are independent (spurious correlation of ratios, Pearson 1897).
- **Studying a selected sample.**
  Selecting on X, Y or their consequence (admitted students, surviving companies, active users) distorts correlations, sometimes reversing them.
- **Controlling for everything available.**
  Partial correlations adjust only for confounders; adjusting for mediators or colliders introduces bias.
- **Correlation mining without correction.**
  With many pairs, a few strong-looking correlations are guaranteed; adjust for multiplicity and replicate out of sample.

## Flashcards

#flashcards/ds/stat

Pearson versus Spearman: what does each measure?
?
Pearson: strength of linear association.
Spearman: Pearson on ranks, so strength of any monotone association; robust to outliers.

How do you build a CI for a Pearson correlation?
?
Fisher transform $z = \operatorname{artanh}(r)$, which is approximately normal with SE $1/\sqrt{n-3}$; take $z \pm 1.96$ SE and transform back with $\tanh$.

What is the point-biserial correlation?
?
Pearson correlation between a binary 0/1 variable and a continuous one; it equals $t/\sqrt{t^2 + n - 2}$ for the two-sample t-statistic.

Why report Cramer's V instead of a chi-square p-value?
?
The chi-square statistic grows with $n$ at fixed proportions; V rescales it to 0 to 1 so it measures strength, not sample size.

Name two measures that detect non-monotone dependence.
?
Mutual information (zero iff independent) and distance correlation (zero iff independent, bounded in 0 to 1).

What is a partial correlation?
?
The correlation between the residuals of X and Y after regressing each on Z; equivalently $-P_{XY}/\sqrt{P_{XX}P_{YY}}$ from the inverse correlation matrix.

What is restriction of range?
?
Selecting a sample on one variable (only admitted students) shrinks its variance and attenuates its correlation with others.

What does $(1+\tau)/2$ mean for Kendall's tau?
?
The probability that a random pair of observations is ordered the same way on both variables (without ties).

## Connections

- Before this: [Descriptive Statistics](01-Descriptive-Statistics-and-Robust-Summaries.md) and [Choosing Tests](04-Choosing-and-Running-Statistical-Tests.md).
- Next: [Regression Modeling for Inference](08-Regression-Modeling-for-Inference.md), which generalizes partial correlation to many controls with uncertainty.
- Causation: [Causal Inference Foundations](../07-Experimentation-and-Causal-Inference/08-Causal-Inference-Foundations-Potential-Outcomes-and-DAGs.md) for confounders, mediators and colliders.
- Visual counterpart: [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) for scatter plots, correlation matrices, Simpson's paradox and Anscombe's quartet.
- ML use: [Feature Selection](../08-Machine-Learning-Foundations/07-Feature-Selection.md) (correlation and mutual-information filters) and [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).
- In The-Quant-Prep: [Expectation, Variance and Linearity](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/04-Expectation-Variance-and-Linearity.md) and [Joint Distributions and Transformations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/05-Joint-Distributions-and-Transformations.md).
- Labs: [Statistical Thinking in Python, part 1](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-1) (covariance and the Pearson correlation coefficient) and [part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) (hypothesis tests on correlation).

## Further reading

- Cohen, Cohen, West and Aiken, *Applied Multiple Regression/Correlation Analysis for the Behavioral Sciences*, 3rd ed. (2003): correlation, partial correlation and their pitfalls.
- Agresti, *Categorical Data Analysis*, 3rd ed. (2013): association in contingency tables.
- Szekely, Rizzo and Bakirov, "Measuring and testing dependence by correlation of distances", *Annals of Statistics* 35(6) (2007).
- Kraskov, Stogbauer and Grassberger, "Estimating mutual information", *Physical Review E* 69 (2004): the estimator behind scikit-learn's `mutual_info_regression`.
- Bergsma, "A bias-correction for Cramer's V and Tschuprow's T", *Journal of the Korean Statistical Society* 42 (2013).
