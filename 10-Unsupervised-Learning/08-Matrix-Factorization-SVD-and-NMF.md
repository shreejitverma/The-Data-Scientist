---
type: concept
level: core
track: [ml]
status: solid
prereqs: [pca-in-practice, bag-of-words-tf-idf-and-text-classification]
est_hours: 3
sources: [Deerwester Dumais Furnas Landauer and Harshman - Indexing by latent semantic analysis - JASIS 1990, Lee and Seung - Learning the parts of objects by non-negative matrix factorization - Nature 1999, Lee and Seung - Algorithms for non-negative matrix factorization - NeurIPS 2001, Mazumder Hastie and Tibshirani - Spectral regularization algorithms for learning large incomplete matrices - JMLR 2010, Owen and Perry - Bi-cross-validation of the SVD and the nonnegative matrix factorization - Annals of Applied Statistics 2009, https://scikit-learn.org/stable/modules/decomposition.html]
---

# Matrix Factorization: SVD and NMF

Many data science tables are matrices whose rows and columns are both entities: documents by words, users by items, samples by genes, images by pixels.
Matrix factorization writes such a matrix as the product of two thin matrices, $X \approx WH$, so that each row and each column gets a short vector of latent factors.
Which constraints you put on $W$ and $H$ decides what the factors mean.

## TL;DR

- Truncated SVD gives the best rank-$k$ approximation in squared error, works directly on sparse matrices without centering, and on TF-IDF is called latent semantic analysis (LSA).
- LSA maps documents that share no words but share context to nearby vectors, which is how it handles synonyms.
- NMF constrains both factors to be nonnegative, so data is explained as a sum of parts; its components are often directly interpretable, at a small cost in reconstruction error.
- Choose the rank by held-out reconstruction of masked entries, never by training error, which always falls as rank grows.
- Missing-value and implicit-feedback matrices (recommenders) need factorizations fit only on observed entries; see [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md).

## Learning objectives

- Write the factorization $X \approx WH$ and state what SVD, PCA, NMF and ALS-style factorizations each constrain or optimize.
- Apply truncated SVD to a sparse TF-IDF matrix and explain how LSA captures synonymy.
- Fit NMF, interpret its components, and explain why nonnegativity yields parts.
- Choose the rank with a held-out-entry protocol.
- Pick the right factorization for dense, sparse, nonnegative and partially observed matrices.

## Core concepts

### One idea, several constraints

Every method here approximates an $n \times p$ matrix with rank $k \ll \min(n, p)$:

$$
X \approx W H, \qquad W \in \mathbb{R}^{n \times k}, \; H \in \mathbb{R}^{k \times p}.
$$

Rows of $H$ are the $k$ latent components (topics, parts, taste dimensions); rows of $W$ say how much of each component every row of $X$ contains.

| Method | Constraint or objective | Unique? | Typical input | scikit-learn |
| :--- | :--- | :--- | :--- | :--- |
| PCA | Center columns, orthogonal $H$, minimize squared error | Yes, up to sign | Dense numeric features | `PCA` |
| Truncated SVD | No centering, orthogonal $H$, minimize squared error | Yes, up to sign | Sparse counts, TF-IDF | `TruncatedSVD` |
| NMF | $W, H \ge 0$, minimize squared error or KL divergence | No | Nonnegative: counts, intensities, spectra | `NMF`, `MiniBatchNMF` |
| Masked factorization (ALS, SGD) | Fit only observed entries, L2 penalty | No | Ratings, interactions with missing cells | Not in scikit-learn; see recommenders |

> [!info] Covered in depth elsewhere
> The SVD and the Eckart-Young theorem (truncated SVD is the best rank-$k$ approximation in Frobenius and spectral norm) are proved in [SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md) in The-Quant-Prep.

### Truncated SVD and latent semantic analysis

Keep the top $k$ singular triplets: $X \approx U_k S_k V_k^\top$, with document coordinates $U_k S_k$ (`transform`) and term loadings $V_k$ (`components_`).

`TruncatedSVD` differs from `PCA` in one practical way: it does not subtract column means.
Centering a sparse matrix turns every zero into a nonzero, so a matrix that fits in a megabyte becomes hundreds of megabytes dense (Example 2).
On TF-IDF matrices, truncated SVD is latent semantic analysis (Deerwester et al. 1990):

- Words that occur in similar documents get similar loadings, so documents using different words for the same thing ("car" and "automobile") land near each other.
- The first component often tracks document length or overall term weight; L2-normalize rows after the projection before computing cosine similarities.
- A few hundred components is typical for retrieval on real corpora; the right $k$ depends on the task (Example 1 shows how much it matters).

LSA is the linear ancestor of word and document embeddings; see [Word Embeddings](../12-Natural-Language-Processing/03-Word-Embeddings.md) for the PPMI-plus-SVD connection and [Topic Modeling](../12-Natural-Language-Processing/04-Topic-Modeling.md) for LDA and NMF topics.

### NMF: learning parts

Nonnegative matrix factorization (Lee and Seung 1999) solves

$$
\min_{W \ge 0,\, H \ge 0} \lVert X - WH \rVert_F^2 \quad \text{(or a KL or other beta divergence)}.
$$

Because nothing can be subtracted, each row of $X$ is built by adding nonnegative amounts of nonnegative parts.
Faces decompose into noses and eyes, documents into topics, spectra into constituent chemicals, purchase histories into shopping missions.
SVD components, by contrast, are orthogonal and signed: they explain variance with positive and negative weights that cancel, which is efficient but rarely nameable.

**Algorithms.**
The classic multiplicative updates (Lee and Seung 2001) keep factors nonnegative automatically:

$$
H \leftarrow H \odot \frac{W^\top X}{W^\top W H}, \qquad W \leftarrow W \odot \frac{X H^\top}{W H H^\top}.
$$

scikit-learn's default solver is coordinate descent (`solver="cd"`), which is usually faster; use `solver="mu"` for KL or other beta divergences, and `MiniBatchNMF` for large data.

**Practical notes.**

- The problem is non-convex and the factorization is not unique; initialize with `init="nndsvda"` (a deterministic SVD-based start) and check stability across seeds.
- $W$ and $H$ trade scale ($WH = (WD)(D^{-1}H)$ for any positive diagonal $D$), so normalize components before comparing them.
- Add L1 regularization (`alpha_W`, `alpha_H`, `l1_ratio`) for sparser, more distinct parts.
- Scaling matters: NMF on raw counts is dominated by frequent items; TF-IDF or other weighting usually gives better parts.

> [!tip] Intuition
> SVD asks "what directions explain the most variance?" and accepts that the answer uses minus signs.
> NMF asks "what building blocks can be stacked to make each example?" and forbids subtraction, which is why its blocks look like parts.

### Choosing the rank

Training reconstruction error falls monotonically with rank, so it cannot choose $k$.
Use held-out entries instead, in the spirit of Owen and Perry's bi-cross-validation (2009), which holds out blocks of rows and columns rather than scattered cells:

```mermaid
flowchart LR
    A[Mask a random 10 to 50 percent of cells] --> B[For each rank k, fit using only unmasked cells]
    B --> C[Predict the masked cells]
    C --> D[Held-out error against k]
    D --> E[Pick the k with the lowest held-out error, or the smallest k within one standard error]
```

Fitting with missing cells needs a method that ignores them: alternating least squares, SGD on observed entries, or iterative SVD imputation (hard-impute or soft-impute, Mazumder, Hastie and Tibshirani 2010).
When the factors feed a downstream task (retrieval, classification, recommendations), choosing $k$ by that task's validation metric is better still.
For NMF topics, coherence and stability across seeds are the usual extra checks (see [Topic Modeling](../12-Natural-Language-Processing/04-Topic-Modeling.md)).

### Factorizing interaction data

User-item matrices are mostly missing, not zero.
Running plain SVD on them treats "never seen" as "rated zero" and learns that unseen means disliked.
Recommender factorizations therefore fit only observed cells with regularization (explicit ratings) or weight observed and unobserved cells by confidence (implicit feedback, Hu, Koren and Volinsky 2008).
The ALS derivation, implicit feedback and ranking evaluation live in [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md); this note supplies the factorization view and the rank choice.

### Which factorization?

```mermaid
flowchart TD
    A[Matrix to factorize] --> B{Cells missing rather than zero?}
    B -- yes --> C[Masked factorization: ALS or SGD, see recommender systems]
    B -- no --> D{Sparse, for example TF-IDF or one-hot?}
    D -- yes --> E{Need interpretable parts?}
    E -- yes --> F[NMF on the weighted matrix]
    E -- no --> G[TruncatedSVD, LSA]
    D -- no --> H{All entries nonnegative and parts wanted?}
    H -- yes --> F
    H -- no --> I[PCA on centered, scaled data]
```

## Worked examples

All numbers below are computed in [code/matrix_factorization_svd_and_nmf.py](code/matrix_factorization_svd_and_nmf.py).

### Example 1: LSA finds synonyms

Nine short documents: four about cars ("the car engine needs oil", "automobile wheels and tires", ...), four about medicine ("the doctor treats the patient", "physician sees the patient", ...), and one bridge, "car crash sends patient to hospital".
TF-IDF with English stop words gives a $9 \times 19$ matrix with only 32 nonzeros.

| Pair | Raw TF-IDF cosine | LSA cosine, $k = 2$ |
| :--- | :--- | :--- |
| "the car engine needs oil" and "automobile wheels and tires" | 0.000 | about 0.986 |
| "the doctor treats the patient" and "physician sees the patient" | 0.185 | about 0.998 |
| Car document and doctor document | | about 0.029 |

The first pair shares no words at all, yet both documents sit among other documents that use "engine", "wheels" and "tires", so two components place them together.
The bridge document scores 0.90 to 0.92 against the four medical documents: with only two factors it is forced to pick a side, and "patient" and "hospital" win.

Rank matters: with three components the extra factor pulls the first pair apart, and their similarity drops to about 0.003.
The best $k$ is the one that serves the retrieval or classification task, chosen by validation.

### Example 2: why TruncatedSVD does not center

A $10{,}000 \times 5{,}000$ sparse matrix at 0.1 percent density takes 0.6 MB in CSR format.
Centered, every cell becomes nonzero: 400 MB of float64, for a matrix that is still small by text standards.
`TruncatedSVD` factorizes the sparse matrix directly.

### Example 3: NMF learns parts, SVD learns axes

500 images of $8 \times 8$ pixels, each a nonnegative random mix of a few of 16 bars (8 horizontal, 8 vertical), plus a little noise.
Fit 16 components with NMF and with truncated SVD:

| | NMF | Truncated SVD | PCA |
| :--- | :--- | :--- | :--- |
| Mean best cosine of each true bar with a component (absolute values for SVD and PCA) | above 0.999 | about 0.55 | about 0.55 |
| Components with negative entries | none (about 20 percent of entries below $10^{-6}$, effectively zero) | about half of entries | signed |
| Reconstruction error (Frobenius) | about 2.22 | about 2.19 | |

For SVD and PCA the cosine uses the absolute values of each signed component, which can only raise it: a nonnegative bar has a dot product with $|c|$ at least as large as with $c$, and the norms are equal.
NMF components are already nonnegative and are used as they are.

![Data, NMF components and SVD components on the bars data](assets/nmf-vs-svd-bars.png)

NMF recovers every bar essentially exactly (minimum cosine above 0.999).
SVD reconstructs the data slightly better (NMF costs about 1.7 percent more error, as Eckart-Young guarantees) but its components are signed checkerboards that no one could name.

### Example 4: choosing the rank with held-out cells

A $200 \times 100$ matrix of rank 4 plus unit-variance noise, with half the cells held out, fit by hard-impute at each rank:

| Rank | 1 | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Training RMSE | 1.78 | 1.47 | 1.16 | 0.94 | 0.91 | 0.88 | 0.85 | 0.82 |
| Held-out RMSE | 1.86 | 1.57 | 1.28 | **1.07** | 1.11 | 1.15 | 1.20 | 1.25 |

Training error keeps falling as extra factors fit noise; held-out error is minimized at the true rank, 4.
The held-out minimum (about 1.07) is close to the noise floor of 1.0, the best any method could do.

## Pitfalls

- **Running PCA on a sparse matrix.**
  Centering makes it dense; use `TruncatedSVD` and normalize rows afterwards if you need cosine similarities.
- **Choosing the rank by reconstruction error on the training cells.**
  It always improves with rank; hold out cells or use the downstream metric.
- **Treating missing as zero.**
  For ratings and interactions, a plain SVD learns that unobserved means disliked; fit only observed cells.
- **Comparing NMF components without normalizing.**
  Scale moves freely between $W$ and $H$; normalize rows of $H$ before reading or matching them.
- **Trusting one NMF run.**
  The factorization is not unique; use `nndsvda` initialization, then check that components reappear across seeds.
- **Feeding negative values to NMF.**
  It rejects them; shift or clip only if that has a meaning, otherwise use SVD.
- **Reading LSA components as topics.**
  Signed components mix topics; use NMF or LDA when people will read the factors.
- **Fitting the factorization on all rows before evaluating a downstream model.**
  Like any learned transform, fit it inside the cross-validation fold (see [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md)).

## Flashcards

#flashcards/ds/unsup

How does TruncatedSVD differ from PCA?
?
It does not center the columns, so it works on sparse matrices without densifying them; otherwise it is the same rank-$k$ SVD.

What is latent semantic analysis?
?
Truncated SVD of a TF-IDF (or count) term-document matrix; documents and terms get low-dimensional vectors in which co-occurring vocabulary is merged, so synonyms end up close.

Why does NMF produce parts-based components?
?
Both factors are nonnegative, so each example is a sum of components with no subtraction; components must therefore look like pieces that add up.

What does NMF give up relative to SVD?
?
Some reconstruction accuracy (SVD is optimal for squared error), uniqueness and convexity: NMF has local optima and scale and permutation ambiguity.

How should you choose the rank of a factorization?
?
Mask a random subset of cells, fit using only the rest, and pick the rank with the lowest error on the masked cells; training error always falls with rank.

Why is plain SVD wrong for a ratings matrix?
?
Missing cells would be treated as zero ratings, teaching the model that unseen items are disliked; fit only observed cells with regularization, as in ALS.

What does `init="nndsvda"` do for NMF?
?
Starts NMF from a nonnegative version of the truncated SVD, giving a deterministic, usually better starting point than random initialization.

Give three kinds of data where NMF is a natural fit.
?
Text counts or TF-IDF (topics), image or spectral intensities (parts, constituents), and nonnegative usage or purchase counts (behavior patterns).

## Connections

- Before this: [PCA in Practice](06-PCA-in-Practice.md) and [Bag of Words and TF-IDF](../12-Natural-Language-Processing/02-Bag-of-Words-TF-IDF-and-Text-Classification.md) for the matrices LSA factorizes.
- Next: [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) for factorization of partially observed and implicit-feedback matrices, and [Topic Modeling](../12-Natural-Language-Processing/04-Topic-Modeling.md) for NMF and LDA topics.
- Related: [Word Embeddings](../12-Natural-Language-Processing/03-Word-Embeddings.md), where SVD of a PPMI matrix gives word vectors.
- In The-Quant-Prep: [SVD and Low-Rank Approximation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/03-SVD-and-Low-Rank-Approximation.md) for the theory and [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) for statistical factor models of returns.
- Labs: [Discovering interpretable features (NMF)](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/Discovering_interpretable_features.py), with its [Wikipedia articles data](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/DataSets/Wikipedia%20articles) and [LCD digits](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/DataSets/lcd-digits.csv).

## Further reading

- Deerwester, Dumais, Furnas, Landauer and Harshman, "Indexing by latent semantic analysis", *Journal of the American Society for Information Science* 41 (1990).
- Lee and Seung, "Learning the parts of objects by non-negative matrix factorization", *Nature* 401 (1999), and "Algorithms for non-negative matrix factorization", NeurIPS (2001).
- Owen and Perry, "Bi-cross-validation of the SVD and the nonnegative matrix factorization", *Annals of Applied Statistics* 3 (2009): choosing the rank.
- Mazumder, Hastie and Tibshirani, "Spectral regularization algorithms for learning large incomplete matrices", *JMLR* 11 (2010): soft-impute.
- Koren, Bell and Volinsky, "Matrix factorization techniques for recommender systems", *IEEE Computer* 42 (2009).
- [scikit-learn user guide: truncated SVD and NMF](https://scikit-learn.org/stable/modules/decomposition.html).
