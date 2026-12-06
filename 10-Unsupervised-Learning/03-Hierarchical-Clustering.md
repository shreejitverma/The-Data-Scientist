---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [clustering-overview-and-evaluation, k-means-and-variants]
est_hours: 2.5
sources: [Hastie Tibshirani and Friedman - The Elements of Statistical Learning 2nd ed sec 14.3.12, Ward - Hierarchical grouping to optimize an objective function - JASA 1963, Sokal and Rohlf - The comparison of dendrograms by objective methods - Taxon 1962, Mullner - Modern hierarchical agglomerative clustering algorithms - arXiv 2011, https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html]
---

# Hierarchical Clustering

Hierarchical clustering builds the whole family of nested partitions at once, from every point alone to everything in one group.
You choose the number of clusters afterwards by cutting a tree, and the linkage you pick decides what shape of cluster the tree favors.

## TL;DR

- Agglomerative clustering starts with $n$ singletons and repeatedly merges the two closest clusters; the merge history is a dendrogram.
- The linkage defines "closest": single (nearest pair) finds chains and arbitrary shapes, complete (farthest pair) finds compact groups, average is the robust middle, Ward merges to minimize the increase in within-cluster variance.
- Cut the dendrogram at a height (or a number of clusters); large jumps in merge height are natural cut points, but a tree often supports several defensible cuts.
- Cophenetic correlation measures how faithfully the tree's merge heights preserve the original pairwise distances.
- The full algorithm needs the $O(n^2)$ distance matrix, so it suits up to roughly $10^4$ to $2 \times 10^4$ points; beyond that use k-means, HDBSCAN, or a connectivity-constrained version.

## Learning objectives

- Run agglomerative clustering by hand with single, complete, average and Ward linkage.
- Read a dendrogram and choose where to cut it.
- Choose a linkage for a given cluster shape and noise level.
- Compute and interpret the cophenetic correlation.
- Know the memory and time limits, and the scalable alternatives.

## Core concepts

### Agglomerative clustering

```mermaid
flowchart LR
    A[Every point is its own cluster] --> B[Find the closest pair of clusters under the linkage]
    B --> C[Merge them; record the merge height]
    C --> D{One cluster left?}
    D -- no --> B
    D -- yes --> E[Dendrogram: cut it at a height or a number of clusters]
```

The merge history is stored as an $(n-1) \times 4$ linkage matrix: the two clusters merged, the merge height, and the new cluster's size.
Divisive clustering (top-down splitting, such as bisecting k-means) also produces a tree, but agglomerative is the standard.

### Linkages

For clusters $A$ and $B$ with pairwise distance $d$:

| Linkage | Distance between clusters | Tends to find | Weakness |
| :--- | :--- | :--- | :--- |
| Single | $\min_{a \in A, b \in B} d(a, b)$ | Elongated and non-convex shapes; the minimum spanning tree | Chaining: one bridge of points merges two clusters |
| Complete | $\max_{a, b} d(a, b)$ | Compact clusters of similar diameter | Sensitive to outliers; breaks large clusters |
| Average (UPGMA) | $\frac{1}{\lvert A\rvert\lvert B\rvert}\sum_{a, b} d(a, b)$ | A compromise; works with any distance | Still biased toward round shapes |
| Ward | Increase in total within-cluster SSE from merging: $\frac{\lvert A\rvert\lvert B\rvert}{\lvert A\rvert+\lvert B\rvert}\lVert \bar{a} - \bar{b}\rVert^2$ | Compact, similar-size clusters, like k-means | Euclidean distance only |

Ward's method (Ward 1963) is the hierarchical cousin of k-means: both minimize within-cluster sum of squares, Ward greedily and k-means iteratively.
In scipy the reported Ward merge height is $\sqrt{2\,\Delta \text{SSE}}$, so two singletons merge at their Euclidean distance.

> [!tip] Intuition
> Single linkage asks "is there any path of short hops between you?"; complete linkage asks "is everyone in the merged group close to everyone else?"
> The first finds rivers, the second finds islands.

### Dendrograms and cutting

A dendrogram draws each merge as a bracket at its merge height.
Cutting it horizontally at height $h$ gives the clusters that exist just below $h$:

- `fcluster(Z, t, "distance")` cuts at a height; `fcluster(Z, k, "maxclust")` asks for $k$ clusters.
- A long vertical stretch with no merges means the clusters below it are well separated; cut through the longest stretches.
- Unlike k-means, refitting for a different $k$ costs nothing: the whole tree is already built.

Merge heights are monotone for single, complete, average and Ward linkage, so the tree is well defined.
Centroid and median linkage can produce inversions (a merge lower than an earlier one) and are best avoided.

### Cophenetic correlation

The cophenetic distance between two points is the height at which they first join the same cluster.
The cophenetic correlation coefficient (Sokal and Rohlf 1962) is the Pearson correlation between the cophenetic distances and the original distances over all pairs.
Values near 1 mean the tree is a faithful summary of the distance matrix.
Average linkage usually maximizes it, since it is built from average distances; a high value says the tree represents the distances well, not that the clusters are right.

### Cost and scaling

The standard algorithms (Mullner 2011) take $O(n^2)$ time for single linkage via the minimum spanning tree, and about $O(n^2)$ to $O(n^2 \log n)$ for the others, with $O(n^2)$ memory for the distance matrix.
The condensed matrix holds $n(n-1)/2$ float64 values, which is the binding limit (Example 4).

Ways around it:

- Fit on a sample or on k-means micro-clusters (for example, 500 centroids), then assign the rest to the nearest leaf.
- Use scikit-learn's `AgglomerativeClustering(connectivity=kneighbors_graph(X, 10))` so only neighbors can merge, which is faster and respects the data manifold.
- Use HDBSCAN, which builds a density-based hierarchy from a minimum spanning tree and scales further (see [Density-based clustering](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md)).

### When to use hierarchical clustering

- You want the hierarchy itself: taxonomies, phylogenies, product or topic trees, nested segments.
- You have a precomputed or non-Euclidean distance (correlation distance between assets, edit distance between strings) and fewer than about 20,000 items.
- You want to explore several levels of granularity without refitting.
- Reordering a correlation matrix or heatmap so similar rows sit together (seaborn's `clustermap`).

> [!info] Covered in depth elsewhere
> Clustering assets by correlation distance and the hierarchical risk-parity idea live in finance; [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) in The-Quant-Prep covers the correlation-matrix side.

## Worked examples

All numbers below are computed in [code/hierarchical_clustering.py](code/hierarchical_clustering.py).

### Example 1: merges by hand

Five points on a line: $0, 1, 4, 5, 11$.
The first two merges are the same under every linkage: $\{0, 1\}$ and $\{4, 5\}$ at height 1.
The next merge joins those two pairs; the last adds 11.

| Linkage | $\{0,1\}$ with $\{4,5\}$ | Then with $\{11\}$ |
| :--- | :--- | :--- |
| Single | $4 - 1 = 3$ | $11 - 5 = 6$ |
| Complete | $5 - 0 = 5$ | $11 - 0 = 11$ |
| Average | $(4 + 5 + 3 + 4)/4 = 4$ | $(11 + 10 + 7 + 6)/4 = 8.5$ |
| Ward | $\sqrt{2 \cdot 16} \approx 5.657$ | $10.752$ |

For Ward, merging $\{0, 1\}$ (mean 0.5) with $\{4, 5\}$ (mean 4.5) raises the SSE by $\frac{2 \cdot 2}{4}(4)^2 = 16$.
All four values match scipy's `linkage`.
The same merge order but different heights is typical: linkages disagree most about the late, large merges, which are exactly the ones that decide the clusters.

### Example 2: linkage versus cluster shape

Each dataset is cut at its true number of clusters; ARI is against the truth and $c$ is the cophenetic correlation, both quoted to about two decimals.

| Data | Single | Complete | Average | Ward |
| :--- | :--- | :--- | :--- | :--- |
| Three blobs | ARI 0.57, $c$ 0.91 | ARI 0.92, $c$ 0.92 | ARI 0.91, $c$ 0.93 | ARI 0.91, $c$ 0.93 |
| Two moons | **ARI 1.00**, $c$ 0.47 | ARI 0.30, $c$ 0.71 | ARI 0.43, $c$ 0.71 | ARI 0.24, $c$ 0.71 |
| Two blobs joined by a 15-point chain | **ARI 0.00**, $c$ 0.45 | ARI 0.97, $c$ 0.91 | ARI 0.97, $c$ 0.94 | ARI 0.95, $c$ 0.92 |

![Four linkages on blobs, moons and bridged blobs](assets/linkage-comparison.png)

- On blobs, single linkage peels off one outlying point and merges two real blobs (cluster sizes 1, 100, 199).
- On moons, only single linkage follows the curved shapes, because each moon is a connected chain of short hops.
- On bridged blobs, the same property is fatal: the chain of 15 points links both blobs, and single linkage returns one cluster of 314 points plus a lone outlier.
- Cophenetic correlation is about 0.93 for average and Ward linkage on the blobs, but only about 0.47 for single linkage on moons, where single linkage nevertheless gives the right answer: a faithful tree and a useful partition are different goals.

scikit-learn's `AgglomerativeClustering(linkage="ward")` gives exactly the same partition as scipy's tree cut (ARI 1.0).

### Example 3: choosing the cut

On the 300-point three-blob data from Example 2 with Ward linkage, the last four merge heights are about 10.8, 12.0, 36.3 and 114.5.

- The largest jump (36.3 to 114.5) suggests $k = 2$: two of the three blobs are close and merge first.
- The next jump (12.0 to 36.3) suggests $k = 3$; cutting at height 24.2 gives three clusters with ARI about 0.91 against the truth.

![Ward dendrogram with a three-cluster cut](assets/ward-dendrogram-cut.png)

To keep the leaves readable, the figure draws the dendrogram of a separate 30-point sample from the same three blobs, so its merge heights are not the 300-point values quoted above; the shape, two close blobs and one far blob, is the same.

Both cuts are defensible descriptions of the data at different resolutions.
A dendrogram makes that visible instead of hiding it behind a single "best $k$".

### Example 4: the memory wall

| $n$ | Condensed distance matrix (float64) |
| :--- | :--- |
| 10,000 | 0.4 GB |
| 20,000 | 1.6 GB |
| 50,000 | 10.0 GB |
| 100,000 | 40.0 GB |

Memory grows with $n^2$, so doubling the data quadruples it; plan on sampling or micro-clustering above about 20,000 points.

## Pitfalls

- **Using single linkage on noisy data.**
  A few points between clusters chain them together; use average or Ward, or clean noise first with a density method.
- **Using Ward with a non-Euclidean distance.**
  Ward's update formula assumes squared Euclidean geometry; with cosine, correlation or Gower distance, use average or complete linkage.
- **Forgetting to scale.**
  Hierarchical clustering is as distance-driven as k-means; standardize features first.
- **Reading the horizontal order of leaves as meaningful.**
  Only the merge heights carry information; any internal node can be flipped. Use `optimal_ordering=True` in scipy for a nicer layout.
- **Treating a high cophenetic correlation as validation of the clusters.**
  It measures how well the tree preserves distances, not whether the cut is useful.
- **Running it on 100,000 rows.**
  The distance matrix alone is 40 GB; sample, micro-cluster, or switch algorithms.
- **Expecting stability.**
  Greedy merges are never undone, so a small perturbation early in the tree can change the final partition; check stability by resampling as in [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md).

## Flashcards

#flashcards/ds/unsup

How does agglomerative clustering work?
?
Start with every point as its own cluster and repeatedly merge the two closest clusters, recording each merge height, until one cluster remains.

Define single, complete and average linkage.
?
Single: distance of the closest pair across the two clusters.
Complete: distance of the farthest pair.
Average: mean of all cross-cluster pairwise distances.

What is chaining, and which linkage suffers from it?
?
Single linkage: a thin bridge of points links two separate clusters into one, because only the closest pair matters.

What does Ward linkage minimize at each merge?
?
The increase in total within-cluster sum of squares, $\frac{|A||B|}{|A|+|B|}\lVert \bar a - \bar b \rVert^2$; it is the greedy hierarchical analog of k-means.

How do you choose where to cut a dendrogram?
?
Cut through long vertical stretches with no merges, which mark large jumps in merge height, and check the result against usefulness; several cuts can be defensible.

What is the cophenetic correlation?
?
The correlation between the original pairwise distances and the heights at which each pair first merges in the tree.
It measures how faithfully the tree represents the distances.

Why does hierarchical clustering not scale to 100,000 points?
?
It needs the $O(n^2)$ distance matrix: about 40 GB in float64 at $n = 100{,}000$, plus roughly quadratic time.

Which linkage would you use with a correlation or cosine distance?
?
Average or complete linkage; Ward assumes Euclidean geometry.

## Connections

- Before this: [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md) and [k-Means and Variants](02-k-Means-and-Variants.md), whose objective Ward linkage shares.
- Next: [Density-based clustering](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md), where HDBSCAN builds a hierarchy from density rather than distance.
- Used in: correlation heatmap ordering in [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) and topic trees over [document embeddings](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md).
- In The-Quant-Prep: [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) for the correlation matrices that asset clustering starts from.
- Labs: [Cluster Analysis in Python, hierarchical clustering](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/Hierarchical_Clustering.py) and [Unsupervised Learning in Python, hierarchical clustering and t-SNE](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/Visualization_with_hierarchical_clustering_and_t-SNE.py).

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., section 14.3.12: hierarchical clustering and dendrograms.
- Ward, "Hierarchical grouping to optimize an objective function", *Journal of the American Statistical Association* 58 (1963).
- Sokal and Rohlf, "The comparison of dendrograms by objective methods", *Taxon* 11 (1962): the cophenetic correlation.
- Mullner, "Modern hierarchical, agglomerative clustering algorithms", arXiv:1109.2378 (2011): the algorithms behind scipy and fastcluster.
- Kaufman and Rousseeuw, *Finding Groups in Data* (1990), chapters 5 and 6: agglomerative and divisive methods.
- [SciPy hierarchical clustering reference](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html) and the [scikit-learn user guide on hierarchical clustering](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering).
