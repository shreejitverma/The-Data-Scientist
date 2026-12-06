---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [clustering-overview-and-evaluation, k-means-and-variants]
est_hours: 3
sources: [Ester Kriegel Sander and Xu - A density-based algorithm for discovering clusters in large spatial databases with noise - KDD 1996, Ankerst Breunig Kriegel and Sander - OPTICS ordering points to identify the clustering structure - SIGMOD 1999, Campello Moulavi and Sander - Density-based clustering based on hierarchical density estimates - PAKDD 2013, Schubert Sander Ester Kriegel and Xu - DBSCAN revisited revisited - ACM TODS 2017, https://scikit-learn.org/stable/modules/clustering.html#dbscan]
---

# Density-Based Clustering: DBSCAN and HDBSCAN

Density-based methods define a cluster as a dense region separated from other dense regions by sparse space.
They find arbitrary shapes, do not need the number of clusters, and are allowed to say "this point belongs to no cluster", which is often the most honest answer.

## TL;DR

- DBSCAN has two parameters: a radius $\varepsilon$ and a count `min_samples`; points with enough neighbors are core points, clusters are chains of core points within $\varepsilon$ of each other, and everything unreachable is noise.
- Choose `min_samples` first (about $2d$, larger for noisy data), then $\varepsilon$ from the knee of the sorted $k$-distance plot.
- One global $\varepsilon$ cannot fit clusters of different densities: a small radius dissolves sparse clusters into noise, a large one merges dense neighbors.
- HDBSCAN removes $\varepsilon$ by building the hierarchy over all radii and keeping the most persistent clusters; its main knob is `min_cluster_size`, and it is usually the better default.
- OPTICS orders points by reachability so that DBSCAN at any $\varepsilon$, and variable-density clusters, can be read off one run.

## Learning objectives

- Classify points as core, border or noise by hand for given $\varepsilon$ and `min_samples`.
- Choose `min_samples` and $\varepsilon$ with the $k$-distance plot, and predict how results change as they move.
- Explain why DBSCAN fails on clusters of varying density and how HDBSCAN and OPTICS fix it.
- Describe mutual reachability distance and the condensed tree behind HDBSCAN.
- Evaluate a clustering that contains noise labels without fooling yourself.

## Core concepts

### DBSCAN's definitions

With a distance $d$, radius $\varepsilon$ and threshold $m$ = `min_samples`:

- The $\varepsilon$-neighborhood of $p$ is $N_\varepsilon(p) = \{q : d(p, q) \le \varepsilon\}$, which includes $p$ itself.
- $p$ is a **core point** if $|N_\varepsilon(p)| \ge m$.
- $q$ is **directly density-reachable** from $p$ if $p$ is core and $q \in N_\varepsilon(p)$.
- A **cluster** is a maximal set of points connected through chains of direct reachability; its core points form its skeleton.
- A **border point** is not core but lies within $\varepsilon$ of a core point.
- A **noise point** is neither: DBSCAN labels it $-1$.

```mermaid
flowchart TD
    A[For each point p] --> B{At least min_samples points within eps, p included?}
    B -- yes --> C[Core point: start or extend a cluster]
    C --> D[Add every point within eps; expand through neighbors that are core]
    B -- no --> E{Within eps of some core point?}
    E -- yes --> F[Border point: joins that core point's cluster]
    E -- no --> G[Noise: label -1]
```

Border points within reach of two clusters go to whichever cluster reaches them first, so DBSCAN is deterministic for core and noise points but border assignment can depend on data order.
With a spatial index (KD-tree or ball tree) and a moderate $\varepsilon$, a run takes roughly $O(n \log n)$ in low dimensions; with a large $\varepsilon$ or in high dimensions it degrades toward $O(n^2)$ (Schubert et al. 2017).

> [!tip] Intuition
> Imagine dropping a disk of radius $\varepsilon$ on every point.
> Where the disks are crowded, they fuse into connected islands: those are clusters.
> Points whose disks reach no crowd are left at sea as noise.

### Choosing the parameters

**`min_samples` first.**
It sets the smallest density that counts as a cluster and how aggressively noise is rejected.
Common guidance (Sander et al. 1998, Schubert et al. 2017) is $m \approx 2d$ for $d$ dimensions, at least 4 or 5, and larger for noisy or duplicate-heavy data.
scikit-learn's `min_samples` counts the point itself, so `min_samples=5` means the point plus four neighbors.

**Then $\varepsilon$ from the $k$-distance plot.**
For each point compute the distance to its $k$-th nearest neighbor with $k = m$, sort ascending, and plot.
Points inside clusters have small, slowly rising $k$-distances; noise points sit on the steep tail.
The knee, where the curve turns upward, is a good $\varepsilon$: smaller and real cluster members become noise, larger and noise and nearby clusters get absorbed.

Scale features first: $\varepsilon$ is a single radius in all directions.

### Where DBSCAN breaks: varying density

A cluster is "a region denser than $m$ points per $\varepsilon$-ball", one threshold for the whole space.
When a dense pair of clusters sits next to a sparse cluster, no $\varepsilon$ works:

- small enough to keep the dense pair apart, it declares the sparse cluster noise;
- large enough to capture the sparse cluster, it bridges the dense pair.

High dimensions make it worse, because distances concentrate and the $k$-distance curve loses its knee (see [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md)).
Reduce dimension first ([PCA](06-PCA-in-Practice.md), or UMAP as in [Manifold Learning](07-Manifold-Learning-t-SNE-and-UMAP.md)) before running density clustering on embeddings.

### HDBSCAN: all radii at once

HDBSCAN (Campello, Moulavi and Sander 2013) asks which clusters persist across a range of densities:

1. **Core distance**: $\text{core}_k(x)$ is the distance from $x$ to its $k$-th neighbor; a small value means a dense spot.
2. **Mutual reachability distance**: $d_{\text{mreach}}(a, b) = \max\{\text{core}_k(a), \text{core}_k(b), d(a, b)\}$.
   Sparse points are pushed away from everything, while distances inside dense regions are unchanged.
3. **Minimum spanning tree** on mutual reachability distances, then single linkage on it: the full hierarchy of DBSCAN-like clusterings for every $\varepsilon$.
4. **Condense the tree**: when a split sheds fewer than `min_cluster_size` points, treat them as points falling out of the parent, not as a new cluster.
5. **Select clusters by stability**: with $\lambda = 1/\varepsilon$, a cluster's stability is $\sum_{x}(\lambda_{\text{leave}}(x) - \lambda_{\text{birth}})$; choose the set of non-overlapping clusters with maximum total stability.

The result: clusters of different densities, noise labels, and a per-point membership strength (`probabilities_`).
scikit-learn provides `sklearn.cluster.HDBSCAN` (since 1.3); the standalone `hdbscan` package adds GLOSH outlier scores and approximate prediction for new points.

| Parameter | Effect |
| :--- | :--- |
| `min_cluster_size` | Smallest group you would call a cluster; the main knob |
| `min_samples` | Defaults to `min_cluster_size`; larger values are more conservative, more points become noise |
| `cluster_selection_epsilon` | Merges clusters closer than this distance, to avoid many micro-clusters |
| `cluster_selection_method` | `"eom"` (default) prefers larger, persistent clusters; `"leaf"` gives many small homogeneous ones |

### OPTICS: an ordering instead of a partition

OPTICS (Ankerst et al. 1999) walks the data in an order where each next point is the one with the smallest reachability distance from those already visited.
Plotting reachability against this order gives valleys for clusters and peaks for the gaps between them:

- Cutting the plot horizontally at height $\varepsilon$ reproduces DBSCAN at that $\varepsilon$ (`cluster_optics_dbscan`), so one run answers every $\varepsilon$.
- The $\xi$ method extracts clusters from steep drops and rises, which adapts to local density; it is sensitive to `xi` and `min_cluster_size`.

### Choosing among them

```mermaid
flowchart TD
    A[Need arbitrary shapes or a noise label?] -- no --> K[k-means or a GMM is simpler]
    A -- yes --> B{Clusters of similar density and a known scale?}
    B -- yes --> C[DBSCAN: min_samples about 2d, eps from the k-distance knee]
    B -- no --> D{Want a reachability plot to explore?}
    D -- yes --> E[OPTICS]
    D -- no --> F[HDBSCAN with min_cluster_size from the domain]
    F --> G{Thousands of dimensions?}
    G -- yes --> H[Reduce with PCA or UMAP first]
```

## Worked examples

All numbers below are computed in [code/density_based_clustering_dbscan_and_hdbscan.py](code/density_based_clustering_dbscan_and_hdbscan.py).

### Example 1: core, border and noise by hand

Points $0, 1, 2, 3, 6, 10, 11, 12, 20$ on a line with $\varepsilon = 1.5$ and `min_samples` $= 3$:

- 1 has $\{0, 1, 2\}$ within 1.5: core. 2 has $\{1, 2, 3\}$: core. 11 has $\{10, 11, 12\}$: core.
- 0 and 3 have only two points in their neighborhoods, but each is within 1.5 of a core point: border points of the first cluster.
- 10 and 12 are border points of the second cluster.
- 6 and 20 are within 1.5 of nothing: noise.

scikit-learn returns labels $[0, 0, 0, 0, -1, 1, 1, 1, -1]$ with core indices $[1, 2, 6]$ (the points 1, 2 and 11).

### Example 2: the k-distance knee on noisy moons

600 points on two moons plus 30 uniform background points, `min_samples` $= 5$.
The knee of the sorted 5-distance curve is at $\varepsilon \approx 0.116$.

| $\varepsilon$ | Clusters | Noise | ARI on moon points | Background points flagged |
| :--- | :--- | :--- | :--- | :--- |
| 0.05 | about 36 | about 38 percent | about 0.03 | about 93 percent |
| **0.12 (knee)** | **2** | **about 3.5 percent** | **about 1.00** | **about 73 percent** |
| 0.2 | 2 | about 2.5 percent | about 1.00 | about 53 percent |
| 0.3 | 1 | about 1.6 percent | about 0.00 | about 33 percent |

![k-distance plot and the resulting DBSCAN clustering of noisy moons](assets/dbscan-k-distance.png)

At the knee both moons are recovered essentially perfectly and most background points are noise.
Below it the moons shatter into about 36 fragments; above it the moons fuse and more background is absorbed.
HDBSCAN with `min_cluster_size=15` and no $\varepsilon$ also finds 2 clusters (ARI above 0.99) and flags about 63 percent of the background.

### Example 3: varying density defeats a single radius

Two tight clusters (standard deviation 0.15, centers 1 apart) beside a wide one (standard deviation 1.0), 700 points in all, `min_samples` $= 10$:

| Method | Clusters | Noise | ARI (noise as singletons) |
| :--- | :--- | :--- | :--- |
| DBSCAN, $\varepsilon = 0.2$ | 4 | about 41 percent | about 0.54 |
| DBSCAN, $\varepsilon = 0.5$ | 2 | about 3 percent | about 0.61 |
| DBSCAN, best $\varepsilon$ on a grid (1.35 to 1.95 tie) | 2 | under 1 percent | about 0.67 |
| HDBSCAN, `min_cluster_size=20` | 3 | under 1 percent | above 0.99 |
| OPTICS, $\xi = 0.1$, `min_cluster_size=50` | 3 | under 1 percent | above 0.99 |

- At $\varepsilon = 0.2$ the tight pair is separated, but about 95 percent of the wide cluster is noise.
- At $\varepsilon = 0.5$ the wide cluster is found (about 92 percent of it) but the tight pair merges into one.
- No $\varepsilon$ between 0.05 and 1.95 does better than ARI about 0.67; HDBSCAN gets above 0.99 with its default-style setting.

![DBSCAN at two radii versus HDBSCAN on clusters of different density](assets/dbscan-vs-hdbscan-densities.png)

OPTICS also succeeds here once `xi` and `min_cluster_size` are tuned; cutting its reachability plot at 0.5 reproduces DBSCAN at $\varepsilon = 0.5$ (ARI above 0.99 between the two).

> [!warning] Score noise honestly
> `adjusted_rand_score` treats the label $-1$ as one more cluster.
> A run that calls an entire sparse cluster "noise" then looks perfect, because all those points share a label.
> The example file gives every noise point its own singleton label before scoring, and also reports the noise fraction separately.

## Pitfalls

- **Tuning $\varepsilon$ before `min_samples`.**
  The $k$-distance plot depends on $k$; fix `min_samples` from the dimension and noise level, then read $\varepsilon$ off the plot for that $k$.
- **Forgetting that `min_samples` includes the point.**
  scikit-learn counts the point itself; the original paper's MinPts does too, but some libraries do not.
- **Running DBSCAN on unscaled or high-dimensional data.**
  One radius in all directions needs comparable units, and in hundreds of dimensions the knee disappears; standardize and reduce first.
- **Scoring noise as a cluster.**
  Report the noise fraction, and score with noise as singletons or on clustered points only.
- **Expecting a `predict` for new points.**
  Neither DBSCAN nor scikit-learn's HDBSCAN predicts; assign new points to the cluster of their nearest core point, or use the `hdbscan` package's `approximate_predict`.
- **Ignoring a giant noise fraction.**
  If half the data is noise, the density threshold is wrong for this data or the data has no dense structure; neither is a finding to report as clusters.
- **Choosing `min_cluster_size` by maximizing an internal index.**
  Silhouette is biased toward convex clusters (see [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md)); choose it from the smallest group that would matter in the domain.

## Flashcards

#flashcards/ds/unsup

Define core, border and noise points in DBSCAN.
?
Core: at least `min_samples` points (itself included) within $\varepsilon$.
Border: not core, but within $\varepsilon$ of a core point.
Noise: neither; labeled $-1$.

How do you choose DBSCAN's $\varepsilon$?
?
Fix `min_samples` first (about $2d$), compute each point's distance to its `min_samples`-th neighbor, sort, and take the knee of that curve.

Why does DBSCAN fail when clusters have different densities?
?
It uses one density threshold for the whole space: a radius small enough to separate dense clusters turns sparse clusters into noise, and one large enough for sparse clusters merges dense neighbors.

What is the mutual reachability distance in HDBSCAN?
?
$\max\{\text{core}_k(a), \text{core}_k(b), d(a, b)\}$: sparse points are pushed away from everything while dense regions keep their distances.

What is HDBSCAN's main hyperparameter, and what does it mean?
?
`min_cluster_size`: the smallest group you are willing to call a cluster.
It replaces DBSCAN's $\varepsilon$, which HDBSCAN effectively scans over.

How does OPTICS relate to DBSCAN?
?
OPTICS orders points by reachability distance; cutting the reachability plot at height $\varepsilon$ reproduces DBSCAN at that $\varepsilon$, so one run covers every radius.

Why can ARI flatter a density-based clustering?
?
It treats the noise label $-1$ as a cluster, so labeling a whole sparse cluster as noise can score perfectly.
Score noise points as singletons and report the noise fraction.

When would you choose k-means over HDBSCAN?
?
When clusters are roughly convex and every point must be assigned, when you need a cheap predict for new points, or for very large data where k-means' linear cost matters.

## Connections

- Before this: [Clustering Overview and Evaluation](01-Clustering-Overview-and-Evaluation.md) and [k-Means and Variants](02-k-Means-and-Variants.md), whose failure modes motivate density methods.
- Related: [Hierarchical Clustering](03-Hierarchical-Clustering.md), since HDBSCAN is single linkage on a density-adjusted distance, and [Anomaly Detection](09-Anomaly-Detection.md), where noise points and local density become outlier scores.
- Next: [Manifold Learning](07-Manifold-Learning-t-SNE-and-UMAP.md), whose UMAP embeddings are a common input to HDBSCAN.
- In The-Distinguished-Engineer: [Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md) uses HDBSCAN to map a corpus of text embeddings into topics.
- Labs: [Clustering in the real world](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python/Clustering_in_Real_World.py) and [Unsupervised Learning in Python](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python).

## Further reading

- Ester, Kriegel, Sander and Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise", KDD (1996): the DBSCAN paper.
- Schubert, Sander, Ester, Kriegel and Xu, "DBSCAN revisited, revisited: why and how you should (still) use DBSCAN", *ACM Transactions on Database Systems* 42 (2017): parameter advice and complexity.
- Campello, Moulavi and Sander, "Density-based clustering based on hierarchical density estimates", PAKDD (2013): HDBSCAN.
- McInnes, Healy and Astels, "hdbscan: Hierarchical density based clustering", *Journal of Open Source Software* 2 (2017), and its documentation's [How HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html).
- Ankerst, Breunig, Kriegel and Sander, "OPTICS: ordering points to identify the clustering structure", SIGMOD (1999).
- [scikit-learn user guide: DBSCAN, HDBSCAN and OPTICS](https://scikit-learn.org/stable/modules/clustering.html#dbscan).
