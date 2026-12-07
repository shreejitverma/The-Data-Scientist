---
type: concept
level: advanced
track: [analyst, ml]
status: solid
prereqs: [pca-in-practice, distance-similarity-and-kernels]
est_hours: 3
sources: [van der Maaten and Hinton - Visualizing data using t-SNE - JMLR 2008, McInnes Healy and Melville - UMAP uniform manifold approximation and projection - arXiv 2018, Wattenberg Viegas and Johnson - How to use t-SNE effectively - Distill 2016, Tenenbaum de Silva and Langford - A global geometric framework for nonlinear dimensionality reduction - Science 2000, Kobak and Berens - The art of using t-SNE for single-cell transcriptomics - Nature Communications 2019, https://scikit-learn.org/stable/modules/manifold.html]
---

# Manifold Learning: t-SNE and UMAP

High-dimensional data often lies near a curved, low-dimensional surface: images of a digit vary along a few strokes, not 64 independent pixels.
Manifold learning tries to flatten that surface into two or three dimensions so you can see it.
The resulting pictures are persuasive, which is exactly why you need to know what they preserve and what they invent.

## TL;DR

- PCA is linear and preserves large distances; manifold methods preserve local neighborhoods and can unroll curved structure.
- t-SNE matches neighbor probabilities between the data and the plot; perplexity (roughly the number of effective neighbors, 5 to 50) is its key knob.
- In a t-SNE or UMAP plot, who is next to whom is meaningful; cluster sizes, gaps between clusters and even their order along a line usually are not.
- UMAP is faster, scales further, has a `transform` for new points and tends to keep more global arrangement, but it shares t-SNE's distortions.
- Use embeddings to look and to generate hypotheses; test any claim on the original features.

## Learning objectives

- Explain the manifold hypothesis and why linear projections fail on curved data.
- Describe how t-SNE builds and matches neighbor distributions, and what perplexity controls.
- State what a t-SNE or UMAP plot does and does not preserve, and read one responsibly.
- Choose between PCA, t-SNE, UMAP, Isomap and LLE for a task.
- Measure embedding quality with trustworthiness and neighbor-based checks.

## Core concepts

### Why nonlinear

PCA finds the best flat subspace.
If the data lies on a rolled-up sheet (the Swiss roll), the best flat view overlays distant parts of the sheet, because straight-line (Euclidean) distance cuts across the roll.
Manifold methods instead trust only small distances, where the surface is nearly flat, and build the global picture from local pieces.

| Method | Preserves | Idea | Inverse or `transform` |
| :--- | :--- | :--- | :--- |
| PCA | Global variance, large distances | Linear projection | Yes |
| Isomap (Tenenbaum et al. 2000) | Geodesic distances along the surface | Shortest paths on a kNN graph, then classical MDS | Approximate |
| LLE (Roweis and Saul 2000) | Local linear reconstruction weights | Each point as a weighted mix of its neighbors | Approximate |
| t-SNE (van der Maaten and Hinton 2008) | Local neighborhoods | Match neighbor probabilities, heavy-tailed in 2-D | No |
| UMAP (McInnes et al. 2018) | Local neighborhoods, some global layout | Fuzzy kNN graph, cross-entropy layout | Yes (`transform`) |

Isomap and LLE work well on clean, densely sampled surfaces like the Swiss roll and are fragile with noise, holes or several disconnected pieces; t-SNE and UMAP are the workhorses for real data.

### t-SNE in four steps

1. **Neighbor probabilities in the data.**
   For each point $i$, define a Gaussian over the others,
   $$
   p_{j \mid i} = \frac{\exp(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2)}{\sum_{k \ne i} \exp(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2)} ,
   $$
   with $\sigma_i$ chosen per point by bisection so that the perplexity $2^{H(P_i)}$ equals a target; then symmetrize, $p_{ij} = (p_{j\mid i} + p_{i\mid j})/2n$.
2. **Neighbor probabilities in the plot.**
   For 2-D positions $y_i$, use a Student-$t$ kernel with one degree of freedom:
   $$
   q_{ij} = \frac{(1 + \lVert y_i - y_j\rVert^2)^{-1}}{\sum_{k \ne l}(1 + \lVert y_k - y_l\rVert^2)^{-1}} .
   $$
3. **Match them.** Minimize $\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \ne j} p_{ij}\log(p_{ij}/q_{ij})$ by gradient descent, with an early "exaggeration" phase that multiplies $P$ to form well-separated groups first.
4. **Speed.** Barnes-Hut (scikit-learn's default) or FFT-based approximations make each iteration roughly $O(n \log n)$.

Perplexity is a smooth count of neighbors: a uniform distribution over $k$ neighbors has perplexity exactly $k$.
Because $\sigma_i$ adapts to each point, dense and sparse regions both end up with about the same number of effective neighbors, which is also why t-SNE equalizes cluster densities.

> [!tip] Intuition
> The heavy-tailed Student-$t$ in 2-D gives moderately distant points room to spread out.
> In two dimensions there is not enough space to keep all the moderate distances of a high-dimensional neighborhood (the crowding problem); the heavy tail lets t-SNE push clusters apart and keep neighbors close.
> The price: the size of the gaps it creates means little.

### What an embedding plot means

KL divergence punishes placing true neighbors far apart heavily, and placing non-neighbors close together only lightly.
So t-SNE preserves **who is near whom**, and almost nothing else:

| Reading | Trust it? |
| :--- | :--- |
| Points that sit together are similar in the original space | Mostly yes; check with trustworthiness |
| Separate islands are separate groups | Often, but low perplexity can split continuous data into fake islands |
| One cluster looks bigger or more spread out than another | No: t-SNE equalizes densities (Example 3) |
| The gap between two islands is larger than another gap | No: gaps are not proportional to distances, and order can flip (Example 3) |
| Axes have units or directions | No: the plot can be rotated or reflected freely |
| Two runs that look different disagree | Not necessarily: seeds change the layout, not the neighborhoods |

Kobak and Berens (2019) recommend PCA initialization (now scikit-learn's default), a learning rate that scales with $n$ (`learning_rate="auto"`), and comparing several perplexities; Wattenberg, Viegas and Johnson (2016) show interactively how the same data can produce very different pictures.

### UMAP

UMAP builds a weighted $k$-nearest-neighbor graph in the data, in which each point is connected at least to its nearest neighbor and edge weights fall off from there, and lays out a low-dimensional graph whose edges match it under a cross-entropy loss.
In practice:

- `n_neighbors` (default 15) plays the role of perplexity: small values emphasize fine local structure, large values more global layout.
- `min_dist` (default 0.1) controls how tightly points pack within clusters; it changes the look, not the neighborhoods.
- It runs faster than exact or Barnes-Hut t-SNE on large data, supports `transform` for new points, works as general-purpose reduction to 5 to 50 dimensions, and is a common front end for HDBSCAN.

UMAP is not installed in this environment, so the snippet below is not executed and no number in this note comes from it:

```python
# Not executed here: requires `pip install umap-learn`.
import umap

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=0)
embedding = reducer.fit_transform(X_scaled)  # (n, 2)
new_points = reducer.transform(X_new_scaled)  # project unseen rows
```

UMAP's claim to preserve more global structure than t-SNE is debated, and much of the difference comes from initialization (spectral for UMAP); treat both plots with the same caution.

### Reading embeddings responsibly

```mermaid
flowchart TD
    A[High-dimensional data] --> B[Scale features; PCA to about 50 dimensions to denoise and speed up]
    B --> C[Embed with t-SNE or UMAP at two or three settings and seeds]
    C --> D{Structure stable across settings?}
    D -- no --> E[Treat it as an artifact of the method]
    D -- yes --> F[Color by known variables: labels, batch, time, data source]
    F --> G[Form hypotheses about groups and neighbors]
    G --> H[Test them on the original features: clustering, statistics, a model]
```

- Report the method, perplexity or `n_neighbors`, initialization and seed in the caption.
- Color by possible confounders (data batch, device, date) before celebrating a cluster.
- Do not cluster on t-SNE coordinates and report those clusters as findings; cluster in the original or PCA space, then use the plot to show the result.
- Do not feed t-SNE output to a predictive model; it has no `transform` for new data.

## Worked examples

All numbers below are computed in [code/manifold_learning_t_sne_and_umap.py](code/manifold_learning_t_sne_and_umap.py).

### Example 1: what perplexity measures

A uniform distribution over 30 neighbors has entropy $\log_2 30$, so perplexity exactly 30.
For the first image in the digits data, bisection finds the Gaussian width that gives perplexity 30.00: $\sigma = 6.0$ in pixel-intensity units, applied to distances whose nearest and 30th-nearest neighbors sit at 11.0 and 18.8.
With that width, the 30 most probable neighbors hold 87 percent of the probability mass: "perplexity 30" means about 30 effective neighbors with a soft tail.

### Example 2: three views of handwritten digits

1,797 digit images with 64 pixels each, embedded in 2-D.
Trustworthiness (Venna and Kaski 2001) measures how many of each point's 10 nearest neighbors in the plot were also near it in the original space (1 is perfect); 5-NN accuracy asks whether the plot keeps the digit classes together.

| Method | Trustworthiness | 5-NN accuracy in 2-D |
| :--- | :--- | :--- |
| PCA | 0.83 | 0.60 |
| Isomap | 0.84 | 0.70 |
| t-SNE (perplexity 30) | **0.99** | **0.98** |

A 5-NN classifier on all 64 pixels scores about 0.96, so t-SNE's 2-D neighborhoods keep essentially all of the local class structure.
PCA's two components explain about 28.5 percent of the variance (see [PCA in Practice](06-PCA-in-Practice.md)) and blur the classes together.

### Example 3: what t-SNE distorts

Two 10-D Gaussian clusters, one with standard deviation 1 and one with 10, far apart.
The ratio of their spreads is 10.0 in the data and about 1 in the t-SNE plot: they look the same size.

Three unit clusters on a line at positions 0, 20 and 200.
In the data the cluster at 200 is 10 times as far from the cluster at 0 as the cluster at 20 is; in the t-SNE plot that ratio is about 1.
Worse, the farthest pair in the plot is the clusters at 20 and 200, so even the order along the line is lost: the cluster at 0 ends up between them.

![t-SNE equalizes cluster sizes and gaps](assets/tsne-distorts-size-and-distance.png)

### Example 4: unrolling a Swiss roll

1,500 points on a rolled 2-D sheet in 3-D, with the position along the roll known.
The best absolute Spearman correlation between an embedding coordinate and that position is about 0.21 for PCA, against above 0.999 for both Isomap and LLE.

![Swiss roll, its PCA projection and its Isomap embedding](assets/swiss-roll-pca-vs-isomap.png)

PCA flattens the roll onto itself; Isomap follows the surface and lays it out as the rectangle it really is.

## Pitfalls

- **Reading cluster sizes or gaps from t-SNE or UMAP.**
  Both are distorted by design; compare sizes and distances in the original space.
- **Using one perplexity and one seed.**
  Low perplexity can fragment continuous data into islands; show two or three settings and check that conclusions survive.
- **Running t-SNE on raw high-dimensional data.**
  Reduce to about 50 dimensions with PCA first: it removes noise and makes neighbors more meaningful, and it is much faster.
- **Clustering on the embedding.**
  Clusters found in a t-SNE plot inherit its distortions; cluster in a faithful space and use the plot only to display them.
- **Using t-SNE features in a model.**
  There is no `transform` for unseen rows, and the coordinates change with every run.
- **Forgetting confounders.**
  Batch effects, data sources and dates often create the most striking clusters; color by them first.
- **Unscaled features.**
  Neighborhoods come from distances, so the same scaling rules as for k-means apply.

## Flashcards

#flashcards/ds/unsup

What does t-SNE preserve, and what does it not?
?
It preserves local neighborhoods (who is near whom).
It does not preserve cluster sizes, densities, distances between clusters or even their order.

What is perplexity in t-SNE?
?
$2^{H}$ of each point's neighbor distribution, a smooth count of effective neighbors; a uniform distribution over $k$ neighbors has perplexity $k$.
Typical values are 5 to 50.

Why does t-SNE use a Student-t distribution in the low-dimensional space?
?
Its heavy tail relieves the crowding problem: moderately distant points can be placed far apart in 2-D while true neighbors stay close.

Why can't you use t-SNE coordinates as model features?
?
scikit-learn's t-SNE has no `transform` for new points, and coordinates change between runs; use PCA or UMAP for reusable reductions.

How does Isomap differ from PCA?
?
It replaces Euclidean distances with geodesic distances (shortest paths on a kNN graph) before a classical MDS, so it can unroll curved surfaces like the Swiss roll.

What two UMAP parameters matter most?
?
`n_neighbors`, the local-versus-global balance like perplexity, and `min_dist`, how tightly points pack within clusters.

How would you check whether a t-SNE cluster is real?
?
Check it is stable across perplexities and seeds, color by possible confounders, and confirm the group with a clustering or a test on the original features.

What does trustworthiness measure?
?
Whether each point's nearest neighbors in the embedding were also near neighbors in the original space; 1 means no false neighbors were introduced.

## Connections

- Before this: [PCA in Practice](06-PCA-in-Practice.md), the linear baseline, and [Distance, Similarity and Kernels](../02-Math-for-Data-Science/03-Distance-Similarity-and-Kernels.md) for the curse of dimensionality.
- Next: [Density-based clustering](04-Density-Based-Clustering-DBSCAN-and-HDBSCAN.md), often run on UMAP output, and [Topic Modeling](../12-Natural-Language-Processing/04-Topic-Modeling.md), where BERTopic chains embeddings, UMAP and HDBSCAN.
- Used in: [Bivariate and Multivariate Analysis](../05-EDA-and-Visualization/03-Bivariate-and-Multivariate-Analysis.md) for exploratory projections and [Word Embeddings](../12-Natural-Language-Processing/03-Word-Embeddings.md) for visualizing vector spaces.
- In The-Distinguished-Engineer: [Embeddings](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_05_Embeddings.md), on dimensionality and using embedding spaces.
- Labs: [Visualization with hierarchical clustering and t-SNE](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python/Visualization_with_hierarchical_clustering_and_t-SNE.py).

## Further reading

- van der Maaten and Hinton, "Visualizing data using t-SNE", *JMLR* 9 (2008).
- Wattenberg, Viegas and Johnson, ["How to use t-SNE effectively"](https://distill.pub/2016/misread-tsne/), *Distill* (2016): interactive demonstrations of every pitfall above.
- Kobak and Berens, "The art of using t-SNE for single-cell transcriptomics", *Nature Communications* 10 (2019): initialization, learning rate and perplexity advice.
- McInnes, Healy and Melville, "UMAP: uniform manifold approximation and projection for dimension reduction", arXiv:1802.03426 (2018), and the [UMAP documentation](https://umap-learn.readthedocs.io/en/latest/).
- Tenenbaum, de Silva and Langford, "A global geometric framework for nonlinear dimensionality reduction", *Science* 290 (2000): Isomap; and Roweis and Saul, "Nonlinear dimensionality reduction by locally linear embedding", *Science* 290 (2000).
- Venna and Kaski, "Neighborhood preservation in nonlinear projection methods: an experimental study", ICANN (2001): trustworthiness.
- [scikit-learn user guide: manifold learning](https://scikit-learn.org/stable/modules/manifold.html).
