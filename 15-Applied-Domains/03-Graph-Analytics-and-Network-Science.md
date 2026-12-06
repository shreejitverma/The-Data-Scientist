---
type: concept
level: core
track: [analyst, ml]
status: solid
prereqs: [clustering-overview-and-evaluation, classification-metrics]
est_hours: 4
sources: [Newman - Networks - 2nd ed Oxford 2018, Barabasi - Network Science - Cambridge 2016, Page Brin Motwani and Winograd - The PageRank citation ranking - Stanford tech report 1999, Blondel Guillaume Lambiotte and Lefebvre - Fast unfolding of communities in large networks - J Stat Mech 2008, Liben-Nowell and Kleinberg - The link-prediction problem for social networks - JASIST 2007, https://networkx.org/documentation/stable/reference/algorithms/index.html]
---

# Graph Analytics and Network Science

Some data is about relationships more than about rows: who calls whom, which accounts share a device, which pages link to which.
Graph analytics turns those relationships into answers to three questions: who matters (centrality), what belongs together (communities) and what is missing (link prediction).

## TL;DR

- A graph is nodes plus edges; store it as an edge list for I/O, an adjacency list for traversal and a sparse adjacency matrix for linear algebra.
- **Centrality** measures different kinds of importance: degree (many contacts), betweenness (on many shortest paths, a broker), closeness (near everyone) and PageRank (pointed to by important nodes).
- **PageRank** is the stationary distribution of a random surfer who follows links with probability $\alpha = 0.85$ and teleports otherwise; compute it by power iteration.
- **Community detection** finds densely connected groups, usually by maximizing modularity (Louvain, Leiden); the result depends on resolution and random seed, and the modularity optimum need not match the real-world split.
- **Link prediction** heuristics (common neighbors, Jaccard, Adamic-Adar, preferential attachment) score unconnected pairs; evaluate by hiding edges, and they fail for pairs with no shared neighbors.
- Graph features (degree, PageRank, community id, neighbor aggregates) are often the most valuable inputs to tabular models for fraud, churn and recommendation.

## Learning objectives

- Choose a graph representation and compute its memory cost.
- Compute degree, betweenness, closeness and PageRank and explain what each ranks highly.
- Derive PageRank as a Markov chain stationary distribution and implement power iteration.
- Run Louvain community detection, interpret modularity and judge communities against ground truth.
- Build a link-prediction evaluation by edge hiding and compare neighborhood heuristics with AUC.
- Turn graph structure into features for a downstream model without leaking the target.

## Core concepts

### Graphs and their representations

A graph $G = (V, E)$ has $n = |V|$ nodes and $m = |E|$ edges.
Edges can be directed (follows, links, payments), weighted (call minutes, amounts) and typed (a knowledge graph has many relation types).
A **bipartite** graph connects two node types, such as users and items; projecting it onto one side gives a co-occurrence graph.

| Representation | Memory | Good for |
| :--- | :--- | :--- |
| Edge list (`src, dst, weight` table) | $O(m)$ | Storage, SQL, joins, Parquet |
| Adjacency list (dict of neighbor sets) | $O(n + m)$ | Traversal, BFS, neighborhood queries; networkx's model |
| Dense adjacency matrix $A$ | $O(n^2)$ | Small graphs only |
| Sparse adjacency matrix (CSR) | $O(n + m)$ | Linear algebra: PageRank, spectral methods, GNNs |

Real graphs are sparse: the density $2m / (n(n-1))$ of a social network is far below 1 percent.
A dense matrix for a million nodes needs $10^{12}$ entries; the CSR matrix needs a few times $m$.

> [!info] Covered in depth elsewhere
> Graph traversal algorithms (BFS, DFS, Dijkstra, topological sort) and their complexity live in [The-Distinguished-Engineer graphs topic](https://github.com/shreejitverma/The-Distinguished-Engineer/tree/main/03-Data-Structures-Algorithms/01-Topics/Graphs).
> This note uses them as tools.

### Structural statistics

Before any model, describe the graph:

- **Degree distribution**: many real networks are heavy-tailed, with a few hubs and many low-degree nodes (Barabasi 2016).
- **Clustering coefficient**: the fraction of a node's neighbor pairs that are themselves connected; social networks have high clustering ("friends of friends are friends").
- **Path lengths and diameter**: "small world" networks have short average paths despite high clustering.
- **Connected components**: a giant component plus many small ones is typical; analyze them separately.

### Centrality

| Measure | Definition | High for | Cost |
| :--- | :--- | :--- | :--- |
| Degree | $\deg(v)/(n-1)$ | Hubs with many contacts | $O(m)$ |
| Closeness | $(n-1)/\sum_u d(v,u)$ | Nodes near everyone | $O(nm)$ |
| Betweenness | $\sum_{s \ne v \ne t} \sigma_{st}(v)/\sigma_{st}$ | Brokers on paths between groups | $O(nm)$ (Brandes) |
| Eigenvector | $x_v \propto \sum_{u \to v} x_u$ | Nodes linked to important nodes | Power iteration |
| PageRank | Random-surfer stationary probability | Like eigenvector, robust for directed graphs | Power iteration, $O(m)$ per step |

Here $d(v,u)$ is the shortest-path distance and $\sigma_{st}(v)$ the number of shortest $s$-$t$ paths through $v$.
Betweenness on large graphs is estimated from a sample of source nodes (`betweenness_centrality(G, k=...)`).

> [!tip] Intuition
> Degree asks "how many people do you know?".
> Betweenness asks "how many conversations must pass through you?".
> PageRank asks "how many important people know you?".

### PageRank

A random surfer on page $u$ follows one of its out-links uniformly with probability $\alpha$, or teleports to a uniformly random page with probability $1 - \alpha$.
With $P$ the row-stochastic transition matrix (rows of dangling nodes with no out-links set to uniform), the PageRank vector $r$ solves

$$
r = \alpha\, r P + \frac{1 - \alpha}{n}\mathbf{1}^\top,
\qquad
\sum_v r_v = 1 .
$$

Teleportation makes the chain irreducible and aperiodic, so $r$ is the unique stationary distribution and power iteration $r^{(t+1)} = \alpha r^{(t)} P + (1-\alpha)/n$ converges geometrically at rate $\alpha$.
Stationary distributions and their uniqueness are covered in [The-Quant-Prep Markov chains note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/10-Markov-Chains.md), and power iteration in the [eigendecomposition note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/02-Eigendecomposition-and-Spectral-Theorem.md).

Variants used in data science:

- **Personalized PageRank**: teleport only to a seed set (a user's items, known fraudsters), which scores nodes by proximity to the seeds; the basis of many graph recommenders and fraud propagation scores.
- **Weighted PageRank**: transition probabilities proportional to edge weights.

### Community detection

A community is a set of nodes with more edges inside than expected by chance.
**Modularity** formalizes "more than expected" by comparing with a random graph with the same degrees:

$$
Q = \frac{1}{2m}\sum_{i,j}\left(A_{ij} - \frac{k_i k_j}{2m}\right)\mathbb{1}[c_i = c_j],
$$

with $k_i$ the degree of $i$ and $c_i$ its community.
$Q$ ranges up to 1; values above about 0.3 usually indicate clear structure.

| Method | Idea | Notes |
| :--- | :--- | :--- |
| Louvain | Greedy local moves to raise $Q$, then collapse communities and repeat | Fast, near-linear; can produce badly connected communities |
| Leiden | Louvain plus a refinement step | Guarantees connected communities (Traag et al. 2019) |
| Label propagation | Each node adopts its neighbors' majority label | Very fast, unstable |
| Spectral clustering | k-means on eigenvectors of the graph Laplacian | Needs $k$; good for small to medium graphs |
| Stochastic block models | Fit a generative model of block-wise edge probabilities | Principled, gives uncertainty |

> [!warning] Modularity has a resolution limit
> Maximizing $Q$ cannot resolve communities smaller than roughly $\sqrt{2m}$ edges and merges small groups (Fortunato and Barthelemy 2007).
> Use the resolution parameter, check stability across seeds, and validate against something external.

### Link prediction

Given the graph today, which pairs will connect next, or which existing links are missing from the data?
Classical heuristics score a pair $(u, v)$ by its neighborhoods $\Gamma(u), \Gamma(v)$:

| Heuristic | Score | Intuition |
| :--- | :--- | :--- |
| Common neighbors | $\lvert\Gamma(u) \cap \Gamma(v)\rvert$ | Triadic closure: friends of friends become friends |
| Jaccard | $\lvert\Gamma(u) \cap \Gamma(v)\rvert / \lvert\Gamma(u) \cup \Gamma(v)\rvert$ | Normalize away hubs |
| Adamic-Adar | $\sum_{w \in \Gamma(u) \cap \Gamma(v)} 1/\log \deg(w)$ | A shared obscure friend says more than a shared celebrity |
| Preferential attachment | $\deg(u)\cdot\deg(v)$ | Hubs attract links |

**Evaluation protocol**: hide a random 10 percent of edges (or, better, the edges created after a cutoff date), compute scores on the remaining graph for the hidden edges and an equal number of sampled non-edges, and report ROC AUC or precision@k.
The supervised version feeds these scores plus node features into a classifier; [graph neural networks](04-Graph-Neural-Networks.md) learn the features end to end.

### Graph features for tabular models

```mermaid
flowchart LR
    A[Event tables: payments, calls, logins] --> B[Build graph up to time T]
    B --> C[Node features: degree, PageRank, clustering, community id]
    B --> D[Neighbor aggregates: share of neighbors flagged before T]
    C --> E[Join to entity table at time T]
    D --> E
    E --> F[GBDT or logistic model]
```

Fraud rings share devices, cards and addresses; churners call other churners.
The leakage trap: a neighbor-label feature ("share of neighbors who are fraudsters") must use only labels known at prediction time, and a graph built on all data lets test edges leak into training features.
See [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md).

## Worked examples

All numbers below are computed in [code/graph_analytics_and_network_science.py](code/graph_analytics_and_network_science.py).

### Example 1: PageRank on four pages

Links: A to B, A to C, B to C, C to A, D to C, with $\alpha = 0.85$.

- D has no in-links, so it gets only the teleport mass: $0.15/4 = 0.038$.
- The equations are $r_A = 0.0375 + 0.85\, r_C$, $r_B = 0.0375 + 0.85\, r_A/2$ and $r_C = 0.0375 + 0.85(r_A/2 + r_B + r_D)$.
- Power iteration converges in about 56 steps (to a tolerance of $10^{-12}$) to A 0.373, B 0.196, C 0.394, D 0.038, matching `nx.pagerank`.
- A and B each have one in-link, but A's comes from C, the top page, with its full vote, while B gets half of A's vote: A scores almost twice B.

### Example 2: centrality in Zachary's karate club

The club network (34 members, 78 friendships, density 0.139) split in two after a conflict between the instructor (node 0) and the administrator (node 33).

| Measure | Top three nodes | Leader values |
| :--- | :--- | :--- |
| Degree | 33, 0, 32 | 33 has 17 friends, 0 has 16 |
| Betweenness | 0, 33, 32 | 0 is 0.438, 33 is 0.304 |
| PageRank | 33, 0, 32 | 33 is 0.101, 0 is 0.097 |
| Closeness | 0, 2, 33 | |

- All measures find the two leaders, but they disagree on order: 33 has more friends, 0 sits on more shortest paths.
- Node 31 has only 6 friends (tied for sixth in degree) yet the fifth-highest betweenness (0.138): it bridges the two factions, which is what a broker looks like.
- Average clustering is 0.571 and the diameter is 5: a small world.

### Example 3: communities versus the real split

| Partition | Communities | Modularity $Q$ | ARI against the real split |
| :--- | :--- | :--- | :--- |
| Louvain (seed 0) | 4 | 0.420 | 0.465 |
| Greedy modularity | 3 | 0.381 | - |
| The real two-way split | 2 | 0.358 | 1 |
| Kernighan-Lin bisection (2 parts) | 2 | - | 0.772 |

- Louvain finds a higher-modularity partition than the one the club actually split into: it splits the club into 4 groups that mostly, but not entirely, nest within the factions: one group mixes members of both.
- When the number of groups is known, a two-way cut recovers the real split far better (ARI 0.772).
- Modularity is a structural objective, not ground truth; the "right" communities depend on the question.

### Example 4: link prediction by hiding edges

A clustered scale-free graph (1,000 nodes, 3,977 edges, Holme-Kim model) has 397 edges hidden; each heuristic scores them against 397 sampled non-edges.

| Heuristic | ROC AUC |
| :--- | :--- |
| Adamic-Adar | 0.806 |
| Common neighbors | 0.798 |
| Jaccard | 0.786 |
| Preferential attachment | 0.701 |

- Neighborhood-overlap heuristics win in a graph built by triadic closure; Adamic-Adar edges out raw counts by down-weighting hubs.
- 32 percent of hidden edges have **zero** common neighbors in the training graph, so every overlap heuristic gives them the same score as most non-edges.
  That ceiling is why learned embeddings and GNNs, which see beyond two hops and use node features, help.

## Pitfalls

- **Picking a centrality without a question.**
  Degree finds popular nodes, betweenness finds brokers, PageRank finds endorsed nodes; they disagree, so choose from the decision.
- **Exact betweenness on a large graph.**
  It is $O(nm)$; sample sources with `k=` or use approximate libraries.
- **Ignoring direction and weights.**
  Payments and follows are directed; treating them as undirected changes PageRank and communities.
  Note that networkx's karate club graph carries weights by default, and `pagerank` and `modularity` use them unless told otherwise.
- **Trusting one Louvain run.**
  Results vary with the seed and resolution; report stability (for example, ARI between runs) and prefer Leiden for connected communities.
- **Leaking through the graph.**
  Edges or labels from after the prediction time make graph features look predictive; build the graph as of the cutoff.
- **Random edge hiding for temporal problems.**
  Future links are not a random sample of edges; evaluate on edges created after a cutoff.
- **Hairball plots as analysis.**
  Force-directed drawings of thousands of nodes show nothing; report statistics, and draw only small subgraphs or community-level summaries.

## Flashcards

#flashcards/ds/app

What is PageRank in Markov-chain terms?
?
The stationary distribution of a random surfer who follows a random out-link with probability $\alpha$ (usually 0.85) and teleports to a uniform random node otherwise.

Why does PageRank need teleportation?
?
It makes the chain irreducible and aperiodic, so the stationary distribution exists, is unique and is reached by power iteration; it also handles dangling nodes and sinks.

What kind of node has high betweenness but low degree?
?
A broker or bridge between groups: few connections, but many shortest paths between communities pass through it.

Define modularity in words.
?
The fraction of edges inside communities minus the fraction expected if edges were rewired at random keeping every node's degree.

What is the resolution limit of modularity?
?
Modularity maximization cannot resolve communities smaller than roughly $\sqrt{2m}$ edges and merges them, so small real groups disappear.

Why does Adamic-Adar weight shared neighbors by $1/\log \deg$?
?
A shared low-degree neighbor is strong evidence of a connection, while sharing a hub that everyone knows is weak evidence.

How do you evaluate link prediction offline?
?
Hide a set of edges (ideally those created after a time cutoff), score hidden edges and sampled non-edges using the remaining graph, and report AUC or precision@k.

Which representation do you use for a 10-million-node graph and PageRank?
?
A sparse adjacency matrix (CSR) or edge list: memory is $O(n + m)$ and each power-iteration step is one sparse matrix-vector product.

What is personalized PageRank used for?
?
Scoring nodes by proximity to a seed set, by teleporting only to the seeds; used for recommendations and fraud propagation.

## Connections

- Before this: [Clustering Overview and Evaluation](../10-Unsupervised-Learning/01-Clustering-Overview-and-Evaluation.md) for ARI and internal metrics, and [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) for AUC.
- Next: [Graph Neural Networks](04-Graph-Neural-Networks.md) for learned node and link representations, and [Recommender Systems](01-Recommender-Systems.md), where user-item data is a bipartite graph.
- Related: [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md) for time-correct graph features, and [Experiment Pitfalls](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) for network interference in experiments.
- In The-Quant-Prep: [Markov chains](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/10-Markov-Chains.md) for stationary distributions and [eigendecomposition](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/02-Eigendecomposition-and-Spectral-Theorem.md) for power iteration.
- In The-Distinguished-Engineer: [graph algorithms](https://github.com/shreejitverma/The-Distinguished-Engineer/tree/main/03-Data-Structures-Algorithms/01-Topics/Graphs) for traversal and shortest paths.
- Labs: [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python) for the clustering background used by spectral and community methods.

## Further reading

- Newman, *Networks*, 2nd edition (Oxford 2018): the standard text; chapters on centrality, community structure and random graphs.
- Barabasi, *Network Science* (Cambridge 2016): scale-free networks and degree distributions; free online.
- Easley and Kleinberg, *Networks, Crowds, and Markets* (Cambridge 2010): an accessible introduction including PageRank and link analysis.
- Page, Brin, Motwani and Winograd, "The PageRank citation ranking: bringing order to the web", Stanford technical report (1999).
- Brandes, "A faster algorithm for betweenness centrality", *Journal of Mathematical Sociology* (2001).
- Blondel, Guillaume, Lambiotte and Lefebvre, "Fast unfolding of communities in large networks", *Journal of Statistical Mechanics* (2008): Louvain.
- Traag, Waltman and van Eck, "From Louvain to Leiden: guaranteeing well-connected communities", *Scientific Reports* (2019).
- Fortunato and Barthelemy, "Resolution limit in community detection", *PNAS* (2007).
- Liben-Nowell and Kleinberg, "The link-prediction problem for social networks", *JASIST* (2007).
- Zachary, "An information flow model for conflict and fission in small groups", *Journal of Anthropological Research* (1977).
- [NetworkX algorithms reference](https://networkx.org/documentation/stable/reference/algorithms/index.html).
