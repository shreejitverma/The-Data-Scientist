---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [graph-analytics-and-network-science, pytorch-fundamentals, neural-network-fundamentals-and-backpropagation]
est_hours: 5
sources: [Hamilton - Graph Representation Learning - Morgan and Claypool 2020, Kipf and Welling - Semi-supervised classification with graph convolutional networks - ICLR 2017, Hamilton Ying and Leskovec - Inductive representation learning on large graphs - NeurIPS 2017, Velickovic et al - Graph attention networks - ICLR 2018, Xu Hu Leskovec and Jegelka - How powerful are graph neural networks - ICLR 2019, https://pytorch-geometric.readthedocs.io/en/latest/]
---

# Graph Neural Networks

A graph neural network (GNN) learns a vector for every node by repeatedly mixing it with its neighbors' vectors.
After $k$ rounds each node's vector summarizes its $k$-hop neighborhood, which is exactly the information that tabular models and hand-made graph features struggle to capture.

## TL;DR

- Every mainstream GNN is **message passing**: each layer computes messages from neighbors, aggregates them with a permutation-invariant function (sum, mean, max, attention) and updates the node's state.
- A **GCN** layer is $H' = \sigma(\hat D^{-1/2}(A + I)\hat D^{-1/2} H W)$: a degree-normalized neighbor average followed by a shared linear map.
- **GraphSAGE** keeps a separate weight for the node itself and samples neighbors, so it scales and works on unseen nodes; **GAT** learns attention weights over neighbors.
- Tasks come in three shapes: **node** (classify accounts), **link** (predict edges from pairs of node embeddings) and **graph** (classify molecules by pooling all nodes).
- GNNs exploit **homophily** (linked nodes are alike); on heterophilous graphs a plain GCN can do worse than ignoring the graph.
- Deep GNNs **over-smooth**: after many rounds every node looks the same, so 2 to 3 layers is the norm.

## Learning objectives

- Write the message-passing framework and place GCN, GraphSAGE and GAT in it.
- Compute one GCN layer by hand on a toy graph.
- Implement GCN, GraphSAGE-mean and a GAT layer in plain PyTorch.
- Choose node-, link- or graph-level heads and the matching loss.
- Diagnose when the graph helps (homophily) and when deeper is worse (over-smoothing).
- Set up a leakage-free evaluation for transductive and inductive settings.

## Core concepts

### Why not just use graph features?

[Graph analytics](03-Graph-Analytics-and-Network-Science.md) hand-crafts features: degree, PageRank, neighbor label shares.
Those work, but each encodes one guess about what matters.
Shallow embeddings (DeepWalk, node2vec) learn a free vector per node from random walks, but they ignore node attributes and cannot embed a node that was not in training.
GNNs learn a function of attributes and structure, so they use both and apply to new nodes and new graphs.

### Message passing

Let $h_v^{(0)} = x_v$, the node's input features.
Layer $k$ updates every node in parallel:

$$
m_v^{(k)} = \operatorname{AGG}\left(\{\, \phi(h_u^{(k-1)}, h_v^{(k-1)}, e_{uv}) : u \in \mathcal N(v) \,\}\right),
\qquad
h_v^{(k)} = \psi\left(h_v^{(k-1)}, m_v^{(k)}\right),
$$

with $\phi$ the message function, AGG a permutation-invariant aggregator and $\psi$ the update (Gilmer et al. 2017).
The weights are shared across nodes, like convolution filters shared across pixels, so the parameter count does not grow with the graph.

```mermaid
flowchart LR
    subgraph Layer k
    N1[h_u1] --> M[Aggregate: sum, mean, max or attention]
    N2[h_u2] --> M
    N3[h_u3] --> M
    S[h_v] --> U[Update: linear layer plus nonlinearity]
    M --> U
    end
    U --> O[h_v at layer k+1]
```

After $K$ layers a node's representation depends on its $K$-hop neighborhood, its receptive field.

> [!tip] Intuition
> A GNN layer is "average your friends, then apply a small neural network".
> Two layers is "average your friends' averages of their friends".

### GCN

The graph convolutional network of Kipf and Welling (2017) uses

$$
H^{(k)} = \sigma\!\left(\hat D^{-1/2} \hat A\, \hat D^{-1/2} H^{(k-1)} W^{(k)}\right),
\qquad
\hat A = A + I,\ \hat D_{ii} = \textstyle\sum_j \hat A_{ij}.
$$

- The self-loop $I$ keeps a node's own features in the mix.
- The symmetric normalization weights the edge $u$-$v$ by $1/\sqrt{\hat d_u \hat d_v}$, so hubs do not blow up feature scales and a message from a hub counts less.
- Per node, $h_v' = \sigma\!\left(\sum_{u \in \mathcal N(v) \cup \{v\}} \frac{1}{\sqrt{\hat d_u \hat d_v}} W^\top h_u\right)$.

It comes from a first-order approximation of spectral graph convolutions, but the spatial reading (normalized neighbor averaging) is all you need in practice.
GCN is **transductive** in its basic form: the full graph, including test nodes, is present during training, and only training labels are used.

### GraphSAGE

Hamilton, Ying and Leskovec (2017) separate self from neighbors and sample:

$$
h_v' = \sigma\!\left(W_{\text{self}}\, h_v + W_{\text{neigh}} \cdot \operatorname{mean}_{u \in S(v)} h_u\right),
$$

where $S(v)$ is a fixed-size random sample of neighbors (for example 25 at layer 1 and 10 at layer 2).

- Sampling bounds the cost per node, so training runs in mini-batches on graphs with billions of edges; PinSage (Ying et al. 2018) used this for Pinterest recommendations.
- Because it learns a function rather than per-node vectors, it is **inductive**: it embeds new nodes and new graphs.
- The separate self weight lets the model keep a node's own signal even when neighbors disagree with it.

### GAT

Graph attention networks (Velickovic et al. 2018) learn how much each neighbor matters:

$$
e_{vu} = \operatorname{LeakyReLU}\!\left(a^\top [W h_v \,\|\, W h_u]\right),
\qquad
\alpha_{vu} = \operatorname{softmax}_{u \in \mathcal N(v) \cup \{v\}}(e_{vu}),
\qquad
h_v' = \sigma\!\left(\sum_u \alpha_{vu} W h_u\right).
$$

Multi-head attention concatenates or averages several such heads.
GATv2 (Brody, Alon and Yahav 2022) fixes a limitation where the ranking of neighbors cannot depend on the query node.

### Comparing the families

| Model | Aggregation | Strengths | Weaknesses |
| :--- | :--- | :--- | :--- |
| GCN | Fixed degree-normalized mean, self included | Simple, strong baseline on homophilous graphs | Full-graph training; assumes homophily |
| GraphSAGE | Mean, max-pool or LSTM over sampled neighbors, separate self weight | Inductive, scalable mini-batches | Sampling variance |
| GAT | Learned attention weights | Adapts neighbor importance | More memory; attention is not explanation |
| GIN | Sum plus MLP | As expressive as the 1-WL isomorphism test (Xu et al. 2019); best for graph classification | Needs more data |

Message-passing GNNs cannot distinguish graphs that the Weisfeiler-Lehman test cannot; sum aggregation is the most expressive of the standard choices because mean and max lose multiplicity.

### Node, link and graph tasks

| Task | Example | Head | Loss |
| :--- | :--- | :--- | :--- |
| Node classification or regression | Fraud account, paper topic | Linear layer on $h_v$ | Cross-entropy on labeled nodes |
| Link prediction | Friend suggestion, drug-target interaction | Score $s(u,v) = h_u^\top h_v$ or an MLP on $[h_u, h_v, h_u \odot h_v]$ | Binary cross-entropy with sampled negative pairs |
| Graph classification or regression | Molecule toxicity, program bug detection | Readout: sum, mean or attention pooling over all $h_v$, then MLP | Cross-entropy or MSE per graph |

For link prediction, remove the target edges from the message-passing graph during training, or the model sees the answer in its input.

### Homophily and heterophily

**Edge homophily** is the fraction of edges joining same-class nodes.
GCN-style averaging is a low-pass filter: it smooths features over edges, which denoises when neighbors share labels (citation networks, friends) and destroys signal when they do not (fraudsters connecting to victims, buyers to sellers).
Remedies for heterophily: separate self and neighbor weights (GraphSAGE), higher-order neighborhoods, signed or learned filters (Zhu et al. 2020).

### Over-smoothing and depth

Repeatedly applying $\hat D^{-1/2}\hat A\hat D^{-1/2}$ converges to its top eigenvector, which depends only on degrees: all node features in a connected component become proportional, so classes become indistinguishable (Li, Han and Wu 2018).
Hence 2 to 3 layers is typical, and deeper models need residual connections, normalization or jumping-knowledge concatenation.
A related limit is **over-squashing**: information from an exponentially growing neighborhood must pass through a fixed-size vector.

### In practice

Not executed here: PyTorch Geometric is not installed in this vault's environment.

```python
from torch_geometric.nn import GCNConv, SAGEConv


class Net(torch.nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.c1, self.c2 = SAGEConv(d, h), SAGEConv(h, k)

    def forward(self, x, edge_index):
        return self.c2(self.c1(x, edge_index).relu(), edge_index)
```

PyTorch Geometric and DGL store graphs as a sparse `edge_index` of shape $2 \times m$ and implement neighbor sampling (`NeighborLoader`).
The runnable example below writes the layers by hand with dense matrices, which is fine for a few thousand nodes.

## Worked examples

All numbers below are computed in [code/graph_neural_networks.py](code/graph_neural_networks.py).

### Example 1: one GCN layer by hand

Graph: edges 0-1, 1-2, 2-3 and 1-3; one scalar feature $h = (1, 0, 0, 4)$; weight $W = 1$, no nonlinearity.

- Degrees with self-loops: $\hat d = (2, 4, 3, 3)$.
- Row 1 of the propagation matrix: $1/\sqrt{4 \cdot 2} = 0.354$ for node 0, $1/4 = 0.25$ for itself, $1/\sqrt{4 \cdot 3} = 0.289$ for nodes 2 and 3.
- $h_1' = 0.354 \cdot 1 + 0.25 \cdot 0 + 0.289 \cdot 0 + 0.289 \cdot 4 = 1.508$.
- The full output is $(0.5, 1.508, 1.333, 1.333)$: node 0 keeps half of its own value, node 2 inherits a third of node 3's large value, and the large feature has spread over the neighborhood.

### Example 2: when the graph helps and when it hurts

A stochastic block model has 600 nodes in 3 classes, 16 noisy features per node (class signal weak relative to noise) and only 20 labeled nodes per class.
Each model is a 2-layer network with 32 hidden units trained for 200 full-batch Adam steps; accuracy is on the 540 unlabeled nodes, and the example asserts each value within 0.02 because float32 training moves a few nodes across platforms.

| Model | Homophilous graph (83 percent same-class edges) | Heterophilous graph (14 percent same-class edges) |
| :--- | :--- | :--- |
| MLP (features only) | about 0.74 | about 0.74 |
| GCN | **about 1.00** | about 0.55 |
| GraphSAGE-mean | about 0.99 | **about 0.77** |
| GAT | about 0.95 | about 0.50 |

- On the homophilous graph, averaging over about 12 neighbors, most of the same class, cancels the feature noise: GCN goes from about 0.74 to nearly 1.00 with the same 60 labels.
- On the heterophilous graph, GCN and GAT mix each node with mostly other-class neighbors and fall well below the graph-free MLP.
- GraphSAGE survives because its separate self weight lets it keep the node's own features and use the neighbor mean as a different signal; here it even beats the MLP.
- Always run the MLP baseline: it tells you whether the graph adds information.

### Example 3: over-smoothing

Applying the GCN propagation matrix $k$ times to the raw features of the homophilous graph, with no weights:

| Propagation steps $k$ | Mean pairwise cosine of node vectors | Between-class share of variance |
| :--- | :--- | :--- |
| 1 | about 0.225 | about 0.432 |
| 2 | about 0.436 | about 0.724 |
| 4 | about 0.693 | **about 0.861** |
| 8 | about 0.924 | about 0.759 |
| 16 | about 0.997 | about 0.142 |
| 64 | about 1.000 | about 0.008 |

- A few rounds denoise within classes, so class separation peaks at $k = 4$.
- After that all nodes converge toward the same direction (cosine about 1.000) and class information vanishes (about 0.008).
- Each GNN layer is one propagation step plus a learned map, so this is why stacking 16 GCN layers performs worse than 2.

## Pitfalls

- **No graph-free baseline.**
  Report an MLP on node features and a GBDT on features plus classic graph features; GNN gains are often smaller than papers suggest (Shchur et al. 2018).
- **Single random split on small benchmarks.**
  Results on Cora-sized graphs swing by several points across splits and seeds; average over many.
- **Leaking target edges in link prediction.**
  Remove validation and test edges from the message-passing graph, and respect time for evolving graphs.
- **Transductive evaluation for an inductive product.**
  If new users arrive daily, evaluate on nodes unseen during training, with GraphSAGE-style models.
- **Too many layers.**
  Over-smoothing degrades accuracy past 2 to 3 layers without residuals or normalization.
- **Assuming homophily.**
  Measure edge homophily first; fraud and marketplace graphs are often heterophilous.
- **Full-batch training on a large graph.**
  Memory scales with nodes times hidden size times layers; use neighbor sampling or cluster-based mini-batches.
- **Reading attention weights as explanations.**
  GAT weights are one ingredient of the output, not a faithful attribution.

## Flashcards

#flashcards/ds/app

Write the GCN propagation rule.
?
$H' = \sigma(\hat D^{-1/2}(A + I)\hat D^{-1/2} H W)$: add self-loops, normalize symmetrically by degree, average neighbors, apply a shared linear map and nonlinearity.

What are the three steps of message passing?
?
Compute a message from each neighbor, aggregate the messages with a permutation-invariant function, and update the node state from its old state and the aggregate.

Why must the aggregator be permutation invariant?
?
A node's neighbors have no natural order, so the output must not change when they are listed differently.

What makes GraphSAGE inductive and scalable?
?
It learns an aggregation function (not a vector per node) and samples a fixed number of neighbors per layer, so it embeds unseen nodes and trains in mini-batches.

What does GAT learn that GCN fixes?
?
The weight of each neighbor: attention coefficients from a learned score of the two nodes' transformed features, normalized by softmax over the neighborhood.

What is over-smoothing?
?
After many propagation steps all node representations converge to the same direction, so classes become indistinguishable; it limits GNNs to a few layers.

When can a GCN do worse than an MLP on node features?
?
On heterophilous graphs, where most edges join different classes: neighbor averaging mixes in the wrong class's features.

How do you build a graph-level prediction from node embeddings?
?
Apply a permutation-invariant readout (sum, mean or attention pooling) over all node embeddings, then an MLP head.

How is a GNN used for link prediction?
?
Score a pair with a function of the two node embeddings, such as their dot product, and train with binary cross-entropy against sampled non-edges, with target edges removed from the input graph.

## Connections

- Before this: [Graph Analytics and Network Science](03-Graph-Analytics-and-Network-Science.md), [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) and [Neural Network Fundamentals](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md).
- Related: [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md), the grid-graph special case of weight sharing, and [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), which are GNNs on a fully connected graph.
- Applications: [Recommender Systems](01-Recommender-Systems.md) (user-item graphs) and fraud features in [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md).
- In The-Distinguished-Engineer: [the transformer from scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) for the attention mechanism GAT borrows.
- Labs: [Deep Learning Codebasics](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics) for the PyTorch and neural-network groundwork.

## Further reading

- Hamilton, *Graph Representation Learning* (Morgan and Claypool 2020): concise and rigorous; [free draft online](https://www.cs.mcgill.ca/~wlh/grl_book/).
- Sanchez-Lengeling, Reif, Pearce and Wiltschko, ["A gentle introduction to graph neural networks"](https://distill.pub/2021/gnn-intro/), *Distill* (2021).
- Kipf and Welling, "Semi-supervised classification with graph convolutional networks", ICLR (2017).
- Hamilton, Ying and Leskovec, "Inductive representation learning on large graphs", NeurIPS (2017): GraphSAGE.
- Velickovic, Cucurull, Casanova, Romero, Lio and Bengio, "Graph attention networks", ICLR (2018).
- Gilmer, Schoenholz, Riley, Vinyals and Dahl, "Neural message passing for quantum chemistry", ICML (2017).
- Xu, Hu, Leskovec and Jegelka, "How powerful are graph neural networks?", ICLR (2019): GIN and the WL connection.
- Li, Han and Wu, "Deeper insights into graph convolutional networks for semi-supervised learning", AAAI (2018): over-smoothing.
- Zhu et al., "Beyond homophily in graph neural networks: current limitations and effective designs", NeurIPS (2020).
- Ying et al., "Graph convolutional neural networks for web-scale recommender systems", KDD (2018): PinSage.
- Shchur, Mumme, Bojchevski and Gunnemann, "Pitfalls of graph neural network evaluation", NeurIPS Relational Representation Learning workshop (2018).
- [PyTorch Geometric documentation](https://pytorch-geometric.readthedocs.io/en/latest/).
