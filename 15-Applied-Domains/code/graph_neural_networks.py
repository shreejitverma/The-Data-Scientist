"""Numbers quoted in 04-Graph-Neural-Networks.md.

Run from this folder: python graph_neural_networks.py
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


def normalized_adjacency(A: torch.Tensor) -> torch.Tensor:
    """GCN propagation matrix D^-1/2 (A + I) D^-1/2."""
    A_hat = A + torch.eye(A.shape[0])
    d = A_hat.sum(1)
    return A_hat / torch.sqrt(d[:, None] * d[None, :])


def example_1_gcn_layer_by_hand() -> None:
    """Path graph 0-1-2-3 plus edge 1-3; one scalar feature per node, one GCN layer, W = 1."""
    A = torch.zeros(4, 4)
    for u, v in [(0, 1), (1, 2), (2, 3), (1, 3)]:
        A[u, v] = A[v, u] = 1
    S = normalized_adjacency(A)
    H = torch.tensor([[1.0], [0.0], [0.0], [4.0]])
    out = S @ H
    deg_hat = (A + torch.eye(4)).sum(1)
    print(f"ex1 degrees with self-loop={deg_hat.tolist()}")
    print(f"ex1 S[1]={[round(x, 3) for x in S[1].tolist()]}")
    print(f"ex1 H' = S H = {[round(x, 3) for x in out[:, 0].tolist()]}")
    assert deg_hat.tolist() == [2.0, 4.0, 3.0, 3.0]
    assert [round(x, 3) for x in S[1].tolist()] == [0.354, 0.25, 0.289, 0.289]
    # Node 1 by hand: 1/sqrt(4*2)*1 + 1/sqrt(4*4)*0 + 1/sqrt(4*3)*0 + 1/sqrt(4*3)*4
    by_hand = 1 / np.sqrt(8) * 1 + 1 / np.sqrt(12) * 4
    assert np.isclose(out[1, 0].item(), by_hand) and round(by_hand, 3) == 1.508
    assert [round(x, 3) for x in out[:, 0].tolist()] == [0.5, 1.508, 1.333, 1.333]
    assert torch.allclose(S, S.T), "symmetric normalization keeps S symmetric"


def sbm(p_in: float, p_out: float, seed: int, n_per: int = 200, k: int = 3, dim: int = 16):
    """Stochastic block model with weak, noisy class-dependent features."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n_per)
    n = len(y)
    P = np.where(y[:, None] == y[None, :], p_in, p_out)
    U = rng.random((n, n))
    A = np.triu(U < P, 1)
    A = (A | A.T).astype(np.float32)
    centers = rng.normal(0, 1, (k, dim))
    X = (0.35 * centers[y] + rng.normal(0, 1, (n, dim))).astype(np.float32)
    train = np.zeros(n, dtype=bool)
    for c in range(k):
        train[rng.choice(np.nonzero(y == c)[0], 20, replace=False)] = True
    return torch.tensor(A), torch.tensor(X), torch.tensor(y), torch.tensor(train)


class MLP(nn.Module):
    def __init__(self, d: int, h: int, k: int):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, k)

    def forward(self, X, A):
        return self.l2(torch.relu(self.l1(X)))


class GCN(nn.Module):
    def __init__(self, d: int, h: int, k: int):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, k)

    def forward(self, X, A):
        S = normalized_adjacency(A)
        return S @ self.l2(torch.relu(S @ self.l1(X)))


class SAGE(nn.Module):
    """GraphSAGE-mean: separate weights for self and for the mean of neighbors."""

    def __init__(self, d: int, h: int, k: int):
        super().__init__()
        self.s1, self.n1 = nn.Linear(d, h), nn.Linear(d, h, bias=False)
        self.s2, self.n2 = nn.Linear(h, k), nn.Linear(h, k, bias=False)

    def forward(self, X, A):
        M = A / A.sum(1, keepdim=True).clamp(min=1)
        H = torch.relu(self.s1(X) + self.n1(M @ X))
        return self.s2(H) + self.n2(M @ H)


class GATLayer(nn.Module):
    """Single-head graph attention: alpha_ij = softmax_j(LeakyReLU(a^T [W h_i || W h_j]))."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.W = nn.Linear(d, h, bias=False)
        self.a_src = nn.Parameter(torch.randn(h) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(h) * 0.1)

    def forward(self, X, A):
        Z = self.W(X)
        e = nn.functional.leaky_relu((Z @ self.a_src)[:, None] + (Z @ self.a_dst)[None, :], 0.2)
        mask = (A + torch.eye(A.shape[0])) > 0
        alpha = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=1)
        return alpha @ Z


class GAT(nn.Module):
    def __init__(self, d: int, h: int, k: int):
        super().__init__()
        self.g1, self.g2 = GATLayer(d, h), GATLayer(h, k)

    def forward(self, X, A):
        return self.g2(torch.relu(self.g1(X, A)), A)


def train_eval(model_cls, A, X, y, train, seed: int = 0) -> float:
    torch.manual_seed(seed)
    model = model_cls(X.shape[1], 32, int(y.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train()
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(X, A)[train], y[train])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(X, A).argmax(1)
    return float((pred[~train] == y[~train]).float().mean())


def example_2_node_classification() -> None:
    models = {"MLP": MLP, "GCN": GCN, "GraphSAGE": SAGE, "GAT": GAT}
    rows = {}
    settings = {"homophilous": (0.05, 0.005), "heterophilous": (0.01, 0.03)}
    for name, (p_in, p_out) in settings.items():
        A, X, y, train = sbm(p_in, p_out, seed=0)
        same = (y[:, None] == y[None, :]).float()
        homophily = float((A * same).sum() / A.sum())
        accs = {m: train_eval(cls, A, X, y, train) for m, cls in models.items()}
        rows[name] = (homophily, accs)
        if name == "homophilous":
            assert round(float(A.sum(1).mean())) == 12
        acc_txt = " ".join(f"{m}={a:.3f}" for m, a in accs.items())
        print(f"ex2 {name} edge homophily={homophily:.2f} mean degree={A.sum(1).mean():.1f}")
        print(f"ex2 {name} test acc {acc_txt}")
    h_hom, a_hom = rows["homophilous"]
    h_het, a_het = rows["heterophilous"]
    assert round(h_hom, 2) == 0.83 and round(h_het, 2) == 0.14
    # Float32 training moves a few test nodes across platforms (heterophilous GAT is 0.498 on
    # macOS arm64 and 0.493 on Linux x86_64), so compare accuracies to two decimals.
    ref_hom = {"MLP": 0.741, "GCN": 0.998, "GraphSAGE": 0.993, "GAT": 0.946}
    ref_het = {"MLP": 0.741, "GCN": 0.554, "GraphSAGE": 0.772, "GAT": 0.498}
    assert all(abs(a_hom[m] - ref_hom[m]) < 0.02 for m in models), a_hom
    assert all(abs(a_het[m] - ref_het[m]) < 0.02 for m in models), a_het
    assert a_hom["GCN"] > a_hom["MLP"] + 0.2
    assert a_het["GraphSAGE"] > a_het["MLP"] + 0.01, "a separate self weight survives heterophily"
    assert a_het["GCN"] < a_het["MLP"] - 0.1, "averaging over unlike neighbors destroys the signal"
    assert a_het["GAT"] < a_het["MLP"] - 0.1


def example_3_oversmoothing() -> None:
    """Apply the GCN propagation k times with no weights and watch node features converge."""
    A, X, y, _ = sbm(0.05, 0.005, seed=0)
    S = normalized_adjacency(A)
    H = X.clone()
    out = {}
    for k in range(1, 65):
        H = S @ H
        if k in (1, 2, 4, 8, 16, 64):
            Hn = H / H.norm(dim=1, keepdim=True)
            cos = float((Hn @ Hn.T).mean())
            centroid = torch.stack([H[y == c].mean(0) for c in range(3)])
            within = float(sum(((H[y == c] - centroid[c]) ** 2).sum() for c in range(3)))
            between = float(((centroid[y] - H.mean(0)) ** 2).sum())
            out[k] = (cos, between / (between + within))
    for k, (cos, sep) in out.items():
        print(f"ex3 k={k:2d} mean pairwise cosine={cos:.3f} between-class variance share={sep:.3f}")
    # Float32 matrix products: allow one unit in the quoted third decimal.
    cos_ref = [0.225, 0.436, 0.693, 0.924, 0.997, 1.0]
    share_ref = [0.432, 0.724, 0.861, 0.759, 0.142, 0.008]
    assert np.allclose([out[k][0] for k in out], cos_ref, atol=1e-3)
    assert np.allclose([out[k][1] for k in out], share_ref, atol=1e-3)
    assert max(out, key=lambda k: out[k][1]) == 4


if __name__ == "__main__":
    example_1_gcn_layer_by_hand()
    example_2_node_classification()
    example_3_oversmoothing()
