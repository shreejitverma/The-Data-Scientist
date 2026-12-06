"""Numbers quoted in 07-Attention-and-Transformers.md.

Run from this folder: python attention_and_transformers.py
"""

from __future__ import annotations

import math

import torch
from torch import nn

torch.set_num_threads(1)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None):
    """Scaled dot-product attention. q: (..., n_q, d), k and v: (..., n_k, d)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


def example_1_soft_lookup() -> None:
    """Attention as a differentiable dictionary lookup."""
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    values = torch.tensor([[10.0], [20.0], [30.0], [40.0]])
    query = torch.tensor([[0.2, 0.9]])  # closest to key 2 (index 1)
    assert [round(x, 1) for x in (query @ keys.T)[0].tolist()] == [0.2, 0.9, -0.2, -0.9]
    rows = {}
    for scale in (1.0, 10.0):
        w = (scale * query @ keys.T).softmax(-1)
        rows[scale] = (w, (w @ values).item())
        print(
            f"ex1 query scale {scale:4.0f}: weights={[round(x, 3) for x in w[0].tolist()]} "
            f"output={rows[scale][1]:.2f}"
        )
    assert rows[1.0][0].argmax().item() == 1 and rows[10.0][0][0, 1] > 0.999
    assert abs(rows[1.0][1] - 20.84) < 0.005 and abs(rows[10.0][1] - 19.99) < 0.005
    assert [round(x, 3) for x in rows[1.0][0][0].tolist()] == [0.249, 0.501, 0.167, 0.083]
    assert [round(x, 3) for x in rows[10.0][0][0].tolist()] == [0.001, 0.999, 0.0, 0.0]


def example_2_why_sqrt_d() -> None:
    """Unscaled dot products grow like sqrt(d) and saturate the softmax."""
    g = torch.Generator().manual_seed(0)
    res = {}
    for d in (16, 64, 512):
        q = torch.randn(2000, 1, d, generator=g)
        k = torch.randn(2000, 16, d, generator=g)
        raw = (q @ k.transpose(-2, -1)).squeeze(1)
        max_raw = raw.softmax(-1).max(-1).values.mean().item()
        max_scaled = (raw / math.sqrt(d)).softmax(-1).max(-1).values.mean().item()
        res[d] = (raw.std().item(), max_raw, max_scaled)
        print(
            f"ex2 d={d:3d} std(q.k)={res[d][0]:.1f} (sqrt d={math.sqrt(d):.1f}) "
            f"mean max weight over 16 keys: unscaled={max_raw:.3f} scaled={max_scaled:.3f}"
        )
    for d, (std, _, _) in res.items():
        assert abs(std / math.sqrt(d) - 1) < 0.05
    assert res[512][1] > 0.9 and res[512][2] < 0.3
    assert abs(res[16][2] - res[512][2]) < 0.03, "scaled: same sharpness at any d"
    assert abs(res[16][1] - 0.690) < 0.002 and abs(res[512][1] - 0.947) < 0.002
    assert abs(res[16][2] - 0.246) < 0.002 and abs(res[512][2] - 0.248) < 0.002
    assert abs(res[64][1] - 0.844) < 0.002 and abs(res[64][2] - 0.245) < 0.002
    assert all(abs(res[d][0] - s) < 0.05 for d, s in [(16, 4.0), (64, 8.0), (512, 22.7)])


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, n, self.h, self.d_k).transpose(1, 2) for t in (q, k, v))
        o, _ = attention(q, k, v, mask)  # (B, h, n, d_k)
        return self.out(o.transpose(1, 2).reshape(B, n, d))


def example_3_multihead_matches_torch() -> None:
    torch.manual_seed(0)
    d, h = 32, 4
    mine = MultiHeadSelfAttention(d, h)
    ref = nn.MultiheadAttention(d, h, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(mine.qkv.weight)
        ref.in_proj_bias.copy_(mine.qkv.bias)
        ref.out_proj.weight.copy_(mine.out.weight)
        ref.out_proj.bias.copy_(mine.out.bias)
    x = torch.randn(2, 7, d)
    with torch.no_grad():
        err = (mine(x) - ref(x, x, x, need_weights=False)[0]).abs().max().item()
    counts = {
        heads: sum(p.numel() for p in MultiHeadSelfAttention(64, heads).parameters())
        for heads in (1, 4, 8)
    }
    print(f"ex3 max |mine - nn.MultiheadAttention|={err:.1e}")
    print(f"ex3 parameters at d_model=64 for 1, 4, 8 heads={list(counts.values())}")
    assert err < 1e-6
    assert set(counts.values()) == {4 * 64 * 64 + 4 * 64} == {16_640}


def sinusoidal(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).unsqueeze(1).float()
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2).float() / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


def example_4_position() -> None:
    """Self-attention is permutation-equivariant; positional encodings break the symmetry."""
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(16, 2)
    x = torch.randn(1, 6, 16)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    with torch.no_grad():
        eq_err = (attn(x[:, perm]) - attn(x)[:, perm]).abs().max().item()
        pe = sinusoidal(6, 16)
        pe_err = (attn(x[:, perm] + pe) - (attn(x + pe))[:, perm]).abs().max().item()
    print(f"ex4 no positions: |attn(permuted x) - permuted attn(x)|={eq_err:.1e}")
    print(f"ex4 with sinusoidal positions: same difference={pe_err:.2f}")
    assert eq_err < 1e-6 and abs(pe_err - 0.14) < 0.005

    big = sinusoidal(100, 64)
    dots = {(m, m + 5): (big[m] @ big[m + 5]).item() for m in (0, 20, 70)}
    print(f"ex4 PE(m).PE(m+5) for m=0, 20, 70: {[round(v, 4) for v in dots.values()]}")
    vals = list(dots.values())
    assert max(vals) - min(vals) < 1e-4, "depends only on the offset"
    assert round(vals[0], 3) == 23.504


def example_5_causal_mask() -> None:
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(16, 2)
    n = 8
    x = torch.randn(1, n, 16, requires_grad=True)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    out = attn(x, mask)
    (g,) = torch.autograd.grad(out[0, 3].sum(), x)
    future, past = g[0, 4:].abs().sum().item(), g[0, :4].abs().sum().item()
    print(f"ex5 causal: |d out_3 / d x_(4..7)|={future} |d out_3 / d x_(0..3)|={past:.3f}")
    assert future == 0.0 and abs(past - 4.163) < 0.002


class Block(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyTransformer(nn.Module):
    def __init__(
        self, vocab: int, n: int, d: int = 64, h: int = 4, layers: int = 2, positions: bool = True
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(n, d) * 0.02) if positions else None
        self.blocks = nn.Sequential(*[Block(d, h) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.emb(x)
        if self.pos is not None:
            z = z + self.pos
        return self.head(self.norm(self.blocks(z)))


def train_reverse(L: int, positions: bool, steps: int = 800) -> tuple[float, float, int]:
    torch.manual_seed(0)
    model = TinyTransformer(10, L, positions=positions)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        src = torch.randint(0, 10, (64, L), generator=g)
        opt.zero_grad()
        nn.functional.cross_entropy(model(src).reshape(-1, 10), src.flip(1).reshape(-1)).backward()
        opt.step()
    src = torch.randint(0, 10, (1000, L), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        pred = model(src).argmax(-1)
    n_params = sum(p.numel() for p in model.parameters())
    correct = pred == src.flip(1)
    return correct.float().mean().item(), correct.all(1).float().mean().item(), n_params


def example_6_tiny_transformer() -> None:
    """Reverse a digit sequence with an encoder-only transformer, with and without positions."""
    res = {}
    for L, positions in [(15, False), (15, True)]:
        res[(L, positions)] = train_reverse(L, positions)
        tok, seq, n_params = res[(L, positions)]
        print(
            f"ex6 length {L} positions={positions!s:5s} params={n_params:,} "
            f"token acc={tok:.3f} sequence acc={seq:.3f}"
        )
    assert res[(15, False)][0] < 0.25, "no positions: cannot tell where to copy from"
    # Trained accuracies shift across platforms (whole-sequence 0.994 on macOS, 0.999 on Linux).
    assert abs(res[(15, False)][0] - 0.24) < 0.01 and res[(15, False)][1] == 0.0
    assert res[(15, True)][0] > 0.995 and res[(15, True)][1] > 0.98

    assert (res[(15, False)][2], res[(15, True)][2]) == (101_386, 102_346)


if __name__ == "__main__":
    example_1_soft_lookup()
    example_2_why_sqrt_d()
    example_3_multihead_matches_torch()
    example_4_position()
    example_5_causal_mask()
    example_6_tiny_transformer()
