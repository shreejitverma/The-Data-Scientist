"""Numbers quoted in 06-Transformer-Models-for-NLP.md.

Run from this folder: python transformer_models_for_nlp.py

No pretrained weights are downloaded: parameter counts are computed from published configs and
checked against PyTorch modules of the same shape, and the behavioral experiments use tiny
transformers trained from scratch on a synthetic order-sensitive task.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn


def encoder_layer_params(h: int, inter: int) -> int:
    attn = 4 * (h * h + h)  # Q, K, V and output projections with biases
    ffn = (h * inter + inter) + (inter * h + h)
    norms = 2 * (2 * h)  # two LayerNorms, scale and shift
    return attn + ffn + norms


def example_1_parameter_counts() -> None:
    # BERT-base: vocab 30522, 512 positions, 2 segment types, hidden 768, 12 layers, FFN 3072.
    v, pos, seg, h, n_layers, inter = 30522, 512, 2, 768, 12, 3072
    emb = (v + pos + seg) * h + 2 * h
    layers = n_layers * encoder_layer_params(h, inter)
    pooler = h * h + h
    bert = emb + layers + pooler
    torch_layer = nn.TransformerEncoderLayer(h, 12, inter, batch_first=True)
    n_torch = sum(p.numel() for p in torch_layer.parameters())
    print(f"ex1 one encoder layer: formula={encoder_layer_params(h, inter):,} torch={n_torch:,}")
    print(f"ex1 BERT-base embeddings={emb:,} layers={layers:,} pooler={pooler:,} total={bert:,}")
    print(f"ex1 BERT-base share of parameters in the embedding table={emb / bert:.3f}")

    # GPT-2 small: vocab 50257, 1024 positions, 12 layers, hidden 768, output head tied to wte.
    v2, ctx = 50257, 1024
    gpt2 = v2 * h + ctx * h + 12 * encoder_layer_params(h, 4 * h) + 2 * h
    print(f"ex1 GPT-2 small total={gpt2:,}")

    # DistilBERT: BERT-base shape with 6 layers, no segment embeddings and no pooler.
    distil = (v + pos) * h + 2 * h + 6 * encoder_layer_params(h, inter)
    print(f"ex1 DistilBERT total={distil:,}")
    assert n_torch == encoder_layer_params(h, inter) == 7_087_872
    assert (emb, layers, pooler, bert) == (23_837_184, 85_054_464, 590_592, 109_482_240)
    assert round(emb / bert, 3) == 0.218
    assert gpt2 == 124_439_808
    assert distil == 66_362_880


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int, d: int = 32, max_len: int = 16, layers: int = 2, pos=True):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d) if pos else None
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 2)

    def encode(self, x: torch.Tensor, causal: bool = False, use_mask: bool = True):
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1]))
        pad = (x == 0) if use_mask else None
        n = x.shape[1]
        attn = torch.ones(n, n, dtype=torch.bool).triu(1) if causal else None  # True = blocked
        return self.enc(h, mask=attn, src_key_padding_mask=pad, is_causal=causal)

    def forward(self, x):
        h = self.encode(x)
        keep = (x != 0).unsqueeze(-1).float()
        return self.head((h * keep).sum(1) / keep.sum(1))  # mean pooling over real tokens


def example_2_masks() -> None:
    torch.manual_seed(0)
    m = TinyTransformer(vocab=20).eval()
    short = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0, 0]])
    with torch.no_grad():
        ref = m.encode(short)
        masked = m.encode(padded)[:, :3]
        unmasked = m.encode(padded, use_mask=False)[:, :3]
        a = torch.tensor([[3, 4, 5, 6, 7, 8]])
        b = torch.tensor([[3, 4, 5, 9, 9, 9]])  # same prefix, different future tokens
        ca, cb = m.encode(a, causal=True), m.encode(b, causal=True)
        ea, eb = m.encode(a), m.encode(b)
    d_masked = (ref - masked).abs().max().item()
    d_unmasked = (ref - unmasked).abs().max().item()
    d_causal = (ca[:, :3] - cb[:, :3]).abs().max().item()
    d_bidir = (ea[:, :3] - eb[:, :3]).abs().max().item()
    print(f"ex2 padding with mask: max diff vs unpadded={d_masked:.1e}")
    print(f"ex2 padding without mask: max diff vs unpadded={d_unmasked:.3f}")
    print(f"ex2 changing future tokens: causal prefix diff={d_causal:.1e}")
    print(f"ex2 changing future tokens: bidirectional prefix diff={d_bidir:.3f}")
    assert d_masked < 1e-5 and abs(d_unmasked - 1.368) < 0.01
    assert d_causal < 1e-5 and abs(d_bidir - 0.454) < 0.01


def order_task(n: int, seed: int, length: int = 10, vocab: int = 20):
    """Label 1 if token 1 comes before token 2; both always occur, so a bag of words is blind."""
    rng = np.random.default_rng(seed)
    X = rng.integers(3, vocab, size=(n, length))
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        p, q = rng.choice(length, size=2, replace=False)
        first, second = min(p, q), max(p, q)
        X[i, first], X[i, second] = (1, 2) if y[i] else (2, 1)
    return torch.tensor(X), torch.tensor(y)


def train(model, X, y, epochs: int, seed: int, lr: float = 3e-3, bs: int = 64):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for k in range(0, len(X), bs):
            idx = perm[k : k + bs]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def accuracy(model, X, y) -> float:
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def example_3_order_matters() -> None:
    Xtr, ytr = order_task(4000, seed=1)
    Xte, yte = order_task(2000, seed=2)
    to_text = lambda X: [" ".join(f"t{v}" for v in row) for row in X.tolist()]  # noqa: E731
    vec = CountVectorizer(token_pattern=r"\S+")
    bow = LogisticRegression(max_iter=2000).fit(vec.fit_transform(to_text(Xtr)), ytr.numpy())
    acc_bow = bow.score(vec.transform(to_text(Xte)), yte.numpy())

    torch.manual_seed(0)
    with_pos = train(TinyTransformer(20, pos=True), Xtr, ytr, epochs=15, seed=0)
    torch.manual_seed(0)
    no_pos = train(TinyTransformer(20, pos=False), Xtr, ytr, epochs=15, seed=0)
    acc_pos, acc_nopos = accuracy(with_pos, Xte, yte), accuracy(no_pos, Xte, yte)
    print(f"ex3 bag-of-words LR acc={acc_bow:.3f}")
    print(f"ex3 transformer with positions acc={acc_pos:.3f} without positions acc={acc_nopos:.3f}")
    pos_rate = yte.float().mean().item()
    print(f"ex3 test positive rate={pos_rate:.3f}")
    assert round(pos_rate, 3) == 0.498  # seeded NumPy data: exact
    # Trained accuracies move across platforms (the position-free transformer scores 0.484 on
    # macOS arm64 and 0.498 on Linux x86_64), so assert the lesson: both blind models sit at
    # chance, and positions solve the task.
    assert abs(acc_bow - 0.48) < 0.01 and abs(acc_nopos - 0.5) < 0.03
    assert acc_pos > 0.995


def example_4_seed_variance() -> None:
    Xtr, ytr = order_task(600, seed=3)
    Xte, yte = order_task(2000, seed=4)
    accs = []
    for seed in range(5):
        torch.manual_seed(seed)
        m = train(TinyTransformer(20), Xtr, ytr, epochs=20, seed=seed)
        accs.append(accuracy(m, Xte, yte))
    a = np.array(accs)
    print(f"ex4 600 training examples, 5 seeds: accs={np.round(a, 3).tolist()}")
    print(f"ex4 mean={a.mean():.3f} std={a.std(ddof=1):.3f} range={a.max() - a.min():.3f}")
    # Per-seed accuracies shift by up to 0.005 across platforms; the spread is the lesson.
    assert 0.965 < a.min() and a.max() < 0.995 and abs(a.mean() - 0.98) < 0.01
    assert 0.004 < a.std(ddof=1) < 0.015 and 0.01 < a.max() - a.min() < 0.03


if __name__ == "__main__":
    torch.set_num_threads(2)
    example_1_parameter_counts()
    example_2_masks()
    example_3_order_matters()
    example_4_seed_variance()
