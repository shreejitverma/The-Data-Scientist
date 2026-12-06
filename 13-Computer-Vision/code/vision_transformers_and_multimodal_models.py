"""Numbers quoted in 06-Vision-Transformers-and-Multimodal-Models.md.

Run from this folder: python vision_transformers_and_multimodal_models.py

No pretrained weights are downloaded. ViT sizes are computed from the published configuration,
patchification is run on scikit-learn's china.jpg, InfoNCE is computed by hand, and a tiny
CLIP-style model is trained on 8x8 digit images paired with template captions.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits, load_sample_image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(2)


def example_1_vit_arithmetic() -> None:
    img, patch, d, layers, mlp, classes = 224, 16, 768, 12, 3072, 1000
    n_patches = (img // patch) ** 2
    tokens = n_patches + 1  # plus the [CLS] token
    patch_dim = patch * patch * 3
    embed = patch_dim * d + d  # linear patch projection
    pos, cls = tokens * d, d
    layer = 4 * (d * d + d) + (d * mlp + mlp) + (mlp * d + d) + 4 * d
    head = 2 * d + d * classes + classes  # final LayerNorm and classifier
    total = embed + pos + cls + layers * layer + head
    print(f"ex1 ViT-B/16 at 224px: patches={n_patches} tokens={tokens} patch dim={patch_dim}")
    print(f"ex1 ViT-B/16 parameters={total:,}")
    t384 = (384 // patch) ** 2 + 1
    print(f"ex1 tokens at 384px={t384}; attention pairs grow {t384**2 / tokens**2:.1f}x")
    assert (n_patches, tokens, patch_dim) == (196, 197, 768)
    assert total == 86_567_656
    assert t384 == 577 and round(t384**2 / tokens**2, 1) == 8.6


def patchify(x: np.ndarray, p: int) -> np.ndarray:
    """H x W x C image -> (H/p * W/p) x (p*p*C) patch vectors, row-major over the patch grid."""
    h, w, c = x.shape
    return x.reshape(h // p, p, w // p, p, c).transpose(0, 2, 1, 3, 4).reshape(-1, p * p * c)


def unpatchify(t: np.ndarray, p: int, h: int, w: int, c: int) -> np.ndarray:
    return t.reshape(h // p, w // p, p, p, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)


def example_2_patches() -> None:
    img = load_sample_image("china.jpg")[100:324, 200:424]  # a 224 x 224 crop
    t = patchify(img, 16)
    back = unpatchify(t, 16, 224, 224, 3)
    print(f"ex2 crop {img.shape} -> patch tokens {t.shape}")
    assert t.shape == (196, 768) and np.array_equal(back, img)
    assert np.array_equal(t[15].reshape(16, 16, 3), img[16:32, 16:32])  # row 1, column 1


def info_nce(sim: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP): diagonal entries are the matching pairs."""
    logits = sim / tau
    target = torch.arange(len(sim))
    return (
        nn.functional.cross_entropy(logits, target) + nn.functional.cross_entropy(logits.T, target)
    ) / 2


def example_3_infonce() -> None:
    sim = torch.tensor([[0.8, 0.1, 0.2], [0.3, 0.7, 0.1], [0.0, 0.2, 0.9]])  # cosine similarities
    res = {}
    for tau in (1.0, 0.1):
        logits = sim / tau
        rows = -(logits.diag() - torch.logsumexp(logits, 1)).mean()  # image -> text
        cols = -(logits.diag() - torch.logsumexp(logits, 0)).mean()  # text -> image
        loss = info_nce(sim, tau)
        assert torch.isclose(loss, (rows + cols) / 2)
        res[tau] = (rows.item(), cols.item(), loss.item())
        print(f"ex3 tau={tau}: image->text={rows:.4f} text->image={cols:.4f} symmetric={loss:.4f}")
    p_first = torch.softmax(sim[0] / 0.1, 0)[0].item()
    print(f"ex3 tau=0.1: probability image 0 assigns to its own caption={p_first:.4f}")
    # Uninformative embeddings: every pair looks alike and the loss equals log N.
    for n in (8, 256):
        assert np.isclose(info_nce(torch.zeros(n, n), 0.1).item(), np.log(n))
    print(f"ex3 log N for N=8, 256, 32768: {np.log(8):.3f} {np.log(256):.3f} {np.log(32768):.3f}")
    r = {k: tuple(round(x, 4) for x in v) for k, v in res.items()}
    assert r == {1.0: (0.7187, 0.7181, 0.7184), 0.1: (0.0083, 0.0058, 0.0071)}
    assert round(p_first, 4) == 0.9966
    assert [round(np.log(n), 3) for n in (8, 256, 32768)] == [2.079, 5.545, 10.397]


NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = [
    "a photo of the digit {}",
    "a handwritten {}",
    "the number {} written by hand",
    "a blurry scan of a {}",
    "a small picture of a {}",
]


class TextEncoder(nn.Module):
    def __init__(self, vocab: dict[str, int], d: int = 32):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.EmbeddingBag(len(vocab), 64, mode="mean")
        self.proj = nn.Sequential(nn.ReLU(), nn.Linear(64, d))

    def forward(self, texts: list[str]) -> torch.Tensor:
        ids = [torch.tensor([self.vocab[w] for w in t.split()]) for t in texts]
        offsets = torch.tensor([0] + [len(i) for i in ids[:-1]]).cumsum(0)
        return self.proj(self.emb(torch.cat(ids), offsets))


class ImageEncoder(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128, d),
        )

    def forward(self, x):
        return self.net(x)


def normalize(z: torch.Tensor) -> torch.Tensor:
    return z / z.norm(dim=-1, keepdim=True)


def example_4_tiny_clip() -> None:
    d = load_digits()
    X = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = d.target
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=0)
    vocab = {
        w: i for i, w in enumerate(sorted({w for t in TEMPLATES for w in t.split()} | set(NAMES)))
    }
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    img_enc, txt_enc = ImageEncoder(), TextEncoder(vocab)
    log_tau = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))
    opt = torch.optim.Adam([*img_enc.parameters(), *txt_enc.parameters(), log_tau], lr=3e-3)
    train_templates = TEMPLATES[:4]  # the fifth template is never seen in training
    for _ in range(30):
        perm = rng.permutation(idx_tr)
        for k in range(0, len(perm), 64):
            b = perm[k : k + 64]
            caps = [train_templates[rng.integers(4)].format(NAMES[y[i]]) for i in b]
            zi, zt = normalize(img_enc(X[b])), normalize(txt_enc(caps))
            sim = zi @ zt.T
            # Two images of the same digit in a batch are both "correct" for a caption.
            same = torch.tensor(y[b][:, None] == y[b][None, :], dtype=torch.float32)
            target = same / same.sum(1, keepdim=True)
            logits = sim / log_tau.exp()
            loss = (
                nn.functional.cross_entropy(logits, target)
                + nn.functional.cross_entropy(logits.T, target.T)
            ) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        zi = normalize(img_enc(X[idx_te]))
        res = {}
        for name, temps in [
            ("seen template", [TEMPLATES[0]]),
            ("unseen template", [TEMPLATES[4]]),
            ("ensemble of all 5 templates", TEMPLATES),
        ]:
            zt = torch.stack(
                [normalize(txt_enc([t.format(n) for n in NAMES])) for t in temps]
            ).mean(0)
            pred = (zi @ normalize(zt).T).argmax(1).numpy()
            res[name] = (pred == y[idx_te]).mean()
            print(f"ex4 zero-shot with {name:28s} acc={res[name]:.3f}")
        # Linear probe on frozen image embeddings with only 5 labels per class.
        ztr = normalize(img_enc(X[idx_tr])).numpy()
        few = np.concatenate([np.where(y[idx_tr] == c)[0][:5] for c in range(10)])
        probe = LogisticRegression(max_iter=2000).fit(ztr[few], y[idx_tr][few])
        probe_acc = probe.score(zi.numpy(), y[idx_te])
        res["linear probe, 5 labels per class"] = probe_acc
        print(
            f"ex4 linear probe on frozen image embeddings, 5 labels per class acc={probe_acc:.3f}"
        )
        tau = log_tau.exp().item()
        print(f"ex4 learned temperature={tau:.3f} test images={len(idx_te)}")
    assert (len(idx_tr), len(idx_te)) == (1257, 540)
    # Trained values differ across platforms (macOS arm64 vs Linux x86_64: unseen template
    # 0.980 vs 0.972), so check them within a tolerance and assert the lesson as orderings.
    ref = {
        "seen template": (0.99, 0.02),
        "unseen template": (0.98, 0.025),
        "ensemble of all 5 templates": (0.99, 0.02),
        "linear probe, 5 labels per class": (0.99, 0.02),
    }
    assert all(abs(res[k] - v) < tol for k, (v, tol) in ref.items()), res
    unseen = res["unseen template"]
    assert res["seen template"] - unseen > 0.004  # an unfamiliar prompt costs accuracy
    assert res["ensemble of all 5 templates"] - unseen > 0.004  # the ensemble recovers it
    assert abs(tau - 0.084) < 0.005 and tau < 0.1  # sharper than its starting value


if __name__ == "__main__":
    example_1_vit_arithmetic()
    example_2_patches()
    example_3_infonce()
    example_4_tiny_clip()
