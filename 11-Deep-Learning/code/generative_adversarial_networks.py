"""Numbers quoted in 10-Generative-Adversarial-Networks.md.

Run from this folder: python generative_adversarial_networks.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg, special, stats
from torch import nn

torch.set_num_threads(1)


def example_1_optimal_discriminator() -> None:
    """V(D*, G) = -log 4 + 2 JSD(p_data || p_g), checked by numerical integration."""
    x = np.linspace(-9, 12, 200_001)
    dx = x[1] - x[0]
    p = stats.norm.pdf(x, 0, 1)
    rows = {}
    for mu in (0.0, 1.0, 3.0):
        q = stats.norm.pdf(x, mu, 1)
        d_star = p / (p + q)
        v = np.sum(special.xlogy(p, d_star) + special.xlogy(q, 1 - d_star)) * dx
        m = 0.5 * (p + q)
        jsd = 0.5 * np.sum(special.xlogy(p, p / m) + special.xlogy(q, q / m)) * dx
        rows[mu] = (v, jsd)
        print(f"ex1 p_g=N({mu:.0f},1): V(D*,G)={v:.4f} JSD={jsd:.4f}")
        assert abs(v - (-math.log(4) + 2 * jsd)) < 1e-6
    assert round(rows[0.0][0], 4) == -1.3863 and rows[0.0][1] < 1e-9
    assert round(rows[1.0][1], 4) == 0.1114 and round(rows[3.0][1], 4) == 0.5268
    assert round(rows[1.0][0], 4) == -1.1635 and round(rows[3.0][0], 4) == -0.3327


def example_2_disjoint_supports() -> None:
    """Point masses at 0 and theta: JSD is stuck at log 2, Wasserstein-1 is |theta|."""
    for theta in (0.5, 1.0, 5.0):
        p, q = np.array([1.0, 0.0]), np.array([0.0, 1.0])  # mass at 0 and at theta
        m = 0.5 * (p + q)
        kl_pm = sum(a * math.log(a / b) for a, b in zip(p, m, strict=True) if a > 0)
        kl_qm = sum(a * math.log(a / b) for a, b in zip(q, m, strict=True) if a > 0)
        jsd = 0.5 * kl_pm + 0.5 * kl_qm
        w1 = stats.wasserstein_distance([0.0], [theta])
        print(f"ex2 theta={theta}: JSD={jsd:.4f} (log 2={math.log(2):.4f}) W1={w1}")
        assert abs(jsd - math.log(2)) < 1e-12 and w1 == theta


def example_3_saturation() -> None:
    """Generator gradient w.r.t. the discriminator logit when D confidently rejects a fake."""
    a = torch.tensor(math.log(0.01 / 0.99), requires_grad=True)  # D(G(z)) = 0.01
    (g_sat,) = torch.autograd.grad(torch.log(1 - torch.sigmoid(a)), a)  # minimize log(1 - D)
    a2 = torch.tensor(math.log(0.01 / 0.99), requires_grad=True)
    (g_ns,) = torch.autograd.grad(-torch.log(torch.sigmoid(a2)), a2)  # minimize -log D
    print(f"ex3 D(G(z))=0.01: saturating grad={g_sat.item():.3f} non-saturating={g_ns.item():.3f}")
    assert round(g_sat.item(), 3) == -0.010 and round(g_ns.item(), 3) == -0.990


MODES = torch.tensor(
    [[2 * math.cos(2 * math.pi * k / 8), 2 * math.sin(2 * math.pi * k / 8)] for k in range(8)]
)


def ring(n: int, g: torch.Generator) -> torch.Tensor:
    idx = torch.randint(0, 8, (n,), generator=g)
    return MODES[idx] + 0.05 * torch.randn(n, 2, generator=g)


def mlp(d_in: int, d_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, d_out)
    )


def mode_stats(x: torch.Tensor) -> tuple[int, float]:
    """Modes holding at least 1 percent of samples within 3 sigma; fraction of such samples."""
    dist = torch.cdist(x, MODES)
    near, which = dist.min(1)
    good = near < 0.15
    counts = torch.bincount(which[good], minlength=8)
    return int((counts > 0.01 * len(x)).sum()), good.float().mean().item()


def train_gan(kind: str, steps: int, seed: int = 0):
    torch.manual_seed(seed)
    G, D = mlp(2, 2), mlp(2, 1)
    betas = (0.5, 0.9)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4 if kind == "wgan-gp" else 2e-4, betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-4 if kind == "wgan-gp" else 2e-4, betas=betas)
    g = torch.Generator().manual_seed(seed)
    bce = nn.functional.binary_cross_entropy_with_logits
    for _ in range(steps):
        for _ in range(5 if kind == "wgan-gp" else 1):
            real = ring(256, g)
            fake = G(torch.randn(256, 2, generator=g)).detach()
            if kind == "wgan-gp":
                eps = torch.rand(256, 1, generator=g)
                mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
                (grad,) = torch.autograd.grad(D(mix).sum(), mix, create_graph=True)
                gp = ((grad.norm(dim=1) - 1) ** 2).mean()
                loss_d = D(fake).mean() - D(real).mean() + 10 * gp
            else:
                loss_d = bce(D(real), torch.ones(256, 1)) + bce(D(fake), torch.zeros(256, 1))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
        fake = G(torch.randn(256, 2, generator=g))
        loss_g = -D(fake).mean() if kind == "wgan-gp" else bce(D(fake), torch.ones(256, 1))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
    with torch.no_grad():
        return G, G(torch.randn(5000, 2, generator=torch.Generator().manual_seed(123)))


def example_4_mode_coverage() -> dict[str, torch.Tensor]:
    """3,000 generator steps for the GAN; 2,000 (with 5 critic steps each) for WGAN-GP."""
    res, samples = {}, {}
    for kind, steps in (("ns-gan", 3000), ("wgan-gp", 2000)):
        _, samples[kind] = train_gan(kind, steps)
        res[kind] = mode_stats(samples[kind])
        print(
            f"ex4 {kind:7s} modes covered={res[kind][0]}/8 high-quality samples={res[kind][1]:.3f}"
        )
    # GAN training is chaotic: float rounding moves it as much as a new seed does. Mode counts
    # differ across platforms (WGAN-GP: 8/8 on macOS arm64, 7/8 on Linux x86-64), and over
    # seeds 0 to 5 on macOS the high-quality fraction of runs without collapse spans 0.13 to
    # 0.75 (0.70 and 0.21 at seed 0). Assert the lesson: neither collapses, neither is sharp.
    assert res["ns-gan"][0] >= 6 and res["wgan-gp"][0] >= 6, "neither model collapses"
    assert all(0.1 < res[k][1] < 0.8 for k in res), "neither model is sharp"
    return samples


def fid(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature matrices (rows = samples)."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def example_5_fid() -> None:
    rng = np.random.default_rng(0)
    d = 64
    same = {n: fid(rng.normal(size=(n, d)), rng.normal(size=(n, d))) for n in (200, 2000, 20000)}
    shifted = fid(rng.normal(size=(20000, d)), rng.normal(0.1, 1, size=(20000, d)))
    print(
        "ex5 FID between two samples of the SAME 64-d Gaussian: "
        + ", ".join(f"n={n}: {v:.3f}" for n, v in same.items())
    )
    print(f"ex5 FID with a 0.1 mean shift in every coordinate (n=20000): {shifted:.3f}")
    assert same[200] > same[2000] > same[20000] > 0
    assert abs(shifted - (0.64 + same[20000])) < 0.05, "true 64 * 0.1^2 = 0.64, plus the bias"
    assert same[200] > 10 * shifted
    # Seeded draws, but covariances and sqrtm go through BLAS/LAPACK: compare within 0.002.
    ref = [11.286, 1.089, 0.115]
    assert all(abs(v - r) < 0.002 for v, r in zip(same.values(), ref, strict=True))
    assert abs(shifted - 0.778) < 0.002


def figure(samples: dict[str, torch.Tensor], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, sharey=True)
    real = ring(2000, torch.Generator().manual_seed(5))
    ax[0].scatter(real[:, 0], real[:, 1], s=2)
    ax[0].set_title("Real: 8 Gaussians")
    for a, kind in zip(ax[1:], ("ns-gan", "wgan-gp"), strict=True):
        s = samples[kind]
        a.scatter(s[:2000, 0], s[:2000, 1], s=2, color="C1")
        a.scatter(MODES[:, 0], MODES[:, 1], marker="x", color="k")
        a.set_title(f"{kind}: {mode_stats(s)[0]}/8 modes")
    for a in ax:
        a.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_optimal_discriminator()
    example_2_disjoint_supports()
    example_3_saturation()
    gan_samples = example_4_mode_coverage()
    example_5_fid()
    if "--figures" in sys.argv:
        out = Path(__file__).resolve().parents[1] / "assets" / "gan-eight-gaussians.png"
        figure(gan_samples, out)
