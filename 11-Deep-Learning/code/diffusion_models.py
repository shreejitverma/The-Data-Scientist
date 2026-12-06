"""Numbers quoted in 11-Diffusion-Models.md.

A class-conditional DDPM on 2-D two-moons data, with classifier-free guidance.
Run from this folder: python diffusion_models.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from sklearn.datasets import make_moons
from torch import nn

torch.set_num_threads(1)


def example_1_schedule() -> None:
    """The DDPM linear schedule (T=1000, beta 1e-4 to 0.02) and the closed-form marginal."""
    T = 1000
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    abar = torch.cumprod(1 - betas, 0)
    snr = abar / (1 - abar)
    picks = {t: (abar[t - 1].item(), snr[t - 1].item()) for t in (1, 250, 500, 1000)}
    for t, (a, s) in picks.items():
        print(f"ex1 t={t:4d}: alpha_bar={a:.3e} signal std={math.sqrt(a):.3f} SNR={s:.3e}")
    assert f"{picks[1000][0]:.2e}" == "4.04e-05"
    assert round(math.sqrt(picks[500][0]), 3) == 0.280
    assert round(picks[250][0], 3) == 0.524 and round(picks[500][0], 4) == 0.0786
    assert round(picks[1][0], 4) == 0.9999 and round(math.sqrt(picks[1][0]), 3) == 1.0
    assert (
        round(math.sqrt(picks[250][0]), 3) == 0.724 and round(math.sqrt(picks[1000][0]), 3) == 0.006
    )
    assert round(picks[1][1]) == 9999 and round(picks[250][1], 2) == 1.10
    assert round(picks[500][1], 3) == 0.085 and f"{picks[1000][1]:.1e}" == "4.0e-05"

    # Iterate the one-step chain on 200,000 copies of x0 = 2 and compare with the closed form.
    g = torch.Generator().manual_seed(0)
    x = torch.full((200_000,), 2.0, dtype=torch.float64)
    for t in range(500):
        x = torch.sqrt(1 - betas[t]) * x + torch.sqrt(betas[t]) * torch.randn(
            x.shape, generator=g, dtype=torch.float64
        )
    mean_cf, var_cf = math.sqrt(picks[500][0]) * 2, 1 - picks[500][0]
    print(
        f"ex1 after 500 steps from x0=2: simulated mean={x.mean():.3f} var={x.var():.3f}; "
        f"closed form mean={mean_cf:.3f} var={var_cf:.3f}"
    )
    assert abs(x.mean().item() - mean_cf) < 0.01 and abs(x.var().item() - var_cf) < 0.01
    assert round(x.mean().item(), 3) == 0.556 and round(x.var().item(), 3) == 0.924
    assert round(mean_cf, 3) == 0.561 and round(var_cf, 3) == 0.921


T = 100
BETAS = torch.linspace(1e-4, 0.1, T)
ALPHAS = 1 - BETAS
ABAR = torch.cumprod(ALPHAS, 0)
NULL = 2  # class index meaning "no label" for classifier-free guidance


def moons(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    X, y = make_moons(n_samples=n, noise=0.05, random_state=seed)
    X = (X - [0.5, 0.25]) / [0.9, 0.5]  # roughly centered, unit scale
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y)


def time_embedding(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    freqs = torch.exp(-math.log(1000.0) * torch.arange(dim // 2) / (dim // 2))
    ang = t.float().unsqueeze(1) * freqs
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class Denoiser(nn.Module):
    """Predicts the noise eps from (x_t, t, class)."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.cls = nn.Embedding(3, 16)
        self.net = nn.Sequential(
            nn.Linear(2 + 16 + 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_embedding(t), self.cls(c)], dim=1))


def train(steps: int = 6000, p_uncond: float = 0.2) -> Denoiser:
    X, y = moons(20_000, seed=0)
    torch.manual_seed(0)
    model = Denoiser()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (256,), generator=g)
        x0, c = X[idx], y[idx].clone()
        c[torch.rand(256, generator=g) < p_uncond] = NULL  # label dropout
        t = torch.randint(0, T, (256,), generator=g)
        eps = torch.randn(256, 2, generator=g)
        xt = ABAR[t].sqrt().unsqueeze(1) * x0 + (1 - ABAR[t]).sqrt().unsqueeze(1) * eps
        loss = ((model(xt, t, c) - eps) ** 2).mean()  # the simple DDPM objective
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def sample(model: Denoiser, n: int, label: int, w: float = 0.0, seed: int = 1) -> torch.Tensor:
    """Ancestral DDPM sampling with classifier-free guidance weight w (w=0: plain conditional)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)
    c = torch.full((n,), label)
    null = torch.full((n,), NULL)
    for t in reversed(range(T)):
        tt = torch.full((n,), t)
        eps = model(x, tt, c)
        if w != 0.0 and label != NULL:
            eps = (1 + w) * eps - w * model(x, tt, null)
        mean = (x - BETAS[t] / (1 - ABAR[t]).sqrt() * eps) / ALPHAS[t].sqrt()
        x = mean + (BETAS[t].sqrt() * torch.randn(n, 2, generator=g) if t > 0 else 0)
    return x


def quality(samples: torch.Tensor, ref: torch.Tensor, ref_y: torch.Tensor, label: int):
    """Mean distance to the nearest real point, fraction within 0.1 of one, and the fraction
    landing on the requested moon."""
    near, idx = torch.cdist(samples, ref).min(1)
    on_class = (ref_y[idx] == label).float().mean().item() if label != NULL else float("nan")
    return near.mean().item(), (near < 0.1).float().mean().item(), on_class


def example_2_ddpm(model: Denoiser) -> dict:
    ref, ref_y = moons(5000, seed=1)
    noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(2))
    base = quality(noise, ref, ref_y, NULL)
    uncond = quality(sample(model, 2000, NULL), ref, ref_y, NULL)
    print(f"ex2 pure noise: mean distance to data={base[0]:.3f} within 0.1={base[1]:.3f}")
    print(f"ex2 DDPM unconditional: mean distance={uncond[0]:.3f} within 0.1={uncond[1]:.3f}")
    assert uncond[0] < base[0] / 3 and uncond[1] > base[1] + 0.3

    res = {"noise": base, "uncond": uncond}
    for w in (0.0, 1.0, 4.0):
        res[w] = quality(sample(model, 2000, 0, w), ref, ref_y, 0)
        print(
            f"ex2 class 0, guidance w={w:.0f}: on requested moon={res[w][2]:.3f} "
            f"mean distance={res[w][0]:.3f} within 0.1={res[w][1]:.3f}"
        )
    assert res[4.0][2] >= res[0.0][2]
    assert [round(v, 3) for v in base[:2]] == [0.241, 0.399]
    assert abs(uncond[0] - 0.06) < 0.01 and abs(uncond[1] - 0.80) < 0.03
    assert 1.8 < uncond[1] / base[1] < 2.2
    for w, dist in [(0.0, 0.02), (1.0, 0.01), (4.0, 0.01)]:
        assert res[w][2] > 0.995 and abs(res[w][0] - dist) < 0.006 and res[w][1] > 0.98, res[w]
    assert res[1.0][1] > 0.985 and res[4.0][1] > 0.985
    return res


def figure(model: Denoiser, out: Path) -> None:
    import matplotlib.pyplot as plt

    X, y = moons(2000, seed=3)
    eps = torch.randn(X.shape, generator=torch.Generator().manual_seed(4))
    panels = [("data $x_0$", X, y)]
    for t in (20, 50):
        xt = ABAR[t - 1].sqrt() * X + (1 - ABAR[t - 1]).sqrt() * eps
        panels.append((f"forward noising, t={t}", xt, y))
    s0, s1 = sample(model, 1000, 0, 1.0), sample(model, 1000, 1, 1.0)
    panels.append(
        (
            "DDPM samples (w=1)",
            torch.cat([s0, s1]),
            torch.cat([torch.zeros(1000), torch.ones(1000)]),
        )
    )
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), sharex=True, sharey=True)
    for a, (title, pts, lab) in zip(ax, panels, strict=True):
        a.scatter(pts[:, 0], pts[:, 1], c=lab, cmap="coolwarm", s=2)
        a.set(title=title, xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_schedule()
    print(f"ex2 training schedule: T={T}, alpha_bar_T={ABAR[-1]:.4f}")
    assert round(ABAR[-1].item(), 4) == 0.0056
    trained = train()
    example_2_ddpm(trained)
    if "--figures" in sys.argv:
        figure(trained, Path(__file__).resolve().parents[1] / "assets" / "diffusion-two-moons.png")
