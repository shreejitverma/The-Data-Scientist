"""Numbers quoted in 09-Autoencoders-and-Variational-Autoencoders.md.

Run from this folder: python autoencoders_and_variational_autoencoders.py [--figures]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

torch.set_num_threads(1)


def digits():
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X / 16.0, y, test_size=0.3, random_state=0, stratify=y
    )
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return f(X_tr), f(X_te), y_tr, y_te


def fit(model: nn.Module, loss_fn, X, steps: int, lr: float = 3e-3, seed: int = 0) -> nn.Module:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (128,), generator=g)
        opt.zero_grad()
        loss_fn(model, X[idx]).backward()
        opt.step()
    return model


def mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b) ** 2).mean().item()


def example_1_linear_ae_is_pca() -> None:
    """An undercomplete linear autoencoder converges to the PCA subspace."""
    X_tr, X_te, _, _ = digits()
    pca = PCA(n_components=2).fit(X_tr.numpy())
    pca_rec = torch.tensor(pca.inverse_transform(pca.transform(X_te.numpy())), dtype=torch.float32)
    torch.manual_seed(0)
    lin = nn.Sequential(nn.Linear(64, 2), nn.Linear(2, 64))
    fit(lin, lambda m, x: ((m(x) - x) ** 2).mean(), X_tr, steps=3000)
    torch.manual_seed(0)
    deep = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 2),
        nn.Linear(2, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
    )
    fit(deep, lambda m, x: ((m(x) - x) ** 2).mean(), X_tr, steps=3000)
    with torch.no_grad():
        res = {
            "PCA": mse(pca_rec, X_te),
            "linear AE": mse(lin(X_te), X_te),
            "nonlinear AE": mse(deep(X_te), X_te),
        }
    for k, v in res.items():
        print(f"ex1 2-dimensional code, test reconstruction MSE {k:12s}={v:.4f}")
    assert abs(res["linear AE"] / res["PCA"] - 1) < 0.03
    assert res["nonlinear AE"] < 0.8 * res["PCA"], "nonlinear AE beats PCA by a clear margin"
    # Trained MSEs shift in the fourth decimal (nonlinear 0.0364 on macOS, 0.0365 on Linux).
    assert abs(res["PCA"] - 0.0528) < 0.0002 and abs(res["linear AE"] - 0.053) < 0.0005
    assert abs(res["nonlinear AE"] - 0.0364) < 0.001
    assert abs(1 - res["nonlinear AE"] / res["PCA"] - 0.31) < 0.02


def example_2_denoising() -> None:
    X_tr, X_te, _, _ = digits()
    sigma = 0.3
    torch.manual_seed(0)
    dae = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 32),
        nn.ReLU(),
        nn.Linear(32, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
    )

    def loss(m, x):
        return ((m(x + sigma * torch.randn_like(x)) - x) ** 2).mean()

    fit(dae, loss, X_tr, steps=3000)
    noisy = X_te + sigma * torch.randn(X_te.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        res = mse(noisy, X_te), mse(noisy.clamp(0, 1), X_te), mse(dae(noisy), X_te)
    print(f"ex2 sigma={sigma}: MSE noisy={res[0]:.4f} clipped={res[1]:.4f} denoised={res[2]:.4f}")
    assert abs(res[0] - sigma**2) < 0.002 and res[2] < res[0] / 3
    assert abs(res[0] - 0.0908) < 0.0002 and abs(res[1] - 0.0518) < 0.0002
    assert abs(res[2] - 0.0188) < 0.001


def example_3_sparse() -> None:
    """Overcomplete code (256 units for 64 pixels) with and without an L1 penalty."""
    X_tr, X_te, _, _ = digits()
    out = {}
    for lam in (0.0, 1e-3):
        torch.manual_seed(0)
        enc, dec = nn.Sequential(nn.Linear(64, 256), nn.ReLU()), nn.Linear(256, 64)
        model = nn.ModuleDict({"enc": enc, "dec": dec})

        def loss(m, x, lam=lam):
            h = m["enc"](x)
            return ((m["dec"](h) - x) ** 2).mean() + lam * h.abs().sum(1).mean()

        fit(model, loss, X_tr, steps=3000)
        with torch.no_grad():
            h = enc(X_te)
            active = (h > 1e-3).float().mean().item()
            rec = mse(dec(h), X_te)
        out[lam] = (active, rec)
        print(f"ex3 L1={lam:g}: fraction of code units active={active:.3f} recon MSE={rec:.4f}")
    assert out[1e-3][0] < 0.5 * out[0.0][0]
    assert out[0.0][1] < 0.001 and abs(out[1e-3][1] - 0.00125) < 0.0005
    # Active fractions shift in the third decimal across platforms (0.158 macOS, 0.159 Linux).
    assert abs(out[0.0][0] - 0.66) < 0.01 and abs(out[1e-3][0] - 0.16) < 0.01


class VAE(nn.Module):
    def __init__(self, d: int = 64, h: int = 128, z: int = 2) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu, self.logvar = nn.Linear(h, z), nn.Linear(h, z)
        self.dec = nn.Sequential(
            nn.Linear(z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d)
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.enc(x)
        return self.mu(e), self.logvar(e)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # reparameterization
        return self.dec(z), mu, logvar


def vae_terms(m: VAE, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-example reconstruction term (Bernoulli NLL on pixel intensities) and KL to N(0, I)."""
    logits, mu, logvar = m(x)
    rec = nn.functional.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
    kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1)
    return rec.mean(), kl.mean()


def example_4_kl_closed_form() -> None:
    mu, s = 1.0, 0.5
    closed = 0.5 * (mu**2 + s**2 - 1 - math.log(s**2))
    g = torch.Generator().manual_seed(0)
    z = mu + s * torch.randn(1_000_000, generator=g, dtype=torch.float64)
    log_q = -0.5 * ((z - mu) / s) ** 2 - math.log(s) - 0.5 * math.log(2 * math.pi)
    log_p = -0.5 * z**2 - 0.5 * math.log(2 * math.pi)
    mc = (log_q - log_p).mean().item()
    print(f"ex4 KL(N(1, 0.5^2) || N(0, 1)) closed form={closed:.4f} Monte Carlo={mc:.4f}")
    assert round(closed, 4) == 0.8181 and round(mc, 4) == 0.8188


def example_5_reparameterization() -> None:
    """Two unbiased estimators of d/dmu E[z^2] for z ~ N(mu, sigma^2); the true value is 2 mu."""
    mu, s, n = 1.0, 0.5, 100_000
    eps = torch.randn(n, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    z = mu + s * eps
    reparam = 2 * z  # d/dmu of (mu + s eps)^2
    score = z**2 * (z - mu) / s**2  # f(z) * d/dmu log q(z)
    print(
        f"ex5 true gradient={2 * mu}; reparameterization mean={reparam.mean():.3f} "
        f"var={reparam.var():.2f}; score function mean={score.mean():.3f} var={score.var():.2f}"
    )
    assert round(reparam.mean().item(), 3) == 2.0 and round(score.mean().item(), 3) == 2.01
    assert round(reparam.var().item(), 2) == 1.01 and round(score.var().item(), 1) == 21.9
    assert score.var().item() > 20 * reparam.var().item()


def train_vae() -> tuple[VAE, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    X_tr, X_te, y_tr, y_te = digits()
    torch.manual_seed(0)
    vae = VAE()

    def loss(m, x):
        rec, kl = vae_terms(m, x)
        return rec + kl

    fit(vae, loss, X_tr, steps=4000, lr=1e-3)
    return vae, X_tr, X_te, y_tr, y_te


def example_6_vae() -> None:
    vae, X_tr, X_te, y_tr, y_te = train_vae()
    vae.eval()
    torch.manual_seed(1)
    with torch.no_grad():
        rec, kl = vae_terms(vae, X_te)
        z_tr, z_te = vae.encode(X_tr)[0].numpy(), vae.encode(X_te)[0].numpy()
    pca = PCA(2).fit(X_tr.numpy())
    knn = KNeighborsClassifier(5)
    acc_vae = knn.fit(z_tr, y_tr).score(z_te, y_te)
    acc_pca = knn.fit(pca.transform(X_tr.numpy()), y_tr).score(pca.transform(X_te.numpy()), y_te)
    print(f"ex6 VAE test: reconstruction NLL={rec:.1f} KL={kl:.2f} -ELBO={rec + kl:.1f} nats")
    print(f"ex6 5-NN accuracy from a 2-D code: VAE means={acc_vae:.3f} PCA={acc_pca:.3f}")
    assert acc_vae > acc_pca + 0.2
    assert 2.0 < kl.item() < 10.0
    # Trained VAE numbers shift across platforms (KL 3.04 and 5-NN 0.872 on macOS, 3.01 and 0.863
    # on Linux), so they are checked to the precision the note quotes.
    assert abs(rec.item() - 21.1) < 0.3 and abs(kl.item() - 3.0) < 0.1
    assert abs((rec + kl).item() - 24.1) < 0.4
    assert abs(acc_vae - 0.87) < 0.03 and abs(acc_pca - 0.606) < 0.01


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    vae, X_tr, X_te, y_tr, y_te = train_vae()
    vae.eval()
    with torch.no_grad():
        z = vae.encode(X_te)[0].numpy()
        grid = torch.tensor(
            [[a, b] for b in np.linspace(2, -2, 8) for a in np.linspace(-2, 2, 8)],
            dtype=torch.float32,
        )
        imgs = torch.sigmoid(vae.dec(grid)).view(8, 8, 8, 8).numpy()
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    sc = ax[0].scatter(z[:, 0], z[:, 1], c=y_te, cmap="tab10", s=8)
    ax[0].set(title="Test digits in the 2-D VAE latent space", xlabel="$z_1$", ylabel="$z_2$")
    fig.colorbar(sc, ax=ax[0], ticks=range(10))
    mosaic = np.zeros((8 * 10, 8 * 10))
    for r in range(8):
        for c in range(8):
            mosaic[r * 10 + 1 : r * 10 + 9, c * 10 + 1 : c * 10 + 9] = imgs[r, c]
    ax[1].imshow(mosaic, cmap="gray_r")
    ax[1].set(title="Decoder outputs on a grid, z in [-2, 2]^2", xticks=[], yticks=[])
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_linear_ae_is_pca()
    example_2_denoising()
    example_3_sparse()
    example_4_kl_closed_form()
    example_5_reparameterization()
    example_6_vae()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "vae-latent-space-digits.png")
