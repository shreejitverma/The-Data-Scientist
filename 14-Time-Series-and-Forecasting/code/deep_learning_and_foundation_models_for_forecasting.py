"""Numbers quoted in 07-Deep-Learning-and-Foundation-Models-for-Forecasting.md.

Run from this folder: python deep_learning_and_foundation_models_for_forecasting.py
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

L, H = 56, 14  # lookback and horizon
torch.set_num_threads(1)


def make_series(n: int, length: int, period: int, seed: int) -> np.ndarray:
    """Positive series with level, mild trend, a seasonal cycle of `period` and AR(1) noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    out = np.empty((n, length))
    for i in range(n):
        level = rng.uniform(20, 2_000)
        trend = rng.uniform(-0.001, 0.003)
        amp = rng.uniform(0.1, 0.5)
        phase = rng.uniform(0, 2 * np.pi)
        noise = np.zeros(length)
        for k in range(1, length):
            noise[k] = 0.5 * noise[k - 1] + rng.normal(0, 0.06)
        season = 1 + amp * np.sin(2 * np.pi * t / period + phase)
        out[i] = level * (1 + trend * t) * season * np.exp(noise)
    return out


def windows(series: np.ndarray, stride: int = 7) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for s in series:
        for start in range(0, len(s) - L - H + 1, stride):
            xs.append(s[start : start + L])
            ys.append(s[start + L : start + L + H])
    return np.array(xs), np.array(ys)


class MLPForecaster(nn.Module):
    """N-BEATS-flavored MLP on a mean-scaled window, with a Gaussian head (mean, log sd)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(L, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2 * H)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = x.mean(dim=1, keepdim=True)  # mean scaling, as in DeepAR and Chronos
        out = self.net(x / scale)
        mu, log_sd = out[:, :H], out[:, H:].clamp(-6, 3)
        return mu * scale, torch.exp(log_sd) * scale


def train(series: np.ndarray, seed: int = 0, epochs: int = 40) -> MLPForecaster:
    torch.manual_seed(seed)
    X, Y = windows(series)
    X_t, Y_t = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    model = MLPForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X_t), generator=g)
        for i in range(0, len(perm), 256):
            idx = perm[i : i + 256]
            mu, sd = model(X_t[idx])
            scale = X_t[idx].mean(dim=1, keepdim=True)
            z = (Y_t[idx] - mu) / sd
            nll = (0.5 * z**2 + torch.log(sd / scale)).mean()  # Gaussian NLL on the scaled target
            opt.zero_grad()
            nll.backward()
            opt.step()
    return model


def evaluate(model: MLPForecaster, series: np.ndarray, period: int) -> dict[str, float]:
    """Forecast the last H points of each series from the L before them."""
    x = torch.tensor(series[:, -L - H : -H], dtype=torch.float32)
    y = series[:, -H:]
    with torch.no_grad():
        mu, sd = model(x)
    mu, sd = mu.numpy(), sd.numpy()
    snaive = np.concatenate(
        [series[:, -H - period : -H]] * (H // period + 1), axis=1
    )[:, :H]  # fmt: skip
    scale = np.mean(np.abs(np.diff(series[:, :-H], n=1, axis=1)), axis=1, keepdims=True)
    z80 = 1.2816
    inside = (y >= mu - z80 * sd) & (y <= mu + z80 * sd)
    return {
        "MASE model": float(np.mean(np.abs(y - mu) / scale)),
        "MASE seasonal naive": float(np.mean(np.abs(y - snaive) / scale)),
        "80% coverage": float(inside.mean()),
    }


def example_1_global_model() -> None:
    train_series = make_series(300, 240, period=7, seed=0)
    history = train_series[:, :-H]
    model = train(history)
    n_params = sum(p.numel() for p in model.parameters())
    n_windows = len(windows(history)[0])
    print(f"ex1 parameters={n_params:,} training windows={n_windows:,}")
    assert n_windows == 6_900
    seen = evaluate(model, train_series, period=7)
    new_same = evaluate(model, make_series(200, 240, period=7, seed=1), period=7)
    new_other = evaluate(model, make_series(200, 240, period=12, seed=2), period=12)
    for name, res in [
        ("training series, unseen window", seen),
        ("new series, same family", new_same),
        ("new series, period 12", new_other),
    ]:
        print(f"ex1 {name:31s} MASE model={res['MASE model']:.3f} "
              f"seasonal naive={res['MASE seasonal naive']:.3f} "
              f"80% coverage={res['80% coverage']:.2f}")  # fmt: skip
    assert seen["MASE model"] < seen["MASE seasonal naive"]
    assert new_same["MASE model"] < new_same["MASE seasonal naive"]
    assert new_other["MASE model"] > 2 * new_other["MASE seasonal naive"]
    assert abs(new_same["80% coverage"] - 0.8) < 0.08
    # Float32 training drifts slightly across platforms, so compare to two decimals.
    got = [list(r.values()) for r in (seen, new_same, new_other)]
    ref = [[0.489, 0.608, 0.826], [0.429, 0.544, 0.825], [1.881, 0.866, 0.312]]
    assert np.allclose(got, ref, atol=0.015), got
    snaive = [round(r["MASE seasonal naive"], 3) for r in (seen, new_same, new_other)]
    assert snaive == [0.608, 0.544, 0.866], snaive
    assert n_params == 87_580


def example_2_tokenization() -> None:
    """How Chronos-style and PatchTST-style models turn a series into tokens."""
    rng = np.random.default_rng(3)
    x = 500 * (1 + 0.3 * np.sin(2 * np.pi * np.arange(512) / 7)) * rng.lognormal(0, 0.05, 512)
    # Chronos: divide by the mean absolute value, then quantize into uniform bins on [-15, 15].
    scaled = x / np.mean(np.abs(x))
    edges = np.linspace(-15, 15, 4094 - 1)
    centers = np.concatenate([[-15.0], (edges[:-1] + edges[1:]) / 2, [15.0]])
    tokens = np.digitize(scaled, edges)
    recon = centers[tokens] * np.mean(np.abs(x))
    rel_err = np.max(np.abs(recon - x) / x)
    print(f"ex2 Chronos-style bins={len(centers)} bin width={edges[1] - edges[0]:.5f} (scaled)")
    print(f"ex2 max relative quantization error={rel_err:.4%}")
    assert len(centers) == 4094 and rel_err < 0.01
    assert round(edges[1] - edges[0], 5) == 0.00733 and round(rel_err, 4) == 0.0053
    # PatchTST: pad S copies of the last value, then patches of 16 with stride 8 (Nie et al. 2023).
    padded = np.concatenate([x, np.repeat(x[-1], 8)])
    patches = np.lib.stride_tricks.sliding_window_view(padded, 16)[::8]
    n_patches = len(patches)
    print(f"ex2 PatchTST tokens for L=512, patch 16, stride 8, end padding 8: {n_patches}")
    print(f"ex2 attention pairs: point tokens {512**2:,} vs patches {n_patches**2:,} "
          f"({512**2 / n_patches**2:.0f}x fewer)")  # fmt: skip
    assert n_patches == (512 - 16) // 8 + 2 == 64 and 512**2 // n_patches**2 == 64


if __name__ == "__main__":
    example_1_global_model()
    example_2_tokenization()
