"""Numbers quoted in 11-Regression-Discontinuity-and-Instrumental-Variables.md.

Run from this folder: python regression_discontinuity_and_instrumental_variables.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)


def mu(x: np.ndarray) -> np.ndarray:
    """Smooth, curved outcome function of the running variable."""
    return 1 + 1.5 * x + 1.2 * x**2 - 0.8 * x**3


def sharp_rd_data(rng, n: int = 4_000, tau: float = 2.0):
    x = rng.uniform(-1, 1, n)
    d = (x >= 0).astype(float)
    y = mu(x) + tau * d + rng.normal(0, 1, n)
    return x, d, y


def local_linear(x, y, h: float, cutoff: float = 0.0) -> tuple[float, float]:
    """Jump at the cutoff from separate triangular-kernel weighted linear fits on each side."""
    est, var = [], []
    for side in (x < cutoff, x >= cutoff):
        m = side & (np.abs(x - cutoff) < h)
        xs, ys = x[m] - cutoff, y[m]
        w = 1 - np.abs(xs) / h
        X = np.column_stack([np.ones_like(xs), xs])
        XtW = X.T * w
        beta = np.linalg.solve(XtW @ X, XtW @ ys)
        resid = ys - X @ beta
        bread = np.linalg.inv(XtW @ X)
        meat = (X.T * (w * resid) ** 2) @ X
        est.append(beta[0])
        var.append((bread @ meat @ bread)[0, 0])
    return est[1] - est[0], float(np.sqrt(sum(var)))


def global_poly(x, y, degree: int) -> float:
    d = (x >= 0).astype(float)
    cols = [np.ones_like(x), d] + [x**k for k in range(1, degree + 1)]
    cols += [d * x**k for k in range(1, degree + 1)]
    return float(np.linalg.lstsq(np.column_stack(cols), y, rcond=None)[0][1])


def example_1_sharp_rd() -> None:
    x, _, y = sharp_rd_data(np.random.default_rng(110))
    naive = y[x >= 0].mean() - y[x < 0].mean()
    linear_global = global_poly(x, y, 1)
    est, se = local_linear(x, y, h=0.3)
    print(f"ex1 naive above-vs-below={naive:.2f} global linear={linear_global:.2f}")
    print(f"ex1 local linear h=0.3: {est:.2f} (se {se:.2f}) truth 2")
    assert round(naive, 2) == 3.12 and abs(linear_global - 2.33) < 0.01
    assert abs(est - 2) < 2 * se and abs(est - 1.97) < 0.01 and abs(se - 0.13) < 0.01


def example_2_bandwidth() -> dict[float, tuple[float, float, float]]:
    """Bias, spread and coverage across 500 samples for several bandwidths."""
    out, se_ratio = {}, {}
    for h in (0.1, 0.25, 0.5, 1.0):
        rng = np.random.default_rng(111)
        ests, ses, cover = [], [], []
        for _ in range(500):
            x, _, y = sharp_rd_data(rng)
            e, s = local_linear(x, y, h)
            ests.append(e)
            ses.append(s)
            cover.append(abs(e - 2) < Z * s)
        ests = np.array(ests)
        out[h] = (ests.mean() - 2, ests.std(), float(np.mean(cover)))
        se_ratio[h] = np.mean(ses) / ests.std()
        print(
            f"ex2 h={h}: bias={out[h][0]:+.3f} sd={out[h][1]:.3f} 95% coverage={out[h][2]:.3f} "
            f"mean se / sd={se_ratio[h]:.3f}"
        )
    assert abs(out[0.1][0]) < 0.05 and out[1.0][0] > 0.1
    assert abs(out[0.1][1] / out[0.5][1] - 2.26) < 0.01
    assert all(0.93 < se_ratio[h] < 0.95 for h in (0.1, 0.25, 0.5))
    assert out[1.0][0] > 2 * out[1.0][1]
    assert out[1.0][2] < 0.5 and out[0.1][2] > 0.91
    sd_noise, coverage_noise = 1 / np.sqrt(2 * (500 - 1)), np.sqrt(0.95 * 0.05 / 500)
    print(f"ex2 Monte Carlo error of 500 samples: sd {sd_noise:.1%}, coverage {coverage_noise:.3f}")
    assert round(sd_noise, 2) == 0.03 and round(coverage_noise, 2) == 0.01
    want = {
        0.1: (-0.006, 0.233, 0.92),
        0.25: (0.003, 0.146, 0.926),
        0.5: (0.02, 0.103, 0.926),
        1.0: (0.16, 0.069, 0.392),
    }
    for h, (bias, sd, coverage) in want.items():
        assert np.allclose(out[h][:2], [bias, sd], rtol=0, atol=1e-3), (h, out[h])
        assert abs(out[h][2] - coverage) <= 1 / 500, (h, out[h])
    return out


def example_3_manipulation() -> None:
    """Some users just below a loyalty threshold push themselves over it."""
    rng = np.random.default_rng(112)
    x = rng.uniform(-1, 1, 20_000)
    movers = (x > -0.05) & (x < 0) & (rng.random(x.size) < 0.5)
    x = np.where(movers, rng.uniform(0, 0.05, x.size), x)
    below = int(np.sum((x > -0.05) & (x < 0)))
    above = int(np.sum((x >= 0) & (x < 0.05)))
    p = stats.binomtest(above, below + above, 0.5).pvalue
    print(f"ex3 counts within 0.05 of the cutoff: below={below} above={above} binomial p={p:.1e}")
    assert above > 2.5 * below and 1e-54 < p < 1e-53
    assert (below, above) == (272, 761)


def example_4_fuzzy_rd() -> None:
    """Crossing the cutoff raises take-up from 20 to 80 percent; effect of take-up is 2."""
    rng = np.random.default_rng(113)
    n = 20_000
    x = rng.uniform(-1, 1, n)
    take = rng.random(n) < np.where(x >= 0, 0.8, 0.2)
    y = mu(x) + 2.0 * take + rng.normal(0, 1, n)
    jump_y, _ = local_linear(x, y, 0.3)
    jump_d, _ = local_linear(x, take.astype(float), 0.3)
    print(
        f"ex4 jump in outcome={jump_y:.3f} jump in take-up={jump_d:.3f} ratio={jump_y / jump_d:.3f}"
    )
    assert abs(jump_d - 0.606) < 1e-3 and abs(jump_y - 1.186) < 1e-3
    assert abs(jump_y / jump_d - 1.957) < 1e-3
    assert abs(1 - jump_y / 2 - 0.41) < 0.01  # raw jump understates the effect by about 40 percent


def tsls(y, d, z) -> tuple[float, float]:
    """Just-identified 2SLS with an intercept; heteroskedasticity-robust SE."""
    X = np.column_stack([np.ones_like(d), d])
    Zm = np.column_stack([np.ones_like(z), z])
    beta = np.linalg.solve(Zm.T @ X, Zm.T @ y)
    u = y - X @ beta
    a = np.linalg.inv(Zm.T @ X)
    meat = (Zm.T * u**2) @ Zm
    v = a @ meat @ a.T
    return float(beta[1]), float(np.sqrt(v[1, 1]))


def example_5_encouragement_iv() -> None:
    """Random email (z) encourages using a feature (d). Motivation (u) drives use and outcome.

    Types: 20 percent always-takers, 50 percent compliers, 30 percent never-takers.
    Effect of using the feature: 6 for always-takers, 2 for compliers, 0.5 for never-takers.
    """
    rng = np.random.default_rng(114)
    n = 50_000
    kind = rng.choice(3, size=n, p=[0.2, 0.5, 0.3])  # 0 always, 1 complier, 2 never
    u = np.array([1.0, 0.0, -1.0])[kind] + rng.normal(0, 1, n)
    effect = np.array([6.0, 2.0, 0.5])[kind]
    z = rng.integers(0, 2, n)
    d = np.where(kind == 0, 1, np.where(kind == 2, 0, z)).astype(float)
    y = 3 * u + effect * d + rng.normal(0, 1, n)
    ols = np.polyfit(d, y, 1)[0]
    itt = y[z == 1].mean() - y[z == 0].mean()
    first = d[z == 1].mean() - d[z == 0].mean()
    late, se = tsls(y, d, z)
    ate = effect.mean()
    late_true = effect[kind == 1].mean()
    att = effect[d == 1].mean()
    print(f"ex5 OLS={ols:.3f} ITT={itt:.3f} first stage={first:.3f}")
    print(f"ex5 Wald/2SLS={itt:.4f}/{first:.4f}={late:.3f} (se {se:.3f})")
    print(f"ex5 complier effect (LATE)={late_true:.2f} ATE={ate:.3f} ATT={att:.3f}")
    assert np.isclose(late, itt / first)
    assert abs(ols - 6.761) < 1e-3 and round(first, 3) == 0.501 and round(itt, 3) == 1.021
    assert round(itt, 4) == 1.0210 and round(first, 4) == 0.5012
    assert round(1.0210 / 0.5012, 3) == 2.037
    assert abs(late - late_true) < 2 * se and abs(late - ate) > 3.5 * se
    assert abs(late - 2.037) < 1e-3 and abs(se - 0.084) < 1e-3
    assert (round(ate, 3), round(att, 3), late_true) == (2.345, 3.786, 2.0)


def example_6_weak_instruments() -> dict[str, tuple[float, float, float]]:
    """Strong versus weak first stage, with confounding; true effect 1."""
    out = {}
    for label, pi in [("strong", 0.3), ("weak", 0.05)]:
        rng = np.random.default_rng(115)
        ests, cover, fs = [], [], []
        for _ in range(2_000):
            n = 1_000
            z = rng.normal(size=n)
            u = rng.normal(size=n)
            d = pi * z + u + 0.2 * rng.normal(size=n)
            y = 1.0 * d + 2 * u + 0.3 * rng.normal(size=n)
            b, s = tsls(y, d, z)
            ests.append(b)
            cover.append(abs(b - 1) < Z * s)
            g = np.polyfit(z, d, 1)
            resid = d - np.polyval(g, z)
            se_g = np.sqrt(resid.var(ddof=2) / ((z - z.mean()) ** 2).sum())
            fs.append((g[0] / se_g) ** 2)
        q25, q75 = np.percentile(ests, [25, 75])
        out[label] = (float(np.median(fs)), float(np.median(ests)), float(np.mean(cover)), q25, q75)
        print(
            f"ex6 {label}: median first-stage F={out[label][0]:.1f} "
            f"median 2SLS={out[label][1]:.3f} IQR=[{q25:.2f}, {q75:.2f}] "
            f"95% coverage={out[label][2]:.3f}"
        )
    # 1 + cov(d, 2u) / var(d), with var(d) = pi^2 + 1 + 0.04
    ols_plim = {label: 1 + 2 / (pi**2 + 1.04) for label, pi in [("strong", 0.3), ("weak", 0.05)]}
    print(f"ex6 OLS probability limit: strong={ols_plim['strong']:.2f} weak={ols_plim['weak']:.2f}")
    s, w = out["strong"], out["weak"]
    assert s[0] > 50 and abs(s[1] - 1) < 0.02 and s[2] > 0.93
    assert abs(s[0] - 86.5) < 0.1 and abs(s[1] - 1.004) < 1e-3 and abs(s[2] - 0.949) <= 1 / 2000
    assert np.allclose(s[3:], [0.84, 1.13], rtol=0, atol=0.01)
    assert w[0] < 3 and w[1] > 1.1 and w[2] < 0.9
    assert abs(w[0] - 2.4) < 0.1 and abs(w[1] - 1.197) < 1e-3 and abs(w[2] - 0.874) <= 1 / 2000
    assert np.allclose(w[3:], [0.13, 1.74], rtol=0, atol=0.01)
    assert (round(ols_plim["strong"], 2), round(ols_plim["weak"], 2)) == (2.77, 2.92)
    assert 5 < (w[4] - w[3]) / (s[4] - s[3]) < 6
    return out


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    x, _, y = sharp_rd_data(np.random.default_rng(110))
    bins = np.linspace(-1, 1, 41)
    mids = (bins[:-1] + bins[1:]) / 2
    means = [y[(x >= a) & (x < b)].mean() for a, b in zip(bins[:-1], bins[1:], strict=True)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(mids, means, s=14, color="#4C72B0", label="binned means")
    for side in (-1, 1):
        g = np.linspace(0, side, 50)
        lab = "true mean" if side < 0 else None
        ax.plot(g, mu(g) + 2.0 * (side > 0), color="grey", lw=1, ls=":", label=lab)
        m = (np.sign(x) == side) & (np.abs(x) < 0.3)
        c = np.polyfit(x[m], y[m], 1)
        gg = np.linspace(0, side * 0.3, 10)
        lab = "linear fit within 0.3" if side < 0 else None
        ax.plot(gg, np.polyval(c, gg), color="#C44E52", lw=2, label=lab)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(
        xlabel="Running variable (distance to the threshold)",
        ylabel="Outcome",
        title="Sharp regression discontinuity (true jump 2)",
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_sharp_rd()
    example_2_bandwidth()
    example_3_manipulation()
    example_4_fuzzy_rd()
    example_5_encouragement_iv()
    example_6_weak_instruments()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "regression-discontinuity.png")
