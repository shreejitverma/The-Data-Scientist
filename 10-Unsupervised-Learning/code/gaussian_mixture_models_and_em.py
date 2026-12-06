"""Numbers quoted in 05-Gaussian-Mixture-Models-and-EM.md.

Run from this folder: python gaussian_mixture_models_and_em.py [--figures]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

COV_TYPES = ("full", "tied", "diag", "spherical")
KS = range(1, 9)


def one_d_data() -> np.ndarray:
    """300 draws from N(0, 1) and 200 from N(4, 0.8^2): true weights 0.6 and 0.4."""
    rng = np.random.default_rng(0)
    return np.r_[rng.normal(0, 1, 300), rng.normal(4, 0.8, 200)]


def em_1d(x: np.ndarray, w, mu, sd, tol: float = 1e-8, max_iter: int = 500):
    """EM for a two-component 1-D Gaussian mixture; returns params and the log-likelihood path."""
    w, mu, sd = (np.asarray(v, dtype=float) for v in (w, mu, sd))
    path = []
    for _ in range(max_iter):
        dens = w * norm.pdf(x[:, None], mu, sd)  # E-step numerator, shape (n, 2)
        total = dens.sum(1)
        path.append(float(np.log(total).sum()))
        if len(path) > 1 and path[-1] - path[-2] < tol:
            break
        r = dens / total[:, None]  # responsibilities
        nk = r.sum(0)  # M-step
        w = nk / len(x)
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk)
    return w, mu, sd, path


def ellipses() -> tuple[np.ndarray, np.ndarray]:
    """Three elliptical, differently oriented Gaussian clusters in 2-D (750 points)."""
    rng = np.random.default_rng(1)
    covs = [
        np.array([[2, 1.5], [1.5, 2]]),
        np.array([[1, -0.6], [-0.6, 1]]) * 0.5,
        np.array([[3, 0], [0, 0.3]]),
    ]
    mus, ns = [[0, 0], [5, 4], [6, -2]], [300, 200, 250]
    parts = [
        rng.multivariate_normal(m, c, n, method="cholesky")
        for m, c, n in zip(mus, covs, ns, strict=True)
    ]
    X = np.vstack(parts)
    return X, np.repeat([0, 1, 2], ns)


def example_1_e_step_by_hand() -> None:
    """Responsibilities of x = 2 under the starting guess w=(.5,.5), mu=(-1,1), sd=(1,1)."""
    num = 0.5 * norm.pdf(2, [-1, 1], [1, 1])
    r = num / num.sum()
    ratio = np.exp(-((2 - 1) ** 2) / 2) / np.exp(-((2 + 1) ** 2) / 2)
    print(f"ex1 responsibilities of x=2: {r.round(4).tolist()}; likelihood ratio e^4={ratio:.1f}")
    assert r.round(3).tolist() == [0.018, 0.982] and np.isclose(ratio, np.exp(4))


def example_2_em_from_scratch() -> None:
    x = one_d_data()
    w, mu, sd, path = em_1d(x, [0.5, 0.5], [-1.0, 1.0], [1.0, 1.0])
    print(f"ex2 log-likelihood first steps {[round(v, 1) for v in path[:3]]}, final {path[-1]:.2f}")
    print(f"ex2 after {len(path)} E-steps: w={w.round(3)} mu={mu.round(3)} sd={sd.round(3)}")
    assert np.all(np.diff(path) >= -1e-9), "EM never decreases the likelihood"
    assert [round(v, 1) for v in path[:3]] == [-1745.6, -1048.6, -1042.3]
    assert round(path[-1], 2) == -975.27 and 27 <= len(path) <= 29
    assert w.round(3).tolist() == [0.602, 0.398]
    assert mu.round(2).tolist() == [-0.04, 4.02] and sd.round(2).tolist() == [1.0, 0.74]

    g = GaussianMixture(2, tol=1e-10, max_iter=1000, random_state=0).fit(x[:, None])
    order = np.argsort(g.means_.ravel())
    assert np.allclose(g.means_.ravel()[order], mu, atol=1e-4)
    assert np.allclose(g.weights_[order], w, atol=1e-4)
    assert np.isclose(g.score(x[:, None]) * len(x), path[-1], atol=1e-3)

    r_mid = w * norm.pdf(2.0, mu, sd)
    r_mid /= r_mid.sum()
    dens = w * norm.pdf(x[:, None], mu, sd)
    resp = dens / dens.sum(1, keepdims=True)
    unsure = np.mean(resp.max(1) < 0.9)
    print(
        f"ex2 fitted responsibilities at x=2: {r_mid.round(2).tolist()}; max<0.9 for {unsure:.1%}"
    )
    assert r_mid.round(2).tolist() == [0.85, 0.15] and round(unsure, 3) == 0.018

    def gap(t: float) -> float:
        dens_t = w * norm.pdf(t, mu, sd)
        return float(dens_t[0] - dens_t[1])

    boundary = brentq(gap, mu[0], mu[1])
    print(f"ex2 the 50/50 point is x={boundary:.2f}, not the midpoint {mu.mean():.2f}")
    assert round(boundary, 2) == 2.31 and round(mu.mean(), 2) == 1.99


def example_3_parameter_counts() -> None:
    rng = np.random.default_rng(0)
    counts = {}
    for d, k in ((2, 3), (50, 10)):
        X = rng.normal(size=(200, d))
        for ct in COV_TYPES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gm = GaussianMixture(k, covariance_type=ct, max_iter=1).fit(X)
            counts[d, k, ct] = gm._n_parameters()
    formula = {
        "full": lambda d, k: k * d + k * d * (d + 1) // 2 + k - 1,
        "tied": lambda d, k: k * d + d * (d + 1) // 2 + k - 1,
        "diag": lambda d, k: k * d + k * d + k - 1,
        "spherical": lambda d, k: k * d + k + k - 1,
    }
    for (d, k, ct), n in counts.items():
        assert n == formula[ct](d, k)
    print("ex3 parameters d=2,K=3: " + str({ct: counts[2, 3, ct] for ct in COV_TYPES}))
    print("ex3 parameters d=50,K=10: " + str({ct: counts[50, 10, ct] for ct in COV_TYPES}))
    assert [counts[2, 3, ct] for ct in COV_TYPES] == [17, 11, 14, 11]
    assert [counts[50, 10, ct] for ct in COV_TYPES] == [13259, 1784, 1009, 519]


def bic_table(X: np.ndarray) -> dict[tuple[str, int], tuple[float, float]]:
    out = {}
    for ct in COV_TYPES:
        for k in KS:
            gm = GaussianMixture(k, covariance_type=ct, n_init=3, random_state=0).fit(X)
            out[ct, k] = (gm.bic(X), gm.aic(X))
    return out


def example_4_bic_selection() -> None:
    X, y = ellipses()
    tab = bic_table(X)
    best = min(tab, key=lambda key: tab[key][0])
    per_type = {ct: min(KS, key=lambda k, ct=ct: tab[ct, k][0]) for ct in COV_TYPES}
    full_bic = [round(tab["full", k][0]) for k in KS]
    print(f"ex4 lowest BIC: {best}; best K per covariance type {per_type}")
    print(f"ex4 full-covariance BIC K=1..8: {full_bic}")
    restricted = min(tab[key][0] for key in tab if key[0] != "full")
    gap = restricted - tab[best][0]
    print(f"ex4 best restricted-type BIC minus best full BIC: {gap:.0f}")
    assert best == ("full", 3) and per_type["full"] == 3
    assert all(per_type[ct] >= 4 for ct in ("tied", "diag", "spherical"))
    assert per_type["tied"] == per_type["spherical"] == 8 and gap > 150
    assert np.allclose(full_bic[:4], [7420, 6470, 5770, 5810], rtol=0.005, atol=0)

    rng = np.random.default_rng(1)
    picks = []
    for _ in range(20):
        Xs = X[rng.choice(len(X), 100, replace=False)]
        fits = [GaussianMixture(k, n_init=2, random_state=0).fit(Xs) for k in range(1, 7)]
        bic = [m.bic(Xs) for m in fits]
        aic = [m.aic(Xs) for m in fits]
        picks.append((1 + int(np.argmin(bic)), 1 + int(np.argmin(aic))))
    picks = np.array(picks)
    bic_hit, aic_hit = np.mean(picks == 3, axis=0)
    aic_over = np.mean(picks[:, 1] > 3)
    print(f"ex4 20 subsamples of 100: BIC picks K=3 in {bic_hit:.0%}, AIC in {aic_hit:.0%}")
    print(f"ex4 AIC picks K>3 in {aic_over:.0%}; mean K BIC={picks[:, 0].mean():.2f}")
    print(f"ex4 mean K AIC={picks[:, 1].mean():.2f}")
    assert bic_hit >= 0.9 and abs(picks[:, 0].mean() - 3.0) < 0.2
    assert abs(aic_hit - 0.6) < 0.11 and abs(aic_over - 0.4) < 0.11
    assert abs(picks[:, 1].mean() - 3.8) < 0.3

    gm = GaussianMixture(3, n_init=3, random_state=0).fit(X)
    a_gm = adjusted_rand_score(y, gm.predict(X))
    a_km = adjusted_rand_score(y, KMeans(3, n_init=10, random_state=0).fit_predict(X))
    print(f"ex4 ARI: full GMM={a_gm:.3f} k-means={a_km:.3f}")
    assert abs(a_gm - 0.99) < 0.01 and abs(a_km - 0.94) < 0.02


def example_5_degenerate_likelihood() -> None:
    """A component that sits on one data point has unbounded likelihood as its sd shrinks."""
    x = one_d_data()
    lls = {}
    for s in (1e-3, 1e-6, 1e-12):
        dens = 0.5 * norm.pdf(x, x.mean(), x.std()) + 0.5 * norm.pdf(x, x[0], s)
        lls[s] = float(np.log(dens).sum())
    print("ex5 log-likelihood by collapsed sd: " + str({k: round(v, 1) for k, v in lls.items()}))
    assert lls[1e-3] < lls[1e-6] < lls[1e-12]
    assert round(lls[1e-6] - lls[1e-3], 1) == round(np.log(1e3), 1) == 6.9
    assert round(lls[1e-12] - lls[1e-6], 1) == round(np.log(1e6), 1) == 13.8
    assert abs(lls[1e-3] + 1438.7) < 0.1
    assert abs(lls[1e-6] + 1431.8) < 0.05 and abs(lls[1e-12] + 1418.0) < 0.05


def figures(assets: Path) -> None:
    import matplotlib.pyplot as plt

    assets.mkdir(exist_ok=True)
    x = one_d_data()
    w, mu, sd, path = em_1d(x, [0.5, 0.5], [-1.0, 1.0], [1.0, 1.0])
    grid = np.linspace(x.min() - 1, x.max() + 1, 400)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].hist(x, bins=40, density=True, color="lightgrey", label="data")
    for j in range(2):
        ax[0].plot(grid, w[j] * norm.pdf(grid, mu[j], sd[j]), label=f"component {j + 1}")
    ax[0].plot(grid, (w * norm.pdf(grid[:, None], mu, sd)).sum(1), "k--", label="mixture")
    ax[0].set(title="EM fit of a two-component mixture", xlabel="x", ylabel="density")
    ax[0].legend(fontsize=8)
    ax[1].plot(range(1, len(path) + 1), path, "o-", ms=3)
    ax[1].set(title="Log-likelihood never decreases", xlabel="E-step", ylabel="log-likelihood")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(assets / "em-1d-fit.png", dpi=110)
    plt.close(fig)

    X, _ = ellipses()
    tab = bic_table(X)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for ct in COV_TYPES:
        ax.plot(list(KS), [tab[ct, k][0] for k in KS], "o-", label=ct)
    ax.set(xlabel="number of components K", ylabel="BIC (lower is better)")
    ax.set_title("Three elliptical clusters: only full covariance needs just 3 components")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(assets / "gmm-bic-covariance-types.png", dpi=110)
    plt.close(fig)
    print(f"wrote figures to {assets}")


if __name__ == "__main__":
    example_1_e_step_by_hand()
    example_2_em_from_scratch()
    example_3_parameter_counts()
    example_4_bic_selection()
    example_5_degenerate_likelihood()
    if "--figures" in sys.argv:
        figures(Path(__file__).resolve().parents[1] / "assets")
