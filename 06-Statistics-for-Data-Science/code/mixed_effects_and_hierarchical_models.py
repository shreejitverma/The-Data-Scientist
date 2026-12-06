"""Numbers quoted in 10-Mixed-Effects-and-Hierarchical-Models.md.

Run from this folder: python mixed_effects_and_hierarchical_models.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning, SingularMatrixWarning

# MixedLM evaluates a singular random-effects covariance at its starting values and warns;
# convergence of every fit is asserted below instead.
# Every fit goes through fit_reml below. L-BFGS alone from the default start reported
# converged=True on Linux with tau=0, an intercept of -7.10 and a log-likelihood of +inf, while
# macOS found tau=0.605 and 7.075: a converged flag is not proof of a sensible optimum.
warnings.filterwarnings("ignore", category=SingularMatrixWarning)


def fit_reml(model):
    """Fit with several optimizers and keep the converged REML fit with the highest likelihood."""
    fits = []
    for method in (["lbfgs"], ["bfgs"], ["nm", "lbfgs"], ["powell", "lbfgs"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            try:
                result = model.fit(reml=True, method=method)
            except (np.linalg.LinAlgError, ValueError):
                continue
        # A collapsed fit can report converged=True with an infinite likelihood.
        if result.converged and np.isfinite(result.llf):
            fits.append(result)
    assert fits, "no optimizer converged"
    return max(fits, key=lambda r: r.llf)


def store_data(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """40 stores of very different sizes; store effects with SD 0.5 around 7.0, noise SD 2."""
    rng = np.random.default_rng(seed)
    n_stores = 40
    sizes = np.round(np.exp(rng.uniform(np.log(3), np.log(200), n_stores))).astype(int)
    true_effect = rng.normal(0, 0.5, n_stores)
    store = np.repeat(np.arange(n_stores), sizes)
    score = 7.0 + true_effect[store] + rng.normal(0, 2.0, store.size)
    df = pd.DataFrame({"store": store, "score": score})
    return df, 7.0 + true_effect


def example_1_partial_pooling() -> None:
    """No pooling, complete pooling and partial pooling of store means."""
    df, truth = store_data()
    g = df.groupby("store")["score"]
    n_j, ybar_j = g.size().to_numpy(), g.mean().to_numpy()
    grand = df["score"].mean()

    m = fit_reml(smf.mixedlm("score ~ 1", df, groups=df["store"]))
    tau2 = float(m.cov_re.iloc[0, 0])
    sigma2 = float(m.scale)
    mu = float(m.fe_params["Intercept"])
    shrink = tau2 / (tau2 + sigma2 / n_j)  # weight on the store's own mean
    by_hand = mu + shrink * (ybar_j - mu)
    blup = mu + np.array([m.random_effects[k].iloc[0] for k in sorted(m.random_effects)])
    assert np.allclose(by_hand, blup, atol=1e-6)

    def rmse(est: np.ndarray) -> float:
        return float(np.sqrt(np.mean((est - truth) ** 2)))

    print(f"ex1 stores={len(n_j)} customers={len(df)} sizes {n_j.min()}..{n_j.max()}")
    print(f"ex1 tau={np.sqrt(tau2):.3f} sigma={np.sqrt(sigma2):.3f} mu={mu:.3f}")
    print(
        f"ex1 RMSE vs truth: no pooling={rmse(ybar_j):.3f} complete={rmse(np.full(40, grand)):.3f} "
        f"partial={rmse(blup):.3f}"
    )
    small, large = int(np.argmin(n_j)), int(np.argmax(n_j))
    for label, j in (("smallest", small), ("largest", large)):
        print(
            f"ex1 {label} store n={n_j[j]}: raw mean={ybar_j[j]:.2f} weight on own mean="
            f"{shrink[j]:.2f} partial pooled={blup[j]:.2f} truth={truth[j]:.2f}"
        )
    icc = tau2 / (tau2 + sigma2)
    print(f"ex1 ICC={icc:.3f}")
    assert m.converged
    assert len(df) == 2_150 and (n_j.min(), n_j.max()) == (3, 198)
    fitted = [np.sqrt(tau2), np.sqrt(sigma2), mu, icc, rmse(blup)]
    assert np.allclose(fitted, [0.605, 1.997, 7.075, 0.084, 0.407], rtol=0, atol=0.003)
    assert round(rmse(ybar_j), 3) == 0.754 and round(rmse(np.full(40, grand)), 3) == 0.542
    assert rmse(blup) < rmse(np.full(40, grand)) - 0.1, "partial pooling beats both extremes"
    assert abs(shrink[small] - 0.22) < 0.01 and abs(shrink[large] - 0.95) < 0.01
    assert (round(ybar_j[small], 2), round(truth[small], 2)) == (7.40, 7.39)
    assert (round(ybar_j[large], 2), round(truth[large], 2)) == (8.06, 7.79)
    assert abs(blup[small] - 7.15) < 0.01 and abs(blup[large] - 8.01) < 0.01


def example_2_store_level_treatment(seed: int = 7) -> None:
    """A remodel applied to half the stores: OLS, cluster-robust and mixed-model SEs."""
    rng = np.random.default_rng(seed)
    n_stores, m = 30, 40
    store = np.repeat(np.arange(n_stores), m)
    remodel = np.repeat(rng.permutation(np.r_[np.ones(15), np.zeros(15)]), m)
    effect = np.repeat(rng.normal(0, 0.8, n_stores), m)
    y = 5 + 0.5 * remodel + effect + rng.normal(0, 2, n_stores * m)
    df = pd.DataFrame({"y": y, "remodel": remodel, "store": store})
    ols = smf.ols("y ~ remodel", df).fit()
    clu = smf.ols("y ~ remodel", df).fit(cov_type="cluster", cov_kwds={"groups": df["store"]})
    mix = fit_reml(smf.mixedlm("y ~ remodel", df, groups=df["store"]))
    print(
        f"ex2 estimate OLS={ols.params['remodel']:.3f} mixed={mix.fe_params['remodel']:.3f}; "
        f"SE OLS={ols.bse['remodel']:.3f} "
        f"cluster={clu.bse['remodel']:.3f} mixed={mix.bse['remodel']:.3f}"
    )
    print(
        f"ex2 p OLS={ols.pvalues['remodel']:.4f} cluster={clu.pvalues['remodel']:.3f} "
        f"mixed={mix.pvalues['remodel']:.3f}"
    )
    assert mix.converged
    assert abs(ols.params["remodel"] - 0.485) < 0.001
    assert abs(ols.bse["remodel"] - 0.120) < 0.001 and abs(clu.bse["remodel"] - 0.325) < 0.001
    assert (
        abs(ols.pvalues["remodel"] - 0.0001) < 0.0001
        and abs(clu.pvalues["remodel"] - 0.135) < 0.001
    )
    assert abs(mix.fe_params["remodel"] - 0.485) < 0.003
    assert abs(mix.bse["remodel"] - 0.330) < 0.003 and abs(mix.pvalues["remodel"] - 0.142) < 0.003


def example_3_random_slopes(seed: int = 2) -> None:
    """Price sensitivity varies by store: random intercepts and slopes."""
    rng = np.random.default_rng(seed)
    n_stores, m = 50, 60
    store = np.repeat(np.arange(n_stores), m)
    price = rng.normal(0, 1, n_stores * m)  # standardized price
    a = rng.normal(0, 1.0, n_stores)
    b = rng.normal(0, 0.4, n_stores)
    y = 10 + a[store] + (-1.0 + b[store]) * price + rng.normal(0, 1, n_stores * m)
    df = pd.DataFrame({"y": y, "price": price, "store": store})
    fit = fit_reml(smf.mixedlm("y ~ price", df, groups=df["store"], re_formula="~price"))
    sd_int, sd_slope = np.sqrt(np.diag(fit.cov_re.to_numpy()))
    slope = fit.fe_params["price"]
    lo, hi = slope - 1.96 * sd_slope, slope + 1.96 * sd_slope
    print(f"ex3 mean price slope={slope:.3f} (SE {fit.bse['price']:.3f}) slope SD={sd_slope:.3f}")
    print(f"ex3 95% of stores have slopes in [{lo:.2f}, {hi:.2f}]; intercept SD={sd_int:.3f}")
    p_neg = norm.cdf(0, loc=slope, scale=sd_slope)
    print(f"ex3 share with a negative slope={p_neg:.4f}; 2.5th/97.5th slope ratio={lo / hi:.1f}")
    ri = fit_reml(smf.mixedlm("y ~ price", df, groups=df["store"]))
    print(f"ex3 SE of mean slope ignoring slope variation={ri.bse['price']:.3f}")
    assert fit.converged and ri.converged
    assert np.allclose([slope, sd_slope, sd_int], [-0.985, 0.420, 0.881], rtol=0, atol=0.003)
    assert abs(lo - -1.81) < 0.01 and abs(hi - -0.16) < 0.01 and lo / hi > 10
    assert abs(p_neg - 0.99) < 0.002
    assert 2.5 < fit.bse["price"] / ri.bse["price"] < 3.5
    assert abs(fit.bse["price"] - 0.062) < 0.003 and abs(ri.bse["price"] - 0.020) < 0.002


if __name__ == "__main__":
    example_1_partial_pooling()
    example_2_store_level_treatment()
    example_3_random_slopes()
