"""Numbers quoted in 06-Sequential-Testing-and-Always-Valid-Inference.md.

Run from this folder: python sequential_testing_and_always_valid_inference.py

Group sequential probabilities are computed exactly (up to grid error) by recursive numerical
integration of the score process, the Armitage-McPherson-Rowe method, and then checked by
simulation. The mSPRT part simulates continuously monitored experiments.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import optimize, stats

ALPHA = 0.05
K = 5
T = np.arange(1, K + 1) / K  # equally spaced information fractions
DRIFT_80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)  # fixed-horizon 80 percent power

GRID = np.arange(-9, 9.0001, 0.01)
H = 0.01


@lru_cache(maxsize=8)
def kernel(dt: float, drift: float) -> np.ndarray:
    """Transition density of the score over an information step dt, times the grid step."""
    return stats.norm.pdf(GRID[:, None] - GRID[None, :], drift * dt, np.sqrt(dt)) * H


def stop_probs(bounds_z: np.ndarray, t: np.ndarray, drift: float = 0.0) -> np.ndarray:
    """P(first |Z_k| >= b_k at look k), with score S(t) a Brownian motion with drift.

    Z_k = S(t_k) / sqrt(t_k). Grid cells that straddle the boundary are split linearly,
    so the result is continuous in the boundary and root finding is precise.
    """
    probs = np.empty(len(t))
    dens = None
    prev = 0.0
    for k, (b, tk) in enumerate(zip(bounds_z, t, strict=True)):
        dt = round(float(tk - prev), 12)
        if dens is None:
            dens = stats.norm.pdf(GRID, drift * dt, np.sqrt(dt))
        else:
            dens = kernel(dt, float(drift)) @ dens
        inside = np.clip((b * np.sqrt(tk) - (np.abs(GRID) - H / 2)) / H, 0.0, 1.0)
        probs[k] = (dens * (1 - inside)).sum() * H
        dens = dens * inside
        prev = tk
    return probs


def pocock_constant() -> float:
    return optimize.brentq(lambda c: stop_probs(np.full(K, c), T).sum() - ALPHA, 2.0, 3.0)


def obf_constant() -> float:
    return optimize.brentq(lambda c: stop_probs(c / np.sqrt(T), T).sum() - ALPHA, 1.9, 2.5)


def example_1_boundaries() -> tuple[np.ndarray, np.ndarray]:
    c_p, c_o = pocock_constant(), obf_constant()
    pocock = np.full(K, c_p)
    obf = c_o / np.sqrt(T)
    print(f"ex1 Pocock constant={c_p:.3f}; O'Brien-Fleming boundaries={np.round(obf, 3).tolist()}")
    nominal_obf = 2 * stats.norm.sf(obf)
    print(f"ex1 OBF nominal p thresholds={np.round(nominal_obf, 4).tolist()}")
    print(f"ex1 Pocock nominal p threshold={2 * stats.norm.sf(c_p):.4f}")
    assert abs(c_p - 2.413) < 5e-4 and abs(c_o - 2.040) < 5e-4
    assert np.allclose(obf, [4.562, 3.226, 2.634, 2.281, 2.040], rtol=0, atol=5e-4)
    assert abs(2 * stats.norm.sf(c_p) - 0.0158) < 5e-5
    assert np.allclose(nominal_obf, [0.0, 0.0013, 0.0084, 0.0226, 0.0413], rtol=0, atol=5e-5)
    return pocock, obf


def example_2_error_rates(pocock: np.ndarray, obf: np.ndarray) -> None:
    """Size, power and expected sample size at a drift that gives 80 percent fixed-horizon power."""
    rows = {}
    for name, b in [("fixed", np.array([stats.norm.ppf(0.975)])), ("pocock", pocock), ("obf", obf)]:
        t = np.array([1.0]) if name == "fixed" else T
        p0, p1 = stop_probs(b, t), stop_probs(b, t, DRIFT_80)
        en0 = (t * p0).sum() + (1 - p0.sum())
        en1 = (t * p1).sum() + (1 - p1.sum())
        rows[name] = (p0.sum(), p1.sum(), en0, en1)
        print(
            f"ex2 {name:6s} size={p0.sum():.4f} power={p1.sum():.3f} "
            f"E[n]/n_max under H0={en0:.3f} under H1={en1:.3f}"
        )
    assert all(abs(r[0] - ALPHA) < 5e-5 for r in rows.values())
    got = [rows["fixed"][1], rows["obf"][1], rows["pocock"][1]]
    assert np.allclose(got, [0.800, 0.789, 0.709], rtol=0, atol=5e-4), got
    assert abs(rows["obf"][1] - 0.7888) < 5e-5
    got = [rows["obf"][3], rows["pocock"][3], rows["obf"][2], rows["pocock"][2]]
    assert np.allclose(got, [0.801, 0.707, 0.993, 0.975], rtol=0, atol=5e-4), got

    # Inflate the maximum sample size until each design has 80 percent power.
    for name, b, want_r, want_en in [("pocock", pocock, 1.228, 0.799), ("obf", obf, 1.028, 0.818)]:
        d = optimize.brentq(lambda x, b=b: stop_probs(b, T, x).sum() - 0.80, 2.0, 4.0)
        r = (d / DRIFT_80) ** 2
        p1 = stop_probs(b, T, d)
        en1 = r * ((T * p1).sum() + (1 - p1.sum()))
        print(f"ex2 {name}: max n = {r:.3f} x fixed; E[n] under H1 = {en1:.3f} x fixed")
        assert abs(r - want_r) < 5e-4 and abs(en1 - want_en) < 5e-4

    # Monte Carlo check of the OBF design under H0 and H1.
    rng = np.random.default_rng(30)
    sims = 200_000
    for drift, target in [(0.0, rows["obf"][0]), (DRIFT_80, rows["obf"][1])]:
        inc = rng.normal(drift / K, np.sqrt(1 / K), size=(sims, K))
        z = np.cumsum(inc, axis=1) / np.sqrt(T)
        rate = np.mean((np.abs(z) >= obf).any(axis=1))
        print(f"ex2 simulated OBF rejection at drift {drift:.2f}: {rate:.4f} (exact {target:.4f})")
        assert abs(rate - target) < 4 * np.sqrt(target * (1 - target) / sims)
        assert round(rate, 4) == (0.0504 if drift == 0 else 0.7874)


def spending_boundaries(spend) -> np.ndarray:
    """Lan-DeMets: choose each boundary so the incremental crossing probability matches."""
    cum = spend(T)
    bounds = []
    for k in range(K):
        target = cum[k] - (cum[k - 1] if k else 0.0)

        def f(b, k=k, target=target):
            return stop_probs(np.r_[bounds, b], T[: k + 1])[k] - target

        bounds.append(optimize.brentq(f, 1.0, 8.0))
    return np.array(bounds)


def example_3_alpha_spending() -> None:
    z = stats.norm.ppf(1 - ALPHA / 2)

    def obf_spend(t):
        return 2 - 2 * stats.norm.cdf(z / np.sqrt(t))

    def obf_spend_per_side(t):
        z_side = stats.norm.ppf(1 - ALPHA / 4)
        return 2 * (2 - 2 * stats.norm.cdf(z_side / np.sqrt(t)))

    def pocock_spend(t):
        return ALPHA * np.log(1 + (np.e - 1) * t)

    print(f"ex3 OBF-type alpha spent by look={np.round(obf_spend(T), 5).tolist()}")
    print(f"ex3 Pocock-type alpha spent by look={np.round(pocock_spend(T), 4).tolist()}")
    b = spending_boundaries(obf_spend)
    print(f"ex3 OBF-type spending boundaries={np.round(b, 3).tolist()}")
    assert round(obf_spend(T)[0], 5) == 0.00001 and round(obf_spend(T)[1], 5) == 0.00194
    assert round(obf_spend(T)[2], 4) == 0.0114 and round(obf_spend(T)[3], 5) == 0.02843
    assert round(obf_spend(T)[4], 2) == 0.05
    assert np.round(pocock_spend(T), 4).tolist() == [0.0148, 0.0262, 0.0354, 0.0432, 0.05]
    assert np.allclose(b, [4.383, 3.1, 2.553, 2.254, 2.064], rtol=0, atol=5e-4)
    assert abs(stop_probs(b, T).sum() - ALPHA) < 1e-4
    b_side = spending_boundaries(obf_spend_per_side)
    print(f"ex3 OBF-type boundaries spending alpha/2 per side={np.round(b_side, 3).tolist()}")
    assert np.allclose(b_side, [4.877, 3.357, 2.680, 2.290, 2.031], rtol=0, atol=5e-4)
    assert abs(stop_probs(b_side, T).sum() - ALPHA) < 1e-4


def msprt_paths(delta: float, n: int, sims: int, tau: float, seed: int):
    """Paired differences d_i ~ N(delta, 2) observed one at a time.

    mSPRT with a N(0, tau^2) mixture over the effect (Johari et al. 2017):
    Lambda_n = sqrt(V / (V + n tau^2)) * exp(n^2 tau^2 dbar^2 / (2 V (V + n tau^2))), V = 2.
    Reject the first time Lambda_n >= 1 / alpha.
    """
    rng = np.random.default_rng(seed)
    v = 2.0
    ns = np.arange(1, n + 1)
    first_msprt = np.full(sims, -1)
    naive_any = np.zeros(sims, bool)
    fixed_reject = np.zeros(sims, bool)
    chunk = 500
    for start in range(0, sims, chunk):
        d = rng.normal(delta, np.sqrt(v), size=(chunk, n))
        dbar = np.cumsum(d, axis=1) / ns
        log_lam = 0.5 * np.log(v / (v + ns * tau**2)) + ns**2 * tau**2 * dbar**2 / (
            2 * v * (v + ns * tau**2)
        )
        hit = log_lam >= np.log(1 / ALPHA)
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        first_msprt[start : start + chunk] = first
        z = dbar * np.sqrt(ns / v)
        naive_any[start : start + chunk] = (np.abs(z[:, 99:]) > 1.96).any(axis=1)
        fixed_reject[start : start + chunk] = np.abs(z[:, -1]) > 1.96
    return first_msprt, naive_any, fixed_reject


def example_4_msprt() -> None:
    n, sims = 10_000, 2_000
    delta = DRIFT_80 * np.sqrt(2 / n)  # fixed horizon at n has 80 percent power
    tau = delta
    first0, naive0, fixed0 = msprt_paths(0.0, n, sims, tau, seed=31)
    first1, _, fixed1 = msprt_paths(delta, n, sims, tau, seed=32)
    fpr_msprt = np.mean(first0 >= 0)
    fpr_naive = naive0.mean()
    power_msprt = np.mean(first1 >= 0)
    power_fixed = fixed1.mean()
    stop_med = np.median(first1[first1 >= 0] + 1) / n
    first2, _, _ = msprt_paths(2 * delta, n, sims, tau, seed=33)
    power_big = np.mean(first2 >= 0)
    stop_big = np.median(first2[first2 >= 0] + 1) / n
    print(f"ex4 delta={delta:.4f} per pair; A/A monitored after every pair from n=100")
    print(f"ex4 false positive rate: mSPRT={fpr_msprt:.4f} naive peeking={fpr_naive:.4f}")
    print(f"ex4 power by n=10,000: mSPRT={power_msprt:.4f} fixed horizon={power_fixed:.4f}")
    print(f"ex4 median stopping point among rejections, share of 10,000: {stop_med:.2f}")
    print(f"ex4 at twice the effect: power={power_big:.4f} median stop={stop_big:.2f}")
    assert fpr_msprt <= ALPHA and round(delta, 4) == 0.0396
    counts = [round(x * sims) for x in (fpr_msprt, fpr_naive, power_msprt, power_fixed, power_big)]
    print(f"ex4 counts out of {sims}: {counts}")
    assert counts == [33, 950, 1051, 1597, 1989]
    assert round(stop_med, 2) == 0.59 and round(stop_big, 2) == 0.28


if __name__ == "__main__":
    p, o = example_1_boundaries()
    example_2_error_rates(p, o)
    example_3_alpha_spending()
    example_4_msprt()
