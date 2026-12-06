"""Numbers quoted in 05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md.

Run from this folder: python experiment_pitfalls_srm_peeking_novelty_and_interference.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)


def example_1_srm_test() -> None:
    """Planned 50/50; observed 50,000 control and 48,800 treatment users."""
    obs = np.array([50_000, 48_800])
    res = stats.chisquare(obs)
    share = obs[1] / obs.sum()
    print(f"ex1 treatment share={share:.4f} chi2={res.statistic:.2f} p={res.pvalue:.2e}")
    assert round(share, 4) == 0.4939
    assert round(res.statistic, 2) == 14.57 and res.pvalue < 0.001
    assert round(res.pvalue * 1e4, 2) == 1.35


def example_2_srm_bias() -> None:
    """A treatment bug drops logging for 4 percent of users, all of them light users.

    The true effect on engagement is zero, yet the logged comparison shows a lift.
    """
    rng = np.random.default_rng(20)
    n = 100_000
    sessions = rng.gamma(1.0, 5.0, size=(2, n))  # identical distributions: no real effect
    light = sessions[1] < np.quantile(sessions[1], 0.10)
    lost = light & (rng.random(n) < 0.4)  # 40 percent of the lightest decile go unlogged
    kept_t = sessions[1][~lost]
    kept_c = sessions[0]
    lift = kept_t.mean() / kept_c.mean() - 1
    se = np.sqrt(kept_t.var(ddof=1) / kept_t.size + kept_c.var(ddof=1) / kept_c.size)
    z = (kept_t.mean() - kept_c.mean()) / se
    srm_p = stats.chisquare([kept_c.size, kept_t.size]).pvalue
    print(f"ex2 logged users control={kept_c.size:,} treatment={kept_t.size:,} srm p={srm_p:.1e}")
    print(f"ex2 spurious lift={lift:.2%} z={z:.1f}")
    assert kept_t.size == 96_017 and 1e-19 < srm_p < 1e-18
    assert round(lost.mean(), 4) == 0.0398  # about 4 percent of treatment users unlogged
    assert round(lift, 4) == 0.0379 and round(z, 1) == 8.4


def peeking_fpr(looks: int, sims: int = 20_000, seed: int = 21) -> float:
    """A/A test checked after each of `looks` equal batches; stop at the first |z| > 1.96."""
    rng = np.random.default_rng(seed)
    increments = rng.standard_normal((sims, looks))
    z = np.cumsum(increments, axis=1) / np.sqrt(np.arange(1, looks + 1))
    return float(np.mean((np.abs(z) > Z).any(axis=1)))


def example_3_peeking() -> dict[int, float]:
    fprs = {k: peeking_fpr(k) for k in (1, 2, 5, 10, 20, 50, 100)}
    print(
        "ex3 false positive rate by number of looks: "
        + ", ".join(f"{k}:{v:.3f}" for k, v in fprs.items())
    )
    assert abs(fprs[1] - 0.05) < 0.005 and round(fprs[1], 3) == 0.049
    assert round(fprs[2], 3) == 0.080 and round(fprs[5], 3) == 0.144
    assert round(fprs[10], 3) == 0.194 and round(fprs[20], 3) == 0.248
    assert round(fprs[50], 3) == 0.319 and round(fprs[100], 3) == 0.378
    return fprs


def example_4_novelty() -> None:
    """Daily effect decays from a novelty spike to a smaller long-run level."""
    days = np.arange(28)
    effect = 0.5 + 1.5 * np.exp(-days / 3)  # percent lift on day d
    week1 = effect[:7].mean()
    weeks34 = effect[14:].mean()
    print(f"ex4 average lift week 1={week1:.2f}% weeks 3-4={weeks34:.2f}% long run=0.50%")
    assert round(week1, 2) == 1.18 and round(weeks34, 2) == 0.50
    assert effect[0] == 2.0 and week1 / 0.5 > 2


def marketplace(rng, treat_share_by_market: np.ndarray, n_buyers=500):
    """Supply-limited markets: interested buyers book first-come-first-served.

    Treatment raises interest from 40 to 44 percent and lets buyers act sooner,
    so treated buyers win scarce items from control buyers in the same market.
    """
    m = treat_share_by_market.size
    supply = rng.integers(150, 251, size=m)
    booked_t = booked_c = n_t = n_c = 0
    per_market = np.empty(m)
    for j in range(m):
        t = rng.random(n_buyers) < treat_share_by_market[j]
        interested = rng.random(n_buyers) < np.where(t, 0.44, 0.40)
        arrival = rng.random(n_buyers) * np.where(t, 0.7, 1.0)
        order = np.argsort(np.where(interested, arrival, np.inf))
        winners = np.zeros(n_buyers, bool)
        k = min(supply[j], interested.sum())
        winners[order[:k]] = True
        booked_t += winners[t].sum()
        booked_c += winners[~t].sum()
        n_t += t.sum()
        n_c += (~t).sum()
        per_market[j] = winners.mean()
    return booked_t / max(n_t, 1), booked_c / max(n_c, 1), per_market


def expected_bookings(p_interested: float, n_buyers: int = 500) -> float:
    """E[min(supply, interested buyers)] when everyone shares one condition."""
    k = np.arange(n_buyers + 1)
    pmf = stats.binom.pmf(k, n_buyers, p_interested)
    return float(np.mean([np.minimum(s, k) @ pmf for s in range(150, 251)]))


def example_5_interference() -> None:
    rng = np.random.default_rng(23)
    m = 200
    true_lift = expected_bookings(0.44) / expected_bookings(0.40) - 1
    # User-level A/B test inside every market.
    rt, rc, _ = marketplace(rng, np.full(m, 0.5))
    user_lift = rt / rc - 1
    # Cluster design: whole markets randomized, analysis on market means.
    arm = rng.permutation(np.r_[np.ones(m // 2), np.zeros(m // 2)]).astype(bool)
    _, _, pm = marketplace(rng, arm.astype(float))
    cl_lift = pm[arm].mean() / pm[~arm].mean() - 1
    cl_se = np.sqrt(pm[arm].var(ddof=1) / arm.sum() + pm[~arm].var(ddof=1) / (~arm).sum())
    cl_se_rel = cl_se / pm[~arm].mean()
    print(f"ex5 true global lift={true_lift:.2%} user-randomized estimate={user_lift:.2%}")
    print(f"ex5 market-randomized estimate={cl_lift:.2%} +/- {Z * cl_se_rel:.2%}")
    assert round(true_lift, 4) == 0.0429
    assert round(user_lift, 4) == 0.2895
    assert abs(cl_lift - true_lift) < Z * cl_se_rel
    assert round(cl_lift, 4) == 0.0448 and round(Z * cl_se_rel, 4) == 0.0317


def example_6_twyman() -> None:
    """Past effects on this metric have sd 1 percent; a test reports +6 percent with SE 2.5."""
    prior_sd, obs, se = 1.0, 6.0, 2.5
    shrink = prior_sd**2 / (prior_sd**2 + se**2)
    post_mean = shrink * obs
    post_sd = np.sqrt(1 / (1 / prior_sd**2 + 1 / se**2))
    p_over_3 = stats.norm.sf(3, post_mean, post_sd)
    print(f"ex6 shrinkage={shrink:.3f} posterior mean={post_mean:.2f}% sd={post_sd:.2f}%")
    print(f"ex6 P(true lift > 3%)={p_over_3:.4f}")
    assert round(shrink, 3) == 0.138 and round(post_mean, 2) == 0.83
    assert round(post_sd, 2) == 0.93 and p_over_3 < 0.01


def figure(out: Path, fprs: dict[int, float]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ks = list(fprs)
    ax.plot(ks, [fprs[k] for k in ks], "o-", color="#C44E52", label="stop at first p < 0.05")
    ax.axhline(0.05, ls="--", color="grey", label="nominal 5%")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set(
        xlabel="Number of interim looks (equally spaced)",
        ylabel="False positive rate in A/A tests",
        title="Peeking inflates the false positive rate",
        ylim=(0, 0.42),
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_srm_test()
    example_2_srm_bias()
    f = example_3_peeking()
    example_4_novelty()
    example_5_interference()
    example_6_twyman()
    if "--figures" in sys.argv:
        figure(
            Path(__file__).resolve().parents[1] / "assets" / "peeking-false-positive-rate.png", f
        )
