"""Numbers quoted in 07-Multi-Armed-Bandits.md.

Run from this folder: python multi_armed_bandits.py [--figures]

Every policy is simulated on the same Bernoulli arms, vectorized over independent replications.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

P = np.array([0.10, 0.11, 0.13])  # true conversion rates; arm 2 is best
T = 10_000
REPS = 500


def run(policy: str, p_fn=None, seed: int = 0, discount: float = 1.0):
    """Simulate a policy; p_fn(t) gives the arm means at round t (default: stationary P).

    Returns cumulative regret curves (REPS x T), pull counts and success counts.
    """
    rng = np.random.default_rng(seed)
    k = P.size
    pulls = np.zeros((REPS, k))
    wins = np.zeros((REPS, k))
    a_post = np.ones((REPS, k))  # discounted Beta posterior for Thompson
    b_post = np.ones((REPS, k))
    regret = np.zeros((REPS, T))
    rows = np.arange(REPS)
    cum = np.zeros(REPS)
    for t in range(T):
        p = P if p_fn is None else p_fn(t)
        if policy == "uniform":
            arm = np.full(REPS, t % k)
        elif policy == "etc":  # explore-then-commit: 1,000 per arm, then the empirical best
            if t < 3_000:
                arm = np.full(REPS, t % k)
            else:
                if t == 3_000:
                    committed = np.argmax(wins / pulls, axis=1)
                arm = committed
        elif policy == "egreedy":
            if t < k:
                arm = np.full(REPS, t)
            else:
                greedy = np.argmax(wins / pulls, axis=1)
                explore = rng.random(REPS) < 0.1
                arm = np.where(explore, rng.integers(0, k, REPS), greedy)
        elif policy == "ucb1":
            if t < k:
                arm = np.full(REPS, t)
            else:
                idx = wins / pulls + np.sqrt(2 * np.log(t) / pulls)
                arm = np.argmax(idx, axis=1)
        elif policy == "thompson":
            arm = np.argmax(rng.beta(a_post, b_post), axis=1)
        else:
            raise ValueError(policy)
        reward = rng.random(REPS) < p[arm]
        pulls[rows, arm] += 1
        wins[rows, arm] += reward
        if discount < 1.0:
            a_post = 1 + (a_post - 1) * discount
            b_post = 1 + (b_post - 1) * discount
        a_post[rows, arm] += reward
        b_post[rows, arm] += ~reward
        cum += p.max() - p[arm]
        regret[:, t] = cum
    return regret, pulls, wins


def example_1_regret() -> tuple[dict[str, np.ndarray], dict[str, tuple]]:
    curves, runs, final = {}, {}, {}
    for i, pol in enumerate(["uniform", "etc", "egreedy", "ucb1", "thompson"]):
        reg, pulls, wins = run(pol, seed=40 + i)
        curves[pol] = reg.mean(axis=0)
        runs[pol] = (pulls, wins)
        final[pol] = (reg[:, -1].mean(), (pulls[:, 2] / T).mean())
        print(f"ex1 {pol:9s} regret at T={final[pol][0]:6.1f} share on best={final[pol][1]:.3f}")
    uniform_theory = T * (P.max() - P).mean()
    assert abs(final["uniform"][0] - uniform_theory) < 1.0
    assert round(uniform_theory, 1) == 166.7
    assert round(final["thompson"][0] / final["uniform"][0], 3) == 0.255
    assert final["thompson"][0] < final["etc"][0] < final["egreedy"][0] < final["ucb1"][0]
    got = {k: round(v[0], 1) for k, v in final.items()}
    assert got == {"uniform": 166.7, "etc": 65.4, "egreedy": 67.2, "ucb1": 124.1, "thompson": 42.5}
    committed_best = (runs["etc"][0][:, 2] > 3_000).mean()
    print(f"ex1 etc committed to the best arm in {committed_best:.1%} of runs")
    assert round(committed_best, 3) == 0.894
    shares = {k: round(v[1], 3) for k, v in final.items()}
    assert shares == {
        "uniform": 0.333,
        "etc": 0.726,
        "egreedy": 0.717,
        "ucb1": 0.491,
        "thompson": 0.817,
    }
    return curves, runs


def example_2_adaptive_bias(runs: dict[str, tuple]) -> None:
    """Sample means from adaptively collected data are biased downward for weak arms."""
    pulls, wins = runs["thompson"]
    bias = (wins / pulls).mean(axis=0) - P
    pu, wu = runs["uniform"]
    bias_u = (wu / pu).mean(axis=0) - P
    se_worst = np.sqrt(P[0] * (1 - P[0]) / pulls[:, 0])
    print(f"ex2 Thompson pulls per arm (mean)={np.round(pulls.mean(axis=0)).astype(int).tolist()}")
    print(f"ex2 bias of sample means: Thompson={np.round(bias, 4).tolist()}")
    print(f"ex2 bias of sample means: uniform={np.round(bias_u, 4).tolist()}")
    print(f"ex2 median SE of worst-arm estimate under Thompson={np.median(se_worst):.4f}")
    assert np.round(pulls.mean(axis=0)).astype(int).tolist() == [594, 1234, 8172]
    assert np.round(bias, 4).tolist() == [-0.011, -0.0079, -0.0004]
    assert np.all(np.abs(bias_u) < 0.0003)
    assert np.round(-bias[:2] / P[:2], 2).tolist() == [0.11, 0.07]  # relative downward bias
    assert round(float(np.median(se_worst)), 4) == 0.0137


def example_3_nonstationary() -> None:
    """At round 5,000 the worst arm becomes the best. Plain Thompson adapts slowly."""

    def p_fn(t: int) -> np.ndarray:
        return P if t < 5_000 else np.array([0.16, 0.11, 0.13])

    reg_plain, _, _ = run("thompson", p_fn=p_fn, seed=60)
    reg_disc, _, _ = run("thompson", p_fn=p_fn, seed=60, discount=0.999)
    early = reg_plain[:, 4_999].mean(), reg_disc[:, 4_999].mean()
    late = (
        (reg_plain[:, -1] - reg_plain[:, 4_999]).mean(),
        (reg_disc[:, -1] - reg_disc[:, 4_999]).mean(),
    )
    print(f"ex3 regret rounds 1-5000: plain={early[0]:.1f} discounted={early[1]:.1f}")
    print(f"ex3 regret rounds 5001-10000: plain={late[0]:.1f} discounted={late[1]:.1f}")
    assert [round(x, 1) for x in early] == [33.2, 50.1]
    assert [round(x, 1) for x in late] == [113.6, 62.0]
    assert round(early[0] + late[0], 1) == 146.8 and round(early[1] + late[1], 1) == 112.1


def figure(out: Path, curves: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    labels = {
        "uniform": "A/B test (uniform)",
        "etc": "Explore 3,000 then commit",
        "egreedy": "Epsilon-greedy (0.1)",
        "ucb1": "UCB1",
        "thompson": "Thompson sampling",
    }
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, c in curves.items():
        ax.plot(np.arange(1, T + 1), c, label=labels[k])
    ax.set(
        xlabel="Round",
        ylabel="Mean cumulative regret (lost conversions)",
        title="Regret on arms with rates 10%, 11% and 13%",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    c, r = example_1_regret()
    example_2_adaptive_bias(r)
    example_3_nonstationary()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "bandit-regret.png", c)
