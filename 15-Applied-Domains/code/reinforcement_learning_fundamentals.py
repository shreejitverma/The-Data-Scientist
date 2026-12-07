"""Numbers quoted in 05-Reinforcement-Learning-Fundamentals.md.

Run from this folder: python reinforcement_learning_fundamentals.py
"""

from __future__ import annotations

import numpy as np

MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ARROWS = "^>v<"


def example_1_policy_evaluation() -> None:
    """Sutton and Barto example 4.1: 4x4 grid, terminal corners, reward -1 per step, gamma = 1."""
    n = 4
    terminal = {(0, 0), (3, 3)}
    V = np.zeros((n, n))
    sweeps = 0
    while True:
        new = np.zeros_like(V)
        for r in range(n):
            for c in range(n):
                if (r, c) in terminal:
                    continue
                total = 0.0
                for dr, dc in MOVES:
                    rr, cc = min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1)
                    total += 0.25 * (-1 + V[rr, cc])
                new[r, c] = total
        sweeps += 1
        if np.abs(new - V).max() < 1e-6:
            V = new
            break
        V = new
    print(f"ex1 random-policy values after {sweeps} sweeps:")
    for row in np.round(V).astype(int):
        print("ex1   " + " ".join(f"{v:4d}" for v in row))
    expected = np.array(
        [[0, -14, -20, -22], [-14, -18, -20, -20], [-20, -20, -18, -14], [-22, -20, -14, 0]]
    )
    assert np.array_equal(np.round(V).astype(int), expected) and sweeps == 258

    # Greedy improvement on these values already yields the optimal policy (shortest path).
    q_1_1 = [(-1 + V[min(max(1 + dr, 0), 3), min(max(1 + dc, 0), 3)]) for dr, dc in MOVES]
    print(f"ex1 q at (1,1) up/right/down/left={[round(float(q), 1) for q in q_1_1]}")
    assert int(np.argmax(q_1_1)) in (0, 3)
    assert [round(float(q)) for q in q_1_1] == [-15, -21, -21, -15]


GRID = [
    "S...",
    ".#.X",
    "...G",
]


def windy_mdp(slip: float):
    """3x4 grid world (Russell and Norvig style): G = +1, X = -1, step cost -0.04, wall #.

    The agent moves as intended with probability 1 - slip and to each perpendicular side
    with probability slip / 2.
    """
    rows, cols = len(GRID), len(GRID[0])
    states = [(r, c) for r in range(rows) for c in range(cols) if GRID[r][c] != "#"]
    idx = {s: k for k, s in enumerate(states)}
    terminal = {
        idx[s]: (1.0 if GRID[s[0]][s[1]] == "G" else -1.0)
        for s in states
        if GRID[s[0]][s[1]] in "GX"
    }
    n, A = len(states), 4
    P = np.zeros((n, A, n))
    R = np.full((n, A), -0.04)

    def step(s, a):
        r, c = s
        dr, dc = MOVES[a]
        rr, cc = r + dr, c + dc
        if not (0 <= rr < rows and 0 <= cc < cols) or GRID[rr][cc] == "#":
            return s
        return (rr, cc)

    for s in states:
        i = idx[s]
        if i in terminal:
            P[i, :, i] = 1.0
            R[i, :] = 0.0
            continue
        for a in range(A):
            for a2, p in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a - 1) % 4, slip / 2)):
                j = idx[step(s, a2)]
                P[i, a, j] += p
                if j in terminal:
                    R[i, a] += p * terminal[j]
    return states, P, R, terminal


def value_iteration(P, R, gamma: float, tol: float = 1e-10):
    V = np.zeros(P.shape[0])
    for it in range(10_000):
        Q = R + gamma * P @ V
        new = Q.max(axis=1)
        if np.abs(new - V).max() < tol:
            return new, Q.argmax(axis=1), it + 1
        V = new
    raise RuntimeError("no convergence")


def policy_iteration(P, R, gamma: float):
    n = P.shape[0]
    pi = np.zeros(n, dtype=int)
    for it in range(100):
        P_pi = P[np.arange(n), pi]
        R_pi = R[np.arange(n), pi]
        V = np.linalg.solve(np.eye(n) - gamma * P_pi, R_pi)
        Q = R + gamma * P @ V
        new = Q.argmax(axis=1)
        # Keep the current action unless another is strictly better: argmax over tied values
        # depends on rounding in P @ V, which differs across platforms, and switching between
        # tied actions can cycle or add needless iterations.
        keep = Q[np.arange(n), pi] >= Q.max(axis=1) - 1e-12
        new[keep] = pi[keep]
        if np.array_equal(new, pi):
            return V, pi, it + 1
        pi = new
    raise RuntimeError("no convergence")


def example_2_value_and_policy_iteration() -> None:
    states, P, R, terminal = windy_mdp(slip=0.2)
    gamma = 0.95
    V_vi, pi_vi, it_vi = value_iteration(P, R, gamma)
    V_pi, pi_pi, it_pi = policy_iteration(P, R, gamma)
    start = states.index((0, 0))
    nonterminal = [k for k in range(len(states)) if k not in terminal]
    grid = [list(row) for row in GRID]
    for k in nonterminal:
        r, c = states[k]
        grid[r][c] = ARROWS[pi_vi[k]]
    print(f"ex2 value iteration sweeps={it_vi} policy iteration steps={it_pi}")
    print(f"ex2 V(start)={V_vi[start]:.3f}; policy (rows top to bottom):")
    for row in grid:
        print("ex2   " + "".join(row))
    v_left_of_pit = V_vi[states.index((1, 2))]
    k01 = states.index((0, 1))
    q01 = R[k01] + gamma * P[k01] @ V_vi
    print(f"ex2 V left of pit={v_left_of_pit:.3f}")
    print(f"ex2 Q at (0,1): left={q01[3]:.3f} right={q01[1]:.3f} down={q01[2]:.3f}")
    assert np.allclose(V_vi, V_pi, atol=1e-8)
    assert np.array_equal(pi_vi[nonterminal], pi_pi[nonterminal])
    # Value iteration stops at sweep 36 with a change of 6.5e-11, well inside the 1e-10
    # tolerance, so the count does not depend on rounding; policy iteration evaluates 4
    # policies, the last one confirming that no action is strictly better.
    assert it_pi == 4 and it_vi == 36
    assert abs(V_vi[start] - 0.501) < 0.001 and abs(v_left_of_pit - 0.604) < 0.001
    assert abs(q01[3] - 0.421) < 0.001 and abs(q01[1] - 0.407) < 0.001
    assert ["".join(row) for row in grid] == ["v<v<", "v#vX", ">>>G"]
    assert q01[3] > q01[1], "detour left, away from the cells next to the pit"


def cliff_env():
    """Sutton and Barto example 6.6: 4x12 grid, start bottom-left, goal bottom-right."""
    rows, cols = 4, 12
    start, goal = (3, 0), (3, 11)

    def step(s, a):
        r, c = s
        dr, dc = MOVES[a]
        r, c = min(max(r + dr, 0), rows - 1), min(max(c + dc, 0), cols - 1)
        if r == 3 and 0 < c < 11:
            return start, -100.0, False
        return (r, c), -1.0, (r, c) == goal

    return rows, cols, start, step


def run_td(method: str, episodes: int, seed: int, alpha: float = 0.5, eps: float = 0.1):
    rows, cols, start, step = cliff_env()
    rng = np.random.default_rng(seed)
    Q = np.zeros((rows, cols, 4))

    def act(s):
        if rng.random() < eps:
            return int(rng.integers(4))
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))

    returns, falls = [], []
    for _ in range(episodes):
        s, a, G, fell = start, None, 0.0, False
        a = act(s)
        for _ in range(10_000):
            s2, r, done = step(s, a)
            G += r
            fell |= r == -100
            a2 = act(s2)
            if method == "q":
                target = r + (0 if done else Q[s2].max())
            else:
                target = r + (0 if done else Q[s2][a2])
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = s2, a2
            if done:
                break
        returns.append(G)
        falls.append(fell)
    return Q, np.array(returns), np.array(falls)


def greedy_path_length(Q) -> int:
    """Steps of the greedy path from start to goal; -1 if it does not get there in 100 steps."""
    _, _, start, step = cliff_env()
    s, steps = start, 0
    while steps < 100:
        s, r, done = step(s, int(np.argmax(Q[s])))
        steps += 1
        if r == -100:
            return -1
        if done:
            return steps
    return -1


def example_3_q_learning_vs_sarsa() -> None:
    res = {}
    for method in ("q", "sarsa"):
        online, fall_rate, lengths = [], [], []
        for seed in range(10):
            Q, ret, falls = run_td(method, 500, seed)
            online.append(ret[-100:].mean())
            fall_rate.append(falls[-100:].mean())
            lengths.append(greedy_path_length(Q))
        res[method] = (float(np.mean(online)), float(np.mean(fall_rate)), lengths)
    for name, key in (("Q-learning", "q"), ("SARSA", "sarsa")):
        ret, fr, ln = res[key]
        print(f"ex3 {name}: online return (last 100 eps)={ret:.1f} fall rate={fr:.2f}")
        print(f"ex3 {name}: greedy path length per seed={ln}")
    q_online, q_fall, q_len = res["q"]
    s_online, s_fall, s_len = res["sarsa"]
    assert all(n == 13 for n in q_len), "Q-learning learns the optimal cliff-edge path"
    assert sorted(s_len) == [-1, -1, 17, 17, 17, 17, 17, 17, 19, 19]
    assert s_online > q_online, "but SARSA earns more while still exploring"
    assert round(q_online, 1) == -49.5 and round(s_online, 1) == -26.2
    assert round(q_fall, 2) == 0.25 and round(s_fall, 2) == 0.05


def example_4_reinforce_bandit() -> None:
    """REINFORCE with a softmax policy on a 3-armed Gaussian bandit, with and without a baseline."""
    means = np.array([1.0, 1.5, 2.0])
    out = {}
    for baseline in (False, True):
        finals, grad_sd = [], []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            theta = np.zeros(3)
            b = 0.0
            grads = []
            for _ in range(2000):
                p = np.exp(theta - theta.max())
                p /= p.sum()
                a = rng.choice(3, p=p)
                r = rng.normal(means[a], 1.0)
                grad_logp = -p
                grad_logp[a] += 1.0
                g = (r - (b if baseline else 0.0)) * grad_logp
                grads.append(g[2])
                theta += 0.05 * g
                b += 0.05 * (r - b)
            finals.append(p[2])
            grad_sd.append(np.std(grads[:200]))
        out[baseline] = (float(np.mean(finals)), float(np.mean(grad_sd)))
    print(
        f"ex4 no baseline:   P(best arm)={out[False][0]:.3f} early gradient sd={out[False][1]:.3f}"
    )
    print(f"ex4 with baseline: P(best arm)={out[True][0]:.3f} early gradient sd={out[True][1]:.3f}")
    assert abs(1 - out[True][1] / out[False][1] - 0.40) < 0.01, "baseline cuts gradient sd"
    assert abs(out[False][0] - 0.987) < 0.002 and abs(out[True][0] - 0.989) < 0.002
    assert abs(out[False][1] - 0.865) < 0.002 and abs(out[True][1] - 0.523) < 0.002


if __name__ == "__main__":
    example_1_policy_evaluation()
    example_2_value_and_policy_iteration()
    example_3_q_learning_vs_sarsa()
    example_4_reinforce_bandit()
