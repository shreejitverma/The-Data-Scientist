"""Numbers quoted in 08-Marketing-Analytics-Attribution-and-Marketing-Mix-Models.md.

Run from this folder: python marketing_analytics_attribution_and_marketing_mix_models.py
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import statsmodels.api as sm
from scipy.optimize import least_squares, minimize

CHANNELS = ["display", "social", "email", "search"]


def simulate_journeys(n: int = 200_000, seed: int = 0):
    """Users see channels in funnel order; latent purchase intent drives both search and buying."""
    rng = np.random.default_rng(seed)
    intent = rng.random(n) < 0.2
    display = rng.random(n) < 0.5
    social = rng.random(n) < 0.4
    email = rng.random(n) < 0.3

    def p_search(d):
        return np.where(intent, 0.8, 0.1) + 0.1 * d  # display ads prompt some extra searches

    search = rng.random(n) < p_search(display)
    lift = {"display": 0.010, "social": 0.005, "email": 0.010, "search": 0.002}

    def expected_conversions(d, so, e, search_on: bool = True) -> float:
        q = lift["search"] * p_search(d) if search_on else 0.0
        p = 0.01 + 0.15 * intent + lift["display"] * d + lift["social"] * so + lift["email"] * e
        return float(np.sum(p + q))

    p_conv = 0.01 + 0.15 * intent + lift["display"] * display + lift["social"] * social
    p_conv = p_conv + lift["email"] * email + lift["search"] * search
    conv = rng.random(n) < p_conv
    X = np.column_stack([display, social, email, search])

    # True incremental conversions: expected conversions with the channel minus without it.
    # Removing display also removes the searches it prompted.
    base = expected_conversions(display, social, email)
    truth = {
        "display": base - expected_conversions(0, social, email),
        "social": base - expected_conversions(display, 0, email),
        "email": base - expected_conversions(display, social, 0),
        "search": base - expected_conversions(display, social, email, search_on=False),
    }
    return X, conv, truth


def rule_based(X, conv):
    """Last-touch, first-touch and linear credit over converting journeys (funnel order)."""
    Xc = X[conv]
    last = np.zeros(4)
    first = np.zeros(4)
    linear = np.zeros(4)
    for row in Xc:
        touched = np.flatnonzero(row)
        if len(touched) == 0:
            continue
        last[touched[-1]] += 1
        first[touched[0]] += 1
        linear[touched] += 1 / len(touched)
    return last, first, linear


def shapley(X, conv):
    """Shapley credit for the coalition game v(S) = excess conversions of channel set S.

    v(S) sums, over every exposure pattern T that is a subset of S, the users with pattern T
    times (conversion rate of T - conversion rate of the unexposed). This is the usual
    observational "data-driven attribution" construction: it is not causal.
    """
    k = X.shape[1]
    keys = X @ (1 << np.arange(k))
    rate = {m: conv[keys == m].mean() for m in range(2**k) if np.any(keys == m)}
    count = {m: int(np.sum(keys == m)) for m in rate}
    base = rate[0]

    def v(S: int) -> float:
        return sum(count[m] * (rate[m] - base) for m in rate if m and (m & S) == m)

    phi = np.zeros(k)
    for i in range(k):
        others = [j for j in range(k) if j != i]
        for size in range(k):
            for combo in combinations(others, size):
                S = sum(1 << j for j in combo)
                w = factorial(size) * factorial(k - size - 1) / factorial(k)
                phi[i] += w * (v(S | (1 << i)) - v(S))
    return phi


def example_1_attribution() -> None:
    X, conv, truth = simulate_journeys()
    last, first, linear = rule_based(X, conv)
    phi = shapley(X, conv)
    no_touch = int(conv[X.sum(axis=1) == 0].sum())
    total = conv.sum()
    true_vec = np.array([truth[c] for c in CHANNELS])

    def share(v):
        return v / v.sum()

    print(f"ex1 users=200000 conversions={total} with no touch={no_touch}")
    print("ex1 channel    last  first  linear  shapley  true-incremental (shares)")
    for j, c in enumerate(CHANNELS):
        print(
            f"ex1 {c:8s} {share(last)[j]:6.3f} {share(first)[j]:6.3f} {share(linear)[j]:7.3f} "
            f"{share(phi)[j]:8.3f} {share(true_vec)[j]:8.3f}"
        )
    print("ex1 true incremental conversions " + " ".join(f"{c}={truth[c]:.0f}" for c in CHANNELS))
    print(
        "ex1 shapley conversions "
        + " ".join(f"{c}={p:.0f}" for c, p in zip(CHANNELS, phi, strict=True))
    )
    s_last, s_phi, s_true = share(last), share(phi), share(true_vec)
    assert total == 10144 and no_touch == 597
    assert [round(v, 3) for v in s_last] == [0.074, 0.103, 0.143, 0.679]
    assert [round(v, 3) for v in share(first)] == [0.579, 0.207, 0.095, 0.119]
    assert [round(v, 3) for v in share(linear)] == [0.279, 0.207, 0.163, 0.35]
    assert [round(v, 3) for v in s_phi] == [0.243, 0.174, 0.147, 0.436]
    assert [round(v, 3) for v in s_true] == [0.478, 0.187, 0.281, 0.054]
    assert [round(truth[c]) for c in CHANNELS] == [1020, 399, 600, 116]
    assert round(true_vec.sum()) == 2134
    assert round(phi.sum()) == 6389, "efficiency: credits add up to v(all channels)"
    assert s_last[3] > 2.5 * s_true[3], "last touch hands search the credit for intent"


def example_2_geo_experiment() -> None:
    """60 geos, half randomly get the campaign for 8 weeks; true lift is 4 percent of sales."""
    rng = np.random.default_rng(1)
    n = 60
    size = rng.lognormal(10, 0.8, n)  # weekly baseline sales per geo
    pre = size * rng.lognormal(0, 0.05, n)
    treat = np.zeros(n, dtype=bool)
    treat[rng.permutation(n)[: n // 2]] = True
    post = size * rng.lognormal(0, 0.05, n) * np.where(treat, 1.04, 1.0)
    spend = 0.02 * size * treat  # spend proportional to geo size
    naive = post[treat].mean() / post[~treat].mean() - 1
    Xr = sm.add_constant(np.column_stack([np.log(pre), treat.astype(float)]))
    fit = sm.OLS(np.log(post), Xr).fit(cov_type="HC1")
    lift, se = fit.params[2], fit.bse[2]
    true_iroas = (post[treat] * (1 - 1 / 1.04)).sum() / spend.sum()

    def iroas(log_lift: float) -> float:
        return float((post[treat] * (1 - np.exp(-log_lift))).sum() / spend.sum())

    lo, hi = lift - 1.96 * se, lift + 1.96 * se
    print(f"ex2 naive post-period difference in means={naive:+.3f}")
    print(f"ex2 log(post) ~ log(pre) + treat: lift={lift:.4f} se={se:.4f} CI=[{lo:.4f}, {hi:.4f}]")
    print(
        f"ex2 iROAS={iroas(lift):.2f} CI=[{iroas(lo):.2f}, {iroas(hi):.2f}] "
        f"(truth {true_iroas:.2f})"
    )
    assert round(naive, 3) == 0.576
    assert abs(lift - 0.0689) < 0.0001 and abs(se - 0.0181) < 0.0001
    assert abs(lo - 0.034) < 0.001 and abs(hi - 0.104) < 0.001
    assert lo < np.log(1.04) < hi and round(np.log(1.04), 3) == 0.039
    assert abs(iroas(lift) - 3.47) < 0.01 and round(true_iroas, 2) == 2.01
    assert abs(iroas(lo) - 1.72) < 0.01 and abs(iroas(hi) - 5.16) < 0.01


def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    out = np.zeros_like(x)
    carry = 0.0
    for t, v in enumerate(x):
        carry = v + decay * carry
        out[t] = carry
    return out


def hill(x: np.ndarray, half: float) -> np.ndarray:
    return x / (x + half)


TRUE_MMM = {
    "tv": dict(beta=900.0, decay=0.7, half=150.0),
    "search": dict(beta=500.0, decay=0.1, half=40.0),
    "social": dict(beta=300.0, decay=0.3, half=60.0),
}


def simulate_mmm(weeks: int = 156, seed: int = 2):
    rng = np.random.default_rng(seed)
    t = np.arange(weeks)
    spend = {
        "tv": np.where(rng.random(weeks) < 0.4, rng.uniform(50, 160, weeks), 0.0),
        "search": rng.uniform(10, 60, weeks),
        "social": rng.uniform(0, 80, weeks),
    }
    base = 2000 + 2.0 * t + 150 * np.sin(2 * np.pi * t / 52)
    contrib = {
        c: p["beta"] * hill(adstock(spend[c], p["decay"]), p["half"]) for c, p in TRUE_MMM.items()
    }
    sales = base + sum(contrib.values()) + rng.normal(0, 40, weeks)
    return t, spend, sales, contrib


def mmm_predict(params, t, spend):
    intercept, trend, season_s, season_c = params[:4]
    y = (
        intercept
        + trend * t
        + season_s * np.sin(2 * np.pi * t / 52)
        + season_c * np.cos(2 * np.pi * t / 52)
    )
    for k, c in enumerate(TRUE_MMM):
        beta, decay, half = params[4 + 3 * k : 7 + 3 * k]
        y = y + beta * hill(adstock(spend[c], decay), half)
    return y


def example_3_mmm_and_budget() -> None:
    t, spend, sales, contrib = simulate_mmm()
    x0 = np.array([1800, 1, 0, 0] + [500, 0.5, 80] * 3, dtype=float)
    lo = [0, -50, -1000, -1000] + [0, 0, 5] * 3
    hi = [5000, 50, 1000, 1000] + [5000, 0.95, 1000] * 3
    fit = least_squares(lambda p: mmm_predict(p, t, spend) - sales, x0, bounds=(lo, hi))
    p = fit.x
    resid_sd = np.std(fit.fun)
    est = {
        c: dict(beta=p[4 + 3 * k], decay=p[5 + 3 * k], half=p[6 + 3 * k])
        for k, c in enumerate(TRUE_MMM)
    }
    for c in TRUE_MMM:
        e, tr = est[c], TRUE_MMM[c]
        print(
            f"ex3 {c:6s} decay={e['decay']:.2f} (true {tr['decay']}) half={e['half']:.0f} "
            f"(true {tr['half']:.0f}) beta={e['beta']:.0f} (true {tr['beta']:.0f})"
        )
    roi_true = {c: contrib[c].sum() / spend[c].sum() for c in TRUE_MMM}
    roi_est = {
        c: (est[c]["beta"] * hill(adstock(spend[c], est[c]["decay"]), est[c]["half"])).sum()
        / spend[c].sum()
        for c in TRUE_MMM
    }
    print(
        "ex3 ROI (incremental sales per unit spend) "
        + " ".join(f"{c}={roi_est[c]:.2f} (true {roi_true[c]:.2f})" for c in TRUE_MMM)
    )
    # Naive linear regression on raw spend ignores carryover and saturation.
    Xl = sm.add_constant(
        np.column_stack(
            [t, np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52)]
            + [spend[c] for c in TRUE_MMM]
        )
    )
    lin = sm.OLS(sales, Xl).fit()
    roi_lin = dict(zip(TRUE_MMM, lin.params[4:], strict=True))
    print("ex3 naive linear ROI " + " ".join(f"{c}={v:.2f}" for c, v in roi_lin.items()))
    print(f"ex3 residual sd={resid_sd:.1f} (noise sd 40)")

    # Budget allocation: steady-state weekly response to constant spend s is beta*hill(s/(1-decay)).
    budget = sum(spend[c].mean() for c in TRUE_MMM)
    current = np.array([spend[c].mean() for c in TRUE_MMM])

    def response(alloc, params):
        return sum(
            params[c]["beta"] * hill(np.array(a / (1 - params[c]["decay"])), params[c]["half"])
            for a, c in zip(alloc, TRUE_MMM, strict=True)
        )

    cons = ({"type": "eq", "fun": lambda a: a.sum() - budget},)
    opt = minimize(
        lambda a: -response(a, est),
        current,
        bounds=[(0, budget)] * 3,
        constraints=cons,
        method="SLSQP",
    )
    alloc = opt.x
    gain_est = response(alloc, est) / response(current, est) - 1
    gain_true = response(alloc, TRUE_MMM) / response(current, TRUE_MMM) - 1
    print(
        f"ex3 weekly budget={budget:.1f} current={np.round(current, 1).tolist()} "
        f"optimal={np.round(alloc, 1).tolist()}"
    )
    print(f"ex3 media-driven sales gain: model says {gain_est:+.1%}, truth {gain_true:+.1%}")
    eps = 1e-3
    marg = [
        (response(alloc + eps * np.eye(3)[k], est) - response(alloc, est)) / eps for k in range(3)
    ]
    print(
        "ex3 marginal response per extra unit at the optimum " + " ".join(f"{m:.2f}" for m in marg)
    )
    assert fit.success and abs(resid_sd - 40.0) < 0.1
    fitted = {"tv": (0.70, 162, 9.26), "search": (0.03, 19, 8.21), "social": (0.30, 65, 3.26)}
    for c, (decay, half, roi) in fitted.items():
        assert abs(est[c]["decay"] - decay) < 0.01 and abs(est[c]["half"] - half) < 1, c
        assert abs(roi_est[c] - roi) < 0.01, c
    assert {c: round(v, 2) for c, v in roi_true.items()} == {
        "tv": 9.46,
        "search": 6.76,
        "social": 3.38,
    }
    assert all(
        abs(roi_lin[c] - v) < 0.01 for c, v in {"tv": 1.69, "search": 4.41, "social": 1.66}.items()
    )
    assert round(1 / (1 - TRUE_MMM["tv"]["decay"]), 1) == 3.3
    print(f"ex3 search ROI overstatement={roi_est['search'] / roi_true['search'] - 1:.3f}")
    assert round(roi_est["search"] / roi_true["search"] - 1, 1) == 0.2
    assert round(budget, 1) == 117.8
    assert np.round(current, 1).tolist() == [40.0, 35.2, 42.7]
    assert np.allclose(alloc, [66.7, 32.4, 18.7], atol=0.1)
    assert abs(gain_est - 0.057) < 0.001 and abs(gain_true - 0.055) < 0.001
    assert abs(np.mean(marg) - 3.32) < 0.01
    assert max(marg) - min(marg) < 0.05, "at the optimum every channel's marginal return is equal"


if __name__ == "__main__":
    example_1_attribution()
    example_2_geo_experiment()
    example_3_mmm_and_budget()
