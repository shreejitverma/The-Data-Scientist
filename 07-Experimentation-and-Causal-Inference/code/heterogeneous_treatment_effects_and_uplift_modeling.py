"""Numbers quoted in 12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md.

Run from this folder: python heterogeneous_treatment_effects_and_uplift_modeling.py [--figures]

A randomized coupon test with a known, heterogeneous effect on conversion. The effect is
positive for some customers (persuadables) and negative for others (sleeping dogs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

VALUE, COST = 10.0, 1.0  # value of a conversion, cost of a coupon


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def simulate(n: int, rng):
    x = rng.normal(size=(n, 5))
    base = -1.5 + 0.8 * x[:, 0] + 0.5 * x[:, 1]
    delta = 0.9 * x[:, 2] + 0.4 * (x[:, 3] > 0) - 0.3
    p0, p1 = sigmoid(base), sigmoid(base + delta)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < np.where(t == 1, p1, p0)).astype(int)
    return x, t, y, p1 - p0, p1


def clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)


def reg():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)


def fit_learners(x, t, y, x_test) -> dict[str, np.ndarray]:
    # S-learner: one model, treatment as a feature.
    s = clf().fit(np.column_stack([x, t]), y)
    n_test = len(x_test)
    tau_s = (
        s.predict_proba(np.column_stack([x_test, np.ones(n_test)]))[:, 1]
        - s.predict_proba(np.column_stack([x_test, np.zeros(n_test)]))[:, 1]
    )
    # T-learner: one model per arm.
    m0 = clf().fit(x[t == 0], y[t == 0])
    m1 = clf().fit(x[t == 1], y[t == 1])
    tau_t = m1.predict_proba(x_test)[:, 1] - m0.predict_proba(x_test)[:, 1]
    # X-learner: impute individual effects with the other arm's model, then regress them.
    d1 = y[t == 1] - m0.predict_proba(x[t == 1])[:, 1]
    d0 = m1.predict_proba(x[t == 0])[:, 1] - y[t == 0]
    g1 = reg().fit(x[t == 1], d1)
    g0 = reg().fit(x[t == 0], d0)
    e = t.mean()  # randomized: constant propensity
    tau_x = e * g0.predict(x_test) + (1 - e) * g1.predict(x_test)
    # Response model (the classic mistake): who is most likely to convert when treated?
    resp = m1.predict_proba(x_test)[:, 1]
    return {"S-learner": tau_s, "T-learner": tau_t, "X-learner": tau_x, "response model": resp}


def qini_curve(score, t, y):
    """Incremental conversions when targeting the top fraction by score (Radcliffe's Qini)."""
    order = np.argsort(-score, kind="stable")
    tt, yy = t[order], y[order]
    n_t, n_c = np.cumsum(tt), np.cumsum(1 - tt)
    y_t, y_c = np.cumsum(yy * tt), np.cumsum(yy * (1 - tt))
    q = y_t - y_c * np.divide(n_t, n_c, out=np.zeros(len(n_t)), where=n_c > 0)
    frac = np.arange(1, len(score) + 1) / len(score)
    return frac, q


def qini_coefficient(score, t, y) -> float:
    frac, q = qini_curve(score, t, y)
    random_line = frac * q[-1]
    return float(np.trapezoid(q - random_line, frac))


def run():
    rng = np.random.default_rng(120)
    x, t, y, tau, _ = simulate(30_000, rng)
    xt, tt, yt, taut, _ = simulate(30_000, rng)
    # One thread: deterministic and fast even on a busy machine.
    with threadpool_limits(limits=1):
        preds = fit_learners(x, t, y, xt)
    return (x, t, y, tau), (xt, tt, yt, taut), preds


def example_1_population(train, test) -> None:
    _, t, y, tau = train
    ate_hat = y[t == 1].mean() - y[t == 0].mean()
    share_neg = np.mean(tau < 0)
    share_profitable = np.mean(tau > COST / VALUE)
    print(f"ex1 true ATE={tau.mean():.4f} estimated from the A/B test={ate_hat:.4f}")
    print(f"ex1 share with negative effect={share_neg:.3f}")
    print(f"ex1 share worth a coupon={share_profitable:.3f}")
    assert round(tau.mean(), 4) == 0.0099 and round(ate_hat, 4) == 0.0073
    assert round(share_neg, 3) == 0.543 and round(share_profitable, 3) == 0.213


def example_2_learners(test, preds) -> None:
    _, tt, yt, taut = test
    rows = {}
    for name in ("S-learner", "T-learner", "X-learner"):
        p = preds[name]
        pehe = np.sqrt(np.mean((p - taut) ** 2))
        corr = np.corrcoef(p, taut)[0, 1]
        rows[name] = (pehe, corr, qini_coefficient(p, tt, yt))
    rows["response model"] = (
        np.nan,
        np.corrcoef(preds["response model"], taut)[0, 1],
        qini_coefficient(preds["response model"], tt, yt),
    )
    rows["oracle (true effect)"] = (0.0, 1.0, qini_coefficient(taut, tt, yt))
    rows["random"] = (
        np.nan,
        0.0,
        qini_coefficient(np.random.default_rng(0).random(len(tt)), tt, yt),
    )
    for k, (pehe, corr, qc) in rows.items():
        print(f"ex2 {k:21s} PEHE={pehe:.4f} corr with true effect={corr:+.3f} Qini={qc:+.1f}")
    assert rows["X-learner"][0] < rows["S-learner"][0] < rows["T-learner"][0]
    assert rows["oracle (true effect)"][2] > rows["X-learner"][2] > rows["response model"][2]
    for name, score in [("oracle", taut), ("X-learner", preds["X-learner"])]:
        frac, q = qini_curve(score, tt, yt)
        peak = frac[np.argmax(q)]
        print(f"ex2 {name} Qini peaks at {peak:.0%} targeted: {q.max():.0f} vs {q[-1]:.0f} for all")
        assert 0.3 < peak < 0.5 and q.max() > 6 * q[-1]
        assert (round(peak, 2), round(q.max()), round(q[-1])) in [
            (0.37, 875, 119),
            (0.45, 849, 119),
        ]
    got = {
        k: (round(float(v[0]), 4), round(float(v[1]), 3), round(v[2], 1)) for k, v in rows.items()
    }
    assert got["S-learner"] == (0.0518, 0.935, 557.7)
    assert got["T-learner"] == (0.0619, 0.911, 531.0)
    assert got["X-learner"] == (0.042, 0.956, 572.4)
    assert got["response model"][1:] == (0.656, 373.9)
    assert got["oracle (true effect)"][2] == 592.4 and got["random"][2] == -24.8
    assert round(1 - 572.4 / 592.4, 3) == 0.034 and 1 - 373.9 / 592.4 > 1 / 3


def example_3_targeting(test, preds) -> None:
    """Expected profit per 10,000 customers of each policy, scored with the true effects."""
    xt, tt, yt, taut = test
    scale = 10_000 / len(taut)

    def profit(treat: np.ndarray) -> float:
        return float(np.sum(treat * (VALUE * taut - COST)) * scale)

    policies = {
        "treat nobody": np.zeros(len(taut), bool),
        "treat everyone": np.ones(len(taut), bool),
        "top 20% by response model": preds["response model"]
        >= np.quantile(preds["response model"], 0.8),
        "X-learner: treat if uplift > cost/value": preds["X-learner"] > COST / VALUE,
        "oracle: treat if true uplift > cost/value": taut > COST / VALUE,
    }
    for k, v in policies.items():
        print(f"ex3 {k:42s} treated={v.mean():.3f} profit={profit(v):9.1f}")
    res = {k: round(profit(v)) for k, v in policies.items()}
    assert list(res.values()) == [0, -8_827, 1_558, 2_444, 2_585], res
    v = list(res.values())
    assert round(v[3] / v[4], 3) == 0.945 and round(v[3] / v[2] - 1, 2) == 0.57
    assert round(policies["X-learner: treat if uplift > cost/value"].mean(), 3) == 0.206
    assert round(policies["oracle: treat if true uplift > cost/value"].mean(), 3) == 0.219


def figure(out: Path, test, preds) -> None:
    import matplotlib.pyplot as plt

    _, tt, yt, taut = test
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, score, ls in [
        ("oracle (true effect)", taut, "-"),
        ("X-learner", preds["X-learner"], "-"),
        ("response model", preds["response model"], "--"),
    ]:
        frac, q = qini_curve(score, tt, yt)
        ax.plot(frac * 100, q, ls=ls, label=name)
    ax.plot([0, 100], [0, q[-1]], color="grey", ls=":", label="random targeting")
    ax.set(
        xlabel="Customers targeted, ranked by score (percent)",
        ylabel="Incremental conversions (Qini)",
        title="Qini curves on 30,000 test customers",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    tr, te, pr = run()
    example_1_population(tr, te)
    example_2_learners(te, pr)
    example_3_targeting(te, pr)
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "qini-curves.png", te, pr)
