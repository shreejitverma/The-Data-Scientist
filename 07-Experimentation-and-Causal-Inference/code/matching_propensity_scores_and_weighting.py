"""Numbers quoted in 09-Matching-Propensity-Scores-and-Weighting.md.

Run from this folder: python matching_propensity_scores_and_weighting.py

Simulated loyalty-program data with a known effect: tau(x) = 2 + x1, so the ATE is 2 and the
ATT is larger because high-x1 customers enroll more. Confounding runs through x1, x2**2 and x3.
"""

from __future__ import annotations

import numpy as np

Z = 1.959963984540054


def simulate(n: int, rng: np.random.Generator, overlap: float = 1.0):
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = (rng.random(n) < 0.4).astype(float)
    logit = -1.0 + overlap * (0.8 * x1 + 0.6 * x2**2 + 0.7 * x3)
    e = 1 / (1 + np.exp(-logit))
    t = (rng.random(n) < e).astype(float)
    tau = 2.0 + x1
    y0 = 5 + 3 * x1 + 2 * x2**2 + 1.5 * x3 + rng.normal(0, 2, n)
    y = y0 + tau * t
    return {"x1": x1, "x2": x2, "x3": x3, "t": t, "y": y, "tau": tau, "e": e}


def features(d: dict, correct: bool, drop_x3: bool = False) -> np.ndarray:
    cols = [d["x1"], d["x2"]] + ([d["x2"] ** 2] if correct else [])
    if not drop_x3:
        cols.append(d["x3"])
    return np.column_stack(cols)


def logistic(X: np.ndarray, t: np.ndarray, iters: int = 25) -> np.ndarray:
    """Unpenalized logistic regression by Newton-Raphson; returns fitted probabilities."""
    Xc = np.column_stack([np.ones(len(t)), X])
    beta = np.zeros(Xc.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xc @ beta))
        grad = Xc.T @ (t - p)
        hess = (Xc * (p * (1 - p))[:, None]).T @ Xc
        beta += np.linalg.solve(hess, grad)
    return 1 / (1 + np.exp(-Xc @ beta))


def outcome_preds(X: np.ndarray, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate linear regressions in each arm, predicted for everyone."""
    Xc = np.column_stack([np.ones(len(y)), X])
    preds = []
    for arm in (0, 1):
        b = np.linalg.lstsq(Xc[t == arm], y[t == arm], rcond=None)[0]
        preds.append(Xc @ b)
    return preds[0], preds[1]


def ipw(t, y, e) -> tuple[float, float]:
    """Horvitz-Thompson and Hajek (normalized) inverse-probability-weighted ATE."""
    w1, w0 = t / e, (1 - t) / (1 - e)
    ht = np.mean(w1 * y) - np.mean(w0 * y)
    hajek = np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)
    return ht, hajek


def aipw(t, y, e, m0, m1) -> tuple[float, float]:
    """Augmented IPW (doubly robust) ATE and its influence-function standard error."""
    phi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    return phi.mean(), phi.std(ddof=1) / np.sqrt(len(y))


def match_att(t, y, e) -> tuple[float, float]:
    """1:1 nearest-neighbour matching on the logit propensity, with replacement and a caliper."""
    lg = np.log(e / (1 - e))
    caliper = 0.2 * lg.std()
    ci = np.flatnonzero(t == 0)
    order = ci[np.argsort(lg[ci])]
    sorted_lg = lg[order]
    treated = np.flatnonzero(t == 1)
    pos = np.clip(np.searchsorted(sorted_lg, lg[treated]), 1, len(order) - 1)
    left, right = sorted_lg[pos - 1], sorted_lg[pos]
    use_left = np.abs(lg[treated] - left) <= np.abs(lg[treated] - right)
    match = np.where(use_left, order[pos - 1], order[pos])
    dist = np.abs(lg[treated] - lg[match])
    ok = dist <= caliper
    return float(np.mean(y[treated[ok]] - y[match[ok]])), float(ok.mean())


def smd(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones_like(x) if w is None else w
    m1 = np.average(x[t == 1], weights=w[t == 1])
    m0 = np.average(x[t == 0], weights=w[t == 0])
    v1, v0 = x[t == 1].var(ddof=1), x[t == 0].var(ddof=1)  # unweighted pooled sd
    return float((m1 - m0) / np.sqrt((v1 + v0) / 2))


def example_1_estimators() -> None:
    rng = np.random.default_rng(90)
    d = simulate(20_000, rng)
    t, y = d["t"], d["y"]
    ate_sample = d["tau"].mean()
    att_sample = d["tau"][t == 1].mean()
    naive = y[t == 1].mean() - y[t == 0].mean()
    Xw = np.column_stack([np.ones_like(y), t, features(d, correct=False)])
    ols_wrong = np.linalg.lstsq(Xw, y, rcond=None)[0][1]
    e_ok, e_bad = logistic(features(d, True), t), logistic(features(d, False), t)
    m0_ok, m1_ok = outcome_preds(features(d, True), t, y)
    m0_bad, m1_bad = outcome_preds(features(d, False), t, y)
    ht, hajek = ipw(t, y, e_ok)
    att_match, kept = match_att(t, y, e_ok)
    dr = {
        "both right": aipw(t, y, e_ok, m0_ok, m1_ok),
        "outcome wrong, PS right": aipw(t, y, e_ok, m0_bad, m1_bad),
        "outcome right, PS wrong": aipw(t, y, e_bad, m0_ok, m1_ok),
        "both wrong": aipw(t, y, e_bad, m0_bad, m1_bad),
    }
    print(
        f"ex1 treated share={t.mean():.3f} sample ATE={ate_sample:.3f} sample ATT={att_sample:.3f}"
    )
    print(f"ex1 naive={naive:.3f} linear regression (no x2^2)={ols_wrong:.3f}")
    print(f"ex1 IPW Horvitz-Thompson={ht:.3f} Hajek={hajek:.3f}")
    print(f"ex1 PS matching ATT={att_match:.3f} (treated kept within caliper {kept:.3f})")
    for k, (est, se) in dr.items():
        print(f"ex1 AIPW {k:24s} {est:.3f} (se {se:.3f})")
    assert round(t.mean(), 3) == 0.463 and abs(kept - 0.992) < 1e-3
    assert round(ate_sample, 3) == 1.988 and round(att_sample, 3) == 2.341
    assert round(naive, 3) == 6.099 and abs(ols_wrong - 3.815) < 1e-3
    assert round(naive / ate_sample, 1) == 3.1 and round(ols_wrong / ate_sample - 1, 2) == 0.92
    assert abs(ht - 2) < 0.15 and abs(hajek - 2) < 0.1
    assert abs(att_match - att_sample) < 0.15
    for k in ("both right", "outcome wrong, PS right", "outcome right, PS wrong"):
        est, se = dr[k]
        assert abs(est - ate_sample) < 2.5 * se, k
    assert abs(dr["both wrong"][0] - ate_sample) > 5 * dr["both wrong"][1]
    got = np.array(list(dr.values()))
    assert np.allclose(got[:, 0], [1.948, 1.979, 1.972, 3.807], rtol=0, atol=1e-3), got
    assert np.allclose(got[:, 1], [0.039, 0.118, 0.032, 0.057], rtol=0, atol=1e-3), got
    assert np.allclose([ht, hajek, att_match], [1.897, 1.933, 2.305], rtol=0, atol=1e-3)


def example_2_balance() -> None:
    rng = np.random.default_rng(90)
    d = simulate(20_000, rng)
    t = d["t"]
    e = logistic(features(d, True), t)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    rows = {"x1": d["x1"], "x2^2": d["x2"] ** 2, "x3": d["x3"]}
    before = {k: smd(v, t) for k, v in rows.items()}
    after = {k: smd(v, t, w) for k, v in rows.items()}
    ess = {arm: w[t == arm].sum() ** 2 / (w[t == arm] ** 2).sum() for arm in (0, 1)}
    print("ex2 SMD before: " + ", ".join(f"{k}={v:.3f}" for k, v in before.items()))
    print("ex2 SMD after IPW: " + ", ".join(f"{k}={v:.3f}" for k, v in after.items()))
    print(f"ex2 effective sample size: control={ess[0]:,.0f} treated={ess[1]:,.0f}")
    assert all(abs(v) > 0.1 for v in before.values())
    assert all(abs(v) < 0.05 for v in after.values())
    assert [round(v, 2) for v in before.values()] == [0.70, 0.58, 0.28]
    assert np.allclose(list(after.values()), [-0.014, 0.012, -0.011], rtol=0, atol=1e-3)
    assert abs(ess[1] - 6_261) < 1 and abs(ess[0] - 5_486) < 1
    print(f"ex2 arm sizes: treated={int(t.sum()):,} control={int((1 - t).sum()):,}")
    assert int(t.sum()) == 9_258 and int((1 - t).sum()) == 10_742


def example_3_coverage_and_overlap() -> None:
    """Repeated samples: AIPW coverage, and what weak overlap does to IPW."""
    rows = {}
    for label, overlap in [("good overlap", 1.0), ("weak overlap", 2.0)]:
        rng = np.random.default_rng(91)
        est_ipw, est_dr, cover, max_w = [], [], [], []
        for _ in range(200):
            d = simulate(4_000, rng, overlap)
            t, y = d["t"], d["y"]
            e = logistic(features(d, True), t)
            m0, m1 = outcome_preds(features(d, True), t, y)
            est_ipw.append(ipw(t, y, e)[1])
            dr, se = aipw(t, y, e, m0, m1)
            est_dr.append(dr)
            cover.append(abs(dr - d["tau"].mean()) < Z * se)
            max_w.append(np.max(np.where(t == 1, 1 / e, 1 / (1 - e))))
        rows[label] = (np.std(est_ipw), np.std(est_dr), np.mean(cover), np.median(max_w))
        print(
            f"ex3 {label}: sd Hajek IPW={rows[label][0]:.3f} sd AIPW={rows[label][1]:.3f} "
            f"AIPW 95% coverage={rows[label][2]:.3f} median max weight={rows[label][3]:.0f}"
        )
    good, weak = rows["good overlap"], rows["weak overlap"]
    assert 0.92 <= good[2] <= 0.98
    assert weak[0] > 3 * good[0] and weak[3] > 3 * good[3]
    assert np.allclose(good[:2], [0.264, 0.081], rtol=0, atol=1e-3)
    assert np.allclose(weak[:2], [1.130, 0.747], rtol=0, atol=1e-3)
    assert np.allclose([good[2], weak[2]], [0.965, 0.945], rtol=0, atol=1 / 200)
    assert abs(good[3] - 37) < 1 and abs(weak[3] - 115) < 1
    ratios = (good[0] / good[1], weak[0] / good[0], weak[1] / good[1], weak[3] / good[3])
    print("ex3 ratios: " + ", ".join(f"{r:.2f}" for r in ratios))
    assert 3 < ratios[0] < 3.5 and 4 < ratios[1] < 4.5 and 9 < ratios[2] < 9.5
    assert 3 < ratios[3] < 3.5


def example_4_unmeasured_confounder() -> None:
    rng = np.random.default_rng(90)
    d = simulate(20_000, rng)
    t, y = d["t"], d["y"]
    e = logistic(features(d, True, drop_x3=True), t)
    m0, m1 = outcome_preds(features(d, True, drop_x3=True), t, y)
    est, se = aipw(t, y, e, m0, m1)
    print(f"ex4 AIPW without x3 (unmeasured)={est:.3f} (se {se:.3f}); truth {d['tau'].mean():.3f}")
    assert abs(est - d["tau"].mean()) > 4 * se
    assert abs(est - 2.206) < 5e-4 and abs(se - 0.039) < 5e-4
    assert round(d["tau"].mean(), 3) == 1.988
    assert (est - d["tau"].mean()) / se > 5


if __name__ == "__main__":
    example_1_estimators()
    example_2_balance()
    example_3_coverage_and_overlap()
    example_4_unmeasured_confounder()
