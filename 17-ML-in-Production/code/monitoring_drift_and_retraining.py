"""Numbers quoted in 05-Monitoring-Drift-and-Retraining.md.

Run from this folder: python monitoring_drift_and_retraining.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, floor: float = 1e-4) -> float:
    """Population Stability Index on decile bins of the reference sample."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(reference, edges)[0] / len(reference)
    a = np.histogram(current, edges)[0] / len(current)
    e, a = np.clip(e, floor, None), np.clip(a, floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def sample(n: int, rng, shift: float = 0.0, prior: float | None = None, concept: bool = False):
    """Reference joint: x ~ N(0, I), y ~ Bernoulli(sigmoid(1.5 x1 - 1.8)).

    covariate shift: move the mean of x1, keep P(y|x).
    label shift: resample to a new P(y), keep P(x|y).
    concept drift: keep P(x), change P(y|x) so that x2 carries the signal instead of x1.
    """
    if prior is not None:
        X, y = sample(20 * n, rng)
        n_pos = int(round(prior * n))
        pos = rng.choice(np.flatnonzero(y == 1), n_pos, replace=False)
        neg = rng.choice(np.flatnonzero(y == 0), n - n_pos, replace=False)
        idx = rng.permutation(np.concatenate([pos, neg]))
        return X[idx], y[idx]
    X = rng.normal(0, 1, (n, 2))
    X[:, 0] += shift
    w = np.array([0.0, 1.5]) if concept else np.array([1.5, 0.0])
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w - 1.8)))).astype(int)
    return X, y


def example_1_three_kinds_of_drift() -> None:
    rng = np.random.default_rng(0)
    X_ref, y_ref = sample(20_000, rng)
    model = LogisticRegression().fit(X_ref, y_ref)
    p_ref = model.predict_proba(X_ref)[:, 1]
    scenarios = {
        "none": sample(5000, rng),
        "covariate shift": sample(5000, rng, shift=0.5),
        "label shift": sample(5000, rng, prior=0.35),
        "concept drift": sample(5000, rng, concept=True),
    }
    rows = {}
    for name, (X, y) in scenarios.items():
        p = model.predict_proba(X)[:, 1]
        ks = stats.ks_2samp(X_ref[:, 0], X[:, 0])
        rows[name] = {
            "psi_x1": psi(X_ref[:, 0], X[:, 0]),
            "ks_x1": ks.statistic,
            "ks_p": ks.pvalue,
            "psi_pred": psi(p_ref, p),
            "auc": roc_auc_score(y, p),
            "mean_p": p.mean(),
            "rate": y.mean(),
        }
        r = rows[name]
        print(
            f"ex1 {name:16s} PSI(x1)={r['psi_x1']:.3f} KS={r['ks_x1']:.3f} p={r['ks_p']:.1e} "
            f"PSI(pred)={r['psi_pred']:.3f} AUC={r['auc']:.3f} "
            f"mean p={r['mean_p']:.3f} rate={r['rate']:.3f}"
        )
    print(f"ex1 reference AUC={roc_auc_score(y_ref, p_ref):.3f} base rate={y_ref.mean():.3f}")
    assert round(y_ref.mean(), 3) == 0.217
    assert abs(roc_auc_score(y_ref, p_ref) - 0.82) < 0.01
    r = {k: {m: round(v, 3) for m, v in d.items() if m != "ks_p"} for k, d in rows.items()}
    exact = {
        "none": (0.002, 0.013, 0.217),
        "covariate shift": (0.225, 0.192, 0.319),
        "label shift": (0.030, 0.076, 0.350),
        "concept drift": (0.001, 0.017, 0.212),
    }
    fitted = {
        "none": (0.82, 0.21),
        "covariate shift": (0.82, 0.32),
        "label shift": (0.82, 0.25),
        "concept drift": (0.50, 0.21),
    }
    for name in rows:
        assert (r[name]["psi_x1"], r[name]["ks_x1"], r[name]["rate"]) == exact[name]
        auc, mean_p = fitted[name]
        assert abs(rows[name]["auc"] - auc) < 0.01 and abs(rows[name]["mean_p"] - mean_p) < 0.01
    assert rows["concept drift"]["ks_p"] > 0.05 and rows["covariate shift"]["ks_p"] < 1e-100


def example_2_psi_thresholds() -> None:
    """Fixed 0.1/0.25 rule versus a threshold calibrated to the window size by resampling."""
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 50_000)
    expected = {200: (0.0453, 0.1013, 0.0897), 5000: (0.0018, 0.0042, 0.0295)}
    for n in (200, 5000):
        null = [psi(reference, rng.choice(reference, n)) for _ in range(500)]
        p99 = np.percentile(null, 99)
        shifted = rng.normal(0.15, 1, n)
        print(
            f"ex2 n={n:5d} null PSI mean={np.mean(null):.4f} p99={p99:.4f} "
            f"P(null > 0.1)={np.mean(np.array(null) > 0.1):.3f} "
            f"PSI for 0.15 sd shift={psi(reference, shifted):.4f}"
        )
        got = (np.mean(null), p99, psi(reference, shifted))
        assert tuple(round(float(v), 4) for v in got) == expected[n]
        theory = 9 / n
        print(f"ex2 n={n:5d} (B-1)/n={theory:.4f}")
        assert abs(np.mean(null) - theory) / theory < 0.05, "null mean ~ (B-1)/n"


def stream(days: int, per_day: int, rng):
    """Gradual concept drift: the true weight vector rotates 90 degrees over the period."""
    X, y, day = [], [], []
    for d in range(days):
        angle = np.pi / 2 * d / (days - 1)
        w = 2.0 * np.array([np.cos(angle), np.sin(angle)])
        Xd = rng.normal(0, 1, (per_day, 2))
        yd = (rng.random(per_day) < 1 / (1 + np.exp(-(Xd @ w)))).astype(int)
        X.append(Xd)
        y.append(yd)
        day.append(np.full(per_day, d))
    return np.vstack(X), np.concatenate(y), np.concatenate(day)


def simulate_policy(policy: str, X, y, day, label_delay: int, days: int, score_from: int):
    """Mean daily accuracy from day score_from on of a deployed model under a retraining policy."""

    def train(upto: int):
        # Only rows whose labels have arrived, from the last 30 labeled days.
        lo = max(0, upto - label_delay - 30)
        mask = (day >= lo) & (day < upto - label_delay)
        return LogisticRegression().fit(X[mask], y[mask])

    model, deployed_at, retrains = train(30 + label_delay), 30 + label_delay, 0
    baseline_acc, acc = None, []
    for d in range(30 + label_delay, days):
        mask = day == d
        if d >= score_from:
            acc.append(np.mean(model.predict(X[mask]) == y[mask]))
        labeled_day = d - label_delay  # today we learn the labels of this day
        if policy == "periodic" and d - deployed_at >= 30:
            model, deployed_at, retrains = train(d + 1), d, retrains + 1
            baseline_acc = None
        elif policy == "triggered" and labeled_day >= deployed_at + 7:
            window = (day > labeled_day - 7) & (day <= labeled_day)
            recent = np.mean(model.predict(X[window]) == y[window])
            if baseline_acc is None:
                baseline_acc = recent
            elif recent < baseline_acc - 0.03:
                model, deployed_at, retrains = train(d + 1), d, retrains + 1
                baseline_acc = None
    return float(np.mean(acc)), retrains


def example_3_retraining_policies() -> None:
    rng = np.random.default_rng(2)
    days = 360
    X, y, day = stream(days, 400, rng)
    score_from = 60
    got = {}
    for delay in (0, 30):
        for policy in ("never", "periodic", "triggered"):
            mean_acc, retrains = simulate_policy(policy, X, y, day, delay, days, score_from)
            got[(delay, policy)] = (mean_acc, retrains)
            print(f"ex3 delay={delay:2d} {policy:9s} mean acc={mean_acc:.4f} retrains={retrains}")
    expected = {
        (0, "never"): (0.66, 0),
        (0, "periodic"): (0.78, 10),
        (0, "triggered"): (0.76, 3),
        (30, "never"): (0.66, 0),
        (30, "periodic"): (0.76, 9),
        (30, "triggered"): (0.75, 3),
    }
    for key, (acc, retrains) in expected.items():
        assert abs(got[key][0] - acc) < 0.01 and got[key][1] == retrains
    for delay in (0, 30):
        gap = got[(delay, "periodic")][0] - got[(delay, "triggered")][0]
        assert 0.005 < gap < 0.02, "the trigger gives up about a point of accuracy"
        assert got[(delay, "triggered")][0] - got[(delay, "never")][0] > 0.05
        fewer = 1 - got[(delay, "triggered")][1] / got[(delay, "periodic")][1]
        print(f"ex3 delay={delay:2d} trigger needs {fewer:.0%} fewer retrains than the schedule")
        assert round(100 * fewer) == {0: 70, 30: 67}[delay]
    assert got[(0, "never")][0] == got[(30, "never")][0], "the frozen model is the same fit"
    for policy in ("periodic", "triggered"):
        cost = got[(0, policy)][0] - got[(30, policy)][0]
        print(f"ex3 label delay cost {policy:9s} {cost:.4f}")
        assert 0.005 < cost < 0.02, "label delay costs each retraining policy about a point"


def example_4_detection_delay() -> None:
    """Abrupt concept drift at day 100: when does a labeled-accuracy monitor notice?"""
    rng = np.random.default_rng(3)
    per_day, change = 400, 100
    X_ref, y_ref = sample(20_000, rng)
    model = LogisticRegression().fit(X_ref, y_ref)
    daily = []
    for d in range(200):
        X, y = sample(per_day, rng, concept=d >= change)
        daily.append(np.mean(model.predict(X) == y))
    daily = np.array(daily)
    base, sd = daily[:change].mean(), daily[:change].std(ddof=1)
    for delay in (0, 30):
        alarm = None
        for today in range(7, 200):
            last = today - delay  # newest day whose labels are known
            if last < 6:
                continue
            if daily[last - 6 : last + 1].mean() < base - 3 * sd / np.sqrt(7):
                alarm = today
                break
        lag = alarm - change
        print(f"ex4 label delay={delay:2d}: alarm on day {alarm}, {lag} day(s) after change")
        assert lag == {0: 1, 30: 31}[delay]


if __name__ == "__main__":
    example_1_three_kinds_of_drift()
    example_2_psi_thresholds()
    example_3_retraining_policies()
    example_4_detection_delay()
