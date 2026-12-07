"""Numbers quoted in 07-Customer-Analytics-Churn-CLV-and-Segmentation.md.

Run from this folder: python customer_analytics_churn_clv_and_segmentation.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TRUE = dict(r=0.25, alpha=4.0, a=0.8, b=2.5)  # close to the CDNOW fit in Fader, Hardie and Lee
CAL_END, HOLDOUT = 52.0, 26.0  # weeks


def simulate_transactions(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """BG/NBD world: Poisson repeat purchases at rate lambda; after each one, drop out w.p. p."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(TRUE["r"], 1 / TRUE["alpha"], n)
    p = rng.beta(TRUE["a"], TRUE["b"], n)
    start = rng.uniform(0, 26, n)  # acquisition week; the first purchase happens at acquisition
    spend_mean = rng.gamma(4.0, 10.0, n)
    rows = []
    for i in range(n):
        t = start[i]
        rows.append((i, t, rng.gamma(5.0, spend_mean[i] / 5.0)))
        while True:
            t += rng.exponential(1 / lam[i])
            if t > CAL_END + HOLDOUT:
                break
            rows.append((i, t, rng.gamma(5.0, spend_mean[i] / 5.0)))
            if rng.random() < p[i]:
                break
    return pd.DataFrame(rows, columns=["customer", "week", "amount"])


def summarize(tx: pd.DataFrame) -> pd.DataFrame:
    """Calibration-period summary: x repeat purchases, recency tx, age T, monetary, holdout."""
    cal = tx[tx.week <= CAL_END]
    g = cal.groupby("customer")
    first = g.week.min()
    out = pd.DataFrame(
        {
            "x": g.size() - 1,
            "t_x": g.week.max() - first,
            "T": CAL_END - first,
            "monetary": g.amount.mean(),
            "recency_weeks": CAL_END - g.week.max(),
        }
    )
    hold = tx[tx.week > CAL_END].groupby("customer")
    out["holdout_n"] = hold.size().reindex(out.index, fill_value=0)
    out["holdout_value"] = hold.amount.sum().reindex(out.index, fill_value=0.0)
    return out


def bgnbd_negll(params, x, tx, T):
    r, alpha, a, b = np.exp(params)
    ln_a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    term1 = betaln(a, b + x) - betaln(a, b) + ln_a1 - (r + x) * np.log(alpha + T)
    with np.errstate(divide="ignore", invalid="ignore"):
        term2 = betaln(a + 1, b + x - 1) - betaln(a, b) + ln_a1 - (r + x) * np.log(alpha + tx)
    ll = np.where(x > 0, np.logaddexp(term1, np.where(x > 0, term2, -np.inf)), term1)
    return -np.sum(ll)


def bgnbd_p_alive(r, alpha, a, b, x, tx, T):
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x)
    return 1 / (1 + np.where(x > 0, odds, 0.0))


def bgnbd_expected(r, alpha, a, b, x, tx, T, t):
    """Expected purchases in (T, T + t] given history (Fader, Hardie and Lee 2005, eq 10)."""
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1)
    num = num * (
        1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z)
    )
    return num * bgnbd_p_alive(r, alpha, a, b, x, tx, T)


def example_1_rfm_segments(s: pd.DataFrame) -> None:
    rfm = s.assign(frequency=s.x + 1)
    rfm["R"] = pd.qcut(-rfm.recency_weeks.rank(method="first"), 5, labels=False) + 1
    # Frequency is mostly ties (one-time buyers), so score it on fixed bins, not quintiles.
    rfm["F"] = pd.cut(rfm.frequency, [0, 1, 2, 3, 5, np.inf], labels=False) + 1
    rfm["M"] = pd.qcut(rfm.monetary.rank(method="first"), 5, labels=False) + 1

    def segment(row) -> str:
        if row.R >= 4 and row.F >= 4:
            return "champions"
        if row.R <= 2 and row.F >= 4:
            return "at risk"
        if row.R >= 4:
            return "recent"
        if row.R <= 2:
            return "lapsed"
        return "middle"

    rfm["segment"] = rfm.apply(segment, axis=1)
    table = (
        rfm.groupby("segment")
        .agg(
            customers=("x", "size"),
            buy_rate=("holdout_n", lambda v: (v > 0).mean()),
            value=("holdout_value", "mean"),
        )
        .sort_values("value", ascending=False)
    )
    table["share_of_value"] = (
        rfm.groupby("segment").holdout_value.sum() / rfm.holdout_value.sum()
    ).reindex(table.index)
    print("ex1 RFM segments and their next-26-week behavior:")
    for seg, row in table.iterrows():
        print(
            f"ex1   {seg:9s} n={row.customers:4.0f} bought={row.buy_rate:.2f} "
            f"value/cust={row.value:6.1f} share={row.share_of_value:.2f}"
        )
    assert list(table.index) == ["champions", "recent", "middle", "lapsed", "at risk"]
    assert table.customers.to_dict() == {
        "champions": 553,
        "recent": 1047,
        "middle": 800,
        "lapsed": 1563,
        "at risk": 37,
    }
    assert round(table.loc["champions", "buy_rate"], 2) == 0.56
    assert round(table.loc["champions", "share_of_value"], 2) == 0.57
    assert round(table.loc["champions", "customers"] / len(rfm), 2) == 0.14
    assert round(table.loc["at risk", "buy_rate"], 2) == 0.03
    assert round(table.loc["lapsed", "buy_rate"], 2) == 0.11
    assert [round(v, 2) for v in table.buy_rate] == [0.56, 0.26, 0.13, 0.11, 0.03]
    assert [round(v, 2) for v in table.share_of_value] == [0.57, 0.24, 0.07, 0.12, 0.0]


def example_2_churn_definition(tx: pd.DataFrame, s: pd.DataFrame) -> None:
    """Inactivity-window churn labels at week 52, checked against the next 26 weeks."""
    out = {}
    for window in (8, 13, 26):
        labeled = s.recency_weeks > window
        returned = labeled & (s.holdout_n > 0)
        out[window] = (labeled.mean(), returned.sum() / labeled.sum())
        print(
            f"ex2 window={window:2d} weeks: labeled churned={labeled.mean():.2f} "
            f"of whom bought again within 26 weeks={returned.sum() / labeled.sum():.2f}"
        )
    assert [round(v[0], 2) for v in out.values()] == [0.88, 0.82, 0.70]
    assert [round(v[1], 2) for v in out.values()] == [0.16, 0.14, 0.12]


def example_3_bgnbd_and_churn_model(s: pd.DataFrame) -> None:
    x, tx, T = s.x.to_numpy(float), s.t_x.to_numpy(), s["T"].to_numpy()
    with np.errstate(all="ignore"):
        res = minimize(
            bgnbd_negll,
            np.log([1, 1, 1, 1]),
            args=(x, tx, T),
            method="Nelder-Mead",
            options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6),
        )
    r, alpha, a, b = np.exp(res.x)
    print(f"ex3 BG/NBD fit r={r:.3f} alpha={alpha:.2f} a={a:.3f} b={b:.2f} (truth {TRUE})")
    exp_hold = bgnbd_expected(r, alpha, a, b, x, tx, T, HOLDOUT)
    naive = x / np.maximum(T, 1) * HOLDOUT
    actual = s.holdout_n.to_numpy()
    mae_bg = np.mean(np.abs(exp_hold - actual))
    mae_naive = np.mean(np.abs(naive - actual))
    print(
        f"ex3 holdout purchases total actual={actual.sum()} BG/NBD={exp_hold.sum():.0f} "
        f"past-rate={naive.sum():.0f}"
    )
    print(f"ex3 per-customer MAE BG/NBD={mae_bg:.3f} past-rate={mae_naive:.3f}")

    # Two customers with the same 5 purchases: one recent, one silent for 30 weeks.
    pa_recent = bgnbd_p_alive(r, alpha, a, b, 5, 40.0, 42.0)
    pa_silent = bgnbd_p_alive(r, alpha, a, b, 5, 12.0, 42.0)
    print(
        f"ex3 P(alive), 5 repeat purchases, age 42 weeks: last at week 40={pa_recent:.3f}, "
        f"last at week 12={pa_silent:.3f}"
    )

    y = (actual == 0).astype(int)
    p_alive = bgnbd_p_alive(r, alpha, a, b, x, tx, T)
    auc_recency = roc_auc_score(y, s.recency_weeks)
    auc_bg = roc_auc_score(y, -exp_hold)
    feats = np.column_stack(
        [np.log1p(s.recency_weeks), np.log1p(x), np.log1p(T), np.log(s.monetary)]
    )
    half = np.arange(len(y)) % 2 == 0
    lr = LogisticRegression(max_iter=1000).fit(feats[half], y[half])
    auc_lr = roc_auc_score(y[~half], lr.predict_proba(feats[~half])[:, 1])
    auc_bg_half = roc_auc_score(y[~half], -exp_hold[~half])
    auc_rec_half = roc_auc_score(y[~half], s.recency_weeks.to_numpy()[~half])
    print(
        f"ex3 same test half: recency={auc_rec_half:.3f} BG/NBD={auc_bg_half:.3f} "
        f"logistic={auc_lr:.3f}"
    )
    print(f"ex3 'no purchase in holdout' rate={y.mean():.4f}")
    print(
        f"ex3 AUC recency only={auc_recency:.3f} BG/NBD expected purchases={auc_bg:.3f} "
        f"logistic RFM (half split)={auc_lr:.3f}"
    )
    assert abs(r - 0.254) < 0.001 and abs(alpha - 4.08) < 0.01
    assert abs(a - 1.217) < 0.001 and abs(b - 4.18) < 0.01
    assert abs(a / (a + b) - 0.225) < 0.001
    assert round(TRUE["a"] / (TRUE["a"] + TRUE["b"]), 3) == 0.242
    assert actual.sum() == 1932 and abs(exp_hold.sum() - 1846) < 2 and round(naive.sum()) == 3421
    assert abs(mae_bg - 0.521) < 0.001 and round(mae_naive, 3) == 0.753
    assert round(naive.sum() / actual.sum() - 1, 2) == 0.77
    assert abs(pa_recent - 0.842) < 0.001 and abs(pa_silent - 0.026) < 0.001
    assert y.sum() == 3142 and round(y.mean(), 2) == 0.79
    assert round(auc_recency, 3) == 0.738 and abs(auc_bg - 0.753) < 0.001
    assert abs(auc_lr - 0.734) < 0.001
    assert round(auc_rec_half, 3) == 0.746 and abs(auc_bg_half - 0.763) < 0.001
    assert p_alive.min() > 0


def example_4_cohort_clv() -> None:
    """Contractual CLV: constant retention versus a heterogeneous (shifted-beta-geometric) cohort.

    Margin is earned at the start of each period, so the first payment is undiscounted.
    """
    margin, d = 100.0, 0.10
    r = 0.75
    clv_const = margin * (1 + d) / (1 + d - r)
    # sBG with churn probability theta ~ Beta(1, 3): mean first-period churn 0.25, as above.
    a, b = 1.0, 3.0
    periods = np.arange(1, 400)
    retention = (b + periods - 1) / (a + b + periods - 1)  # r_t = P(survive t | survived t-1)
    survival = np.r_[1.0, np.cumprod(retention)]
    clv_sbg = margin * np.sum(survival / (1 + d) ** np.arange(len(survival)))
    clv_const_sum = margin * np.sum(r ** np.arange(400) / (1 + d) ** np.arange(400))
    print(f"ex4 sBG retention rates by period: {np.round(retention[:5], 3).tolist()}")
    print(f"ex4 CLV constant 75% retention={clv_const:.1f} (sum={clv_const_sum:.1f})")
    print(f"ex4 CLV heterogeneous cohort={clv_sbg:.1f}")
    print(f"ex4 survivors after 10 periods: constant={r**10:.3f} sBG={survival[10]:.3f}")
    assert round(clv_const, 1) == 314.3 and np.isclose(clv_const, clv_const_sum)
    assert [round(v, 3) for v in retention[:5]] == [0.75, 0.8, 0.833, 0.857, 0.875]
    assert round(clv_sbg, 1) == 429.5
    assert round(clv_sbg / clv_const - 1, 2) == 0.37
    assert round(r**10, 3) == 0.056 and round(survival[10], 3) == 0.231


if __name__ == "__main__":
    tx = simulate_transactions()
    s = summarize(tx)
    assert (len(s), len(tx)) == (4000, 11033) and round(np.mean(s.x > 0), 2) == 0.45
    print(
        f"customers={len(s)} transactions={len(tx)} "
        f"repeat buyers in calibration={np.mean(s.x > 0):.2f}"
    )
    example_1_rfm_segments(s)
    example_2_churn_definition(tx, s)
    example_3_bgnbd_and_churn_model(s)
    example_4_cohort_clv()
