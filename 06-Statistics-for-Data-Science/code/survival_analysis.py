"""Numbers quoted in 12-Survival-Analysis.md.

Kaplan-Meier is implemented in numpy and cross-checked against statsmodels; the log-rank
test and the Cox model use statsmodels.duration.

Run from this folder: python survival_analysis.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

SHAPE, SCALE_MONTHLY, HR_ANNUAL = 0.8, 14.0, 0.6


def subscriptions(n: int = 3_000, seed: int = 0) -> pd.DataFrame:
    """Customers sign up uniformly over 24 months; we analyze at month 24 (staggered entry)."""
    rng = np.random.default_rng(seed)
    annual = rng.integers(0, 2, n)
    # Weibull proportional hazards: scale multiplier HR^(-1/shape) for the annual plan
    scale = SCALE_MONTHLY * np.where(annual == 1, HR_ANNUAL ** (-1 / SHAPE), 1.0)
    true_t = scale * rng.weibull(SHAPE, n)
    signup = rng.uniform(0, 24, n)
    follow = 24 - signup  # administrative censoring at the analysis date
    observed = true_t <= follow
    duration = np.minimum(true_t, follow)
    return pd.DataFrame(
        {"duration": duration, "churned": observed.astype(int), "annual": annual, "true_t": true_t}
    )


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return event times, S(t) just after each, and Greenwood standard errors."""
    order = np.argsort(time)
    time, event = time[order], event[order]
    uniq = np.unique(time[event == 1])
    at_risk = np.array([np.sum(time >= t) for t in uniq])
    deaths = np.array([np.sum((time == t) & (event == 1)) for t in uniq])
    surv = np.cumprod(1 - deaths / at_risk)
    greenwood = np.cumsum(deaths / (at_risk * (at_risk - deaths)))
    return uniq, surv, surv * np.sqrt(greenwood)


def surv_at(times: np.ndarray, surv: np.ndarray, t: float) -> float:
    idx = np.searchsorted(times, t, side="right") - 1
    return 1.0 if idx < 0 else float(surv[idx])


def km_median(times: np.ndarray, surv: np.ndarray) -> float:
    return float(times[np.argmax(surv <= 0.5)])


def example_1_km_by_hand() -> None:
    """Kaplan-Meier for monthly-plan customers, checked against statsmodels."""
    df = subscriptions()
    m = df[df["annual"] == 0]
    t, s, se = kaplan_meier(m["duration"].to_numpy(), m["churned"].to_numpy())
    sf = SurvfuncRight(m["duration"], m["churned"])
    rel_diff = max(np.max(np.abs(s / sf.surv_prob - 1)), np.max(np.abs(se / sf.surv_prob_se - 1)))
    print(f"ex1 max relative difference from statsmodels: {rel_diff:.1e}")
    assert np.allclose(s, sf.surv_prob, rtol=1e-12, atol=0)
    assert np.allclose(se, sf.surv_prob_se, rtol=1e-12, atol=0)
    s12, se12 = surv_at(t, s, 12.0), se[np.searchsorted(t, 12.0, side="right") - 1]
    med = km_median(t, s)
    true_med = SCALE_MONTHLY * np.log(2) ** (1 / SHAPE)
    true_s12 = np.exp(-((12.0 / SCALE_MONTHLY) ** SHAPE))
    print(f"ex1 monthly plan: n={len(m)} censored share={1 - m['churned'].mean():.2f}")
    print(f"ex1 S(12)={s12:.3f} (SE {se12:.3f}, truth {true_s12:.3f})")
    print(f"ex1 median survival={med:.2f} months (truth {true_med:.2f})")
    assert len(m) == 1_435 and round(1 - m["churned"].mean(), 2) == 0.47
    assert round(s12, 3) == 0.421 and round(se12, 3) == 0.015 and round(true_s12, 3) == 0.413
    assert round(med, 2) == 8.46 and round(true_med, 2) == 8.85


def example_2_naive_estimates_are_biased() -> None:
    """Three tempting shortcuts for 'median time to churn' on the monthly plan."""
    df = subscriptions()
    m = df[df["annual"] == 0]
    churned_only = np.median(m.loc[m["churned"] == 1, "duration"])
    as_churn = np.median(m["duration"])  # censored treated as churn at censoring time
    t, s, _ = kaplan_meier(m["duration"].to_numpy(), m["churned"].to_numpy())
    km = km_median(t, s)
    true_med = SCALE_MONTHLY * np.log(2) ** (1 / SHAPE)
    print(
        f"ex2 median: churned only={churned_only:.2f} censored-as-churn={as_churn:.2f} "
        f"KM={km:.2f} truth={true_med:.2f}"
    )
    assert round(churned_only, 2) == 3.23 and round(as_churn, 2) == 4.95
    assert round(km, 2) == 8.46
    assert (
        round(1 - churned_only / true_med, 2) == 0.64 and round(1 - as_churn / true_med, 2) == 0.44
    )


def example_3_log_rank_and_rmst() -> None:
    """Annual versus monthly: log-rank test and restricted mean survival to 18 months."""
    df = subscriptions()
    stat, p = survdiff(df["duration"], df["churned"], df["annual"])
    out = {}
    for plan in (0, 1):
        g = df[df["annual"] == plan]
        t, s, _ = kaplan_meier(g["duration"].to_numpy(), g["churned"].to_numpy())
        grid = np.concatenate([[0.0], t[t <= 18.0], [18.0]])
        steps = np.concatenate([[1.0], s[t <= 18.0]])
        rmst = float(np.sum(steps * np.diff(grid)))
        out[plan] = (surv_at(t, s, 12.0), rmst)
    print(f"ex3 log-rank chi2={stat:.1f} p<1e-20: {p < 1e-20}")
    print(
        f"ex3 S(12): monthly={out[0][0]:.3f} annual={out[1][0]:.3f}; "
        f"RMST(18): monthly={out[0][1]:.2f} annual={out[1][1]:.2f} months"
    )
    assert round(stat, 1) == 93.9 and p < 1e-20
    assert round(out[0][0], 3) == 0.421 and round(out[1][0], 3) == 0.579
    assert round(out[0][1], 2) == 9.55 and round(out[1][1], 2) == 12.22
    assert round(out[1][1] - out[0][1], 1) == 2.7


def example_4_cox() -> None:
    """Cox proportional hazards: recover the true hazard ratio of 0.6 for the annual plan."""
    df = subscriptions()
    fit = smf.phreg("duration ~ annual", df, status=df["churned"].to_numpy(), ties="efron").fit()
    hr = float(np.exp(fit.params[0]))
    lo, hi = np.exp(fit.conf_int()[0])
    print(f"ex4 Cox HR annual={hr:.3f} 95% CI [{lo:.3f}, {hi:.3f}] (truth {HR_ANNUAL})")
    assert np.allclose([hr, lo, hi], [0.593, 0.533, 0.660], rtol=0, atol=0.001)

    # Same model through the array API, to show the two are identical.
    alt = cox_hr(df["duration"].to_numpy(), df["churned"].to_numpy(), df["annual"].to_numpy())
    assert np.isclose(alt, hr)


def cox_hr(duration: np.ndarray, event: np.ndarray, x: np.ndarray, entry=None) -> float:
    fit = PHReg(duration, x.reshape(-1, 1).astype(float), status=event, entry=entry, ties="efron")
    return float(np.exp(fit.fit().params[0]))


def example_5_non_proportional(seed: int = 5, n: int = 4_000) -> None:
    """Crossing hazards: a single hazard ratio averages an early benefit and a late harm."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, n)
    t = np.where(g == 1, 12.0 * rng.weibull(2.0, n), 12.0 * rng.weibull(1.0, n))
    dur, ev = np.minimum(t, 24.0), (t <= 24.0).astype(int)
    hr_all = cox_hr(dur, ev, g)

    # Split follow-up at 6 months: everyone is censored at 6 for the early window; the late
    # window keeps those still at risk at 6 months, entering at 6 (left truncation).
    hr_early = cox_hr(np.minimum(dur, 6.0), np.where(dur <= 6.0, ev, 0), g)
    late = dur > 6.0
    hr_late = cox_hr(dur[late], ev[late], g[late], entry=np.full(late.sum(), 6.0))
    print(
        f"ex5 overall HR={hr_all:.2f}; months 0-6 HR={hr_early:.2f}; after month 6 HR={hr_late:.2f}"
    )
    assert np.allclose([hr_all, hr_early, hr_late], [1.22, 0.51, 1.88], rtol=0, atol=0.01)


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    df = subscriptions()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for plan, label in ((0, "Monthly plan"), (1, "Annual plan")):
        g = df[df["annual"] == plan]
        t, s, se = kaplan_meier(g["duration"].to_numpy(), g["churned"].to_numpy())
        at_risk = np.array([np.sum(g["duration"].to_numpy() >= x) for x in t])
        keep = at_risk >= 30  # stop the curve where it rests on a handful of customers
        t, s, se = t[keep], s[keep], se[keep]
        tt, ss = np.r_[0, t], np.r_[1, s]
        ax.step(tt, ss, where="post", label=label)
        lo, hi = np.r_[1, s - 1.96 * se], np.r_[1, s + 1.96 * se]
        ax.fill_between(tt, lo, hi, step="post", alpha=0.2)
    ax.axhline(0.5, ls="--", color="grey", lw=1)
    ax.set(
        xlabel="Months since signup", ylabel="Share still subscribed", ylim=(0, 1.02), xlim=(0, 24)
    )
    ax.set_title("Kaplan-Meier survival with 95% Greenwood bands (at risk >= 30)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    example_1_km_by_hand()
    example_2_naive_estimates_are_biased()
    example_3_log_rank_and_rmst()
    example_4_cox()
    example_5_non_proportional()
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "kaplan-meier-by-plan.png")
