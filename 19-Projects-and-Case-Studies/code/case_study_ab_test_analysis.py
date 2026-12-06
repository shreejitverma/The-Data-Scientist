"""Numbers quoted in 03-Case-Study-AB-Test-Analysis.md.

A simulated checkout-redesign experiment analyzed end to end: sample ratio mismatch (SRM) check,
root cause, primary metric with Welch's t-test, CUPED, guardrail, pre-registered segments, and a
power check by re-simulation.

Run from this folder: python case_study_ab_test_analysis.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

N_USERS = 120_000
BOT_SHARE = 0.03
NEW_SHARE = 0.30
TRUE_LIFT_RETURNING = 0.04  # treatment raises the order rate of returning users by 4 percent
TRUE_LIFT_NEW = 0.0
ERROR_RATE_CONTROL = 0.010
ERROR_RATE_TREATMENT = 0.010
GUARDRAIL_MARGIN = 0.003  # checkout error rate may not rise by more than 0.3 percentage points
PRE_PERIOD_MULTIPLE = 3  # the pre-period covers 12 weeks, the experiment 4


def simulate(seed: int, n: int = N_USERS, bot_filter_bug: bool = True) -> pd.DataFrame:
    """One experiment's user-level table, as the logging pipeline delivers it.

    Each user has a latent order rate; pre-period and experiment-period orders are Poisson draws
    from it, and revenue is orders times a per-user average order value. New users have no
    pre-period history. Bots never order. With `bot_filter_bug`, the treatment code path drops
    bot sessions before logging while control keeps them: the classic SRM from asymmetric
    filtering.
    """
    rng = np.random.default_rng(seed)
    treat = rng.random(n) < 0.5
    is_bot = rng.random(n) < BOT_SHARE
    is_new = ~is_bot & (rng.random(n) < NEW_SHARE)
    platform = rng.choice(np.array(["web", "ios", "android"]), size=n, p=[0.5, 0.3, 0.2])

    rate = rng.gamma(shape=0.6, scale=1.0, size=n)  # orders per 4 weeks, heavy right tail
    aov = rng.lognormal(mean=np.log(40), sigma=0.5, size=n)  # dollars per order
    pre_orders = np.where(is_new | is_bot, 0, rng.poisson(PRE_PERIOD_MULTIPLE * rate))
    lift = np.where(is_new, TRUE_LIFT_NEW, TRUE_LIFT_RETURNING)
    post_rate = rate * (1 + lift * treat)
    orders = np.where(is_bot, 0, rng.poisson(post_rate))
    err_p = np.where(treat, ERROR_RATE_TREATMENT, ERROR_RATE_CONTROL)
    checkout_error = (orders > 0) & (rng.random(n) < err_p)

    df = pd.DataFrame(
        {
            "arm": np.where(treat, "treatment", "control"),
            "platform": platform,
            "user_type": np.where(is_new, "new", "returning"),
            "is_bot": is_bot,
            "pre_revenue": pre_orders * aov,
            "revenue": orders * aov,
            "converted": orders > 0,
            "checkout_error": checkout_error,
        }
    )
    if bot_filter_bug:
        df = df[~(df["is_bot"] & (df["arm"] == "treatment"))]
    return df.reset_index(drop=True)


def srm_pvalue(n_control: int, n_treatment: int, expected_share: float = 0.5) -> float:
    total = n_control + n_treatment
    expected = [total * (1 - expected_share), total * expected_share]
    return float(stats.chisquare([n_control, n_treatment], f_exp=expected).pvalue)


@dataclass
class Effect:
    diff: float
    se: float
    control_mean: float

    @property
    def lift(self) -> float:
        return self.diff / self.control_mean

    @property
    def ci(self) -> tuple[float, float]:
        return self.diff - 1.96 * self.se, self.diff + 1.96 * self.se

    @property
    def lift_ci(self) -> tuple[float, float]:
        lo, hi = self.ci
        return lo / self.control_mean, hi / self.control_mean

    @property
    def p(self) -> float:
        return float(2 * stats.norm.sf(abs(self.diff / self.se)))


def welch(y: np.ndarray, treat: np.ndarray) -> Effect:
    """Difference in means with the unpooled (Welch) standard error."""
    yt, yc = y[treat], y[~treat]
    se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    return Effect(yt.mean() - yc.mean(), se, yc.mean())


def cuped(y: np.ndarray, x: np.ndarray, treat: np.ndarray) -> tuple[Effect, float, float]:
    """CUPED: subtract theta * (x - mean x) with theta = cov(y, x) / var(x), pooled over arms."""
    theta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    y_adj = y - theta * (x - x.mean())
    reduction = 1 - y_adj.var(ddof=1) / y.var(ddof=1)
    eff = welch(y_adj, treat)
    # Report the lift against the raw control mean, not the adjusted one.
    return Effect(eff.diff, eff.se, y[~treat].mean()), float(theta), float(reduction)


def step_1_srm() -> pd.DataFrame:
    raw = simulate(seed=7)
    counts = raw["arm"].value_counts()
    nc, nt = int(counts["control"]), int(counts["treatment"])
    p_raw = srm_pvalue(nc, nt)
    print(f"step1 logged users control={nc} treatment={nt} share_t={nt / (nc + nt):.4f}")
    print(f"step1 SRM chi-square p={p_raw:.1e}")
    assert p_raw < 1e-6, "a 3 percent bot share dropped from one arm must trip the SRM check"
    assert (nc, nt) == (60_185, 58_069) and round(nt / (nc + nt), 4) == 0.4911
    assert f"{p_raw:.1e}" == "7.6e-10"
    z = (nt - (nc + nt) / 2) / np.sqrt((nc + nt) * 0.25)
    print(f"step1 treatment shortfall z-score={z:.2f}")
    assert round(z, 1) == -6.2

    bots = raw.loc[raw["is_bot"], "arm"].value_counts().reindex(["control", "treatment"])
    bots = bots.fillna(0).astype(int)
    print(f"step1 bots by arm: control={bots['control']} treatment={bots['treatment']}")
    assert bots["treatment"] == 0 and bots["control"] == 1783

    human = raw[~raw["is_bot"]]
    hc = human["arm"].value_counts()
    p_human = srm_pvalue(int(hc["control"]), int(hc["treatment"]))
    print(f"step1 humans control={hc['control']} treatment={hc['treatment']} SRM p={p_human:.2f}")
    n_h = int(hc["control"] + hc["treatment"])
    print(f"step1 humans total={n_h} treatment share={hc['treatment'] / n_h:.4f}")
    assert p_human > 0.05 and n_h == 116_471 and round(hc["treatment"] / n_h, 4) == 0.4986
    assert hc["control"] == 58_402 and round(p_human, 2) == 0.33

    plat_shares = {}
    for plat, g in raw.groupby("platform"):
        c = g["arm"].value_counts()
        share_t = c["treatment"] / len(g)
        plat_shares[plat] = round(float(share_t), 4)
        p_plat = srm_pvalue(c["control"], c["treatment"])
        print(f"step1 SRM by platform {plat}: treatment share={share_t:.4f} p={p_plat:.1e}")
        assert share_t < 0.5, "every platform leans the same way: not a platform bug"

    assert plat_shares == {"android": 0.4954, "ios": 0.491, "web": 0.4894}

    # The biased read: bots (zero revenue) dilute control only, flattering treatment.
    t = raw["arm"].eq("treatment").to_numpy()
    biased = welch(raw["revenue"].to_numpy(), t)
    clean = welch(human["revenue"].to_numpy(), human["arm"].eq("treatment").to_numpy())
    print(f"step1 lift with bots in control={biased.lift:.2%} after filtering={clean.lift:.2%}")
    assert biased.lift > clean.lift + 0.02
    assert round(biased.lift, 4) == 0.0652 and round(clean.lift, 4) == 0.0336
    return human


def step_2_primary(df: pd.DataFrame) -> None:
    t = df["arm"].eq("treatment").to_numpy()
    y = df["revenue"].to_numpy()
    x = df["pre_revenue"].to_numpy()
    raw = welch(y, t)
    rho = np.corrcoef(y, x)[0, 1]
    adj, theta, reduction = cuped(y, x, t)
    print(f"step2 revenue/user control={raw.control_mean:.2f} diff={raw.diff:.2f} se={raw.se:.3f}")
    print(
        f"step2 raw lift={raw.lift:.2%} CI=({raw.lift_ci[0]:.2%}, {raw.lift_ci[1]:.2%}) "
        f"p={raw.p:.3f}"
    )
    print(f"step2 corr(pre, post)={rho:.3f} rho^2={rho**2:.3f} theta={theta:.3f}")
    print(f"step2 CUPED variance reduction={reduction:.3f} se ratio={adj.se / raw.se:.3f}")
    print(f"step2 equivalent sample-size multiplier={1 / (1 - reduction):.2f}")
    assert round(1 / (1 - reduction), 2) == 1.35
    print(
        f"step2 CUPED lift={adj.lift:.2%} CI=({adj.lift_ci[0]:.2%}, {adj.lift_ci[1]:.2%}) "
        f"p={adj.p:.4f}"
    )
    true_lift = TRUE_LIFT_RETURNING * (1 - NEW_SHARE)  # new and returning share one rate law
    print(f"step2 true lift built into the simulation={true_lift:.2%}")
    assert abs(reduction - rho**2) < 0.01, "CUPED variance reduction equals rho squared"
    assert raw.p < 0.05 and adj.p < raw.p
    assert round(raw.lift, 4) == 0.0336 and round(adj.lift, 4) == 0.0300
    assert round(reduction, 3) == 0.262 and round(adj.se / raw.se, 3) == 0.859
    assert abs(adj.lift - true_lift) < abs(raw.lift - true_lift)
    assert round(true_lift, 4) == 0.028
    assert (round(raw.control_mean, 2), round(raw.diff, 2), round(raw.se, 3)) == (
        27.15,
        0.91,
        0.344,
    )
    assert [round(v, 4) for v in (*raw.lift_ci, *adj.lift_ci)] == [0.0088, 0.0585, 0.0087, 0.0514]
    assert (round(raw.p, 3), round(adj.p, 3)) == (0.008, 0.006)
    assert (round(rho, 3), round(rho**2, 3), round(theta, 3)) == (0.512, 0.262, 0.236)

    # Welch's t-test from scipy agrees with the normal-approximation p-value at this n.
    tt = stats.ttest_ind(y[t], y[~t], equal_var=False)
    assert abs(tt.pvalue - raw.p) < 1e-3

    conv = welch(df["converted"].to_numpy().astype(float), t)
    print(f"step2 conversion control={conv.control_mean:.4f} lift={conv.lift:.2%} p={conv.p:.3f}")
    assert (round(conv.control_mean, 4), round(conv.lift, 4), round(conv.p, 3)) == (
        0.3411, 0.0166, 0.041,
    )  # fmt: skip


def step_3_guardrail(df: pd.DataFrame) -> None:
    buyers = df[df["converted"]]
    print(f"step3 buyers={len(buyers)}")
    assert 39_000 < len(buyers) < 41_000
    t = buyers["arm"].eq("treatment").to_numpy()
    e = welch(buyers["checkout_error"].to_numpy().astype(float), t)
    upper = e.ci[1]
    print(
        f"step3 checkout error control={e.control_mean:.4f} diff={e.diff * 100:.3f}pp "
        f"p={e.p:.2f} upper95={upper * 100:.3f}pp margin={GUARDRAIL_MARGIN * 100:.1f}pp"
    )
    # The simulation has no true change, yet the CI still reaches past the margin: the guardrail
    # is underpowered, which is inconclusive rather than harmful.
    assert e.p > 0.05 and upper > GUARDRAIL_MARGIN
    assert round(upper * 100, 2) == 0.33
    print(f"step3 CI half-width={(upper - e.diff) * 100:.3f}pp")
    assert round((upper - e.diff) * 100, 2) == 0.20
    assert (round(e.control_mean, 4), round(e.diff * 100, 3), round(e.p, 2)) == (0.0095, 0.129, 0.2)


def step_4_segments(df: pd.DataFrame) -> None:
    rows = []
    for col in ["user_type", "platform"]:
        for level, g in df.groupby(col):
            t = g["arm"].eq("treatment").to_numpy()
            y, x = g["revenue"].to_numpy(), g["pre_revenue"].to_numpy()
            eff = cuped(y, x, t)[0] if x.var() > 0 else welch(y, t)
            rows.append((f"{col}={level}", len(g), eff.lift, eff.p))
    m = len(rows)
    familywise = 1 - 0.95**m
    print(f"step4 chance of at least one p<0.05 in {m} null tests={familywise:.3f}")
    assert round(familywise, 3) == 0.226
    for name, n, lift, p in rows:
        print(f"step4 {name:20s} n={n:6d} lift={lift:6.2%} raw p={p:.4f}")
    ps = np.array([r[3] for r in rows])
    order = np.argsort(ps)
    holm = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        holm[i] = running
    for (name, *_), h in zip(rows, holm, strict=True):
        print(f"step4 holm-adjusted p {name}: {h:.4f}")
    named = {r[0]: (r[2], h) for r, h in zip(rows, holm, strict=True)}
    assert m == 5
    assert named["user_type=returning"][1] < 0.05, "returning users carry the effect"
    assert named["user_type=new"][1] > 0.05
    assert abs(named["user_type=new"][0]) < 0.03
    assert all(named[f"platform={k}"][1] > 0.05 for k in ["web", "ios", "android"])
    table = {
        r[0]: (r[1], round(r[2], 4), round(r[3], 3), round(h, 3))
        for r, h in zip(rows, holm, strict=True)
    }
    assert table == {
        "user_type=new": (35_284, -0.021, 0.353, 0.625),
        "user_type=returning": (81_187, 0.0538, 0.0, 0.0),
        "platform=android": (23_128, 0.0253, 0.312, 0.625),
        "platform=ios": (35_281, 0.0325, 0.097, 0.291),
        "platform=web": (58_062, 0.0303, 0.048, 0.193),
    }
    assert named["user_type=returning"][1] < 1e-4 and rows[1][3] < 1e-4


def step_5_power(reps: int = 200) -> None:
    """Re-run the experiment many times: how often does each analysis detect the true effect?"""
    hits_raw = hits_cuped = 0
    for r in range(reps):
        df = simulate(seed=1000 + r, n=N_USERS, bot_filter_bug=False)
        df = df[~df["is_bot"]]
        t = df["arm"].eq("treatment").to_numpy()
        y, x = df["revenue"].to_numpy(), df["pre_revenue"].to_numpy()
        hits_raw += welch(y, t).p < 0.05
        hits_cuped += cuped(y, x, t)[0].p < 0.05
    pr, pc = hits_raw / reps, hits_cuped / reps
    print(f"step5 power over {reps} re-runs: raw={pr:.2f} CUPED={pc:.2f}")
    assert round(pr, 2) == 0.62 and round(pc, 2) == 0.76


if __name__ == "__main__":
    humans = step_1_srm()
    step_2_primary(humans)
    step_3_guardrail(humans)
    step_4_segments(humans)
    step_5_power()
