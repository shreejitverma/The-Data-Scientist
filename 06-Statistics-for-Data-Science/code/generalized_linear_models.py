"""Numbers quoted in 09-Generalized-Linear-Models.md.

Run from this folder: python generalized_linear_models.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats


def churn_data(n: int = 5_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.uniform(0, 36, n)  # months
    plan = rng.choice(["monthly", "annual"], size=n, p=[0.6, 0.4])
    tickets = rng.poisson(1.5, n)
    logit = -0.5 - 0.06 * tenure - 1.0 * (plan == "annual") + 0.25 * tickets
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {"churn": churn.astype(int), "tenure": tenure, "plan": plan, "tickets": tickets}
    )


def example_1_logistic() -> None:
    """Churn: odds ratios, their CIs, and what they mean in probabilities."""
    df = churn_data()
    m = smf.glm(
        "churn ~ tenure + C(plan, Treatment('monthly')) + tickets",
        data=df,
        family=sm.families.Binomial(),
    ).fit()
    orr = np.exp(m.params)
    ci = np.exp(m.conf_int())
    key = "C(plan, Treatment('monthly'))[T.annual]"
    print(f"ex1 churn rate={df['churn'].mean():.3f}")
    print(f"ex1 OR tenure (per month)={orr['tenure']:.3f} per year={orr['tenure'] ** 12:.3f}")
    print(
        f"ex1 OR annual vs monthly={orr[key]:.3f} CI [{ci.loc[key, 0]:.3f}, {ci.loc[key, 1]:.3f}]"
    )
    print(f"ex1 OR per support ticket={orr['tickets']:.3f}")

    base = pd.DataFrame({"tenure": [12.0, 12.0], "plan": ["monthly", "annual"], "tickets": [1, 1]})
    p = m.predict(base).to_numpy()
    print(f"ex1 P(churn) at 12 months, 1 ticket: monthly={p[0]:.3f} annual={p[1]:.3f}")
    ame = m.get_margeff(at="overall").summary_frame()
    print(f"ex1 average marginal effect of one more ticket={ame.loc['tickets', 'dy/dx']:.4f}")
    assert round(df["churn"].mean(), 3) == 0.204
    fitted = [orr["tenure"], orr["tenure"] ** 12, orr[key], ci.loc[key, 0], ci.loc[key, 1]]
    assert np.allclose(fitted, [0.939, 0.469, 0.421, 0.359, 0.493], rtol=0, atol=0.001)
    assert abs(orr["tickets"] - 1.265) < 0.001
    assert abs(p[0] - 0.278) < 0.001 and abs(p[1] - 0.140) < 0.001
    assert abs(ame.loc["tickets", "dy/dx"] - 0.0346) < 0.0001


def claims_data(n: int = 4_000, seed: int = 1) -> pd.DataFrame:
    """Policies with varying exposure; claim counts are overdispersed (gamma-mixed Poisson)."""
    rng = np.random.default_rng(seed)
    young = rng.integers(0, 2, n)
    exposure = rng.uniform(0.1, 1.0, n) * np.where(young == 1, 0.6, 1.0)  # policy-years
    urban = rng.integers(0, 2, n)
    rate = 0.8 * np.exp(0.5 * young + 0.3 * urban)  # claims per policy-year
    frailty = rng.gamma(shape=1.0, scale=1.0, size=n)  # mean 1, variance 1
    claims = rng.poisson(rate * exposure * frailty)
    severity = np.where(
        claims > 0,
        rng.gamma(shape=2.0, scale=np.exp(7.5 + 0.2 * young) / 2.0, size=n),
        np.nan,
    )
    return pd.DataFrame(
        {"claims": claims, "exposure": exposure, "young": young, "urban": urban, "cost": severity}
    )


def example_2_poisson_offset() -> None:
    """Claim frequency: a Poisson GLM with log(exposure) as an offset."""
    df = claims_data()
    with_off = smf.glm(
        "claims ~ young + urban",
        data=df,
        family=sm.families.Poisson(),
        offset=np.log(df["exposure"]),
    ).fit()
    no_off = smf.glm("claims ~ young + urban", data=df, family=sm.families.Poisson()).fit()
    rr = np.exp(with_off.params)
    print(
        f"ex2 base rate={rr['Intercept']:.3f}/yr RR young={rr['young']:.3f} urban={rr['urban']:.3f}"
    )
    print(
        f"ex2 without offset: intercept={np.exp(no_off.params['Intercept']):.3f} per policy, "
        f"RR young={np.exp(no_off.params['young']):.3f}"
    )
    print(
        f"ex2 mean exposure young={df.loc[df.young == 1, 'exposure'].mean():.3f} "
        f"other={df.loc[df.young == 0, 'exposure'].mean():.3f}"
    )
    assert np.allclose(rr, [0.731, 1.661, 1.420], rtol=0, atol=0.0005)
    assert round(np.exp(0.5), 2) == 1.65
    assert abs(np.exp(no_off.params["Intercept"]) - 0.410) < 0.0005
    assert abs(np.exp(no_off.params["young"]) - 0.985) < 0.0005
    assert round(df.loc[df.young == 1, "exposure"].mean(), 3) == 0.329
    assert round(df.loc[df.young == 0, "exposure"].mean(), 3) == 0.553


def example_3_overdispersion() -> None:
    """Pearson dispersion, and how much the Poisson understates the SEs."""
    df = claims_data()
    off = np.log(df["exposure"])
    pois = smf.glm(
        "claims ~ young + urban", data=df, family=sm.families.Poisson(), offset=off
    ).fit()
    disp = pois.pearson_chi2 / pois.df_resid
    nb = smf.negativebinomial("claims ~ young + urban", data=df, offset=off).fit(disp=0)
    quasi = smf.glm(
        "claims ~ young + urban", data=df, family=sm.families.Poisson(), offset=off
    ).fit(scale="X2")
    print(f"ex3 Pearson chi2/df={disp:.3f}; NB alpha={nb.params['alpha']:.3f}")
    print(
        f"ex3 SE(young): Poisson={pois.bse['young']:.4f} quasi-Poisson={quasi.bse['young']:.4f} "
        f"NB={nb.bse['young']:.4f}"
    )
    print(f"ex3 AIC Poisson={pois.aic:.0f} NB={nb.aic:.0f}")
    assert abs(disp - 1.460) < 0.001 and abs(nb.params["alpha"] - 1.042) < 0.001
    ses = [pois.bse["young"], quasi.bse["young"], nb.bse["young"]]
    assert np.allclose(ses, [0.0453, 0.0548, 0.0574], rtol=0, atol=0.0001)
    assert np.isclose(quasi.bse["young"], pois.bse["young"] * np.sqrt(disp))
    assert abs(1 - pois.bse["young"] / nb.bse["young"] - 0.21) < 0.01
    assert abs(pois.aic - 7472) < 1 and abs(nb.aic - 7124) < 1


def example_4_gamma_severity() -> None:
    """Claim cost: gamma GLM with log link versus OLS on log(cost)."""
    df = claims_data().dropna(subset=["cost"])
    g = smf.glm(
        "cost ~ young", data=df, family=sm.families.Gamma(link=sm.families.links.Log())
    ).fit()
    ols_log = smf.ols("np.log(cost) ~ young", data=df).fit()
    mean_old = df.loc[df["young"] == 0, "cost"].mean()
    print(f"ex4 claims with cost={len(df)} mean cost (not young)={mean_old:,.0f}")
    print(
        f"ex4 gamma: base mean={np.exp(g.params['Intercept']):,.0f} "
        f"ratio young={np.exp(g.params['young']):.3f}"
    )
    print(
        f"ex4 OLS on log: exp(intercept)={np.exp(ols_log.params['Intercept']):,.0f} "
        f"ratio young={np.exp(ols_log.params['young']):.3f}"
    )
    assert np.isclose(np.exp(g.params["Intercept"]), mean_old)
    assert len(df) == 1218 and round(mean_old) == 1854
    assert abs(np.exp(g.params["young"]) - 1.236) < 0.001
    assert abs(np.exp(ols_log.params["Intercept"]) - 1421) < 1
    assert abs(np.exp(ols_log.params["young"]) - 1.258) < 0.001
    gap = 1 - np.exp(ols_log.params["Intercept"]) / mean_old
    print(f"ex4 geometric mean is {gap:.1%} below the mean")
    assert round(gap, 2) == 0.23


def example_5_deviance_lr_test() -> None:
    """Is urban worth keeping? Deviance difference as a likelihood-ratio test."""
    df = claims_data()
    off = np.log(df["exposure"])
    full = smf.glm(
        "claims ~ young + urban", data=df, family=sm.families.Poisson(), offset=off
    ).fit()
    red = smf.glm("claims ~ young", data=df, family=sm.families.Poisson(), offset=off).fit()
    lr = red.deviance - full.deviance
    p = stats.chi2.sf(lr, 1)
    print(f"ex5 deviance reduced={red.deviance:.1f} full={full.deviance:.1f} LR={lr:.2f} p={p:.1e}")
    assert np.isclose(lr, 2 * (full.llf - red.llf))
    assert abs(lr - 58.99) < 0.01 and abs(p - 1.6e-14) < 0.1e-14
    assert abs(red.deviance - 4726.4) < 0.1 and abs(full.deviance - 4667.4) < 0.1

    disp = full.pearson_chi2 / full.df_resid
    p_quasi = stats.chi2.sf(lr / disp, 1)
    nb = smf.negativebinomial("claims ~ young + urban", data=df, offset=off).fit(disp=0)
    print(f"ex5 urban p: dispersion-scaled LR={p_quasi:.1e} NB Wald={nb.pvalues['urban']:.1e}")
    assert p_quasi < 1e-6 and nb.pvalues["urban"] < 1e-6


if __name__ == "__main__":
    example_1_logistic()
    example_2_poisson_offset()
    example_3_overdispersion()
    example_4_gamma_severity()
    example_5_deviance_lr_test()
