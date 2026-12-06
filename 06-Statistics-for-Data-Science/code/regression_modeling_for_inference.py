"""Numbers quoted in 08-Regression-Modeling-for-Inference.md.

Run from this folder: python regression_modeling_for_inference.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def salaries(n: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """Simulated salaries: log salary depends on experience, education, remote and their mix."""
    rng = np.random.default_rng(seed)
    exp_years = rng.uniform(0, 20, n)
    edu = rng.choice(["HS", "BA", "MS"], size=n, p=[0.3, 0.5, 0.2])
    remote = rng.integers(0, 2, n)
    edu_eff = pd.Series(edu).map({"HS": 0.0, "BA": 0.25, "MS": 0.40}).to_numpy()
    log_sal = (
        np.log(45_000)
        + 0.03 * exp_years
        + edu_eff
        - 0.10 * remote
        + 0.006 * remote * exp_years
        + rng.normal(0, 0.2, n)
    )
    return pd.DataFrame(
        {"salary": np.exp(log_sal), "experience": exp_years, "edu": edu, "remote": remote}
    )


def example_1_reading_the_table() -> None:
    """Log-level model with categorical education: coefficients as percent effects."""
    df = salaries()
    m = smf.ols("np.log(salary) ~ experience + C(edu, Treatment('HS')) + remote", data=df).fit()
    print(m.summary().tables[1])
    b = m.params
    pct_exp = np.exp(b["experience"]) - 1
    pct_ms = np.exp(b["C(edu, Treatment('HS'))[T.MS]"]) - 1
    lo, hi = m.conf_int().loc["C(edu, Treatment('HS'))[T.MS]"]
    print(f"ex1 R2={m.rsquared:.3f} n={int(m.nobs)} cond={m.condition_number:.0f}")
    print(f"ex1 +1 year experience: {pct_exp:.2%}; MS vs HS: {pct_ms:.1%} ")
    print(f"ex1 MS vs HS 95% CI on percent scale: [{np.exp(lo) - 1:.1%}, {np.exp(hi) - 1:.1%}]")
    assert abs(pct_exp - 0.0322) < 0.0001
    fitted = [pct_ms, np.exp(lo) - 1, np.exp(hi) - 1, m.rsquared]
    assert np.allclose(fitted, [0.487, 0.449, 0.526, 0.576], rtol=0, atol=0.001)
    assert abs(m.condition_number - 44) < 1
    assert round(np.exp(0.40) - 1, 2) == 0.49 and round(np.exp(0.03) - 1, 3) == 0.030
    assert abs(b["remote"] - -0.0310) < 0.0001 and abs(m.tvalues["remote"] - -3.44) < 0.01
    assert np.allclose(b.to_numpy(), [10.7007, 0.2406, 0.3968, 0.0317, -0.0310], rtol=0, atol=1e-4)
    assert np.allclose(m.bse.to_numpy(), [0.012, 0.010, 0.013, 0.001, 0.009], rtol=0, atol=1e-3)
    ci = [[10.677, 10.725], [0.220, 0.261], [0.371, 0.423], [0.030, 0.033], [-0.049, -0.013]]
    assert np.allclose(m.conf_int().to_numpy(), ci, rtol=0, atol=1e-3)


def example_2_interaction_and_centering() -> None:
    """Remote x experience: what the remote coefficient means with and without centering."""
    df = salaries()
    raw = smf.ols("np.log(salary) ~ experience * remote + C(edu)", data=df).fit()
    df = df.assign(exp_c=df["experience"] - df["experience"].mean())
    cen = smf.ols("np.log(salary) ~ exp_c * remote + C(edu)", data=df).fit()
    r0, r_mean = raw.params["remote"], cen.params["remote"]
    inter = raw.params["experience:remote"]
    print(f"ex2 remote effect at 0 years={np.exp(r0) - 1:.1%} (p={raw.pvalues['remote']:.1e})")
    print(f"ex2 remote effect at mean experience={np.exp(r_mean) - 1:.1%}")
    print(f"ex2 interaction per year={inter:.4f} (p={raw.pvalues['experience:remote']:.1e})")
    print(f"ex2 experience mean={df['experience'].mean():.2f}")
    assert abs(np.exp(r0) - 1 - -0.086) < 0.001 and abs(np.exp(r_mean) - 1 - -0.031) < 0.001
    assert abs(inter - 0.0059) < 0.0001 and round(df["experience"].mean(), 2) == 9.98
    assert 1e-7 < raw.pvalues["remote"] < 1e-6
    assert abs(raw.pvalues["experience:remote"] - 1.5e-4) < 5e-6
    assert np.isclose(raw.rsquared, cen.rsquared)


def example_3_coding_changes_coefficients_not_fit() -> None:
    """Treatment coding with two references and sum coding: same fitted values."""
    df = salaries()
    fits = {
        "HS": smf.ols("np.log(salary) ~ C(edu, Treatment('HS'))", data=df).fit(),
        "MS": smf.ols("np.log(salary) ~ C(edu, Treatment('MS'))", data=df).fit(),
        "sum": smf.ols("np.log(salary) ~ C(edu, Sum)", data=df).fit(),
    }
    for k, f in fits.items():
        print(f"ex3 {k:3s} params={np.round(f.params.to_numpy(), 3).tolist()}")
    assert np.allclose(fits["HS"].fittedvalues, fits["MS"].fittedvalues)
    assert np.allclose(fits["HS"].fittedvalues, fits["sum"].fittedvalues)
    assert np.allclose(fits["HS"].params.to_numpy(), [10.997, 0.245, 0.404], atol=5e-4)
    assert np.allclose(fits["MS"].params.to_numpy(), [11.401, -0.159, -0.404], atol=5e-4)
    assert np.allclose(fits["sum"].params.to_numpy(), [11.213, 0.029, -0.216], atol=5e-4)


def example_4_confounding(seed: int = 1, n: int = 500) -> None:
    """Ad spend and sales, both driven by store size; true spend effect is 2."""
    rng = np.random.default_rng(seed)
    size = rng.lognormal(0, 0.5, n)
    spend = 10 * size + rng.normal(0, 2, n)
    sales = 2.0 * spend + 50 * size + rng.normal(0, 10, n)
    df = pd.DataFrame({"sales": sales, "spend": spend, "size": size})
    naive = smf.ols("sales ~ spend", data=df).fit()
    adj = smf.ols("sales ~ spend + size", data=df).fit()
    delta = smf.ols("size ~ spend", data=df).fit().params["spend"]
    print(f"ex4 naive spend coef={naive.params['spend']:.2f} adjusted={adj.params['spend']:.2f}")
    print(f"ex4 OVB check: 2 + 50 * delta = {2 + 50 * delta:.2f}")
    lo, hi = adj.conf_int().loc["spend"]
    print(f"ex4 adjusted 95% CI [{lo:.3f}, {hi:.2f}]")
    print(f"ex4 naive / adjusted={naive.params['spend'] / adj.params['spend']:.1f}")
    assert abs(naive.params["spend"] - 6.41) < 0.01 and abs(adj.params["spend"] - 2.44) < 0.01
    assert lo < 2.0 < hi and abs(lo - 1.998) < 0.0005 and abs(hi - 2.87) < 0.01
    assert abs(2 + 50 * delta - 6.33) < 0.01
    assert round(naive.params["spend"] / adj.params["spend"], 1) == 2.6
    assert abs(naive.params["spend"] - (adj.params["spend"] + adj.params["size"] * delta)) < 1e-8


def example_5_robust_and_clustered(seed: int = 2, reps: int = 2_000) -> None:
    """Classic versus HC3 SEs under heteroskedasticity; classic versus clustered SEs."""
    rng = np.random.default_rng(seed)
    n = 200
    covered = {"nonrobust": 0, "HC3": 0}
    for _ in range(reps):
        x = rng.uniform(0, 10, n)
        y = 1 + 0.5 * x + rng.normal(0, 0.05 * x**2, n)  # noise SD grows with x
        fit = sm.OLS(y, sm.add_constant(x)).fit()
        cis = {
            "nonrobust": fit.conf_int()[1],
            "HC3": fit.get_robustcov_results("HC3").conf_int()[1],
        }
        for cov, (lo, hi) in cis.items():
            covered[cov] += lo <= 0.5 <= hi
    cov_rates = {k: v / reps for k, v in covered.items()}
    print(f"ex5 slope CI coverage: classic={cov_rates['nonrobust']:.3f} HC3={cov_rates['HC3']:.3f}")
    assert np.allclose([cov_rates["nonrobust"], cov_rates["HC3"]], [0.881, 0.951], atol=6e-4)

    # Clustered: a training program assigned per team, 40 teams of 25 people.
    teams, m = 40, 25
    team = np.repeat(np.arange(teams), m)
    treated_teams = rng.integers(0, 2, teams)
    treated = np.repeat(treated_teams, m)
    team_effect = np.repeat(rng.normal(0, 1, teams), m)
    score = 0.3 * treated + team_effect + rng.normal(0, 1, teams * m)
    df = pd.DataFrame({"score": score, "treated": treated, "team": team})
    classic = smf.ols("score ~ treated", data=df).fit()
    clus = smf.ols("score ~ treated", data=df).fit(cov_type="cluster", cov_kwds={"groups": team})
    se_c, se_cl = classic.bse["treated"], clus.bse["treated"]
    print(f"ex5 treated teams={treated_teams.sum()} of {teams}")
    print(f"ex5 treated SE classic={se_c:.3f} cluster={se_cl:.3f} ratio={se_cl / se_c:.2f}")
    print(f"ex5 p classic={classic.pvalues['treated']:.1e} cluster={clus.pvalues['treated']:.3f}")
    assert abs(se_c - 0.090) < 0.001 and abs(se_cl - 0.338) < 0.001
    assert abs(se_cl / se_c - 3.75) < 0.01 and treated_teams.sum() == 21
    rho = 1.0 / (1.0 + 1.0)
    deff = 1 + (m - 1) * rho
    n_eff = teams * m / deff
    print(f"ex5 variance ratio={(se_cl / se_c) ** 2:.1f}", end=" ")
    print(f"design effect={deff:.0f} effective n={n_eff:.0f}")
    assert round((se_cl / se_c) ** 2) == 14 and deff == 13 and round(n_eff) == 77
    assert classic.pvalues["treated"] < 1e-10 and abs(clus.pvalues["treated"] - 0.078) < 0.001


def example_6_bad_control(seed: int = 3, n: int = 5_000) -> None:
    """Controlling for a mediator hides the total effect of a discount on revenue."""
    rng = np.random.default_rng(seed)
    discount = rng.integers(0, 2, n)
    visits = 3 + 2 * discount + rng.normal(0, 1, n)  # discount works by bringing visits
    revenue = 10 * visits + rng.normal(0, 5, n)
    df = pd.DataFrame({"revenue": revenue, "discount": discount, "visits": visits})
    total = smf.ols("revenue ~ discount", data=df).fit().params["discount"]
    direct = smf.ols("revenue ~ discount + visits", data=df).fit().params["discount"]
    print(f"ex6 total effect={total:.2f}; 'controlling' for visits={direct:.2f}")
    assert abs(total - 19.52) < 0.01 and abs(direct - -0.29) < 0.01


def example_7_retransformation(seed: int = 4) -> None:
    """exp(predicted log salary) is a median, not a mean: Duan's smearing estimate."""
    df = salaries()
    m = smf.ols("np.log(salary) ~ experience + C(edu) + remote", data=df).fit()
    naive = np.exp(m.fittedvalues).mean()
    smear = np.mean(np.exp(m.resid))
    actual = df["salary"].mean()
    print(f"ex7 mean salary={actual:,.0f} naive exp(fit)={naive:,.0f} smeared={naive * smear:,.0f}")
    print(f"ex7 smearing factor={smear:.4f}")
    assert abs(smear - 1.0204) < 0.0001 and abs(1 - naive / actual - 0.019) < 0.001
    assert round(actual) == 76_624 and abs(naive - 75_133) < 1 and abs(naive * smear - 76_666) < 1


if __name__ == "__main__":
    example_1_reading_the_table()
    example_2_interaction_and_centering()
    example_3_coding_changes_coefficients_not_fit()
    example_4_confounding()
    example_5_robust_and_clustered()
    example_6_bad_control()
    example_7_retransformation()
