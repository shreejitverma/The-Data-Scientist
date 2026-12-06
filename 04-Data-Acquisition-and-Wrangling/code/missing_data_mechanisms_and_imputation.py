"""Numbers quoted in 05-Missing-Data-Mechanisms-and-Imputation.md.

Run from this folder: python missing_data_mechanisms_and_imputation.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N = 5_000


def population(seed: int = 0) -> pd.DataFrame:
    """Age, experience and education drive income (in $k); all four are fully known here."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(22, 65, N)
    experience = np.clip(age - 22 - rng.gamma(2, 2, N), 0, None)
    education = np.round(rng.normal(14, 2, N))
    income = 10 + 0.6 * age + 1.2 * experience + 3.0 * (education - 14) + rng.normal(0, 8, N)
    return pd.DataFrame(
        {"age": age, "experience": experience, "education": education, "income": income}
    )


def logistic(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def make_missing(df: pd.DataFrame, mechanism: str, seed: int = 1) -> pd.Series:
    """Return a boolean mask of missing incomes, about 30 percent under each mechanism."""
    rng = np.random.default_rng(seed)
    if mechanism == "MCAR":
        p = np.full(len(df), 0.3)
    elif mechanism == "MAR":  # depends only on observed age
        p = logistic(-1.2 + 0.12 * (df["age"].to_numpy() - 43))
    elif mechanism == "MNAR":  # depends on income itself: high earners decline to answer
        z = (df["income"] - df["income"].mean()) / df["income"].std()
        p = logistic(-1.2 + 1.5 * z.to_numpy())
    else:
        raise ValueError(mechanism)
    return pd.Series(rng.random(len(df)) < p, index=df.index)


def example_1_deletion_bias() -> dict:
    df = population()
    true_mean = df["income"].mean()
    true_slope = LinearRegression().fit(df[["age"]], df["income"]).coef_[0]
    out = {}
    for mech in ["MCAR", "MAR", "MNAR"]:
        miss = make_missing(df, mech)
        cc = df[~miss]
        slope = LinearRegression().fit(cc[["age"]], cc["income"]).coef_[0]
        auc = roc_auc_score(miss, df["age"])  # can observed age predict missingness?
        out[mech] = {
            "frac": miss.mean(),
            "cc_mean_bias": cc["income"].mean() - true_mean,
            "cc_slope_bias": slope - true_slope,
            "age_auc": auc,
        }
        print(
            f"ex1 {mech:4s} missing={miss.mean():.3f} complete-case mean bias="
            f"{out[mech]['cc_mean_bias']:+.2f} slope bias={out[mech]['cc_slope_bias']:+.3f} "
            f"AUC(age -> missing)={auc:.3f}"
        )
    print(f"ex1 true mean income={true_mean:.2f} true slope on age={true_slope:.3f}")
    assert round(true_mean, 2) == 57.24 and round(true_slope, 3) == 1.763
    assert all(0.27 < out[m]["frac"] < 0.33 for m in out)
    assert abs(out["MCAR"]["cc_mean_bias"]) < 0.5 and abs(out["MCAR"]["cc_slope_bias"]) < 0.05
    assert round(out["MAR"]["cc_mean_bias"], 2) == -8.13  # older, richer people missing
    assert abs(out["MAR"]["cc_slope_bias"]) < 0.05  # regression on the MAR driver is fine
    assert round(out["MNAR"]["cc_mean_bias"], 2) == -8.51
    assert round(out["MNAR"]["cc_slope_bias"], 3) == -0.121  # and here even the slope is biased
    assert 0.47 < out["MCAR"]["age_auc"] < 0.53
    assert out["MAR"]["age_auc"] > 0.8 and out["MNAR"]["age_auc"] > 0.7
    assert [round(out[k]["age_auc"], 3) for k in out] == [0.495, 0.833, 0.797]
    assert [round(out[k]["frac"], 3) for k in out] == [0.304, 0.316, 0.306]
    return out


def em_mvn(x: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood mean and covariance of a multivariate normal with missing values."""
    obs = ~np.isnan(x)
    patterns = [(np.asarray(rows), ~np.array(pat)) for pat, rows in _groups(~obs)]
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    for _ in range(iters):
        filled = np.where(obs, x, 0.0)
        extra = np.zeros_like(sigma)
        for rows, o in patterns:
            m = ~o
            if not m.any():
                continue
            reg = sigma[np.ix_(m, o)] @ np.linalg.inv(sigma[np.ix_(o, o)])
            filled[np.ix_(rows, m)] = mu[m] + (x[np.ix_(rows, o)] - mu[o]) @ reg.T
            extra[np.ix_(m, m)] += len(rows) * (sigma[np.ix_(m, m)] - reg @ sigma[np.ix_(o, m)])
        mu = filled.mean(axis=0)
        diff = filled - mu
        sigma = (diff.T @ diff + extra) / len(x)
    return mu, sigma


def _groups(missing: np.ndarray):
    """Yield (pattern, row indices) for each distinct missingness pattern."""
    keys = pd.Series([tuple(r) for r in missing])
    return keys.groupby(keys).groups.items()


def littles_mcar_test(df: pd.DataFrame) -> tuple[float, int, float]:
    """Little (1988): compare each missingness pattern's observed means with the ML means."""
    x = df.to_numpy(dtype=float)
    mu, sigma = em_mvn(x)
    d2, df_total = 0.0, 0
    for pat, rows in _groups(np.isnan(x)):
        o = ~np.array(pat)
        sub = x[np.asarray(rows)][:, o]
        diff = sub.mean(axis=0) - mu[o]
        d2 += len(sub) * diff @ np.linalg.inv(sigma[np.ix_(o, o)]) @ diff
        df_total += int(o.sum())
    dof = df_total - x.shape[1]
    return float(d2), dof, float(stats.chi2.sf(d2, dof))


def example_2_littles_test() -> None:
    df = population().iloc[:1_000]
    results = {}
    for mech in ["MCAR", "MAR", "MNAR"]:
        d = df[["age", "income"]].copy()
        d.loc[make_missing(df, mech), "income"] = np.nan
        results[mech] = littles_mcar_test(d)
        print(
            f"ex2 Little's test {mech:4s} d2={results[mech][0]:7.2f} df={results[mech][1]} "
            f"p={results[mech][2]:.3g}"
        )
    assert results["MCAR"][1] == 1 and results["MCAR"][2] > 0.05
    assert results["MAR"][2] < 1e-6 and results["MNAR"][2] < 1e-6
    assert [round(results[k][0], 2) for k in results] == [0.39, 279.51, 227.95]
    assert round(results["MCAR"][2], 2) == 0.53


def example_3_single_imputation_distortion() -> None:
    """Mean imputation keeps the mean (under MCAR) but shrinks variance and correlation."""
    df = population()
    miss = make_missing(df, "MCAR")
    filled = df["income"].mask(miss).fillna(df.loc[~miss, "income"].mean())
    sd_ratio = filled.std() / df["income"].std()
    r_true = df["income"].corr(df["age"])
    r_filled = filled.corr(df["age"])
    print(
        f"ex3 mean imputation under MCAR: sd ratio={sd_ratio:.3f} "
        f"(sqrt(1-0.3)={np.sqrt(0.7):.3f}) corr with age {r_true:.3f} -> {r_filled:.3f}"
    )
    assert round(sd_ratio, 3) == 0.837
    assert round(r_true, 3) == 0.902 and round(r_filled, 3) == 0.750


def example_4_imputer_accuracy() -> dict:
    """RMSE of imputed incomes against the hidden truth, under MAR."""
    df = population()
    miss = make_missing(df, "MAR")
    x = df.copy()
    x.loc[miss, "income"] = np.nan
    imputers = {
        "mean": SimpleImputer(strategy="mean"),
        "median": SimpleImputer(strategy="median"),
        "knn (k=10, scaled)": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10)),
        "iterative (MICE-style)": IterativeImputer(random_state=0, max_iter=10),
    }
    out = {}
    truth = df.loc[miss, "income"]
    for name, imp in imputers.items():
        filled = pd.DataFrame(imp.fit_transform(x), columns=x.columns, index=x.index)
        if name.startswith("knn"):  # undo the scaling for the income column
            sc = imp.named_steps["standardscaler"]
            filled["income"] = filled["income"] * sc.scale_[3] + sc.mean_[3]
        err = filled.loc[miss, "income"] - truth
        out[name] = (float(np.sqrt((err**2).mean())), float(err.mean()))
        print(f"ex4 {name:24s} RMSE={out[name][0]:6.2f} bias={out[name][1]:+6.2f}")
    assert out["iterative (MICE-style)"][0] < out["knn (k=10, scaled)"][0] < out["mean"][0]
    assert round(out["mean"][0], 2) == 32.06 and round(out["iterative (MICE-style)"][0], 2) == 7.84
    assert round(out["knn (k=10, scaled)"][0], 2) == 8.21 and round(out["median"][0], 2) == 34.19
    assert round(out["mean"][1], 2) == -25.73  # biased low: the missing are older, richer
    return out


def example_5_missing_indicator() -> None:
    """Under MNAR the fact of missingness predicts the target; an indicator captures it."""
    df = population()
    rng = np.random.default_rng(5)
    y = 0.5 * df["income"] + rng.normal(0, 5, N)
    miss = make_missing(df, "MNAR")
    x = df[["education", "income"]].copy()  # a model without age and experience
    x.loc[miss, "income"] = np.nan
    cv = KFold(5, shuffle=True, random_state=0)
    plain = make_pipeline(SimpleImputer(strategy="mean"), LinearRegression())
    flagged = make_pipeline(SimpleImputer(strategy="mean", add_indicator=True), LinearRegression())
    r2_plain = cross_val_score(plain, x, y, cv=cv, scoring="r2").mean()
    r2_flag = cross_val_score(flagged, x, y, cv=cv, scoring="r2").mean()
    print(f"ex5 MNAR: CV R2 mean-impute={r2_plain:.3f} with missing indicator={r2_flag:.3f}")
    assert round(r2_plain, 3) == 0.475 and round(r2_flag, 3) == 0.696


def example_6_imputation_leakage() -> None:
    """Imputing with the target in the frame, before splitting, leaks y into the features."""
    df = population()
    rng = np.random.default_rng(6)
    y = pd.Series(0.5 * df["income"] + rng.normal(0, 5, N), name="y")
    x = df[["education", "income"]].copy()
    x.loc[rng.random(N) < 0.5, "income"] = np.nan  # half of a key feature is missing (MCAR)
    cv = KFold(5, shuffle=True, random_state=0)

    leaky = IterativeImputer(random_state=0).fit_transform(pd.concat([x, y], axis=1))[:, :2]
    r2_leaky = cross_val_score(LinearRegression(), leaky, y, cv=cv, scoring="r2").mean()
    honest = make_pipeline(IterativeImputer(random_state=0), LinearRegression())
    r2_honest = cross_val_score(honest, x, y, cv=cv, scoring="r2").mean()
    rng_test = np.random.default_rng(7)
    fresh = population(seed=99)
    y_new = 0.5 * fresh["income"] + rng_test.normal(0, 5, N)
    x_new = fresh[["education", "income"]].copy()
    x_new.loc[rng_test.random(N) < 0.5, "income"] = np.nan
    r2_deployed = honest.fit(x, y).score(x_new, y_new)
    print(
        f"ex6 CV R2 impute-with-target-before-split={r2_leaky:.3f} "
        f"pipeline={r2_honest:.3f} new data={r2_deployed:.3f}"
    )
    assert r2_leaky - r2_honest > 0.2
    assert abs(r2_deployed - r2_honest) < 0.05
    assert round(r2_leaky, 3) == 0.927 and round(r2_honest, 3) == 0.440
    assert round(r2_deployed, 3) == 0.473


def rubin(x: pd.DataFrame, col: int, m: int) -> tuple[float, float, float, float]:
    """Pool m stochastic imputations of the mean of column col with Rubin's rules."""
    estimates, variances = [], []
    for i in range(m):
        imp = IterativeImputer(sample_posterior=True, random_state=i, max_iter=10)
        values = imp.fit_transform(x)[:, col]
        estimates.append(values.mean())
        variances.append(values.var(ddof=1) / len(values))
    q_bar = float(np.mean(estimates))
    w = float(np.mean(variances))  # within-imputation variance
    b = float(np.var(estimates, ddof=1))  # between-imputation variance
    t = w + (1 + 1 / m) * b
    return q_bar, float(np.sqrt(w)), float(np.sqrt(t)), (1 + 1 / m) * b / t


def example_7_multiple_imputation(m: int = 20) -> None:
    """Rubin's rules: MI widens the standard error by the imputation uncertainty."""
    df = population()
    true_mean = df["income"].mean()

    miss = make_missing(df, "MAR")
    x = df.copy()
    x.loc[miss, "income"] = np.nan
    q_strong, se1_strong, se_strong, fmi_strong = rubin(x, 3, m)
    cc = df.loc[~miss, "income"]
    print(
        f"ex7 strong predictors, MAR: true={true_mean:.2f} complete-case={cc.mean():.2f} "
        f"MI={q_strong:.2f} SE single={se1_strong:.3f} MI={se_strong:.3f} "
        f"FMI={fmi_strong:.2f}"
    )

    miss = make_missing(df, "MCAR")
    x = df[["education", "income"]].copy()
    x.loc[miss, "income"] = np.nan
    q_weak, se1_weak, se_weak, fmi_weak = rubin(x, 1, m)
    print(
        f"ex7 weak predictor, MCAR: MI={q_weak:.2f} SE single={se1_weak:.3f} "
        f"MI={se_weak:.3f} FMI={fmi_weak:.2f}"
    )

    assert abs(q_strong - true_mean) < 0.3 and true_mean - cc.mean() > 8
    assert round(se1_strong, 3) == 0.344 and round(se_strong, 3) == 0.348
    assert round(fmi_strong, 2) == 0.02
    assert abs(q_weak - true_mean) < 1.0
    assert se_weak / se1_weak > 1.1 and fmi_weak > 0.15
    assert (round(se1_weak, 3), round(se_weak, 3), round(fmi_weak, 2)) == (0.345, 0.389, 0.21)


if __name__ == "__main__":
    example_1_deletion_bias()
    example_2_littles_test()
    example_3_single_imputation_distortion()
    example_4_imputer_accuracy()
    example_5_missing_indicator()
    example_6_imputation_leakage()
    example_7_multiple_imputation()
