"""Numbers quoted in 07-Privacy-Preserving-Data-Science.md.

Run from this folder: python privacy_preserving_data_science.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def example_1_uniqueness_and_k_anonymity() -> None:
    """How many people are unique on (ZIP, birth date, sex), and what generalization buys."""
    rng = np.random.default_rng(0)
    n = 50_000
    people = pd.DataFrame(
        {
            "zip5": rng.integers(0, 40, n) + 10_000,  # 40 ZIP codes, about 1,250 people each
            "birth": pd.to_datetime("1940-01-01")
            + pd.to_timedelta(rng.integers(0, 365 * 60, n), unit="D"),
            "sex": rng.choice(["F", "M"], n),
            "diagnosis": rng.choice(
                ["flu", "asthma", "diabetes", "none"], n, p=[0.1, 0.1, 0.1, 0.7]
            ),
        }
    )

    def k_profile(cols: list[str]) -> tuple[float, int]:
        sizes = people.groupby(cols, observed=True)["sex"].transform("size")
        return float((sizes == 1).mean()), int(sizes.min())

    unique_full, k_full = k_profile(["zip5", "birth", "sex"])
    people["zip4"] = people["zip5"] // 10
    assert people["zip4"].nunique() == 4
    people["birth_year"] = people["birth"].dt.year
    people["decade"] = people["birth_year"] // 10 * 10
    unique_year, k_year = k_profile(["zip5", "birth_year", "sex"])
    n_unique_year = int(round(unique_year * n))
    assert n_unique_year == 2 and k_year == 1
    unique_gen, k_gen = k_profile(["zip4", "decade", "sex"])
    classes = people.groupby(["zip4", "decade", "sex"])["diagnosis"]
    l_div = int(classes.nunique().min())
    print(f"ex1 unique on (zip5, birth date, sex): {unique_full:.3f}, min class size k={k_full}")
    print(
        f"ex1 unique on (zip5, birth year, sex): {n_unique_year} people, min class size k={k_year}"
    )
    print(
        f"ex1 unique on (zip4, decade, sex) with {people['zip4'].nunique()} ZIP prefixes: "
        f"{unique_gen:.3f}, k={k_gen}, l-diversity={l_div}"
    )
    assert (
        round(unique_full, 3) == 0.973
        and k_full == 1
        and k_gen == 993
        and l_div == 4
        and unique_gen == 0
    )

    # Homogeneity attack on a small release: one equivalence class shares a diagnosis.
    small = pd.DataFrame(
        {
            "zip3": [100, 100, 100, 101, 101, 101],
            "decade": [1970] * 6,
            "sex": ["F"] * 6,
            "diagnosis": ["diabetes", "diabetes", "diabetes", "flu", "none", "asthma"],
        }
    )
    groups = small.groupby(["zip3", "decade", "sex"])["diagnosis"]
    print(f"ex1 small release: k={groups.size().min()}, l per class={groups.nunique().tolist()}")
    assert groups.size().min() == 3 and groups.nunique().tolist() == [1, 3]


def laplace_count(true_count: int, epsilon: float, rng, size: int) -> np.ndarray:
    return true_count + rng.laplace(0.0, 1.0 / epsilon, size)  # sensitivity of a count is 1


def example_2_laplace_mechanism() -> None:
    rng = np.random.default_rng(1)
    true = 1234
    got = {}
    for eps in (0.1, 1.0, 5.0):
        noisy = laplace_count(true, eps, rng, 200_000)
        mae = np.mean(np.abs(noisy - true))
        within = np.mean(np.abs(noisy - true) <= 10)
        got[eps] = (round(mae, 2), round(within, 3))
        print(f"ex2 eps={eps:>3}: scale={1 / eps:.1f} mean abs error={mae:.2f}")
        print(f"ex2 eps={eps:>3}: P(|err| <= 10)={within:.3f}")
    assert got == {0.1: (9.98, 0.633), 1.0: (1.0, 1.0), 5.0: (0.2, 1.0)}
    assert np.isclose(got[0.1][1], 1 - np.exp(-1), atol=0.003), "P(|Laplace(b)| <= b) = 1 - 1/e"
    # Privacy guarantee: density ratio for neighboring datasets (counts 1234 vs 1235) <= e^eps.
    eps, x = 1.0, np.linspace(1200, 1270, 701)
    ratio = stats.laplace.pdf(x, true, 1 / eps) / stats.laplace.pdf(x, true + 1, 1 / eps)
    print(f"ex2 max density ratio for neighbors at eps=1: {ratio.max():.4f} (e = {np.e:.4f})")
    assert ratio.max() <= np.e + 1e-9

    # A bounded mean: incomes clipped to [0, 200k], n = 10,000, so sensitivity = 200k / n = 20.
    incomes = np.clip(rng.lognormal(10.8, 0.6, 10_000), 0, 200_000)
    sens = 200_000 / len(incomes)
    noisy_means = incomes.mean() + rng.laplace(0, sens / 1.0, 50_000)
    print(f"ex2 mean income={incomes.mean():.0f} sensitivity={sens:.0f}")
    print(
        f"ex2 eps=1 noise sd={noisy_means.std():.1f} (theory sqrt(2) * 20 = {np.sqrt(2) * 20:.1f})"
    )
    assert sens == 20 and round(incomes.mean()) == 58447
    assert abs(noisy_means.std() - np.sqrt(2) * 20) < 0.5


def example_3_budget_and_randomized_response() -> None:
    """Sequential composition, and local DP by randomized response."""
    total_eps, queries = 1.0, 10
    per_query = total_eps / queries
    print(f"ex3 budget eps={total_eps} over {queries} counts: eps={per_query} each")
    print(f"ex3 noise scale per count={1 / per_query:.0f} versus {1 / total_eps:.0f} for one count")
    assert per_query == 0.1

    rng = np.random.default_rng(2)
    n, true_rate = 20_000, 0.12  # share who cheated on a test
    truth = rng.random(n) < true_rate
    first_coin, second_coin = rng.random(n) < 0.5, rng.random(n) < 0.5
    answers = np.where(first_coin, truth, second_coin)  # heads: tell truth; tails: random answer
    observed = answers.mean()
    estimate = 2 * observed - 0.5  # P(yes) = 0.5 * pi + 0.25
    se = 2 * np.sqrt(observed * (1 - observed) / n)
    eps_rr = np.log(0.75 / 0.25)
    print(
        f"ex3 randomized response: {answers.sum()} of {n} answer yes, observed yes={observed:.5f} "
        f"estimate={estimate:.4f} se={se:.4f}"
    )
    print(f"ex3 epsilon of the fair-coin protocol = ln 3 = {eps_rr:.4f}")
    se_plain = np.sqrt(true_rate * (1 - true_rate) / n)
    print(f"ex3 se without privacy={se_plain:.4f}")
    assert answers.sum() == 6225 and observed == 0.31125 and round(estimate, 4) == 0.1225
    assert round(se, 4) == 0.0065 and round(se_plain, 4) == 0.0023
    assert abs(estimate - true_rate) < 2 * se and np.isclose(eps_rr, np.log(3))
    print(f"ex3 se ratio={se / se_plain:.2f}, sample-size factor={(se / se_plain) ** 2:.1f}")
    assert round(se / se_plain, 1) == 2.8 and round((se / se_plain) ** 2) == 8


def example_4_federated_averaging() -> None:
    """FedAvg: clients train locally, the server averages weights; raw rows never move."""
    rng = np.random.default_rng(3)
    d = 20
    w_true = rng.normal(0, 0.6, d)

    def client_data(n, shift):
        X = rng.normal(shift, 1.0, (n, d))
        y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w_true - 0.5)))).astype(float)
        return X, y

    sizes_shifts = ((60, -0.3), (300, 0.0), (500, 0.2), (800, 0.4), (1000, 0.6))
    clients = [client_data(n, s) for n, s in sizes_shifts]
    X_test, y_test = client_data(5000, 0.2)

    def local_steps(w, b, X, y, epochs=5, lr=0.1):
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(X @ w + b)))
            w = w - lr * X.T @ (p - y) / len(y)
            b = b - lr * np.mean(p - y)
        return w, b

    w, b = np.zeros(d), 0.0
    sizes = np.array([len(y) for _, y in clients])
    for _ in range(60):
        updates = [local_steps(w, b, X, y) for X, y in clients]
        w = np.average([u[0] for u in updates], axis=0, weights=sizes)
        b = float(np.average([u[1] for u in updates], weights=sizes))
    auc_fed = roc_auc_score(y_test, X_test @ w + b)
    X_all = np.vstack([X for X, _ in clients])
    y_all = np.concatenate([y for _, y in clients])
    auc_central = roc_auc_score(
        y_test, LogisticRegression(max_iter=1000).fit(X_all, y_all).decision_function(X_test)
    )
    small = LogisticRegression(max_iter=1000).fit(*clients[0])
    auc_small = roc_auc_score(y_test, small.decision_function(X_test))
    print(f"ex4 clients={sizes.tolist()} rounds=60 local epochs=5")
    print(f"ex4 test AUC federated={auc_fed:.4f} centralized={auc_central:.4f}")
    print(f"ex4 test AUC smallest client alone={auc_small:.4f}")
    assert abs(auc_fed - 0.93) < 0.01 and abs(auc_central - 0.93) < 0.01
    assert abs(auc_fed - auc_central) < 0.005, "federation matches pooling"
    assert abs(auc_small - 0.85) < 0.01 and abs(auc_central - auc_small - 0.08) < 0.01


def example_5_synthetic_data() -> None:
    """Independent marginals versus a Gaussian copula: utility (TSTR) and copying risk."""
    rng = np.random.default_rng(4)
    n = 6000
    cov = np.array([[1.0, 0.7, 0.3], [0.7, 1.0, 0.4], [0.3, 0.4, 1.0]])
    Z = rng.multivariate_normal(np.zeros(3), cov, n, method="cholesky")
    real = pd.DataFrame(
        {
            "age": np.round(40 + 12 * Z[:, 0]),
            "income": np.exp(10.5 + 0.5 * Z[:, 1]),
            "debt": stats.expon.ppf(stats.norm.cdf(Z[:, 2])) * 5000,
        }
    )
    risk = -1 + 1.2 * Z[:, 2] - 0.8 * Z[:, 1]
    real["default"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    train, test = real.iloc[: n // 2], real.iloc[n // 2 :]
    cols, feats = list(real.columns), ["age", "income", "debt"]

    def marginals(df: pd.DataFrame, m: int) -> pd.DataFrame:
        return pd.DataFrame({c: rng.choice(df[c].to_numpy(), m) for c in cols})

    def gaussian_copula(df: pd.DataFrame, m: int) -> pd.DataFrame:
        z = stats.norm.ppf(df.rank().to_numpy() / (len(df) + 1))
        z_new = rng.multivariate_normal(
            np.zeros(len(cols)), np.corrcoef(z, rowvar=False), m, method="cholesky"
        )
        u_new = stats.norm.cdf(z_new)
        return pd.DataFrame(
            {c: np.quantile(df[c], u_new[:, i], method="inverted_cdf") for i, c in enumerate(cols)}
        )

    def design(df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([df["age"], np.log(df["income"]), np.log1p(df["debt"])])

    def tstr_auc(df: pd.DataFrame) -> float:
        model = LogisticRegression(max_iter=1000).fit(design(df), df["default"])
        return roc_auc_score(test["default"], model.decision_function(design(test)))

    mu, sd = train[feats].mean(), train[feats].std()
    real_std = ((train[feats] - mu) / sd).to_numpy()
    results = {}
    for name, data in (
        ("real", train),
        ("marginals", marginals(train, 3000)),
        ("copula", gaussian_copula(train, 3000)),
    ):
        rho = data[["income", "debt"]].corr(method="spearman").iloc[0, 1]
        # Distance to the closest real training record, in standard units, for 500 rows.
        s = ((data[feats].iloc[:500] - mu) / sd).to_numpy()
        dcr = np.sqrt(((s[:, None, :] - real_std[None, :, :]) ** 2).sum(-1)).min(axis=1)
        results[name] = (tstr_auc(data), rho, float(np.median(dcr)))
        print(
            f"ex5 {name:9s} train-on-this test-on-real AUC={results[name][0]:.4f} "
            f"spearman(income, debt)={rho:.3f} median DCR={results[name][2]:.3f}"
        )
    r = {k: tuple(round(v, 3) for v in vals) for k, vals in results.items()}
    assert r["real"][1:] == (0.385, 0.0) and r["marginals"][1:] == (-0.009, 0.13)
    assert abs(results["real"][0] - 0.76) < 0.01 and abs(results["marginals"][0] - 0.63) < 0.01
    assert np.allclose(results["copula"], (0.76, 0.38, 0.10), rtol=0, atol=0.01)
    assert abs(results["copula"][0] - results["real"][0]) < 0.005, "copula keeps the signal"
    assert abs(results["copula"][1] - results["real"][1]) < 0.005, "copula keeps the ranks"


if __name__ == "__main__":
    example_1_uniqueness_and_k_anonymity()
    example_2_laplace_mechanism()
    example_3_budget_and_randomized_response()
    example_4_federated_averaging()
    example_5_synthetic_data()
