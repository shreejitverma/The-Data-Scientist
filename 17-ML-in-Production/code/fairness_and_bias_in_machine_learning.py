"""Numbers quoted in 06-Fairness-and-Bias-in-Machine-Learning.md.

Run from this folder: python fairness_and_bias_in_machine_learning.py

Synthetic lending data: label y = 1 means the applicant repays, prediction 1 means approve.
Group B has a lower historical repayment rate and a noisier credit score (thin files).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def make_data(n: int = 60_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = (rng.random(n) < 0.3).astype(int)  # 1 = group B
    z = rng.normal(0, 1, n)  # true creditworthiness, same distribution in both groups
    offset = np.where(g == 1, -0.6, 0.4)  # historical gap in repayment
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * z + offset)))).astype(int)
    noise_sd = np.where(g == 1, 1.0, 0.5)  # thinner credit files for group B
    score = z + rng.normal(0, 1, n) * noise_sd
    zip_signal = g + rng.normal(0, 0.5, n)  # neighborhood: a proxy for group
    return pd.DataFrame({"g": g, "score": score, "zip": zip_signal, "y": y})


def group_rates(y: np.ndarray, pred: np.ndarray, g: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for name, k in (("A", 0), ("B", 1)):
        m = g == k
        yt, yp = y[m], pred[m]
        out[name] = {
            "base_rate": yt.mean(),
            "selection": yp.mean(),
            "tpr": yp[yt == 1].mean(),
            "fpr": yp[yt == 0].mean(),
            "ppv": yt[yp == 1].mean(),
        }
    return out


def split(df: pd.DataFrame):
    return train_test_split(df, test_size=0.5, random_state=0, stratify=df[["g", "y"]])


def example_1_unaware_model() -> dict:
    """Group attribute dropped ('fairness through unawareness'), zip proxy kept."""
    train, test = split(make_data())
    feats = ["score", "zip"]
    model = LogisticRegression().fit(train[feats], train["y"])
    p = model.predict_proba(test[feats])[:, 1]
    pred = (p >= 0.5).astype(int)
    r = group_rates(test["y"].to_numpy(), pred, test["g"].to_numpy())
    dp_diff = r["A"]["selection"] - r["B"]["selection"]
    di_ratio = r["B"]["selection"] / r["A"]["selection"]
    eo_tpr, eo_fpr = r["A"]["tpr"] - r["B"]["tpr"], r["A"]["fpr"] - r["B"]["fpr"]
    for k in ("A", "B"):
        print("ex1 group " + k + " " + " ".join(f"{m}={v:.3f}" for m, v in r[k].items()))
    print(f"ex1 demographic parity difference={dp_diff:.3f} disparate impact ratio={di_ratio:.3f}")
    print(f"ex1 equalized odds gaps: TPR {eo_tpr:.3f}, FPR {eo_fpr:.3f}")
    print(f"ex1 zip coefficient={model.coef_[0][1]:.3f} (the model learned the proxy)")
    rr = {k: {m: round(v, 3) for m, v in d.items()} for k, d in r.items()}
    assert rr["A"]["base_rate"] == 0.570 and rr["B"]["base_rate"] == 0.387
    assert rr["A"]["selection"] == 0.574 and rr["B"]["selection"] == 0.426
    assert round(dp_diff, 3) == 0.148 and round(di_ratio, 3) == 0.742 and di_ratio < 0.8
    assert round(eo_tpr, 3) == 0.127 and round(eo_fpr, 3) == 0.040
    assert model.coef_[0][1] < 0
    return {"r": r, "test": test, "p": p}


def calibration_by_group(y, p, g, bins=(0.0, 0.3, 0.5, 0.7, 1.0)) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p, "g": np.where(g == 1, "B", "A")})
    df["bin"] = pd.cut(df["p"], bins)
    return df.groupby(["bin", "g"], observed=True).agg(mean_p=("p", "mean"), rate=("y", "mean"))


def example_2_calibration_and_impossibility() -> dict:
    """A group-aware model is calibrated within groups, so error rates must differ."""
    data = make_data()
    data["score_x_g"] = data["score"] * data["g"]  # lets the score's slope differ by group
    train, test = split(data)
    feats = ["score", "g", "score_x_g"]
    model = LogisticRegression().fit(train[feats], train["y"])
    p = model.predict_proba(test[feats])[:, 1]
    y, g = test["y"].to_numpy(), test["g"].to_numpy()
    cal = calibration_by_group(y, p, g)
    max_gap = float((cal["mean_p"] - cal["rate"]).abs().max())
    pred = (p >= 0.5).astype(int)
    r = group_rates(y, pred, g)
    print(f"ex2 calibration table (mean predicted vs observed rate):\n{cal.round(3)}")
    print(f"ex2 largest calibration gap in any bin and group={max_gap:.3f}")
    assert round(max_gap, 3) == 0.026
    for k in ("A", "B"):
        print("ex2 group " + k + " " + " ".join(f"{m}={v:.3f}" for m, v in r[k].items()))
    # Chouldechova (2017) identity, with 'positive' = repay and prediction = approve:
    # FPR = prev/(1-prev) * (1-PPV)/PPV * TPR
    for k in ("A", "B"):
        s = r[k]
        rhs = s["base_rate"] / (1 - s["base_rate"]) * (1 - s["ppv"]) / s["ppv"] * s["tpr"]
        print(f"ex2 group {k}: FPR={s['fpr']:.4f} identity gives {rhs:.4f}")
        assert np.isclose(s["fpr"], rhs)
    assert [round(r["A"][m], 3) for m in ("tpr", "fpr", "ppv")] == [0.792, 0.388, 0.730]
    assert [round(r["B"][m], 3) for m in ("tpr", "fpr", "ppv")] == [0.435, 0.162, 0.629]
    return {"r": r, "p": p, "y": y, "g": g}


def threshold_for_tpr(p: np.ndarray, y: np.ndarray, target: float) -> float:
    """Largest threshold whose TPR reaches the target."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def example_3_post_processing(state: dict) -> None:
    """Equal opportunity: group-specific thresholds that equalize TPR (Hardt et al. 2016)."""
    p, y, g = state["p"], state["y"], state["g"]
    base = (p >= 0.5).astype(int)
    target = base[y == 1].mean()  # keep the overall TPR, equalize it across groups
    t = {k: threshold_for_tpr(p[g == k], y[g == k], target) for k in (0, 1)}
    adjusted = np.where(g == 1, p >= t[1], p >= t[0]).astype(int)
    r0, r1 = group_rates(y, base, g), group_rates(y, adjusted, g)
    acc0, acc1 = (base == y).mean(), (adjusted == y).mean()
    print(f"ex3 thresholds A={t[0]:.3f} B={t[1]:.3f} (single threshold was 0.5)")
    for name, r in (("before", r0), ("after", r1)):
        print(
            f"ex3 {name}: TPR A={r['A']['tpr']:.3f} B={r['B']['tpr']:.3f} "
            f"FPR A={r['A']['fpr']:.3f} B={r['B']['fpr']:.3f} "
            f"selection A={r['A']['selection']:.3f} B={r['B']['selection']:.3f}"
        )
    print(f"ex3 accuracy before={acc0:.4f} after={acc1:.4f}")
    assert round(t[0], 3) == 0.567 and round(t[1], 3) == 0.358
    assert round(r1["A"]["tpr"], 3) == round(r1["B"]["tpr"], 3) == 0.712
    assert round(r1["A"]["fpr"], 3) == 0.292 and round(r1["B"]["fpr"], 3) == 0.388
    assert round(acc0, 4) == 0.7048 and round(acc1, 4) == 0.6925


def example_4_reweighing() -> None:
    """Kamiran and Calders (2012): weight each (group, label) cell to make g and y independent."""
    train, test = split(make_data())
    feats = ["score", "zip"]
    cell = train.groupby(["g", "y"]).size() / len(train)
    pg, py = train["g"].value_counts(normalize=True), train["y"].value_counts(normalize=True)
    w = train.apply(lambda r: pg[r["g"]] * py[r["y"]] / cell[(r["g"], r["y"])], axis=1)
    plain = LogisticRegression().fit(train[feats], train["y"])
    weighted = LogisticRegression().fit(train[feats], train["y"], sample_weight=w)
    y, g = test["y"].to_numpy(), test["g"].to_numpy()
    got = {}
    for name, m in (("plain", plain), ("reweighed", weighted)):
        pred = (m.predict_proba(test[feats])[:, 1] >= 0.5).astype(int)
        r = group_rates(y, pred, g)
        dp = r["A"]["selection"] - r["B"]["selection"]
        print(
            f"ex4 {name:9s} selection A={r['A']['selection']:.3f} B={r['B']['selection']:.3f} "
            f"DP diff={dp:.3f} accuracy={(pred == y).mean():.4f}"
        )
        got[name] = (round(dp, 3), round((pred == y).mean(), 4))
    cell_w = w.groupby([train["g"], train["y"]]).first().round(3)
    print(f"ex4 weights by (group, label) cell: {cell_w.to_dict()}")
    assert got == {"plain": (0.148, 0.6969), "reweighed": (0.037, 0.6943)}
    assert cell_w.to_dict() == {(0, 0): 1.127, (0, 1): 0.904, (1, 0): 0.79, (1, 1): 1.333}


if __name__ == "__main__":
    example_1_unaware_model()
    state = example_2_calibration_and_impossibility()
    example_3_post_processing(state)
    example_4_reweighing()
