"""Numbers quoted in 12-Probability-Calibration.md.

Run from this folder: python probability_calibration.py [--figures]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins: sum_b (n_b/n) |mean(y) - mean(p)|."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def murphy(y: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    """Brier = reliability - resolution + uncertainty, exact when f takes finitely many values."""
    base = y.mean()
    rel = res = 0.0
    for v in np.unique(f):
        m = f == v
        w = m.mean()
        rel += w * (v - y[m].mean()) ** 2
        res += w * (y[m].mean() - base) ** 2
    return float(rel), float(res), float(base * (1 - base))


def splits():
    X, y = make_classification(
        n_samples=40_000,
        n_features=20,
        n_informative=4,
        n_redundant=10,
        class_sep=0.8,
        random_state=0,
    )
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.75, random_state=0)
    X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=2 / 3, random_state=0)
    return X_tr, y_tr, X_cal, y_cal, X_te, y_te


def models():
    return {
        "logistic": LogisticRegression(max_iter=1000),
        "naive Bayes": GaussianNB(),
        "random forest": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1),
    }


def report(name: str, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    row = {
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
        "ece": ece(y, p),
    }
    print(
        f"{name:34s} ROC AUC={row['roc_auc']:.3f} Brier={row['brier']:.4f} "
        f"log loss={row['log_loss']:.3f} ECE={row['ece']:.4f}"
    )
    return row


def example_1_uncalibrated() -> dict[str, dict[str, float]]:
    X_tr, y_tr, _, _, X_te, y_te = splits()
    out = {}
    for name, m in models().items():
        p = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        out[name] = report(f"ex1 {name}", y_te, p)
    return out


def example_2_brier_decomposition() -> tuple[float, float, float, float]:
    X_tr, y_tr, _, _, X_te, y_te = splits()
    p = GaussianNB().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    f = np.round(p, 1)  # forecasts reported to one decimal, as a weather service would
    rel, res, unc = murphy(y_te, f)
    brier = float(np.mean((f - y_te) ** 2))
    print(
        f"ex2 naive Bayes rounded: Brier={brier:.4f} = REL {rel:.4f} - RES {res:.4f} "
        f"+ UNC {unc:.4f}"
    )
    assert np.isclose(brier, rel - res + unc)
    return brier, rel, res, unc


def example_3_recalibrate() -> dict[str, dict[str, float]]:
    """Platt (sigmoid) and isotonic: cross-validated, and prefit on a held-out calibration set."""
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = splits()
    out = {}
    for method in ["sigmoid", "isotonic"]:
        cv_model = CalibratedClassifierCV(GaussianNB(), method=method, cv=5).fit(X_tr, y_tr)
        out[f"cv {method}"] = report(
            f"ex3 naive Bayes + {method} (cv=5)", y_te, cv_model.predict_proba(X_te)[:, 1]
        )
    sizes = (len(y_tr), len(y_cal), len(y_te))
    print(f"ex3 rows: training={sizes[0]} calibration={sizes[1]} test={sizes[2]}")
    assert sizes == (10_000, 10_000, 20_000)
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    for method in ["sigmoid", "isotonic"]:
        prefit = CalibratedClassifierCV(FrozenEstimator(rf), method=method).fit(X_cal, y_cal)
        out[f"rf prefit {method}"] = report(
            f"ex3 forest + {method} (held-out set)", y_te, prefit.predict_proba(X_te)[:, 1]
        )
    return out


def example_4_after_undersampling() -> dict[str, float]:
    """Train on a 50/50 undersample of a 6 percent problem, then repair the probabilities."""
    rng = np.random.default_rng(0)
    n = 60_000
    X = rng.normal(size=(n, 5))
    logit = X @ np.array([1.0, -1.0, 0.5, 0.5, 0.0]) - 3.6
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=0
    )
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    keep = rng.choice(neg, len(pos), replace=False)
    beta = len(keep) / len(neg)
    idx = np.r_[pos, keep]
    m = LogisticRegression(max_iter=1000).fit(X_tr[idx], y_tr[idx])
    p = m.predict_proba(X_te)[:, 1]
    p_prior = beta * p / (beta * p - p + 1)
    iso = CalibratedClassifierCV(FrozenEstimator(m), method="isotonic").fit(X_cal, y_cal)
    p_iso = iso.predict_proba(X_te)[:, 1]
    out = {
        "rate": float(y_te.mean()),
        "beta": float(beta),
        "mean_raw": float(p.mean()),
        "mean_prior": float(p_prior.mean()),
        "mean_iso": float(p_iso.mean()),
        "ece_raw": ece(y_te, p),
        "ece_prior": ece(y_te, p_prior),
        "ece_iso": ece(y_te, p_iso),
        "auc_raw": float(roc_auc_score(y_te, p)),
        "auc_prior": float(roc_auc_score(y_te, p_prior)),
    }
    print(f"ex4 test positive rate={out['rate']:.4f} beta (negatives kept)={beta:.4f}")
    print(
        f"ex4 mean predicted: raw={out['mean_raw']:.3f} prior-corrected={out['mean_prior']:.4f} "
        f"isotonic={out['mean_iso']:.4f}"
    )
    print(
        f"ex4 ECE: raw={out['ece_raw']:.4f} prior-corrected={out['ece_prior']:.4f} "
        f"isotonic={out['ece_iso']:.4f}; ROC AUC unchanged={out['auc_raw']:.4f}"
    )
    return out


def figure(out: Path) -> None:
    import matplotlib.pyplot as plt

    X_tr, y_tr, _, _, X_te, y_te = splits()
    curves = {name: m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1] for name, m in models().items()}
    iso = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_tr, y_tr)
    curves["naive Bayes + isotonic"] = iso.predict_proba(X_te)[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    for name, p in curves.items():
        frac, mean_p = calibration_curve(y_te, p, n_bins=10)
        ax[0].plot(mean_p, frac, "o-", label=f"{name} (ECE {ece(y_te, p):.3f})")
        ax[1].hist(p, bins=20, range=(0, 1), histtype="step", lw=1.5, label=name)
    ax[0].set(xlabel="Mean predicted probability", ylabel="Observed fraction positive")
    ax[0].set_title("Reliability diagram")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].set(xlabel="Predicted probability", ylabel="Count", yscale="log")
    ax[1].set_title("Where the predictions fall")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    e1 = example_1_uncalibrated()
    e2 = example_2_brier_decomposition()
    e3 = example_3_recalibrate()
    e4 = example_4_after_undersampling()

    # Solver and forest outputs move in the last digits across platforms, so every metric is
    # asserted within a tolerance: ROC AUC 0.003, Brier 0.001, log loss 0.01, ECE 0.002.
    tol = (0.003, 0.001, 0.01, 0.002)

    def close(row: dict[str, float], ref: tuple[float, float, float, float]) -> bool:
        got = (row["roc_auc"], row["brier"], row["log_loss"], row["ece"])
        return all(abs(g - r) <= t for g, r, t in zip(got, ref, tol, strict=True))

    assert close(e1["logistic"], (0.746, 0.204, 0.59, 0.020))
    assert close(e1["naive Bayes"], (0.821, 0.221, 0.97, 0.199))
    assert close(e1["random forest"], (0.982, 0.048, 0.19, 0.030))
    assert np.allclose(e2[:3], (0.224, 0.047, 0.073), atol=0.002) and round(e2[3], 4) == 0.25
    assert close(e3["cv sigmoid"], (0.821, 0.180, 0.54, 0.031))
    assert close(e3["cv isotonic"], (0.821, 0.170, 0.51, 0.018))
    assert close(e3["rf prefit sigmoid"], (0.982, 0.047, 0.17, 0.010))
    assert close(e3["rf prefit isotonic"], (0.982, 0.047, 0.17, 0.005))
    # ROC AUC barely moves; isotonic beats sigmoid for naive Bayes.
    for k in ["cv sigmoid", "cv isotonic"]:
        assert abs(e3[k]["roc_auc"] - e1["naive Bayes"]["roc_auc"]) < 0.002
    for k in ["rf prefit sigmoid", "rf prefit isotonic"]:
        assert abs(e3[k]["roc_auc"] - e1["random forest"]["roc_auc"]) < 0.002
        assert e3[k]["ece"] < 0.5 * e1["random forest"]["ece"]
    assert e3["cv isotonic"]["brier"] < e3["cv sigmoid"]["brier"] - 0.005
    assert e3["cv isotonic"]["ece"] < e3["cv sigmoid"]["ece"] - 0.005
    assert (round(e4["rate"], 4), round(e4["beta"], 4)) == (0.0641, 0.0686)  # counts: exact
    assert abs(e4["mean_raw"] - 0.344) < 0.005 and abs(e4["mean_prior"] - 0.064) < 0.001
    assert abs(e4["mean_iso"] - 0.065) < 0.001
    assert abs(e4["ece_raw"] - 0.28) < 0.005 and abs(e4["ece_prior"] - 0.001) < 0.002
    assert abs(e4["ece_iso"] - 0.004) < 0.002
    assert abs(e4["auc_raw"] - e4["auc_prior"]) < 1e-12 and abs(e4["auc_raw"] - 0.846) < 0.003
    ece_ratio = e1["naive Bayes"]["ece"] / e1["logistic"]["ece"]
    print(f"naive Bayes ECE is {ece_ratio:.1f}x logistic; REL/RES={e2[1] / e2[2]:.2f}")
    assert 8.5 < ece_ratio < 12 and 0.6 < e2[1] / e2[2] < 0.67
    if "--figures" in sys.argv:
        figure(Path(__file__).resolve().parents[1] / "assets" / "reliability-diagram.png")
