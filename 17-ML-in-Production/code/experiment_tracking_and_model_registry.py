"""Numbers quoted in 02-Experiment-Tracking-and-Model-Registry.md.

Run from this folder: python experiment_tracking_and_model_registry.py

A minimal file-based tracker and registry built from the standard library, so every concept
(run record, data fingerprint, artifact hash, alias-based promotion, lineage) is visible.
MLflow implements the same ideas; its API appears in the note as non-executed snippets.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def data_fingerprint(df: pd.DataFrame) -> str:
    """Content hash of a table: same rows and columns in the same order give the same id."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return sha256_bytes(row_hashes.tobytes() + ",".join(df.columns).encode())


def code_fingerprint() -> str:
    """Stand-in for the git commit SHA: hash of this source file."""
    return sha256_bytes(Path(__file__).read_bytes())


@dataclass
class Run:
    run_id: str
    params: dict
    data_id: str
    code_id: str
    metrics: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)


class Tracker:
    """Append-only JSON-lines run log plus a content-addressed artifact store."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "artifacts").mkdir(parents=True, exist_ok=True)
        self.log = root / "runs.jsonl"

    def log_artifact(self, run: Run, name: str, obj: object) -> str:
        blob = pickle.dumps(obj)
        digest = sha256_bytes(blob)
        (self.root / "artifacts" / digest).write_bytes(blob)
        run.artifacts[name] = digest
        return digest

    def finish(self, run: Run) -> None:
        with self.log.open("a") as fh:
            fh.write(json.dumps(asdict(run), sort_keys=True) + "\n")

    def runs(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]


class Registry:
    """Model versions are immutable; aliases such as 'champion' are movable pointers."""

    def __init__(self) -> None:
        self.versions: list[dict] = []
        self.aliases: dict[str, int] = {}
        self.history: list[tuple[str, int]] = []

    def register(self, run: dict) -> int:
        self.versions.append({"version": len(self.versions) + 1, "run_id": run["run_id"]})
        return len(self.versions)

    def set_alias(self, alias: str, version: int) -> None:
        self.aliases[alias] = version
        self.history.append((alias, version))


def make_data(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    X, y = make_classification(
        n_samples=6000, n_features=20, n_informative=6, flip_y=0.08, random_state=seed
    )
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(20)]), pd.Series(y, name="y")


def example_1_sweep_and_lineage(tmp: Path) -> tuple[Tracker, list[dict], dict]:
    """Log a 12-run sweep with params, metrics, data id, code id and artifact hashes."""
    X, y = make_data()
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, random_state=0)
    X_val, X_te, y_val, y_te = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)
    tracker = Tracker(tmp)
    data_id, code_id = data_fingerprint(pd.concat([X_tr, y_tr], axis=1)), code_fingerprint()
    grid = [(lr, leaves) for lr in (0.03, 0.1, 0.3) for leaves in (4, 15, 31, 63)]
    for i, (lr, leaves) in enumerate(grid):
        params = {"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": 150, "seed": 0}
        run = Run(f"run-{i:02d}", params, data_id, code_id)
        model = HistGradientBoostingClassifier(
            learning_rate=lr, max_leaf_nodes=leaves, max_iter=150, random_state=0
        ).fit(X_tr, y_tr)
        run.metrics["val_auc"] = round(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]), 4)
        run.metrics["test_auc"] = round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4)
        tracker.log_artifact(run, "model.pkl", model)
        tracker.finish(run)
    runs = tracker.runs()
    same_data_again = data_fingerprint(pd.concat([X_tr, y_tr], axis=1))
    one_cell_changed = X_tr.copy()
    one_cell_changed.iloc[0, 0] += 1e-9
    changed_id = data_fingerprint(pd.concat([one_cell_changed, y_tr], axis=1))
    print(f"ex1 runs logged={len(runs)} data_id={data_id} code_id={code_id[:8]}...")
    print(f"ex1 data id stable={same_data_again == data_id} one-cell edit changes id={changed_id}")
    assert len(runs) == 12 and all(r["data_id"] == data_id for r in runs)
    assert same_data_again == data_id and changed_id != data_id
    stored = len(list((tmp / "artifacts").iterdir()))
    assert stored == 12, "every model artifact is distinct and stored by content hash"
    return tracker, runs, {"X_te": X_te, "y_te": y_te}


def example_2_selection_optimism(runs: list[dict]) -> tuple[dict, list[dict]]:
    """Compare the winner's validation-to-test drop with the drop of every run."""
    best = max(runs, key=lambda r: r["metrics"]["val_auc"])
    top_val = best["metrics"]["val_auc"]
    ranked = sorted(runs, key=lambda r: r["metrics"]["val_auc"], reverse=True)
    candidates = [r for r in ranked if top_val - r["metrics"]["val_auc"] < 0.002]
    worst = min(runs, key=lambda r: r["metrics"]["val_auc"])
    val_best, test_best = best["metrics"]["val_auc"], best["metrics"]["test_auc"]
    gaps = [r["metrics"]["val_auc"] - r["metrics"]["test_auc"] for r in runs]
    print(f"ex2 best run={best['run_id']} params={best['params']}")
    print(f"ex2 best val_auc={val_best:.4f} its test_auc={test_best:.4f}")
    print(f"ex2 val range {worst['metrics']['val_auc']:.4f}..{val_best:.4f}")
    mean_gap = float(np.mean(gaps))
    best_test = max(r["metrics"]["test_auc"] for r in runs)
    print(f"ex2 val-test gap over all runs: mean={mean_gap:+.4f} min={min(gaps):+.4f}")
    print(f"ex2 best test_auc of any run={best_test:.4f}")
    next_gap = top_val - ranked[len(candidates)]["metrics"]["val_auc"]
    for r in candidates:
        val, gap = r["metrics"]["val_auc"], r["metrics"]["val_auc"] - r["metrics"]["test_auc"]
        print(
            f"ex2 candidate {r['run_id']} val={val:.4f} val-test gap={gap:+.4f} "
            f"gap minus mean gap={gap - mean_gap:+.4f}"
        )
    print(f"ex2 {len(candidates)} runs within 0.002 of the top; next run is {next_gap:.4f} below")
    assert len(candidates) >= 2
    assert abs(val_best - 0.94) < 0.01 and abs(test_best - 0.94) < 0.01
    assert min(gaps) > 0 and abs(mean_gap - 0.007) < 0.001, "every run drops on test"
    for r in candidates:
        gap = r["metrics"]["val_auc"] - r["metrics"]["test_auc"]
        assert abs(gap - mean_gap) < 0.002, "the winner drops no more than the average run"
        assert best_test - r["metrics"]["test_auc"] < 0.005
    assert (worst["params"]["learning_rate"], worst["params"]["max_leaf_nodes"]) == (0.03, 4)
    assert ranked[-2]["metrics"]["val_auc"] - worst["metrics"]["val_auc"] > 0.003
    assert abs(worst["metrics"]["val_auc"] - 0.93) < 0.01
    return best, candidates


def paired_bootstrap_auc_diff(y, p_new, p_old, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y, p_new, p_old = map(np.asarray, (y, p_new, p_old))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_old[idx]))
    return np.mean(diffs), np.percentile(diffs, [2.5, 97.5])


def example_3_promotion_gate(
    tmp: Path, runs: list[dict], best: dict, candidates: list[dict], test: dict
) -> None:
    """Champion is run-00; the challenger is promoted only if the paired CI excludes zero."""
    registry = Registry()
    champion_run = runs[0]
    v1 = registry.register(champion_run)
    registry.set_alias("champion", v1)
    v2 = registry.register(best)
    registry.set_alias("challenger", v2)

    def load(run: dict):
        return pickle.loads((tmp / "artifacts" / run["artifacts"]["model.pkl"]).read_bytes())

    p_old = load(champion_run).predict_proba(test["X_te"])[:, 1]
    p_new = load(best).predict_proba(test["X_te"])[:, 1]
    mean_diff, (lo, hi) = paired_bootstrap_auc_diff(test["y_te"], p_new, p_old)
    promote = lo > 0
    if promote:
        registry.set_alias("champion", v2)
    print(f"ex3 champion v1 ({champion_run['params']}) test_auc={champion_run['metrics']}")
    print(f"ex3 challenger v2 diff={mean_diff:+.4f} 95% CI=({lo:+.4f}, {hi:+.4f})")
    print(f"ex3 promote={promote}")
    print(f"ex3 alias history={registry.history} lineage v2 -> {best['run_id']} -> data")
    assert promote and registry.aliases["champion"] == 2
    assert registry.history == [("champion", 1), ("challenger", 2), ("champion", 2)]
    assert abs(champion_run["metrics"]["test_auc"] - 0.92) < 0.01
    assert 0.011 < mean_diff < 0.019 and lo > 0.005 and hi < 0.026
    for r in (c for c in candidates if c is not best):
        p_r = load(r).predict_proba(test["X_te"])[:, 1]
        d_r, (lo_r, hi_r) = paired_bootstrap_auc_diff(test["y_te"], p_r, p_old)
        print(
            f"ex3 if {r['run_id']} were selected: diff={d_r:+.4f} 95% CI=({lo_r:+.4f}, {hi_r:+.4f})"
        )
        assert 0.011 < d_r < 0.019 and lo_r > 0.005 and hi_r < 0.026, r["run_id"]

    rollback = Registry()
    rollback.versions, rollback.aliases = registry.versions, dict(registry.aliases)
    rollback.set_alias("champion", 1)
    assert rollback.aliases["champion"] == 1, "rollback is moving a pointer, not retraining"


if __name__ == "__main__":
    # One OpenMP thread: identical results everywhere and no oversubscription on busy machines.
    with threadpool_limits(1), tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        tracker, runs, test = example_1_sweep_and_lineage(tmp)
        best, candidates = example_2_selection_optimism(runs)
        example_3_promotion_gate(tmp, runs, best, candidates, test)
