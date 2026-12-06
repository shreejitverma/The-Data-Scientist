"""Numbers quoted in 01-From-Notebook-to-Production-Code.md.

Run from this folder: python from_notebook_to_production_code.py

The file is itself a small example of the target structure: a frozen config, pure functions for
each stage, a `main(argv)` entry point with argparse, and logging instead of print for diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import sys
import tomllib
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

log = logging.getLogger("churn_train")

CONFIG_TOML = """
[data]
n_rows = 4000
test_size = 0.25

[model]
n_estimators = 100
max_depth = 6

[run]
seed = 7
"""


@dataclass(frozen=True)
class Config:
    n_rows: int
    test_size: float
    n_estimators: int
    max_depth: int
    seed: int | None

    @classmethod
    def from_toml(cls, text: str) -> Config:
        raw = tomllib.loads(text)
        return cls(**raw["data"], **raw["model"], **raw["run"])


def make_data(cfg: Config) -> pd.DataFrame:
    """Synthetic churn table: tenure in months, monthly spend in dollars, support tickets."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_rows
    tenure = rng.integers(1, 72, n)
    spend = rng.gamma(4.0, 20.0, n).round(2)
    tickets = rng.poisson(1.2, n)
    logit = -1.0 - 0.04 * tenure + 0.01 * spend + 0.5 * tickets
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {"tenure_months": tenure, "spend_usd": spend, "tickets": tickets, "churned": churned}
    )


def train_and_score(cfg: Config, df: pd.DataFrame) -> tuple[float, str]:
    """Return test ROC AUC and a fingerprint of the test-set predictions."""
    X, y = df.drop(columns="churned"), df["churned"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )
    model = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        random_state=cfg.seed,
        n_jobs=1,
    ).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    fingerprint = hashlib.sha256(np.round(p, 12).tobytes()).hexdigest()[:12]
    auc = roc_auc_score(y_te, p)
    log.info("trained rows=%d auc=%.4f fingerprint=%s", len(X_tr), auc, fingerprint)
    return auc, fingerprint


def run(cfg: Config) -> tuple[float, str]:
    return train_and_score(cfg, make_data(cfg))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument("--seed", type=int, help="override run.seed from the config")
    parser.add_argument("--max-depth", type=int, help="override model.max_depth")
    parser.add_argument("--figures", action="store_true", help="unused; accepted for the runner")
    return parser.parse_args(argv)


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    overrides = {"seed": args.seed, "max_depth": args.max_depth}
    return replace(cfg, **{k: v for k, v in overrides.items() if v is not None})


def example_1_config_and_cli() -> None:
    """A TOML config parsed into a frozen dataclass, then overridden from the command line."""
    cfg = Config.from_toml(CONFIG_TOML)
    cli = apply_overrides(cfg, parse_args(["--max-depth", "4"]))
    print(f"ex1 config={asdict(cfg)}")
    print(f"ex1 after --max-depth 4: max_depth={cli.max_depth} seed={cli.seed}")
    assert cfg.max_depth == 6 and cli.max_depth == 4 and cli.seed == 7
    try:
        cfg.seed = 3  # type: ignore[misc]
    except AttributeError:
        frozen = True
    else:
        frozen = False
    assert frozen, "a frozen dataclass rejects mutation, so a run cannot drift from its config"


def example_2_determinism() -> None:
    """Same config twice gives byte-identical predictions; an unpinned seed does not."""
    cfg = Config.from_toml(CONFIG_TOML)
    auc_a, fp_a = run(cfg)
    auc_b, fp_b = run(cfg)
    # Five other seeds stand in for five runs nobody pinned: data draw, split and forest all move.
    unpinned = [run(replace(cfg, seed=s)) for s in range(1, 6)]
    unpinned_aucs = [a for a, _ in unpinned]
    spread = max(unpinned_aucs) - min(unpinned_aucs)
    print(f"ex2 seeded runs: auc={auc_a:.4f} and {auc_b:.4f}, fingerprints {fp_a} {fp_b}")
    print(f"ex2 other-seed aucs={[round(a, 4) for a in unpinned_aucs]} spread={spread:.4f}")
    assert fp_a == fp_b and auc_a == auc_b
    assert len({fp for _, fp in unpinned}) == 5, "every unpinned run differs"
    assert abs(auc_a - 0.76) < 0.01
    assert abs(min(unpinned_aucs) - 0.73) < 0.01 and abs(max(unpinned_aucs) - 0.76) < 0.01
    assert spread > 0.03, "seed noise alone is big enough to fake a model 'improvement'"


def example_3_out_of_order_cell() -> None:
    """A non-idempotent notebook cell run twice silently corrupts a feature."""
    df = make_data(Config.from_toml(CONFIG_TOML))
    original_mean = df["spend_usd"].mean()

    def cell_convert_to_thousands(frame: pd.DataFrame) -> pd.DataFrame:
        frame["spend_usd"] = frame["spend_usd"] / 1000  # rewrites its input column: not idempotent
        return frame

    once = cell_convert_to_thousands(df.copy())
    twice = cell_convert_to_thousands(cell_convert_to_thousands(df.copy()))

    def convert_to_thousands(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(spend_k=frame["spend_usd"] / 1000)  # pure: new column, input intact

    pure_twice = convert_to_thousands(convert_to_thousands(df))
    print(f"ex3 mean spend={original_mean:.2f} once={once['spend_usd'].mean():.4f}")
    print(f"ex3 twice={twice['spend_usd'].mean():.6f}")
    print(f"ex3 pure twice={pure_twice['spend_k'].mean():.4f}")
    assert round(original_mean, 2) == 80.19
    assert np.isclose(twice["spend_usd"].mean() * 1000, once["spend_usd"].mean())
    assert np.isclose(pure_twice["spend_k"].mean(), once["spend_usd"].mean())


def example_4_logging() -> None:
    """Logging with levels and timestamps; INFO goes to the handler, DEBUG is filtered."""
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        log.debug("not shown at INFO")
        run(Config.from_toml(CONFIG_TOML))
        log.warning("class balance %.3f below 0.30", 0.287)
    finally:
        log.removeHandler(handler)
    lines = buffer.getvalue().strip().splitlines()
    print(f"ex4 captured {len(lines)} log lines; first: {lines[0][:60]}")
    assert len(lines) == 2 and lines[0].startswith("INFO churn_train trained")
    assert lines[1].startswith("WARNING")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.seed is not None or args.max_depth is not None:
        cfg = apply_overrides(Config.from_toml(CONFIG_TOML), args)
        auc, fp = run(cfg)
        print(f"auc={auc:.4f} fingerprint={fp}")
        return 0
    example_1_config_and_cli()
    example_2_determinism()
    example_3_out_of_order_cell()
    example_4_logging()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
