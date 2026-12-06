"""Run every runnable example under NN-Section/code/ and report failures.

An example is a .py file with an `if __name__ == "__main__":` guard. It prints and asserts every
number its notes quote, so a drifting library or a wrong claim fails here.
A file opts out with a line `# examples: skip <reason>`.

Usage (from the repo root):
    .venv/bin/python tools/run_examples.py              # run all
    .venv/bin/python tools/run_examples.py 08 09        # only sections starting with these prefixes
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 600


def examples(prefixes: list[str]) -> list[Path]:
    out = []
    for sec in sorted(ROOT.glob("[0-8][0-9]-*/code")):
        if prefixes and not any(sec.parent.name.startswith(p) for p in prefixes):
            continue
        for f in sorted(sec.rglob("*.py")):
            text = f.read_text(encoding="utf-8")
            if "__main__" not in text or "# examples: skip" in text:
                continue
            out.append(f)
    return out


def main(argv: list[str]) -> int:
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    failed = 0
    files = examples(argv)
    for f in files:
        t0 = time.time()
        try:
            r = subprocess.run(
                [sys.executable, f.name],
                cwd=f.parent,
                env=env,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
            )
            ok, tail = r.returncode == 0, (r.stderr or r.stdout).strip().splitlines()[-5:]
        except subprocess.TimeoutExpired:
            ok, tail = False, [f"timeout after {TIMEOUT}s"]
        rel = f.relative_to(ROOT).as_posix()
        print(f"{'ok  ' if ok else 'FAIL'} {time.time() - t0:6.1f}s {rel}")
        if not ok:
            failed += 1
            for line in tail:
                print(f"      {line}")
    print(f"examples: {len(files) - failed} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
