"""Run a quick local verification pass.

This script is meant for first-time visitors who want one command that proves
the package imports, tests pass, examples run, and the main ablation executes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    run([sys.executable, "-c", "import hebbnet; print('hebbnet', hebbnet.__version__)"])
    run([sys.executable, "-m", "pytest", "-q"])
    run([sys.executable, "examples/adapt_mlp.py"])
    run([sys.executable, "benchmarks/ablations.py", "--seeds", "5"])
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
