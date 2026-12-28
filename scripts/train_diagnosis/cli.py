"""Make the model of the early diagnosis anew, by handing over to the `ml.diagnosis` package.

The work needs the plant, the PLC and NumPy, so it always runs in the project environment. The
options are passed on as they are: `--reuse` trains on the episodes of the last run,
`--dry-run` prints the figures and leaves the files alone, `--help` lists them all.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail
from scripts._toolkit.processes import NOT_FOUND, run

SCRIPT_DIR = Path(__file__).resolve().parent


def command(config: dict[str, Any], argv: list[str]) -> list[str]:
    return ["uv", "run", "--no-sync", "python", "-m", str(config["module"]), *argv]


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    config = load_config(SCRIPT_DIR, "train.json")
    result = run(command(config, sys.argv[1:] if argv is None else argv), root)
    if result.returncode == NOT_FOUND:
        fail("uv is not on PATH; it holds the environment the training runs in")
        return 1
    return result.returncode
