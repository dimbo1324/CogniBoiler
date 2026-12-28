"""Point git at the repository's own hooks in .githooks/. Run once per clone."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail, ok
from scripts._toolkit.processes import capture_streams

SCRIPT_DIR = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="install-hooks", description="Install the repository's git hooks."
    )
    parser.parse_args(argv)

    root = repo_root()
    directory = str(load_config(SCRIPT_DIR, "hooks.json")["directory"])
    code, _, err = capture_streams(["git", "config", "core.hooksPath", directory], root)
    if code != 0:
        fail(f"git config failed: {err.strip()}")
        return 1
    hooks = sorted(path.name for path in (root / directory).iterdir() if path.is_file())
    ok(f"git runs {', '.join(hooks)} from {directory}/")
    return 0
