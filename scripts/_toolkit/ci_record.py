"""Where a CI run on this computer leaves its verdict, and where ``pre-push`` looks for it.

The record lies inside git's own directory, one file per commit: it belongs to the clone,
is never committed, and every worktree of the clone sees it.
"""

from __future__ import annotations

from pathlib import Path

from .processes import capture_streams


def record_path(root: Path, commit: str) -> Path:
    code, out, err = capture_streams(["git", "rev-parse", "--git-common-dir"], root, timeout=30)
    if code != 0:
        raise RuntimeError(f"not a git repository: {err.strip()}")
    return (root / out.strip() / "cogniboiler-ci" / f"{commit}.json").resolve()
