"""What a push may do to ``main``: only add commits that passed CI on this computer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from scripts._toolkit.ci_record import record_path
from scripts._toolkit.processes import capture_streams

MAIN = "refs/heads/main"


@dataclass(frozen=True)
class Update:
    """One ref of a push, as git describes it to the hook."""

    commit: str
    target: str
    known: str

    @property
    def deletes(self) -> bool:
        return not self.commit.strip("0")

    @property
    def creates(self) -> bool:
        return not self.known.strip("0")


def parse(line: str) -> Update:
    """``<local ref> <local commit> <remote ref> <remote commit>``"""
    _, commit, target, known = line.split()
    return Update(commit=commit, target=target, known=known)


def problem(root: Path, update: Update) -> str | None:
    """Why this update of ``main`` must not leave the computer, or None."""
    if update.target != MAIN:
        return None
    if update.deletes:
        return "main is never deleted; only the owner does it, by hand"
    if not update.creates and not _contains(root, update.commit, update.known):
        return (
            "this would rewrite main or drop commits that are on the server; fetch and merge first"
        )
    return _ci_problem(root, update.commit)


def _contains(root: Path, commit: str, ancestor: str) -> bool:
    code, _, _ = capture_streams(
        ["git", "merge-base", "--is-ancestor", ancestor, commit], root, timeout=30
    )
    return code == 0


def _ci_problem(root: Path, commit: str) -> str | None:
    how = "run: python dev_tools_scripts_runner.py ci"
    path = record_path(root, commit)
    if not path.is_file():
        return f"{commit[:9]} has not been through CI on this computer — {how}"
    try:
        passed = json.loads(path.read_text(encoding="utf-8")).get("passed") is True
    except ValueError, AttributeError:
        return f"the CI record {path} cannot be read — {how}"
    return None if passed else f"CI failed on {commit[:9]} — fix it and {how}"
