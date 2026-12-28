"""What git runs at commit and push time; the files in .githooks/ only call this.

``pre-commit`` refuses what must never enter the history (a private key, a merge marker, a
new file too large for git) and formats the staged files. ``commit-msg`` holds the subject
line to ``type: what and why``. ``pre-push`` keeps ``main`` whole, runs the quick gate, and
lets ``main`` out only with a green local CI run of exactly that commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail, info
from scripts._toolkit.processes import run

from . import message, pushes, staged

SCRIPT_DIR = Path(__file__).resolve().parent


def pre_commit(root: Path) -> int:
    config = load_config(SCRIPT_DIR, "hooks.json")
    change = staged.read(root)
    problems = staged.problems(change, config)
    for problem in problems:
        fail(problem)
    if problems:
        return 1
    return staged.format_files(root, change, config)


def commit_msg(path: Path) -> int:
    problem = message.problem(path.read_text(encoding="utf-8"))
    if problem is None:
        return 0
    fail(problem)
    info("the rule: .ai/universal/01-workflow.md, for example `fix: hold the valves on a NaN`")
    return 1


def pre_push(root: Path, lines: list[str]) -> int:
    updates = [pushes.parse(line) for line in lines if line.strip()]
    for update in updates:
        problem = pushes.problem(root, update)
        if problem is not None:
            fail(f"push refused: {problem}")
            return 1
    if all(update.deletes for update in updates):
        return 0
    return run([sys.executable, "-m", "scripts.quality_gate", "--quick"], root).returncode


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="git-hooks", description="The repository's git hooks.")
    hooks = parser.add_subparsers(dest="hook", required=True)
    hooks.add_parser("pre-commit")
    hooks.add_parser("commit-msg").add_argument("file", type=Path)
    hooks.add_parser("pre-push").add_argument("remote", nargs="*")
    args = parser.parse_args(argv)
    root = repo_root()
    if args.hook == "pre-commit":
        return pre_commit(root)
    if args.hook == "commit-msg":
        return commit_msg(args.file)
    return pre_push(root, sys.stdin.read().splitlines())
