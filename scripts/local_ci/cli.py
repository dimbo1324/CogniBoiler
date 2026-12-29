"""CI on this computer: check one commit the way a clean machine would see it.

The commit is cloned into ``.ci/`` and gets its own environment, node modules, secrets,
images and a Compose stack of its own beside the developer's, so an uncommitted file, a
stale lock file or an old container cannot hide a failure. The phases are data
(config/ci.json) and belong to the commit: a branch that adds a check is held to it. They
prepare, check the sources, start the stack and check it end to end. A phase with a failure
ends the run, because the next one would only fail for the same reason.

The verdict is kept in the clone's git directory, one file per commit; ``pre-push`` lets
``main`` out only with a green one. After a failure the checkout stays for a look, and the
next run of the same commit starts it afresh.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts._toolkit.ci_record import record_path
from scripts._toolkit.config import ScriptConfigError, load_config, repo_root
from scripts._toolkit.console import fail, heading, info, ok, summary, warn
from scripts._toolkit.files import remove_tree
from scripts._toolkit.processes import capture_streams
from scripts._toolkit.steps import Outcome, duration, execute, not_reached

SCRIPT_DIR = Path(__file__).resolve().parent
#: This script as seen from the root of any checkout.
IN_CHECKOUT = SCRIPT_DIR.relative_to(repo_root())
GIT_TIMEOUT_S = 300
SHORT = 12


class CiError(RuntimeError):
    """The run could not start."""


def git(root: Path, *args: str) -> str:
    code, out, err = capture_streams(["git", *args], root, timeout=GIT_TIMEOUT_S)
    if code != 0:
        raise CiError(f"git {args[0]} failed: {err.strip() or out.strip()}")
    return out.strip()


def check_out(root: Path, commit: str, place: Path) -> None:
    """A clone of its own at ``commit``: nothing uncommitted, nothing ignored, no link back."""
    remove_tree(place, place.parent)
    place.parent.mkdir(parents=True, exist_ok=True)
    git(root, "clone", "--quiet", "--local", "--no-checkout", str(root), str(place))
    git(place, "checkout", "--quiet", "--detach", commit)


def run_phases(
    phases: list[dict[str, Any]], place: Path, stack_env: dict[str, str]
) -> list[Outcome]:
    """Every phase in order, until one of them has a failure."""
    outcomes: list[Outcome] = []
    for phase in phases:
        if any(outcome.failed for outcome in outcomes):
            outcomes.extend(not_reached(phase["steps"]))
            continue
        heading(f"ci — {phase['name']}")
        if phase.get("stack"):
            os.environ.update(stack_env)
        outcomes.extend(execute(phase["steps"], place, keep_going=bool(phase.get("keep_going"))))
    return outcomes


def write_record(path: Path, commit: str, started: datetime, outcomes: list[Outcome]) -> None:
    record = {
        "commit": commit,
        "passed": not any(outcome.failed for outcome in outcomes),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "steps": [{"label": o.label, "verdict": o.verdict} for o in outcomes],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="ci", description="Check one commit on this computer the way a clean machine would."
    )
    parser.add_argument("commit", nargs="?", default="HEAD", help="what to check (default: HEAD)")
    parser.add_argument(
        "--no-stack",
        action="store_true",
        help="only the sources: no images, no stack; leaves no verdict for pre-push",
    )
    parser.add_argument("--keep", action="store_true", help="keep the checkout after a green run")
    args = parser.parse_args(argv)

    root = repo_root()
    config = load_config(SCRIPT_DIR, "ci.json")
    started, clock = datetime.now(UTC), time.perf_counter()
    try:
        commit = git(root, "rev-parse", "--verify", f"{args.commit}^{{commit}}")
        if git(root, "status", "--porcelain"):
            warn(f"uncommitted changes are not part of {commit[:SHORT]} and are not checked")
        place = root / str(config["directory"]) / commit[:SHORT]
        info(f"checking {commit[:SHORT]} in {place}")
        check_out(root, commit, place)
        config = load_config(place / IN_CHECKOUT, "ci.json")
    except (CiError, OSError, ScriptConfigError) as error:
        fail(str(error))
        return 1

    os.environ.update(config["env"])
    os.environ.pop("VIRTUAL_ENV", None)
    phases = [phase for phase in config["phases"] if not (args.no_stack and phase.get("stack"))]
    try:
        outcomes = run_phases(phases, place, config["stack_env"])
    finally:
        # Only a run that started its own stack stops one: without these variables the
        # teardown would reach for the developer's.
        if os.environ.items() >= config["stack_env"].items():
            execute(config["teardown"], place, keep_going=True)

    summary(
        f"ci — {commit[:SHORT]}, {duration(time.perf_counter() - clock)}",
        [(outcome.label, outcome.verdict) for outcome in outcomes],
    )
    passed = not any(outcome.failed for outcome in outcomes)
    if not args.no_stack:
        write_record(record_path(root, commit), commit, started, outcomes)
    if not passed:
        fail(f"{commit[:SHORT]} is not ready; the checkout stays in {place}")
        return 1
    if not args.keep:
        remove_tree(place, place.parent)
    ok(f"{commit[:SHORT]} is ready" + (" (sources only)" if args.no_stack else " for main"))
    return 0
