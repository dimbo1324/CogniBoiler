"""Running a declared list of commands, and reporting honestly which ones failed.

Several scripts are a named sequence of commands with a summary at the end. That shape
belongs here once; the sequences themselves stay in each script's JSON.
"""

from __future__ import annotations

import itertools
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .console import fail, info, ok, step, summary, warn
from .processes import NOT_FOUND, run, run_captured

SECONDS_PER_MINUTE = 60


def select_steps(
    steps: list[dict[str, Any]], root: Path
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Resolve a JSON step list against this checkout.

    ``"python"`` as a program means the interpreter running this script: ``python`` on
    PATH may be a different version, or on Windows a Store stub that does nothing.

    A step declaring ``requires_path`` needs an optional part of the checkout, such as
    the frontend's ``node_modules``. Without it the step is skipped with a reason —
    unless the ``CI`` variable is set, where a silent skip would let unchecked code
    through, so the step runs and fails on its own terms.
    """
    in_ci = bool(os.environ.get("CI"))
    selected: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    for entry in steps:
        argv = list(entry["argv"])
        if argv and argv[0] == "python":
            argv[0] = sys.executable
        required_path = entry.get("requires_path")
        if required_path and not (root / required_path).exists() and not in_ci:
            skipped.append((entry["label"], f"no {required_path}"))
            continue
        selected.append({**entry, "argv": argv})
    return selected, skipped


def run_steps(
    steps: list[dict[str, Any]],
    root: Path,
    *,
    title: str,
    keep_going: bool = False,
    skipped: Sequence[tuple[str, str]] = (),
) -> int:
    """Run every step, then summarise.

    Neighbours that name the same ``group`` run at the same time; each one's output is
    printed in one piece when it ends. Everything else runs alone and streams.

    By default a failed required step stops the run, because the steps after it would
    be meaningless. With ``keep_going`` every step runs regardless, which is what a
    gate wants: one run that names every problem rather than only the first.

    A missing optional tool never stops anything. ``skipped`` rows, produced by
    [`select_steps`], are reported in the summary so a shorter run never reads as a
    complete one.

    Returns a process exit code: 0 if every required step passed.
    """
    rows: list[tuple[str, str]] = [(label, f"skipped ({reason})") for label, reason in skipped]
    for label, reason in skipped:
        warn(f"{label} — skipped: {reason}")
    outcomes = execute(steps, root, keep_going=keep_going)
    summary(title, [*rows, *((outcome.label, outcome.verdict) for outcome in outcomes)])
    return 1 if any(outcome.failed for outcome in outcomes) else 0


@dataclass(frozen=True)
class Outcome:
    """How one step of a run ended."""

    label: str
    verdict: str
    failed: bool = False


def execute(steps: list[dict[str, Any]], root: Path, *, keep_going: bool = False) -> list[Outcome]:
    """Run the steps as [`run_steps`] describes, without a summary of its own."""
    outcomes: list[Outcome] = []
    remaining = list(steps)
    while remaining:
        batch = _next_batch(remaining)
        remaining = remaining[len(batch) :]
        runner = _run_alone if len(batch) == 1 else _run_together
        outcomes.extend(runner(batch, root))
        if not keep_going and any(outcome.failed for outcome in outcomes):
            outcomes.extend(not_reached(remaining))
            break
    return outcomes


def _next_batch(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The first step, with the neighbours that may run beside it."""
    group = steps[0].get("group")
    if group is None:
        return steps[:1]
    return list(itertools.takewhile(lambda entry: entry.get("group") == group, steps))


def _run_alone(batch: list[dict[str, Any]], root: Path) -> list[Outcome]:
    (entry,) = batch
    step(entry["label"])
    started = time.perf_counter()
    result = run(list(entry["argv"]), root)
    return [_judge(entry, result.returncode, time.perf_counter() - started)]


def _run_together(batch: list[dict[str, Any]], root: Path) -> list[Outcome]:
    """Run a group side by side; report each step as soon as it ends."""
    info(f"side by side: {', '.join(entry['label'] for entry in batch)}")
    outcomes: dict[int, Outcome] = {}
    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
        running = {
            pool.submit(_timed, list(entry["argv"]), root): index
            for index, entry in enumerate(batch)
        }
        for done in as_completed(running):
            index = running[done]
            code, output, seconds = done.result()
            step(batch[index]["label"])
            print(f"$ {' '.join(batch[index]['argv'])}")
            print(output.rstrip() or "  (no output)", flush=True)
            outcomes[index] = _judge(batch[index], code, seconds)
    return [outcomes[index] for index in range(len(batch))]


def _timed(argv: list[str], root: Path) -> tuple[int, str, float]:
    started = time.perf_counter()
    result, output = run_captured(argv, root)
    return result.returncode, output, time.perf_counter() - started


def _judge(entry: dict[str, Any], code: int, seconds: float) -> Outcome:
    """Say how one step ended, and whether that fails the run."""
    label = entry["label"]
    required = bool(entry.get("required", True))
    if code == 0:
        ok(f"{label} ({duration(seconds)})")
        return Outcome(label, f"ok, {duration(seconds)}")
    if code == NOT_FOUND:
        note = f"tool not found: {entry['argv'][0]}"
        if required:
            fail(f"{label} — {note}")
            return Outcome(label, "MISSING (required)", failed=True)
        warn(f"{label} — {note}, skipped")
        return Outcome(label, "missing (optional)")
    if required:
        fail(f"{label} — exit {code}")
        return Outcome(label, f"FAILED ({code})", failed=True)
    warn(f"{label} — exit {code}, not required")
    return Outcome(label, f"failed ({code}), optional")


def duration(seconds: float) -> str:
    """``48 s``, or ``2 min 05 s`` from a minute on."""
    whole = round(seconds)
    if whole < SECONDS_PER_MINUTE:
        return f"{whole} s"
    return f"{whole // SECONDS_PER_MINUTE} min {whole % SECONDS_PER_MINUTE:02d} s"


def not_reached(remaining: list[dict[str, Any]]) -> list[Outcome]:
    """What to say of the steps a required failure prevented from running.

    Omitting them made the summary read as though the run had been shorter than it was
    declared to be — a reader comparing a failing summary against a passing one saw
    lines disappear and had to guess whether they were skipped or removed. Naming them
    as not run is the honest report the summary is for.
    """
    return [Outcome(entry["label"], "not run (earlier step failed)") for entry in remaining]
