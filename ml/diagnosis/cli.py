"""Make the diagnosis model: run the episodes, fit, set the threshold, test, write it down.

    python dev_tools_scripts_runner.py train-diagnosis            # about ten minutes
    python dev_tools_scripts_runner.py train-diagnosis --reuse    # the episodes of the last run

Three sets of episodes share nothing: one the weights are fitted on, one the threshold is set
on, one only the report sees. The model goes into the service (`model.json`) and the figures
into the page a reader finds, `docs/architecture/diagnosis.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Read when NumPy is first imported. The matrices are small and the episodes run in processes
# of their own: with a thread for every core the fit takes three times as long.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# The generated stubs are not a package; the service images reach them through PYTHONPATH.
sys.path.insert(0, str(ROOT / "shared" / "generated"))

from ml.diagnosis import report
from ml.diagnosis.episodes import Episode, Plan, plans, run_all
from ml.diagnosis.scoring import scorecard
from ml.diagnosis.training import cut, fit, named, with_threshold

DATASETS = ROOT / "ml" / "datasets" / "diagnosis"
MODEL = ROOT / "apps" / "insight" / "src" / "insight" / "model.json"
PAGE = ROOT / "docs" / "architecture" / "diagnosis.md"
# Each episode holds a plant, a PLC and their tables: about 200 MB a process.
MAX_WORKERS = 12

PHYSICAL = ("burner_fouling", "steam_leak", "feedwater_pump_failure")


def _set(first_seed: int, size: int) -> list[Plan]:
    """Episodes in fixed proportions, `size` of every start and of every stuck valve."""
    return plans(
        first_seed,
        healthy={"": 10 * size, "manual": 2 * size, "hot": size, "cold": size, "restart": size},
        faults=dict.fromkeys(PHYSICAL, 5 * size // 2) | {"valve_stuck": size, "sensor_drift": size},
    )


SETS = {"fit": _set(1_000_000, 16), "tune": _set(2_000_000, 6), "test": _set(3_000_000, 8)}


def generate(name: str, wanted: Sequence[Plan], workers: int) -> list[Episode]:
    """Run a set of episodes, keep it on disk, and say how it went."""
    started = time.perf_counter()
    episodes = list(run_all(wanted, workers))
    DATASETS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATASETS / f"{name}.npz", episodes=np.array(episodes, dtype=object))
    hours = sum(len(episode.rows) for episode in episodes) / 3600
    print(
        f"  {name}: {len(episodes)} episodes, {hours:.0f} h of plant time "
        f"in {time.perf_counter() - started:.0f} s",
        flush=True,
    )
    return episodes


def load(name: str) -> list[Episode]:
    """The episodes of an earlier run. The file is this program's own: pickles are safe."""
    with np.load(DATASETS / f"{name}.npz", allow_pickle=True) as stored:
        return list(stored["episodes"])


def laid_out(document: dict[str, Any]) -> str:
    """The model as JSON a person can read: a line for every entry, a line for every row."""

    def lines(value: Any) -> str:
        if isinstance(value, list) and value and isinstance(value[0], list):
            return "[\n" + ",\n".join(f"    {json.dumps(row)}" for row in value) + "\n  ]"
        return json.dumps(value)

    entries = (f"  {json.dumps(name)}: {lines(value)}" for name, value in document.items())
    return "{\n" + ",\n".join(entries) + "\n}\n"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="train-diagnosis", description=__doc__.splitlines()[0])
    parser.add_argument("--reuse", action="store_true", help="use the episodes of the last run")
    parser.add_argument(
        "--workers", type=int, default=min(MAX_WORKERS, os.cpu_count() or 1), help="processes"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the figures, leave the files alone"
    )
    return parser.parse_args(argv)


def run(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    print("Episodes", flush=True)
    sets = {
        name: load(name) if args.reuse else generate(name, wanted, args.workers)
        for name, wanted in SETS.items()
    }
    print("Training", flush=True)
    model = fit(cut(sets["fit"]))
    model = with_threshold(model, cut(sets["tune"]))
    model = named(model, datetime.now(UTC).date().isoformat())
    card = scorecard(model, sets["test"])
    print(report.table(card))
    print(
        f"  {model.version}: found {card['found']} of {card['episodes']}, named right "
        f"{card['named_at_first']} at first and {card['named']} later, "
        f"{card['false_alarms']} false alarms in {card['healthy_hours']} h",
        flush=True,
    )
    if args.dry_run:
        return 0
    summary = {key: value for key, value in card.items() if key != "kinds"}
    document = model.to_json() | {"scorecard": summary}
    MODEL.write_text(laid_out(document), encoding="utf-8", newline="\n")
    report.write(PAGE, model, card, {name: len(episodes) for name, episodes in sets.items()})
    print(f"  written: {MODEL.relative_to(ROOT)}, {PAGE.relative_to(ROOT)}", flush=True)
    return 0
