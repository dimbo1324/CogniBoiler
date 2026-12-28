"""The committed model against the plant and the PLC as they are now.

The model was fitted on this plant model, these PLC loops and these instruments. When one of
them changes, its idea of a healthy unit may be wrong, and nothing else in the gate would
notice: these few episodes do. If they fail, run `train-diagnosis`.
"""

from __future__ import annotations

import asyncio

import pytest
from insight.model import DiagnosisModel

from ml.diagnosis.episodes import Plan, run
from ml.diagnosis.scoring import Outcome, score


def outcome(kind: str, seed: int) -> Outcome:
    return score(DiagnosisModel.load(), asyncio.run(run(Plan(kind, seed))))


@pytest.mark.parametrize("life", ["healthy", "healthy:manual"])
def test_a_healthy_unit_is_left_alone(life: str) -> None:
    """New loads, new targets, valves by hand: all of it is work, none of it a fault."""
    seen = outcome(life, 4_000_001)
    assert not seen.false_alarm
    assert seen.healthy_s > 1_000.0


@pytest.mark.parametrize("kind", ["burner_fouling", "feedwater_pump_failure", "valve_stuck:steam"])
def test_a_fault_is_found_and_named(kind: str) -> None:
    seen = outcome(kind, 4_000_010)
    assert not seen.false_alarm
    assert seen.last_name == kind
    assert seen.delay_s is not None and seen.delay_s < 600.0
