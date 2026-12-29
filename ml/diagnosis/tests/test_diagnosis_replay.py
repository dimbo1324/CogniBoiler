"""The committed model against the plant and the PLC as they are now.

The model was fitted on this plant model, these PLC loops and these instruments. When one of
them changes, its idea of a healthy unit may be wrong, and nothing else in the gate would
notice: these few episodes do. If they fail, run `train-diagnosis`.
"""

from __future__ import annotations

import asyncio

import pytest
from insight.model import DiagnosisModel
from insight.monitor import Monitor
from insight.observation import observe
from physics_engine.faults import FaultKind, FaultSpec
from physics_engine.plant import PlantConfig, PlantSimulator

from ml.diagnosis.episodes import ClosedLoop, Plan, run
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


@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_the_pump_failure_of_the_demo_gets_its_own_name(seed: int) -> None:
    """The pump stops at once, and the live plant publishes that moment a second time."""
    plant = PlantSimulator(PlantConfig(instrument_noise=1.0, noise_seed=seed))
    loop, monitor = ClosedLoop(plant), Monitor(DiagnosisModel.load())
    monitor.update(observe(await loop.scan()))
    for _ in range(120):
        monitor.update(observe(await loop.step()))
    plant.inject_fault(FaultSpec(FaultKind.FEEDWATER_PUMP_FAILURE, severity=1.0))
    monitor.update(observe(await loop.scan()))
    names = []
    while not loop.tripped:
        diagnosis = monitor.update(observe(await loop.step()))
        if diagnosis is not None and diagnosis.label is not None:
            names.append(diagnosis.label)
    assert set(names) == {"feedwater_pump_failure"}
