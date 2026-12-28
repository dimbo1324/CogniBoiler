"""A hand-made unit for the tests of the diagnosis: telemetry and a model small enough to read."""

from __future__ import annotations

from collections.abc import Iterator

import cogniboiler_pb2 as pb
import numpy as np
from insight.model import HEALTHY, DiagnosisModel, baseline_terms
from insight.observation import CHANNELS, SENSORS, Observation
from insight.signals import (
    FEEDWATER_CAPACITY_KG_S,
    FUEL_CAPACITY_KG_S,
    NOMINAL_PRESSURE_PA,
    OPERATING_POINT,
    RATED_BACKPRESSURE_PA,
    RATED_STEAM_KG_S,
    RATED_STEAM_TEMP_K,
    SIGNAL_NAMES,
    STEAM_CAPACITY_KG_S,
    saturation_temp,
)
from insight.windows import MOTION

STEAM = 0.85 * RATED_STEAM_KG_S
PRESSURE = NOMINAL_PRESSURE_PA

# A unit at 250 MW whose readings agree with each other exactly.
STEADY: dict[str, float] = {
    "drum_pressure": PRESSURE,
    "drum_level": 4.8,
    "drum_water_temp": float(saturation_temp(np.array([PRESSURE]))[0]),
    "furnace_gas_temp": 1300.0,
    "steam_temp": RATED_STEAM_TEMP_K,
    "steam_flow": STEAM,
    "feedwater_flow": STEAM,
    "fuel_flow": 0.6 * FUEL_CAPACITY_KG_S,
    "electrical_power": 250.0e6,
    "fuel_command": 0.6,
    "fuel_position": 0.6,
    "feedwater_command": STEAM / FEEDWATER_CAPACITY_KG_S,
    "feedwater_position": STEAM / FEEDWATER_CAPACITY_KG_S,
    "steam_command": STEAM / STEAM_CAPACITY_KG_S,
    "steam_position": STEAM / STEAM_CAPACITY_KG_S,
    "spray_command": 0.0,
    "spray_position": 0.0,
    "backpressure": RATED_BACKPRESSURE_PA,
}


def reading(
    time_s: float, *, run_id: int = 1, failed: tuple[str, ...] = (), **changes: float
) -> Observation:
    """The steady unit at one moment, with some readings changed."""
    values = STEADY | changes
    return Observation(
        run_id=run_id,
        scenario="steady_state",
        time_s=time_s,
        values=tuple(values[name] for name in CHANNELS),
        failed=failed,
    )


def seconds(start: int, stop: int, **changes: float) -> Iterator[Observation]:
    """One reading a second over [start, stop)."""
    for second in range(start, stop):
        yield reading(float(second), **changes)


LEAK = "steam_leak"
STUCK = "valve_stuck:fuel"


def model(threshold: float = 0.9, persistence: int = 3) -> DiagnosisModel:
    """Knows two faults: water that vanishes, and a fuel valve away from its command."""
    terms = baseline_terms(np.zeros(len(OPERATING_POINT)), np.zeros(len(MOTION))).size
    baseline = np.zeros((terms, len(SIGNAL_NAMES)))
    # Signals that are not zero in a healthy unit; everything else is an exact balance.
    baseline[0, SIGNAL_NAMES.index("fuel_for_load")] = 0.6
    baseline[0, SIGNAL_NAMES.index("power_from_steam")] = 250.0 / 300.0
    baseline[0, SIGNAL_NAMES.index("furnace_temp_for_load")] = 1300.0
    scatter = np.full(len(SIGNAL_NAMES), 0.01)
    scatter[SIGNAL_NAMES.index("furnace_temp_for_load")] = 5.0
    scatter[SIGNAL_NAMES.index("water_temp_vs_pressure")] = 0.5
    weights = np.zeros((3, 2 * len(SIGNAL_NAMES)))
    weights[1, SIGNAL_NAMES.index("drum_water_balance")] = 2.0
    for side in (0, len(SIGNAL_NAMES)):
        weights[2, side + SIGNAL_NAMES.index("fuel_valve_vs_command")] = 2.0
    return DiagnosisModel(
        version="test-model",
        labels=(HEALTHY, LEAK, STUCK),
        baseline=baseline,
        scatter=scatter,
        weights=weights,
        bias=np.array([4.0, 0.0, 0.0]),
        point_low=np.array([0.45, 0.8, 0.5, -100.0]),
        point_high=np.array([1.1, 1.1, 3.0, 20.0]),
        threshold=threshold,
        persistence=persistence,
        scorecard={"episodes": 10, "found": 9},
    )


def telemetry(time_s: float = 100.0, run_id: int = 1, **changes: float) -> pb.PlantStatusMsg:
    """The telemetry message a steady unit publishes."""
    values = STEADY | changes
    message = pb.PlantStatusMsg(
        condenser=pb.CondenserMsg(backpressure_pa=values["backpressure"]),
        simulation=pb.SimulationStatusMsg(
            scenario="steady_state", run_id=run_id, simulation_time_s=time_s
        ),
        actuators=pb.ActuatorStateMsg(
            **{
                f"{valve}_valve_{side}": values[f"{valve}_{side}"]
                for valve in ("fuel", "feedwater", "steam", "spray")
                for side in ("command", "position")
            }
        ),
        timestamp_ms=1_790_000_000_000 + int(time_s * 1000),
    )
    for name in SENSORS:
        message.sensors.add(sensor_id=name, measured_value=values[name], quality=pb.GOOD)
    return message
