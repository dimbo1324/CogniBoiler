"""What the diagnosis may look at: the readings and valves a control room has.

The telemetry message also carries the truth about the simulated plant: its active faults,
its real performance, the wear of its parts. None of that is read here, because a diagnosis
that peeks is worth nothing. A test changes every one of those fields and expects the same
observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cogniboiler_pb2 as pb

SENSORS: tuple[str, ...] = (
    "drum_pressure",
    "drum_level",
    "drum_water_temp",
    "furnace_gas_temp",
    "steam_temp",
    "steam_flow",
    "feedwater_flow",
    "fuel_flow",
    "electrical_power",
)
VALVES: tuple[str, ...] = ("fuel", "feedwater", "steam", "spray")

# One observation is one row of numbers in this order, in SI units and valve fractions.
CHANNELS: tuple[str, ...] = (
    *SENSORS,
    *(f"{valve}_command" for valve in VALVES),
    *(f"{valve}_position" for valve in VALVES),
    "backpressure",
)


@dataclass(frozen=True, slots=True)
class Observation:
    """One moment of the unit, as its instruments and valves report it."""

    run_id: int
    scenario: str
    time_s: float
    values: tuple[float, ...]
    #: Instruments that report BAD: their value is frozen, not measured.
    failed: tuple[str, ...] = ()

    def __getitem__(self, channel: str) -> float:
        return self.values[CHANNELS.index(channel)]


class UnusableTelemetryError(ValueError):
    """The message lacks an instrument or carries a value that is not a number."""


def observe(message: pb.PlantStatusMsg) -> Observation:
    """The observation in one telemetry message, or `UnusableTelemetryError`."""
    readings = {sensor.sensor_id: sensor for sensor in message.sensors}
    missing = [name for name in SENSORS if name not in readings]
    if missing:
        raise UnusableTelemetryError(f"no reading of {', '.join(missing)}")
    valves = message.actuators
    values = (
        *(readings[name].measured_value for name in SENSORS),
        *(getattr(valves, f"{valve}_valve_command") for valve in VALVES),
        *(getattr(valves, f"{valve}_valve_position") for valve in VALVES),
        message.condenser.backpressure_pa,
    )
    if not all(math.isfinite(value) for value in values):
        raise UnusableTelemetryError("a reading is not a finite number")
    return Observation(
        run_id=message.simulation.run_id,
        scenario=message.simulation.scenario,
        time_s=message.simulation.simulation_time_s,
        values=values,
        failed=tuple(name for name in SENSORS if readings[name].quality == pb.BAD),
    )
