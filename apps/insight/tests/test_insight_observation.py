"""What the diagnosis sees, and above all what it must not see."""

from __future__ import annotations

import cogniboiler_pb2 as pb
import pytest
from insight.observation import CHANNELS, SENSORS, UnusableTelemetryError, observe
from insight_harness import STEADY, telemetry


def test_an_observation_carries_every_channel_in_order() -> None:
    seen = observe(telemetry(time_s=42.0, run_id=7))
    assert dict(zip(CHANNELS, seen.values, strict=True)) == STEADY
    assert (seen.time_s, seen.run_id, seen.scenario, seen.failed) == (42.0, 7, "steady_state", ())
    assert seen["steam_flow"] == STEADY["steam_flow"]


def test_the_truth_about_the_plant_changes_nothing() -> None:
    """The message carries the answers; a diagnosis that read them would be worthless."""
    honest = telemetry()
    told = telemetry()
    told.active_faults.add(fault_id="1", severity=0.08, label="steam_leak")
    told.performance.CopyFrom(pb.PerformanceMsg(net_efficiency=0.1, fuel_heat_input_w=2.0))
    told.health.CopyFrom(pb.EquipmentHealthMsg(turbine_damage=0.9))
    told.emissions.CopyFrom(pb.EmissionsMsg(co2_kg_s=99.0))
    for sensor in told.sensors:
        # The flag the simulation raises on a drifted instrument is an answer, too.
        sensor.quality = pb.UNCERTAIN
    assert observe(told) == observe(honest)


def test_a_failed_instrument_is_named() -> None:
    message = telemetry()
    message.sensors[1].quality = pb.BAD
    assert observe(message).failed == (SENSORS[1],)


def test_a_missing_instrument_makes_the_message_unusable() -> None:
    message = telemetry()
    del message.sensors[0]
    with pytest.raises(UnusableTelemetryError, match=SENSORS[0]):
        observe(message)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_reading_that_is_no_number_makes_the_message_unusable(bad: float) -> None:
    with pytest.raises(UnusableTelemetryError, match="finite"):
        observe(telemetry(steam_flow=bad))
