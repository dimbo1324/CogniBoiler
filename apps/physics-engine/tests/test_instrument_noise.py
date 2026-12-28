"""The scatter of the instruments: realistic, repeatable, and off unless asked for."""

from __future__ import annotations

import statistics

import pytest
from physics_engine.faults import FaultKind, FaultSpec
from physics_engine.plant import PlantConfig, PlantSimulator
from physics_engine.scenarios import ScenarioName
from physics_engine.sensors import INSTRUMENT_NOISE, SENSOR_SPANS, Quality, SensorBank, SensorId

MID_SCALE = {sensor: 0.6 * span for sensor, span in SENSOR_SPANS.items()}


def readings(bank: SensorBank, seconds: int, sensor: SensorId) -> list[float]:
    return [bank.read(MID_SCALE, (), float(t))[sensor].measured_value for t in range(seconds)]


class TestScatter:
    def test_instruments_are_exact_unless_asked_otherwise(self) -> None:
        plant = PlantSimulator()
        snapshot = plant.step(5)
        assert snapshot.measured(SensorId.DRUM_PRESSURE) == snapshot.boiler.pressure

    @pytest.mark.parametrize("sensor", list(SensorId))
    def test_a_healthy_reading_scatters_around_the_truth(self, sensor: SensorId) -> None:
        values = readings(SensorBank(noise=1.0), 2000, sensor)
        expected = INSTRUMENT_NOISE[sensor]
        assert statistics.stdev(values) == pytest.approx(expected, rel=0.1)
        assert statistics.fmean(values) == pytest.approx(MID_SCALE[sensor], abs=expected / 5)

    @pytest.mark.parametrize("sensor", list(SensorId))
    def test_the_scatter_is_that_of_a_process_transmitter(self, sensor: SensorId) -> None:
        assert 0.0005 < INSTRUMENT_NOISE[sensor] / SENSOR_SPANS[sensor] < 0.006

    def test_a_meter_at_rest_reads_zero(self) -> None:
        at_rest = dict.fromkeys(SensorId, 0.0)
        read = SensorBank(noise=1.0).read(at_rest, (), 10.0)
        for sensor in (SensorId.STEAM_FLOW, SensorId.FUEL_FLOW, SensorId.ELECTRICAL_POWER):
            assert read[sensor].measured_value == 0.0

    def test_scatter_does_not_touch_the_quality(self) -> None:
        read = SensorBank(noise=1.0).read(MID_SCALE, (), 10.0)
        assert {reading.quality for reading in read.values()} == {Quality.GOOD}


class TestRepeatability:
    def test_the_same_moment_reads_the_same_twice(self) -> None:
        bank = SensorBank(noise=1.0)
        assert bank.read(MID_SCALE, (), 7.0) == bank.read(MID_SCALE, (), 7.0)
        assert bank.read(MID_SCALE, (), 7.0) != bank.read(MID_SCALE, (), 8.0)

    def test_a_new_run_scatters_differently_and_repeats_exactly(self) -> None:
        bank = SensorBank(noise=1.0)
        first = readings(bank, 5, SensorId.DRUM_LEVEL)
        bank.reset(run=2)
        second = readings(bank, 5, SensorId.DRUM_LEVEL)
        bank.reset(run=0)
        assert readings(bank, 5, SensorId.DRUM_LEVEL) == first != second


class TestInThePlant:
    def test_a_failed_instrument_holds_its_last_reading(self) -> None:
        plant = PlantSimulator(PlantConfig(instrument_noise=1.0), ScenarioName.STEADY_STATE)
        plant.step(3)
        plant.inject_fault(FaultSpec(FaultKind.SENSOR_FAILURE, target="drum_level"))
        held = plant.snapshot.measured(SensorId.DRUM_LEVEL)
        assert plant.step(5).measured(SensorId.DRUM_LEVEL) == held

    @pytest.mark.parametrize("noise", [-1.0, float("nan"), float("inf")])
    def test_a_scatter_that_is_no_scale_is_refused(self, noise: float) -> None:
        with pytest.raises(ValueError, match="instrument_noise"):
            PlantConfig(instrument_noise=noise)
