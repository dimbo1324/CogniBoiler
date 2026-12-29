"""The loops with instruments that scatter, as in the live stack: steady, and easy on the valves."""

from __future__ import annotations

import itertools

import pytest
from physics_engine.plant import PlantSnapshot
from physics_engine.scenarios import ScenarioName
from plc_controller.filters import InputFilter
from plc_harness import DirectLoop

MINUTE = 60
HOUR = 60 * MINUTE
FULL_LOAD_W = 300.0e6
NOMINAL_LOAD_W = 250.0e6
# Full strokes a minute a valve may make while nothing happens. Without the input filters the
# feedwater valve makes 1.1 and the spray valve 1.3.
QUIET_TRAVEL_PER_MINUTE = 0.35


def travel_per_minute(seen: list[PlantSnapshot]) -> dict[str, float]:
    """How far each valve moved, in full strokes per minute."""
    commands = {
        "fuel": [s.controls.fuel_valve_command for s in seen],
        "feedwater": [s.controls.feedwater_valve_command for s in seen],
        "steam": [s.controls.steam_valve_command for s in seen],
        "spray": [s.controls.spray_valve_command for s in seen],
    }
    return {
        name: sum(abs(b - a) for a, b in itertools.pairwise(values)) * MINUTE / len(seen)
        for name, values in commands.items()
    }


@pytest.mark.parametrize("delay", [0, 4])
class TestNoisyInstruments:
    async def test_at_flat_load_the_unit_is_steady_and_the_valves_rest(self, delay: int) -> None:
        loop = DirectLoop(delay=delay, noise=1.0)
        await loop.run(5 * MINUTE)
        seen = await loop.run(10 * MINUTE)
        assert not loop.tripped
        assert loop.plc.active_condition_count == 0
        power = [s.turbine.electrical_power for s in seen]
        level = [s.boiler.water_level for s in seen]
        assert max(power) - min(power) < 0.012 * FULL_LOAD_W
        assert max(level) - min(level) < 0.03
        for valve, strokes in travel_per_minute(seen).items():
            assert strokes < QUIET_TRAVEL_PER_MINUTE, valve

    async def test_it_follows_the_load_without_an_alarm(self, delay: int) -> None:
        loop = DirectLoop(delay=delay, noise=1.0)
        await loop.run(MINUTE)
        loop.plc.set_load_demand(FULL_LOAD_W, "test")
        seen = await loop.run(12 * MINUTE)
        assert not loop.tripped
        assert loop.plc.active_condition_count == 0
        settled = [s.turbine.electrical_power for s in seen[-2 * MINUTE :]]
        assert sum(settled) / len(settled) == pytest.approx(FULL_LOAD_W, rel=0.01)


async def test_eight_hours_at_nominal_end_where_they_began() -> None:
    """A whole shift nobody touches the unit: nothing creeps away, and nothing alarms."""
    loop = DirectLoop(noise=1.0)
    await loop.run(5 * MINUTE)
    for hour in range(8):
        seen = await loop.run(HOUR)
        power = [s.turbine.electrical_power for s in seen]
        level = [s.boiler.water_level for s in seen]
        assert sum(power) / HOUR == pytest.approx(NOMINAL_LOAD_W, rel=0.002), hour
        assert max(power) - min(power) < 0.02 * FULL_LOAD_W, hour
        assert sum(level) / HOUR == pytest.approx(4.8, abs=0.01), hour
        assert not loop.tripped, hour
        assert loop.plc.active_condition_count == 0, hour


async def test_a_cold_unit_starts_with_noisy_instruments() -> None:
    loop = DirectLoop(ScenarioName.COLD_START, delay=2, noise=1.0)
    loop.plc.set_load_demand(0.6 * FULL_LOAD_W, "test")
    seen = await loop.run(40 * MINUTE)
    assert not loop.tripped
    assert seen[-1].turbine.electrical_power == pytest.approx(0.6 * FULL_LOAD_W, rel=0.03)


class TestInputFilter:
    def test_it_starts_at_the_first_reading(self) -> None:
        smooth = InputFilter(10.0)
        assert smooth.value is None
        assert smooth.step(5.0, 1.0) == 5.0

    def test_a_step_is_followed_with_its_time_constant(self) -> None:
        smooth = InputFilter(10.0)
        smooth.step(0.0, 1.0)
        for _ in range(10):
            value = smooth.step(1.0, 1.0)
        assert value == pytest.approx(1.0 - (10 / 11) ** 10)

    def test_a_zero_time_constant_passes_the_reading(self) -> None:
        smooth = InputFilter(0.0)
        smooth.step(0.0, 1.0)
        assert smooth.step(3.0, 1.0) == 3.0

    def test_reset_forgets_the_past(self) -> None:
        smooth = InputFilter(100.0)
        smooth.step(0.0, 1.0)
        smooth.reset()
        assert smooth.step(7.0, 1.0) == 7.0
