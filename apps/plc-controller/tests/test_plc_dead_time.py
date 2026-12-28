"""The unit under commands that arrive late, and the transients that once tripped it.

At ten times real speed the plant takes a step every tenth of a second, and a command
answers a state that is several steps old. The loops must hold with that dead time: on flat
load, on a load ramp, through the restart after a trip, and on a start from cold.
"""

from __future__ import annotations

import pytest
from physics_engine import properties
from physics_engine.faults import FaultKind, FaultSpec
from physics_engine.plant import PlantSnapshot
from physics_engine.scenarios import ScenarioName
from physics_engine.sensors import SensorId
from plc_controller.safety_limits import STEAM_TEMP_LIMITS
from plc_controller.service import RuntimeMode
from plc_harness import DirectLoop

MW = 1.0e6
DELAYS = [0, 1, 2, 4]


def main_steam(snapshots: list[PlantSnapshot]) -> list[float]:
    return [snapshot.measured(SensorId.STEAM_TEMP) for snapshot in snapshots]


def superheat(snapshot: PlantSnapshot) -> float:
    saturation = properties.saturation_temperature(snapshot.boiler.pressure)
    return snapshot.measured(SensorId.STEAM_TEMP) - saturation


class TestDeadTime:
    @pytest.mark.parametrize("delay", DELAYS)
    async def test_on_flat_load_the_valves_stand_still(self, delay: int) -> None:
        loop = DirectLoop(delay=delay)
        await loop.scan()
        await loop.run(240)
        settled = await loop.run(60)
        assert not loop.tripped
        for valve in ("fuel_valve", "feedwater_valve", "steam_valve", "spray_valve"):
            positions = [getattr(s.controls, valve).position for s in settled]
            assert max(positions) - min(positions) < 0.005, valve

    @pytest.mark.parametrize("delay", DELAYS)
    async def test_the_unit_ramps_to_full_load(self, delay: int) -> None:
        loop = DirectLoop(delay=delay)
        await loop.scan()
        assert loop.plc.set_load_demand(300.0 * MW, "op").accepted
        seen = await loop.run(420)
        assert not loop.tripped
        assert seen[-1].turbine.electrical_power == pytest.approx(300 * MW, rel=0.01)
        assert max(main_steam(seen)) < 815.0

    @pytest.mark.parametrize("delay", DELAYS)
    async def test_the_restart_after_a_trip_holds(self, delay: int) -> None:
        """The demo of VISION §7, reset on the first step the PLC allows it."""
        loop = DirectLoop(delay=delay)
        await loop.scan()
        assert loop.plc.set_load_demand(300.0 * MW, "op").accepted
        await loop.run(240)
        loop.plant.inject_fault(FaultSpec(FaultKind.FEEDWATER_PUMP_FAILURE))
        falling = await loop.run(600)
        assert loop.tripped
        # The drum runs dry first; losing the spray with the pump only warms the steam.
        assert max(main_steam(falling)) < STEAM_TEMP_LIMITS.warn_high

        loop.plant.clear_faults()
        for _ in range(600):
            if (await loop.plc.reset_emergency_stop("eng")).accepted:
                break
            await loop.run(1)
        assert loop.plc.mode is RuntimeMode.AUTO

        restart = await loop.run(900)
        assert not loop.tripped
        assert restart[-1].turbine.electrical_power == pytest.approx(300 * MW, rel=0.02)
        assert max(main_steam(restart)) < STEAM_TEMP_LIMITS.warn_high
        assert min(superheat(snapshot) for snapshot in restart) > 100.0


class TestStarts:
    @pytest.mark.parametrize(
        ("scenario", "steps"),
        [(ScenarioName.HOT_START, 900), (ScenarioName.COLD_START, 2_400)],
    )
    @pytest.mark.parametrize("delay", [0, 4])
    async def test_a_start_reaches_the_load_in_one_go(
        self, scenario: ScenarioName, steps: int, delay: int
    ) -> None:
        loop = DirectLoop(scenario, delay=delay)
        await loop.scan()
        assert loop.plc.set_load_demand(250.0 * MW, "op").accepted
        seen = await loop.run(steps)
        assert not loop.tripped
        assert seen[-1].turbine.electrical_power == pytest.approx(250 * MW, rel=0.02)
        assert seen[-1].health.turbine_starts == 1
        assert max(main_steam(seen)) < STEAM_TEMP_LIMITS.warn_high

    async def test_the_load_ramp_waits_for_the_boiler_to_raise_pressure(self) -> None:
        loop = DirectLoop(ScenarioName.COLD_START)
        await loop.scan()
        assert loop.plc.set_load_demand(250.0 * MW, "op").accepted
        await loop.run(900)
        status = await loop.plc.get_control_status()
        # Nine hundred seconds of ramp would be far past 250 MW; the unit makes nothing yet.
        assert status.load_setpoint_w < 1.0 * MW
        assert status.load_demand_w == 250.0 * MW


class TestReloadWhileTripped:
    async def test_a_scenario_reloaded_behind_shut_valves_keeps_its_steam(self) -> None:
        loop = DirectLoop()
        await loop.scan()
        await loop.plc.set_mode(RuntimeMode.ESTOP, "eng")
        loop.plant.load_scenario(ScenarioName.STEADY_STATE)
        temperatures = []
        for _ in range(120):
            loop.plant.step(1)
            snapshot = await loop.scan()
            temperatures.append(snapshot.measured(SensorId.STEAM_TEMP))
        assert snapshot.controls.fuel_valve.position == 0.0
        assert max(temperatures) < STEAM_TEMP_LIMITS.warn_high
        assert max(temperatures) - min(temperatures) < 15.0
