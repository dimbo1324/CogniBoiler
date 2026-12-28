"""Restarts: the unit after a trip, and the PLC while the unit is tripped.

The demo of VISION §7 trips the unit on a failed feedwater pump, repairs the pump and
resets the E-Stop "once the cause has cleared". The first tests play that path through the
real gRPC servers in lockstep and reset on the first step the PLC allows it: the worst
timing an engineer can choose. `test_plc_dead_time.py` plays it with late commands.

The rest stop the PLC itself while a trip is latched and start another in its place.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import cogniboiler_pb2 as pb2
import pytest
from physics_engine.faults import FaultKind, FaultSpec
from plc_controller.client import PhysicsClient, PhysicsClientConfig
from plc_controller.latch_memory import LatchMemory
from plc_controller.service import PLCService, RuntimeMode
from plc_fakes import plc, state
from plc_harness import Rig, rig

MW = 1.0e6
DEMO_LOAD_W = 300.0 * MW
# Steps are one simulated second. The bounds are generous: a slow trip or a slow recovery
# is not what these tests are about.
TRIP_WITHIN_STEPS = 600
RESET_WITHIN_STEPS = 1_200
RECOVERY_STEPS = 900
RECOVERED_W = 150.0 * MW
STEAM_TEMP_TRIP_K = 853.15


async def trip_on_a_failed_feedwater_pump(plant: Rig) -> pb2.PLCStatusMsg:
    ack = await plant.stub.SetLoadDemand(
        pb2.LoadDemandRequest(load_w=DEMO_LOAD_W, operator_id="op")
    )
    assert ack.accepted, ack.reason
    await plant.runtime.inject_fault(FaultSpec(FaultKind.FEEDWATER_PUMP_FAILURE))
    for _ in range(TRIP_WITHIN_STEPS):
        await plant.advance(1)
        status = await plant.stub.GetControlStatus(pb2.Empty())
        if status.emergency_stop_active:
            return status
    raise AssertionError("the failed pump never tripped the unit")


async def reset_as_soon_as_allowed(plant: Rig) -> None:
    """Repair the pump, then reset on the first step the PLC permits it."""
    await plant.runtime.clear_faults()
    for _ in range(RESET_WITHIN_STEPS):
        await plant.advance(1)
        status = await plant.stub.GetControlStatus(pb2.Empty())
        if status.reset_permitted:
            reset = await plant.stub.ResetEmergencyStop(
                pb2.ResetRequest(operator_id="eng")
            )
            assert reset.accepted, reset.reason
            return
    raise AssertionError("the reset was never permitted after the pump was repaired")


class TestRestartAfterALowLevelTrip:
    async def test_the_failed_pump_trips_the_unit_on_the_drum_level(self) -> None:
        async with rig() as plant:
            status = await trip_on_a_failed_feedwater_pump(plant)
            assert status.active_trip.parameter in {"water_level_m", "fuel_permissive"}
            assert status.latest_command.fuel_valve == 0.0

    async def test_a_reset_is_refused_until_the_pump_is_repaired(self) -> None:
        async with rig() as plant:
            await trip_on_a_failed_feedwater_pump(plant)
            for _ in range(60):
                await plant.advance(1)
            status = await plant.stub.GetControlStatus(pb2.Empty())
            assert not status.reset_permitted
            refused = await plant.stub.ResetEmergencyStop(
                pb2.ResetRequest(operator_id="eng")
            )
            assert not refused.accepted

    async def test_in_lockstep_the_unit_comes_back_on_load_without_a_second_trip(
        self,
    ) -> None:
        async with rig() as plant:
            await trip_on_a_failed_feedwater_pump(plant)
            await reset_as_soon_as_allowed(plant)
            hottest_k = 0.0
            for _ in range(RECOVERY_STEPS):
                await plant.advance(1)
                hottest_k = max(hottest_k, plant.runtime.snapshot.turbine.steam_temp_in)
            status = await plant.stub.GetControlStatus(pb2.Empty())
            assert not status.emergency_stop_active, (
                f"tripped again: {status.active_trip.parameter} "
                f"{status.active_trip.value:.1f} (limit {status.active_trip.threshold:.1f})"
            )
            assert status.trip_count == 1
            assert plant.runtime.snapshot.turbine.electrical_power > RECOVERED_W
            assert hottest_k < STEAM_TEMP_TRIP_K


def successor(plant: Rig, memory: LatchMemory | None) -> PLCService:
    """The PLC that takes over the same plant after the first one has stopped."""
    return PLCService(
        physics_client=PhysicsClient(PhysicsClientConfig(target=plant.physics_target)),
        retry_delay_s=0.05,
        enable_alert_publishing=False,
        latch_memory=memory,
    )


class TestAPlcRestartWhileTripped:
    async def test_it_comes_back_tripped_and_holds_the_unit(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        async with rig(latch_memory=LatchMemory(tmp_path)) as plant:
            before = await trip_on_a_failed_feedwater_pump(plant)
            await plant.runtime.clear_faults()
            await plant.plc.close()

            with caplog.at_level(logging.WARNING, logger="plc_controller"):
                restarted = successor(plant, LatchMemory(tmp_path))
                await restarted.start()
                try:
                    for _ in range(90):
                        await plant.runtime.step(1)
                        await scanned(restarted, plant)
                    status = await restarted.get_control_status()
                    snapshot = plant.runtime.snapshot
                    # How soon the level allows a reset depends on the step at which the
                    # new PLC opened its stream, so the reset waits for the permission.
                    for _ in range(RESET_WITHIN_STEPS):
                        if (await restarted.get_control_status()).reset_permitted:
                            break
                        await plant.runtime.step(1)
                        await scanned(restarted, plant)
                    reset = await restarted.reset_emergency_stop("eng")
                finally:
                    await restarted.close()

        assert status.mode == pb2.ControlMode.ESTOP
        assert status.emergency_stop_active
        assert status.active_trip == before.active_trip
        assert status.latest_command.source == pb2.CommandSource.SAFETY
        # The trip response goes on: no fire, and the drum is filled back to its level.
        assert snapshot.controls.fuel_valve_command == 0.0
        assert snapshot.boiler.water_level > before.active_trip.value + 1.0
        assert "E-Stop restored from before the restart" in caplog.text
        assert "looks tripped" not in caplog.text
        assert reset.accepted, reset.reason
        assert restarted.mode is RuntimeMode.AUTO
        assert not LatchMemory(tmp_path).path.exists()

    async def test_after_a_reset_the_next_start_is_in_auto(
        self, tmp_path: Path
    ) -> None:
        async with rig(latch_memory=LatchMemory(tmp_path)) as plant:
            await plant.plc.set_mode(RuntimeMode.ESTOP, "eng")
            assert LatchMemory(tmp_path).path.exists()
            await plant.advance(2)
            reset = await plant.plc.reset_emergency_stop("eng")
            assert reset.accepted, reset.reason
            await plant.plc.close()
            restarted = successor(plant, LatchMemory(tmp_path))
            assert restarted.mode is RuntimeMode.AUTO
            await restarted.close()

    async def test_a_plc_without_a_memory_says_what_it_sees(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The volume is gone: a tripped unit looks like a standby, so it only warns."""
        async with rig() as plant:
            await plant.plc.set_mode(RuntimeMode.ESTOP, "eng")
            await plant.advance(30)
            await plant.plc.close()
            restarted = successor(plant, None)
            with caplog.at_level(logging.WARNING, logger="plc_controller"):
                await restarted.start()
                try:
                    await plant.runtime.step(1)
                    await scanned(restarted, plant)
                finally:
                    await restarted.close()
        assert restarted.mode is RuntimeMode.AUTO
        assert "looks tripped" in caplog.text
        assert "remembers no latched trip" in caplog.text

    async def test_a_plant_in_operation_raises_no_such_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        svc, _ = plc()
        with caplog.at_level(logging.WARNING, logger="plc_controller"):
            await svc.process_state(state(step=0))
            await svc.process_state(state(step=0, run_id=2, fuel_command=0.0))
        assert svc.mode is RuntimeMode.AUTO
        assert "looks tripped" not in caplog.text


async def scanned(svc: PLCService, plant: Rig) -> None:
    target = plant.runtime.simulation_status().step_count
    deadline = time.monotonic() + 10.0
    while svc.last_scanned_step < target:
        assert time.monotonic() < deadline, f"PLC did not scan step {target}"
        await asyncio.sleep(0.001)
