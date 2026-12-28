"""The file a latched trip lives in: what it keeps, and how it fails."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest
from plc_controller.latch_memory import (
    LATCH_FILE_NAME,
    UNREADABLE_MEMORY,
    LatchMemory,
)
from plc_controller.safety_limits import (
    SafetyAction,
    SafetyEvent,
    SafetyLevel,
    trip_overrides,
)
from plc_controller.service import PLCService, RuntimeMode
from plc_fakes import FakePhysics, state


def trip(parameter: str = "water_level_m", value: float = 0.48) -> SafetyEvent:
    return SafetyEvent(
        timestamp_ms=1_798_000_000_123,
        parameter=parameter,
        value=value,
        threshold=0.5,
        level=SafetyLevel.TRIP,
        action=SafetyAction.EMERGENCY_STOP,
    )


def service(memory: LatchMemory, physics: FakePhysics | None = None) -> PLCService:
    return PLCService(
        physics_client=physics or FakePhysics(),  # type: ignore[arg-type]
        enable_control_loop=False,
        enable_alert_publishing=False,
        latch_memory=memory,
    )


class TestFile:
    def test_no_file_means_no_trip(self, tmp_path: Path) -> None:
        assert LatchMemory(tmp_path / "never" / "made").recall() is None

    def test_the_cause_comes_back_as_it_was(self, tmp_path: Path) -> None:
        folder = tmp_path / "state"
        assert LatchMemory(folder).remember(trip())
        assert LatchMemory(folder).recall() == trip()
        assert [entry.name for entry in folder.iterdir()] == [LATCH_FILE_NAME]

    def test_a_trip_on_a_reading_that_is_not_a_number_is_kept(
        self, tmp_path: Path
    ) -> None:
        LatchMemory(tmp_path).remember(trip("steam_temp_quality", math.nan))
        recalled = LatchMemory(tmp_path).recall()
        assert recalled is not None
        assert recalled.parameter == "steam_temp_quality"
        assert math.isnan(recalled.value)

    def test_forgetting_is_safe_to_repeat(self, tmp_path: Path) -> None:
        memory = LatchMemory(tmp_path)
        memory.remember(trip())
        memory.forget()
        memory.forget()
        assert memory.recall() is None

    @pytest.mark.parametrize(
        "content",
        [
            b"",
            b"{",
            b"[]",
            b"null",
            b"{}",
            b'{"parameter": "", "value": 1, "threshold": 1, "timestamp_ms": 1}',
            b'{"parameter": "x", "value": "high", "threshold": 1, "timestamp_ms": 1}',
            b'{"parameter": "x", "value": 1, "threshold": NaN, "timestamp_ms": 1}',
            b"\xff\xfe\x00",
        ],
    )
    def test_a_damaged_file_counts_as_a_latched_trip(
        self, tmp_path: Path, content: bytes, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / LATCH_FILE_NAME).write_bytes(content)
        with caplog.at_level(logging.WARNING, logger="plc_controller"):
            recalled = LatchMemory(tmp_path).recall()
        assert recalled is not None
        assert recalled.parameter == UNREADABLE_MEMORY
        assert trip_overrides(recalled) == trip_overrides(None)
        assert "the PLC starts latched" in caplog.text


class TestInThePlc:
    async def test_the_trip_is_written_down_after_the_valves_were_told(
        self, tmp_path: Path
    ) -> None:
        physics = FakePhysics()
        memory = LatchMemory(tmp_path)
        written_when_told: list[bool] = []
        apply = physics.apply_command

        async def watched(command: object) -> object:
            written_when_told.append(memory.path.exists())
            return await apply(command)  # type: ignore[arg-type]

        physics.apply_command = watched  # type: ignore[assignment, method-assign]
        svc = service(memory, physics)
        await svc.process_state(state(step=0))
        await svc.process_state(state(step=1, water_level_m=0.4))
        assert svc.mode is RuntimeMode.ESTOP
        assert written_when_told == [False]
        recalled = LatchMemory(tmp_path).recall()
        assert recalled is not None
        assert (recalled.parameter, recalled.value) == ("water_level_m", 0.4)

    async def test_a_disk_that_fails_does_not_stop_the_trip(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        blocked = tmp_path / "state"
        blocked.write_text("a file where the folder should be", encoding="utf-8")
        physics = FakePhysics()
        svc = service(LatchMemory(blocked), physics)
        with caplog.at_level(logging.WARNING, logger="plc_controller"):
            await svc.process_state(state(step=0))
            await svc.process_state(state(step=1, water_level_m=0.4))
            await svc.process_state(state(step=2, water_level_m=0.4))
            assert svc.mode is RuntimeMode.ESTOP
            assert physics.commands[-1].fuel_valve == 0.0
            assert caplog.text.count("could not be written") == 1

            blocked.unlink()
            await svc.process_state(state(step=3, water_level_m=0.4))
        assert LatchMemory(blocked).recall() is not None

    async def test_a_restored_trip_refuses_commands_and_does_not_count_again(
        self, tmp_path: Path
    ) -> None:
        LatchMemory(tmp_path).remember(trip())
        svc = service(LatchMemory(tmp_path))
        await svc.process_state(state(step=0))
        refused = await svc.set_mode(RuntimeMode.AUTO, "op")
        assert not refused.accepted
        status = await svc.get_control_status()
        assert status.emergency_stop_active
        assert status.active_trip.parameter == "water_level_m"
        assert status.active_trip.timestamp_ms == trip().timestamp_ms
        assert status.trip_count == 0

    async def test_a_reset_that_cannot_remove_the_file_is_still_a_reset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        LatchMemory(tmp_path).remember(trip())
        svc = service(LatchMemory(tmp_path))
        await svc.process_state(state(step=0))

        def refuse(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError("read-only")

        monkeypatch.setattr(Path, "unlink", refuse)
        with caplog.at_level(logging.WARNING, logger="plc_controller"):
            reset = await svc.reset_emergency_stop("eng")
        assert reset.accepted
        assert svc.mode is RuntimeMode.AUTO
        assert "will come up latched" in caplog.text

    async def test_every_trip_is_written_not_only_the_first(
        self, tmp_path: Path
    ) -> None:
        svc = service(LatchMemory(tmp_path))
        await svc.process_state(state(step=0))
        await svc.set_mode(RuntimeMode.ESTOP, "eng")
        assert (await svc.reset_emergency_stop("eng")).accepted
        assert LatchMemory(tmp_path).recall() is None
        await svc.set_mode(RuntimeMode.ESTOP, "eng")
        recalled = LatchMemory(tmp_path).recall()
        assert recalled is not None
        assert recalled.parameter == "manual_trip"
