"""The labelled episodes: each kind is what its name says, and a rerun gives the same."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from insight.model import HEALTHY
from insight.observation import CHANNELS
from plc_controller.service import RuntimeMode

from ml.diagnosis import episodes
from ml.diagnosis.cli import SETS
from ml.diagnosis.episodes import (
    COOLING_WATER_RANGE_K,
    FAULTS,
    HEALTHY_KINDS,
    LEVEL_RANGE_M,
    PRESSURE_RANGE_PA,
    Plan,
    _Shift,
    draw_fault,
    plans,
    run,
)


@pytest.fixture
def short(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two minutes instead of twenty-five; the fault strikes after one."""
    monkeypatch.setattr(episodes, "EPISODE_S", 120)
    build = _Shift.__init__

    def early(self: _Shift, plan: Plan) -> None:
        build(self, plan)
        self.repair = None
        if self.onset is not None:
            self.onset = 60

    monkeypatch.setattr(_Shift, "__init__", early)


@pytest.mark.usefixtures("short")
class TestRun:
    async def test_an_episode_is_what_the_service_would_have_received(self) -> None:
        episode = await run(Plan("feedwater_pump_failure", 11))
        assert episode.rows.shape == (120, len(CHANNELS))
        assert np.isfinite(episode.rows).all()
        assert (episode.onset_s, episode.repaired_s) == (60.0, None)
        assert (np.diff(episode.times_s) == 1.0).all()

    async def test_the_same_seed_gives_the_same_episode(self) -> None:
        first, again = [await run(Plan(HEALTHY, 12)) for _ in range(2)]
        assert np.array_equal(first.rows, again.rows)
        assert first.onset_s is None

    async def test_two_seeds_differ_in_their_noise(self) -> None:
        rows = [(await run(Plan(HEALTHY, seed))).rows for seed in (13, 14)]
        assert not np.array_equal(rows[0], rows[1])


class TestCrew:
    """People go on working while the diagnosis watches."""

    @staticmethod
    async def lived(shift: _Shift, seconds: int) -> None:
        await shift.loop.scan()
        for second in range(seconds):
            await shift.act(second)
            await shift.loop.step()

    async def test_the_engineer_sets_new_targets_within_reason(self) -> None:
        shift = _Shift(Plan(HEALTHY, 21))
        before = shift.loop.plc.get_setpoints()
        shift._next_targets = 0
        # Every target is left as it is as often as not: a few rounds change them all.
        for _ in range(12):
            shift._retarget()
        after = shift.loop.plc.get_setpoints()
        assert after != before
        assert PRESSURE_RANGE_PA[0] <= after.pressure_pa <= PRESSURE_RANGE_PA[1]
        assert LEVEL_RANGE_M[0] <= after.water_level_m <= LEVEL_RANGE_M[1]

    async def test_the_operator_takes_the_valves_and_gives_them_back(self) -> None:
        shift = _Shift(Plan("healthy:manual", 22))
        shift._by_hand = range(5, 20)
        await self.lived(shift, 10)
        assert shift.loop.plc.mode is RuntimeMode.MANUAL
        for second in range(10, 25):
            await shift.act(second)
            await shift.loop.step()
        assert shift.loop.plc.mode is RuntimeMode.AUTO

    async def test_a_restart_trips_stands_and_comes_back(self) -> None:
        shift = _Shift(Plan("healthy:restart", 23))
        shift._trip, shift._reset = 3, 60
        await self.lived(shift, 10)
        assert shift.loop.tripped
        for second in range(10, 400):
            await shift.act(second)
            await shift.loop.step()
        assert not shift.loop.tripped

    async def test_a_repair_ends_the_fault(self) -> None:
        shift = _Shift(Plan("steam_leak", 24))
        shift.onset, shift.repair = 2, 8
        await self.lived(shift, 5)
        assert len(shift.loop.plant.snapshot.faults) == 1
        for second in range(5, 10):
            await shift.act(second)
            await shift.loop.step()
        assert shift.loop.plant.snapshot.faults == ()


class TestPlans:
    def test_the_three_sets_share_no_episode(self) -> None:
        seeds = [plan.seed for wanted in SETS.values() for plan in wanted]
        assert len(seeds) == len(set(seeds))

    def test_every_fault_and_every_healthy_life_is_in_every_set(self) -> None:
        healthy = {f"{HEALTHY}:{life}" if life else HEALTHY for life in HEALTHY_KINDS}
        for wanted in SETS.values():
            assert {plan.kind for plan in wanted} == healthy | set(FAULTS)

    def test_a_start_is_healthy(self) -> None:
        assert Plan("healthy:cold", 1).label == HEALTHY
        assert Plan("healthy:cold", 1).life == "cold"
        assert Plan("valve_stuck:fuel", 1).label == "valve_stuck:fuel"
        assert Plan("valve_stuck:fuel", 1).life == ""

    def test_the_order_is_mixed_and_repeatable(self) -> None:
        healthy = dict.fromkeys(HEALTHY_KINDS, 2)
        wanted = [plans(5, healthy, {"steam_leak": 3}) for _ in range(2)]
        assert wanted[0] == wanted[1]
        assert [p.seed for p in wanted[0]] != sorted(p.seed for p in wanted[0])


@pytest.mark.parametrize("label", FAULTS)
def test_a_drawn_fault_has_the_size_its_kind_allows(label: str) -> None:
    kind, _, target = label.partition(":")
    draw = np.random.default_rng(3)
    for _ in range(20):
        fault = draw_fault(label, draw)
        assert (fault.kind.value, fault.target) == (kind, target)
        assert 0.0 < abs(fault.severity) <= 1.0


def test_the_weather_stays_in_the_range_the_page_names() -> None:
    low, high = COOLING_WATER_RANGE_K
    assert low == 280.0 and high == 303.0


def test_a_plan_can_be_run_again_under_another_seed() -> None:
    assert replace(Plan(HEALTHY, 1), seed=2) == Plan(HEALTHY, 2)
