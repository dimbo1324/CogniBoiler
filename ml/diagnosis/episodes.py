"""Labelled episodes: the plant model under the real PLC, with one fault or none.

Every episode draws its own cooling water, scatter of the instruments and lateness of the
commands, and a crew that goes on working: new loads, new targets, now and then a hand on the
valves. Then a fault of random size at a random moment, and in some episodes its repair. What
an episode records is what the diagnosis service would have received: each step goes through
the telemetry message and `insight.observation.observe`, so training sees exactly what the
service sees. The label is kept beside it and never inside it.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import cast

import cogniboiler_pb2 as pb2
import numpy as np
from insight.model import HEALTHY
from insight.observation import SENSORS, VALVES, observe
from insight.signals import Matrix
from physics_engine.faults import FaultKind, FaultSpec
from physics_engine.plant import PlantConfig, PlantSimulator, PlantSnapshot
from physics_engine.proto_mapping import plant_status_to_proto, system_state_to_proto
from physics_engine.runtime import RunState, SimulationStatus
from physics_engine.scenarios import ScenarioName
from plc_controller.client import PhysicsClient
from plc_controller.service import PLCService, RuntimeMode

EPISODE_S = 1800
# A start needs its time before there is anything to diagnose: ten minutes from hot standby,
# an hour from cold.
START_EPISODE_S = {"hot": 2400, "cold": 5000, "restart": 3600}
MANUAL = "manual"
# How a healthy unit may live through an episode; "" is an ordinary shift on load.
HEALTHY_KINDS: tuple[str, ...] = ("", MANUAL, *START_EPISODE_S)

ON_LOAD_SCENARIOS = (ScenarioName.STEADY_STATE, ScenarioName.PART_LOAD, ScenarioName.FULL_LOAD)
START_SCENARIOS = {"hot": ScenarioName.HOT_START, "cold": ScenarioName.COLD_START}

COOLING_WATER_RANGE_K = (280.0, 303.0)
# What the crew may ask of the unit, narrower than what the PLC would accept: targets nobody
# runs a unit at would only blur the picture of a healthy one.
LOAD_RANGE_W = (150.0e6, 300.0e6)
PRESSURE_RANGE_PA = (115.0e5, 150.0e5)
LEVEL_RANGE_M = (4.3, 5.3)
STEAM_TEMP_RANGE_K = (790.0, 820.0)
# In every second episode somebody changes the targets, and every other target each time.
RETARGETING_SHARE = 0.5
CHANGED_SHARE = 0.5
# One nudge of a valve by hand, in fractions of its travel.
NUDGE = 0.012
# A fault lasts long enough to be found before some of the crews repair it.
REPAIRED_SHARE = 0.4
REPAIR_AFTER_S = (700, 900)
# After a manual trip the unit stands this long before somebody resets it.
STANDSTILL_RANGE_S = (60, 900)
OPERATOR = "episode"
# How many steps late a command may reach the plant at high simulation speed.
MAX_COMMAND_DELAY = 3

FAULTS: tuple[str, ...] = (
    "burner_fouling",
    "steam_leak",
    "feedwater_pump_failure",
    *(f"valve_stuck:{valve}" for valve in VALVES),
    *(f"sensor_drift:{sensor}" for sensor in SENSORS),
)


@dataclass(frozen=True)
class Plan:
    """One episode to run; the seed decides everything the kind leaves open."""

    kind: str
    seed: int

    @property
    def label(self) -> str:
        """What the episode shows: a fault, or a healthy unit however it lives."""
        return HEALTHY if self.kind.startswith(HEALTHY) else self.kind

    @property
    def life(self) -> str:
        """One of `HEALTHY_KINDS`; an episode with a fault is an ordinary shift."""
        return self.kind.partition(":")[2] if self.label == HEALTHY else ""


@dataclass(frozen=True)
class Episode:
    """What the instruments reported, and when what broke."""

    plan: Plan
    times_s: Matrix
    rows: Matrix
    #: Plant time of the fault and of its repair, None where there is none.
    onset_s: float | None
    repaired_s: float | None
    #: When the PLC raised a new alarm after the fault, and when it tripped the unit.
    alarm_s: float | None
    trip_s: float | None


def draw_fault(label: str, draw: np.random.Generator) -> FaultSpec:
    """A fault of this label with a random size, from hardly visible to serious."""
    kind, _, target = label.partition(":")
    match FaultKind(kind):
        case FaultKind.BURNER_FOULING:
            size, ramp = draw.uniform(0.03, 0.20), draw.uniform(0.0, 900.0)
        case FaultKind.STEAM_LEAK:
            size, ramp = draw.uniform(0.01, 0.10), draw.uniform(0.0, 300.0)
        case FaultKind.FEEDWATER_PUMP_FAILURE:
            size, ramp = draw.uniform(0.08, 0.80), draw.uniform(0.0, 600.0)
        case FaultKind.SENSOR_DRIFT:
            size, ramp = draw.choice((-1.0, 1.0)) * draw.uniform(0.002, 0.02), 0.0
        case _:
            size, ramp = 1.0, 0.0
    return FaultSpec(FaultKind(kind), target=target, severity=float(size), ramp_s=float(ramp))


class _LatePlant:
    """Stands in for the PhysicsService client; commands arrive some steps late."""

    def __init__(self, plant: PlantSimulator, delay: int) -> None:
        self._plant = plant
        self._delay = delay
        self._sent: deque[pb2.ControlCommandMsg] = deque()

    async def apply_command(self, command: pb2.ControlCommandMsg) -> pb2.CommandAck:
        self._sent.append(command)
        return pb2.CommandAck(accepted=True)

    def deliver(self) -> None:
        while len(self._sent) > self._delay:
            command = self._sent.popleft()
            self._plant.apply_command(
                fuel_valve=command.fuel_valve,
                feedwater_valve=command.feedwater_valve,
                steam_valve=command.steam_valve,
                spray_valve=command.spray_valve,
            )


class ClosedLoop:
    """The deterministic plant scanned step by step by the real PLC logic."""

    def __init__(self, plant: PlantSimulator, delay: int = 0) -> None:
        self.plant = plant
        self._link = _LatePlant(plant, delay)
        self.plc = PLCService(
            physics_client=cast(PhysicsClient, self._link),
            enable_control_loop=False,
            enable_alert_publishing=False,
        )

    @property
    def tripped(self) -> bool:
        return self.plc.mode is RuntimeMode.ESTOP

    async def scan(self) -> pb2.PlantStatusMsg:
        """Let the PLC act on the plant as it is, and return the telemetry of this step."""
        snapshot = self.plant.snapshot
        status = _status(snapshot)
        await self.plc.process_state(system_state_to_proto(snapshot, status))
        self._link.deliver()
        return plant_status_to_proto(snapshot, status)

    async def step(self) -> pb2.PlantStatusMsg:
        self.plant.step(1)
        return await self.scan()


def _status(snapshot: PlantSnapshot) -> SimulationStatus:
    return SimulationStatus(
        run_state=RunState.RUNNING,
        speed_factor=1.0,
        simulation_time_s=snapshot.simulation_time_s,
        step_count=snapshot.step_count,
        scenario=snapshot.scenario,
        run_id=snapshot.run_id,
        step_s=snapshot.step_s,
    )


class _Shift:
    """What happens to the unit during one episode, second by second."""

    def __init__(self, plan: Plan) -> None:
        self._plan = plan
        self._draw = draw = np.random.default_rng(plan.seed)
        self.length = START_EPISODE_S.get(plan.life, EPISODE_S)
        faulty = plan.label != HEALTHY
        self.onset = int(draw.uniform(300, 600)) if faulty else None
        repaired = self.onset is not None and draw.random() < REPAIRED_SHARE
        self.repair = (self.onset or 0) + int(draw.uniform(*REPAIR_AFTER_S)) if repaired else None
        self._next_load = 0 if plan.life in START_SCENARIOS else int(draw.uniform(30, 400))
        retargeting = draw.random() < RETARGETING_SHARE
        self._next_targets = int(draw.uniform(30, 900)) if retargeting else None
        self._trip = int(draw.uniform(120, 400)) if plan.life == "restart" else None
        self._reset = (self._trip or 0) + int(draw.uniform(*STANDSTILL_RANGE_S))
        by_hand = int(draw.uniform(200, 600))
        self._by_hand = (
            range(by_hand, by_hand + int(draw.uniform(180, 600)))
            if plan.life == MANUAL
            else range(0)
        )
        scenario = START_SCENARIOS.get(plan.life) or ScenarioName(
            str(draw.choice(ON_LOAD_SCENARIOS))
        )
        config = PlantConfig(
            cooling_water_temp_k=float(draw.uniform(*COOLING_WATER_RANGE_K)),
            instrument_noise=1.0,
            noise_seed=plan.seed,
        )
        delay = int(draw.integers(0, MAX_COMMAND_DELAY + 1))
        self.loop = ClosedLoop(PlantSimulator(config, scenario), delay)

    async def act(self, second: int) -> None:
        """The crew's and the fault's part in this second."""
        plc, draw = self.loop.plc, self._draw
        if second == self._next_load:
            plc.set_load_demand(float(draw.uniform(*LOAD_RANGE_W)), OPERATOR)
            self._next_load += int(draw.uniform(200, 700))
        if second == self._next_targets:
            self._retarget()
            self._next_targets += int(draw.uniform(300, 900))
        if second in self._by_hand and (second - self._by_hand.start) % 60 == 0:
            await self._nudge()
        if self._by_hand and second == self._by_hand.stop:
            await plc.set_mode(RuntimeMode.AUTO, OPERATOR)
        if second == self.onset:
            self.loop.plant.inject_fault(draw_fault(self._plan.label, draw))
        if second == self.repair:
            self.loop.plant.clear_faults()
        if second == self._trip:
            await plc.set_mode(RuntimeMode.ESTOP, OPERATOR)
        if self._trip is not None and second >= self._reset and self.loop.tripped:
            await plc.reset_emergency_stop(OPERATOR)

    def _retarget(self) -> None:
        """New targets, each left as it is as often as not."""
        now = self.loop.plc.get_setpoints()

        def drawn(limits: tuple[float, float], current: float) -> float:
            changed = self._draw.random() < CHANGED_SHARE
            return float(self._draw.uniform(*limits)) if changed else current

        self.loop.plc.update_setpoints(
            drawn(PRESSURE_RANGE_PA, now.pressure_pa),
            drawn(LEVEL_RANGE_M, now.water_level_m),
            drawn(STEAM_TEMP_RANGE_K, now.steam_temp_k),
            OPERATOR,
        )

    async def _nudge(self) -> None:
        """Take the valves by hand, or move them a little if they are in hand already."""
        held = self.loop.plc.latest_command()

        def moved(position: float) -> float:
            return float(np.clip(position + self._draw.normal(0.0, NUDGE), 0.0, 1.0))

        await self.loop.plc.send_command(
            fuel_valve=moved(held.fuel_valve),
            feedwater_valve=moved(held.feedwater_valve),
            steam_valve=moved(held.steam_valve),
            source=pb2.CommandSource.OPERATOR,
            operator_id=OPERATOR,
        )


async def run(plan: Plan) -> Episode:
    """Run one episode to its end, or to the trip a fault brings about."""
    shift = _Shift(plan)
    loop, onset, repair = shift.loop, shift.onset, shift.repair
    await loop.scan()
    rows, alarms_before = [], 0
    alarm_s: float | None = None
    trip_s: float | None = None
    for second in range(shift.length):
        if second == onset:
            alarms_before = loop.plc.active_condition_count
        await shift.act(second)
        rows.append(observe(await loop.step()))
        if onset is None or second < onset or (repair is not None and second >= repair):
            continue
        now = rows[-1].time_s
        if alarm_s is None and loop.plc.active_condition_count > alarms_before:
            alarm_s = now
        if loop.tripped:
            trip_s = now
            break
    return Episode(
        plan=plan,
        times_s=np.array([row.time_s for row in rows]),
        rows=np.array([row.values for row in rows], dtype=np.float64),
        onset_s=None if onset is None else float(onset),
        repaired_s=float(repair) if repair is not None and trip_s is None else None,
        alarm_s=alarm_s,
        trip_s=trip_s,
    )


def _work(plan: Plan) -> Episode:
    logging.disable(logging.CRITICAL)
    episode = asyncio.run(run(plan))
    # Half precision of what the service computes with is still finer than any instrument.
    return replace(episode, rows=episode.rows.astype(np.float32).astype(np.float64))


def run_all(plans: Sequence[Plan], workers: int) -> Iterator[Episode]:
    """Every episode, in the order of the plans, spread over processes."""
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(_work, plans, chunksize=2)


def plans(first_seed: int, healthy: Mapping[str, int], faults: Mapping[str, int]) -> list[Plan]:
    """A set of episodes; sets with different first seeds share nothing.

    `healthy` counts episodes by `HEALTHY_KINDS`, `faults` by fault kind for each target.
    """
    counts = {f"{HEALTHY}:{life}" if life else HEALTHY: healthy[life] for life in HEALTHY_KINDS}
    counts |= {label: faults.get(label.partition(":")[0], 0) for label in FAULTS}
    kinds = [kind for kind, count in counts.items() for _ in range(count)]
    found = [Plan(kind, first_seed + index) for index, kind in enumerate(kinds)]
    np.random.default_rng(first_seed).shuffle(found)
    return found
