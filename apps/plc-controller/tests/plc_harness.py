"""The PLC on a simulated plant, advanced in lockstep: one plant step, then its PLC scan.

`rig` puts the services behind their real gRPC servers. `DirectLoop` leaves the network out,
which is a hundred times faster and lets a test choose how late the commands arrive.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast

import cogniboiler_pb2 as pb2
import cogniboiler_pb2_grpc as pb2_grpc
import grpc.aio
from physics_engine.models import BoilerState
from physics_engine.plant import PlantConfig, PlantSimulator, PlantSnapshot
from physics_engine.proto_mapping import system_state_to_proto
from physics_engine.runtime import (
    PhysicsRuntime,
    PhysicsRuntimeConfig,
    RunState,
    SimulationStatus,
)
from physics_engine.scenarios import ScenarioName
from physics_engine.server import PhysicsServicer
from plc_controller.client import PhysicsClient, PhysicsClientConfig
from plc_controller.latch_memory import LatchMemory
from plc_controller.server import PLCServicer
from plc_controller.service import PLCService, RuntimeMode


@dataclass
class Rig:
    runtime: PhysicsRuntime
    plc: PLCService
    stub: pb2_grpc.PLCServiceStub
    physics_target: str

    async def settle(self) -> None:
        """Wait until the PLC has scanned the plant's latest step."""
        target = self.runtime.simulation_status().step_count
        deadline = time.monotonic() + 10.0
        while self.plc.last_scanned_step < target:
            assert time.monotonic() < deadline, f"PLC did not scan step {target}"
            await asyncio.sleep(0.001)

    async def advance(self, steps: int) -> None:
        """Step the plant one step at a time, each followed by its PLC scan."""
        for _ in range(steps):
            await self.runtime.step(1)
            await self.settle()


@asynccontextmanager
async def rig(
    scenario: ScenarioName = ScenarioName.STEADY_STATE,
    initial_state: BoilerState | None = None,
    latch_memory: LatchMemory | None = None,
) -> AsyncIterator[Rig]:
    runtime = PhysicsRuntime(
        PhysicsRuntimeConfig(
            scenario=scenario, dt=1.0, start_paused=True, initial_state=initial_state
        )
    )
    await runtime.start()
    physics_server = grpc.aio.server()
    pb2_grpc.add_PhysicsServiceServicer_to_server(PhysicsServicer(runtime), physics_server)
    physics_port = physics_server.add_insecure_port("127.0.0.1:0")
    await physics_server.start()
    target = f"127.0.0.1:{physics_port}"
    plc = PLCService(
        physics_client=PhysicsClient(PhysicsClientConfig(target=target)),
        retry_delay_s=0.05,
        enable_alert_publishing=False,
        latch_memory=latch_memory,
    )
    await plc.start()
    plc_server = grpc.aio.server()
    pb2_grpc.add_PLCServiceServicer_to_server(PLCServicer(plc), plc_server)
    plc_port = plc_server.add_insecure_port("127.0.0.1:0")
    await plc_server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{plc_port}")
    found = Rig(runtime, plc, pb2_grpc.PLCServiceStub(channel), target)
    try:
        await found.settle()
        yield found
    finally:
        await channel.close()
        await plc_server.stop(grace=None)
        await plc.close()
        await physics_server.stop(grace=None)
        await runtime.stop()


class LatePlant:
    """A physics client whose commands reach the plant `delay` steps after they are sent.

    At ten times real speed, or on a busy machine, the plant takes several steps while the
    PLC still works on an older state. Delay 0 is lockstep.
    """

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

    async def close(self) -> None:
        return None


class DirectLoop:
    """The deterministic plant and the PLC logic in one process, without any server.

    `noise` scales the scatter of the instruments; 0 keeps them exact, 1 is the live stack.
    """

    def __init__(
        self,
        scenario: ScenarioName = ScenarioName.STEADY_STATE,
        delay: int = 0,
        noise: float = 0.0,
    ) -> None:
        self.plant = PlantSimulator(PlantConfig(instrument_noise=noise), scenario)
        self._link = LatePlant(self.plant, delay)
        self.plc = PLCService(
            physics_client=cast(PhysicsClient, self._link),
            enable_control_loop=False,
            enable_alert_publishing=False,
        )

    @property
    def tripped(self) -> bool:
        return self.plc.mode is RuntimeMode.ESTOP

    async def scan(self) -> PlantSnapshot:
        """The PLC judges the plant as it is now; commands that are due arrive."""
        snapshot = self.plant.snapshot
        status = SimulationStatus(
            run_state=RunState.RUNNING,
            speed_factor=1.0,
            simulation_time_s=snapshot.simulation_time_s,
            step_count=snapshot.step_count,
            scenario=snapshot.scenario,
            run_id=snapshot.run_id,
            step_s=snapshot.step_s,
        )
        await self.plc.process_state(system_state_to_proto(snapshot, status))
        self._link.deliver()
        return snapshot

    async def run(self, steps: int) -> list[PlantSnapshot]:
        """Advance the plant step by step and return every snapshot; stop at a trip."""
        seen = []
        for _ in range(steps):
            self.plant.step(1)
            seen.append(await self.scan())
            if self.tripped:
                break
        return seen
