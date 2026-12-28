"""
Upstreams of the WebSocket channels.

- telemetry: the PhysicsService state stream;
- plc: PLCService status polled at a fixed interval, and PLC events from `plc/events`;
- alarms: alarm changes from `alarms/changes`, published by alert-manager;
- insights: the early diagnosis from `insights/diagnosis`, and whether its service is there.

Each source reconnects on its own after a delay and logs once per outage, not once per
retry. A message that cannot be turned into a frame (a NaN from a diverging physics step,
an enum value this gateway does not know yet) is skipped with one warning per run of bad
messages; anything else a source did not expect is an error with its traceback, after
which the source starts over. Only cancellation ends a source.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any
from uuid import uuid4

import grpc
from aiomqtt import Client
from cogniboiler_runtime import MqttSession, OutageLog, subscribe_all
from cogniboiler_runtime.contracts import (
    AlarmChangeMessage,
    ContractError,
    DiagnosisMessage,
    PlcEventMessage,
    decode_payload,
)
from cogniboiler_runtime.topics import (
    TOPIC_ALARM_CHANGES,
    TOPIC_DIAGNOSIS,
    TOPIC_PLC_EVENTS,
    TOPIC_STATUS_INSIGHT,
)
from pydantic import BaseModel

from api_gateway.clients import PhysicsGatewayClient, PLCGatewayClient
from api_gateway.insight_state import InsightState
from api_gateway.observability import REALTIME_REJECTED
from api_gateway.plant_state import plant_state
from api_gateway.plc_state import plc_status_from_proto
from api_gateway.realtime.hub import Channel, RealtimeHub

logger = logging.getLogger(__name__)

RECONNECT_DELAY_S = 3.0
# Both topics are published at QoS 1 and matter to the operator's screen.
EVENT_QOS = 1


class _Frames:
    """Publishes one kind of frame; a message that cannot become one is skipped."""

    def __init__(self, hub: RealtimeHub, channel: Channel, kind: str, source: str) -> None:
        self._hub = hub
        self._channel = channel
        self._kind = kind
        self._rejects = OutageLog(logger, f"Realtime source {source}: valid frames")

    def publish[M](self, convert: Callable[[M], BaseModel], message: M) -> None:
        try:
            data = convert(message).model_dump(mode="json")
            self._hub.publish(self._channel, self._kind, data)
        except (ValueError, TypeError) as exc:
            # pydantic's ValidationError is a ValueError, and so is a NaN the strict
            # JSON encoder refuses.
            self._rejects.failed(exc)
            return
        self._rejects.recovered()


class _Defects:
    """A failure nobody planned for: an error with traceback once, until a success."""

    def __init__(self, source: str) -> None:
        self._source = source
        self._failing = False

    def failed(self) -> None:
        if self._failing:
            logger.debug("Realtime source %s failed again", self._source, exc_info=True)  # noqa: LOG014 - called from a handler
            return
        self._failing = True
        logger.error(
            "Realtime source %s failed; restarting it in %.0f s",
            self._source,
            RECONNECT_DELAY_S,
            exc_info=True,  # noqa: LOG014 - called from a handler
        )

    def cleared(self) -> None:
        self._failing = False


def report_source_end(task: asyncio.Task[None]) -> None:
    """Done callback of a source task: a source that stops for any reason but
    cancellation is a defect, and must not stop silently."""
    if task.cancelled():
        return
    error = task.exception()
    if error is None:
        logger.error("Realtime source %s returned; its channel is dead", task.get_name())
    else:
        logger.error(
            "Realtime source %s died; its channel is dead",
            task.get_name(),
            exc_info=error,
        )


class _Route:
    """One contract topic: its channel and frame kind, and what a valid payload is."""

    def __init__(
        self,
        topic: str,
        channel: Channel,
        kind: str,
        parse: Callable[[Mapping[str, Any]], object],
    ) -> None:
        self.channel = channel
        self.kind = kind
        self._parse = parse
        self.topic = topic
        self._rejects = OutageLog(logger, f"Realtime source {self.topic}: valid messages")

    def forward(self, hub: RealtimeHub, raw: object) -> None:
        try:
            if not isinstance(raw, bytes | bytearray):
                raise ContractError("payload is not bytes")
            payload = decode_payload(raw)
            self._parse(payload)
        except ContractError as exc:
            REALTIME_REJECTED.labels(self.topic).inc()
            self._rejects.failed(exc)
            return
        self._rejects.recovered()
        hub.publish(self.channel, self.kind, dict(payload))


class _InsightRoute:
    """A topic of the diagnosis service: it updates the state, and the state is the frame."""

    def __init__(self, topic: str, state: InsightState, take: Callable[[bytes], None]) -> None:
        self.topic = topic
        self._state = state
        self._take = take
        self._rejects = OutageLog(logger, f"Realtime source {topic}: valid messages")

    def forward(self, hub: RealtimeHub, raw: object) -> None:
        try:
            if not isinstance(raw, bytes | bytearray):
                raise ContractError("payload is not bytes")
            self._take(bytes(raw))
        except ValueError as exc:
            # A ContractError is one, and so is what pydantic raises for a model card
            # this gateway cannot read.
            REALTIME_REJECTED.labels(self.topic).inc()
            self._rejects.failed(exc)
            return
        self._rejects.recovered()
        publish_insights(hub, self._state)


def publish_insights(hub: RealtimeHub, state: InsightState) -> None:
    hub.publish(Channel.INSIGHTS, "state", state.view.model_dump(mode="json"))


async def run_telemetry(hub: RealtimeHub, physics: PhysicsGatewayClient) -> None:
    outage = OutageLog(logger, "Realtime source telemetry")
    defects = _Defects("telemetry")
    frames = _Frames(hub, Channel.TELEMETRY, "state", "telemetry")
    while True:
        try:
            async for message in physics.stream_system_state(interval_s=0.0):
                outage.recovered()
                defects.cleared()
                frames.publish(plant_state, message)
        except grpc.RpcError as exc:
            outage.failed(exc)
        except Exception:  # noqa: BLE001 - logged by `defects`; the source starts again
            defects.failed()
        await asyncio.sleep(RECONNECT_DELAY_S)


async def run_plc_status(hub: RealtimeHub, plc: PLCGatewayClient, interval_s: float) -> None:
    outage = OutageLog(logger, "Realtime source plc status")
    defects = _Defects("plc status")
    frames = _Frames(hub, Channel.PLC, "status", "plc status")
    while True:
        try:
            status = await plc.get_control_status()
            outage.recovered()
            defects.cleared()
            frames.publish(plc_status_from_proto, status)
        except grpc.RpcError as exc:
            outage.failed(exc)
            await asyncio.sleep(RECONNECT_DELAY_S)
            continue
        except Exception:  # noqa: BLE001 - logged by `defects`; the source starts again
            defects.failed()
            await asyncio.sleep(RECONNECT_DELAY_S)
            continue
        await asyncio.sleep(interval_s)


async def run_mqtt_events(
    hub: RealtimeHub,
    host: str,
    port: int,
    username: str | None = None,
    password: str | None = None,
    insights: InsightState | None = None,
) -> None:
    """Forward the JSON topics the console listens to, across broker outages.

    The gateway is a reader here: a payload is passed on to the browser only when it
    parses as its topic's contract (`cogniboiler_runtime.contracts`), and is forwarded
    as it arrived, so a field a producer adds reaches the console unchanged. Anything
    else is dropped, counted per topic, and warned about once per run of bad messages.

    The diagnosis is different in one way: its service may be absent, so what goes out is
    the state of `insights` as a whole, presence included.
    """
    state = insights if insights is not None else InsightState()
    routes: dict[str, _Route | _InsightRoute] = {
        route.topic: route
        for route in (
            _Route(TOPIC_PLC_EVENTS, Channel.PLC, "event", PlcEventMessage.parse),
            _Route(TOPIC_ALARM_CHANGES, Channel.ALARMS, "change", AlarmChangeMessage.parse),
            _InsightRoute(
                TOPIC_DIAGNOSIS, state, lambda raw: state.heard(DiagnosisMessage.parse(raw))
            ),
            _InsightRoute(TOPIC_STATUS_INSIGHT, state, state.presence),
        )
    }

    async def lose_sight() -> None:
        state.lost_sight()
        publish_insights(hub, state)

    def open_client() -> Client:
        return Client(
            hostname=host,
            port=port,
            identifier=f"api-gateway-{uuid4().hex[:12]}",
            username=username,
            password=password,
        )

    async def consume(client: Client) -> None:
        await subscribe_all(client, [(topic, EVENT_QOS) for topic in routes])
        async for message in client.messages:
            route = routes.get(str(message.topic))
            if route is None:
                logger.debug("Ignored MQTT message on %s", message.topic)
                continue
            route.forward(hub, message.payload)

    session: MqttSession[Client] = MqttSession(
        open_client,
        name="Realtime MQTT events",
        reconnect_delay_s=RECONNECT_DELAY_S,
        logger=logger,
    )
    await session.run(consume, on_failure=lose_sight)
