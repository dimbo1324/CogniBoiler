"""
MQTT -> InfluxDB historian subscriber.

Flow:
    MQTT broker
        -> HistorianSubscriber.run()
        -> _handle_message(topic, raw_payload)
        -> point builders (historian.writer, historian.points)
        -> batched InfluxWriter writes in a worker thread

Topic contract:
    sensors/plant            ← PlantStatusMsg  (protobuf): plant status, KPIs, labels
    sensors/boiler           ← BoilerStateMsg  (protobuf)
    sensors/turbine          ← TurbineStateMsg (protobuf)
    alarms/changes           ← JSON alarm after a state change (alert-manager)
    plc/events               ← JSON PLC event (plc-controller)
    insights/diagnosis       ← JSON diagnosis (insight), retained
    status/physics-engine,   ← retained online / offline
    status/plc-controller,
    status/insight

Boiler and turbine values are tagged with the scenario of the latest plant status;
scenario loads and fault changes are written as simulation events. The session is
persistent, so alarm changes and PLC events published while the historian restarts are
delivered once it is back.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

import cogniboiler_pb2 as pb
from aiomqtt import Client
from cogniboiler_observability import MQTT_RECEIVED
from cogniboiler_runtime import (
    DEFAULT_RECONNECT_DELAY_S,
    MqttSession,
    consume,
    decode_json_object,
    unsubscribe_all,
)
from cogniboiler_runtime.contracts import DiagnosisMessage
from cogniboiler_runtime.topics import (
    FILTER_SENSORS,
    FILTER_STATUS,
    STATUS_PREFIX,
    TOPIC_ALARM_CHANGES,
    TOPIC_BOILER,
    TOPIC_DIAGNOSIS,
    TOPIC_HEARTBEAT,
    TOPIC_PLANT,
    TOPIC_PLC_EVENTS,
    TOPIC_STATUS_INSIGHT,
    TOPIC_STATUS_PHYSICS_ENGINE,
    TOPIC_STATUS_PLC_CONTROLLER,
    TOPIC_TURBINE,
)
from google.protobuf.message import DecodeError

from historian.metrics import MESSAGES_SKIPPED
from historian.points import (
    RunLabels,
    build_alarm_change_point,
    build_availability_point,
    build_diagnosis_points,
    build_plant_point,
    build_plc_event_point,
    build_simulation_event_point,
)
from historian.writer import (
    InfluxWriter,
    PointLike,
    build_boiler_point,
    build_turbine_point,
)

logger = logging.getLogger(__name__)

SUBSCRIPTIONS: tuple[tuple[str, int], ...] = (
    (TOPIC_PLANT, 0),
    (TOPIC_BOILER, 0),
    (TOPIC_TURBINE, 0),
    (TOPIC_ALARM_CHANGES, 1),
    (TOPIC_PLC_EVENTS, 1),
    (TOPIC_DIAGNOSIS, 1),
    (TOPIC_STATUS_PHYSICS_ENGINE, 1),
    (TOPIC_STATUS_PLC_CONTROLLER, 1),
    (TOPIC_STATUS_INSIGHT, 1),
)
# What this persistent session subscribed to before it named its topics.
RETIRED_FILTERS: tuple[str, ...] = (FILTER_SENSORS, FILTER_STATUS)
RECONNECT_DELAY_S: float = DEFAULT_RECONNECT_DELAY_S
MAX_JSON_BYTES: int = 64 * 1024
INCOMING_QUEUE_LIMIT: int = 10_000


class HistorianSubscriber:
    """
    Async MQTT subscriber that persists telemetry and events to InfluxDB.

    Usage:
        writer = InfluxWriter(...)
        sub = HistorianSubscriber(writer, mqtt_host="localhost")
        await sub.run()   # blocks, reconnects on disconnect
    """

    def __init__(
        self,
        writer: InfluxWriter,
        mqtt_host: str = "localhost",
        mqtt_port: int = 1883,
        *,
        batch_size: int = 1,
        flush_interval_s: float = 2.0,
        client_id: str | None = None,
        mqtt_username: str | None = None,
        mqtt_password: str | None = None,
    ) -> None:
        self._writer = writer
        self._host = mqtt_host
        self._port = mqtt_port
        self._username = mqtt_username
        self._password = mqtt_password
        self._client_id = client_id
        self._batch_size = max(batch_size, 1)
        self._buffer: list[PointLike] = []
        self._flush_lock = asyncio.Lock()
        self._flush_interval_s = max(flush_interval_s, 0.1)
        self._last_flush_at = time.monotonic()
        self._labels = RunLabels()
        self._received: int = 0
        self._stored: int = 0
        self._skipped: int = 0
        self._session: MqttSession[Client] = MqttSession(
            self._open_client,
            name="Historian",
            reconnect_delay_s=RECONNECT_DELAY_S,
            logger=logger,
        )
        self._handlers: dict[str, Callable[[bytes], list[PointLike] | None]] = {
            TOPIC_PLANT: self._plant,
            TOPIC_BOILER: self._boiler,
            TOPIC_TURBINE: self._turbine,
            TOPIC_ALARM_CHANGES: self._alarm_change,
            TOPIC_PLC_EVENTS: self._plc_event,
            TOPIC_DIAGNOSIS: self._diagnosis,
        }

    @property
    def connected(self) -> bool:
        """True while subscribed to the broker; the liveness file follows it."""
        return self._session.connected

    @property
    def stats(self) -> dict[str, int]:
        return {
            "received": self._received,
            "stored": self._stored,
            "skipped": self._skipped,
        }

    # ─── Message handling ─────────────────────────────────────────────────────

    def _plant(self, raw: bytes) -> list[PointLike] | None:
        msg = pb.PlantStatusMsg()
        msg.ParseFromString(raw)
        events = self._labels.update(msg)
        return [build_plant_point(msg)] + [build_simulation_event_point(event) for event in events]

    def _boiler(self, raw: bytes) -> list[PointLike] | None:
        msg = pb.BoilerStateMsg()
        msg.ParseFromString(raw)
        return [build_boiler_point(msg, self._labels.scenario)]

    def _turbine(self, raw: bytes) -> list[PointLike] | None:
        msg = pb.TurbineStateMsg()
        msg.ParseFromString(raw)
        return [build_turbine_point(msg, self._labels.scenario)]

    def _alarm_change(self, raw: bytes) -> list[PointLike] | None:
        payload = decode_json_object(raw, max_bytes=MAX_JSON_BYTES)
        point = build_alarm_change_point(payload) if payload is not None else None
        return [point] if point is not None else None

    def _plc_event(self, raw: bytes) -> list[PointLike] | None:
        payload = decode_json_object(raw, max_bytes=MAX_JSON_BYTES)
        point = build_plc_event_point(payload) if payload is not None else None
        return [point] if point is not None else None

    def _diagnosis(self, raw: bytes) -> list[PointLike] | None:
        return build_diagnosis_points(DiagnosisMessage.parse(raw))

    async def _handle_message(self, topic: str, raw_payload: bytes) -> None:
        """
        Turn one MQTT message into points and store them.

        Skips the heartbeat, unknown topics and malformed payloads.
        """
        self._received += 1
        MQTT_RECEIVED.labels(topic).inc()

        if topic.startswith(STATUS_PREFIX):
            point = build_availability_point(topic.removeprefix(STATUS_PREFIX), raw_payload)
            points = [point] if point is not None else None
        elif (handler := self._handlers.get(topic)) is not None:
            try:
                points = handler(raw_payload)
            except (DecodeError, ValueError) as exc:
                logger.warning("Malformed payload on %s: %s", topic, exc)
                points = None
            except Exception as exc:  # noqa: BLE001
                # A payload error must never reach MqttSession: it would drop the
                # session and lose seconds of telemetry for one bad message.
                logger.warning(
                    "Payload on %s could not be recorded (%s: %s)",
                    topic,
                    type(exc).__name__,
                    exc,
                )
                points = None
        else:
            if topic != TOPIC_HEARTBEAT:
                logger.debug("No handler for topic: %s", topic)
            points = None

        if not points:
            self._skipped += 1
            MESSAGES_SKIPPED.inc()
            return
        for point in points:
            await self._store_point(point)

    async def _store_point(self, point: PointLike) -> None:
        """Append to the current batch and flush when needed."""
        self._buffer.append(point)
        if len(self._buffer) >= self._batch_size:
            await self.flush()
            return

        if time.monotonic() - self._last_flush_at >= self._flush_interval_s:
            await self.flush()
            return

    async def flush(self) -> None:
        """Flush the current batch to InfluxDB without blocking the event loop.

        One flush at a time: the periodic flush and a full batch would otherwise
        write concurrently, and out of order.
        """
        async with self._flush_lock:
            if not self._buffer:
                return
            batch = list(self._buffer)
            self._buffer.clear()
            self._last_flush_at = time.monotonic()
            self._stored += await asyncio.to_thread(self._writer.write_points, batch)

    async def flush_periodically(self) -> None:
        """Flush a partial batch when messages stop, e.g. while the plant is paused."""
        while True:
            await asyncio.sleep(self._flush_interval_s)
            if time.monotonic() - self._last_flush_at >= self._flush_interval_s:
                await self.flush()

    def _open_client(self) -> Client:
        return Client(
            hostname=self._host,
            port=self._port,
            identifier=self._client_id,
            username=self._username,
            password=self._password,
            clean_session=False if self._client_id else None,
            max_queued_incoming_messages=INCOMING_QUEUE_LIMIT,
        )

    async def _consume(self, client: Client) -> None:
        await unsubscribe_all(client, RETIRED_FILTERS)
        await consume(client, SUBSCRIPTIONS, self._handle_message)

    async def run(self) -> None:
        """Record what the broker delivers, across as many sessions as it takes.

        Whatever was buffered for a connection that just died is flushed before the next
        attempt, so a broker outage costs no points already taken in.
        """
        await self._session.run(self._consume, on_failure=self.flush)
