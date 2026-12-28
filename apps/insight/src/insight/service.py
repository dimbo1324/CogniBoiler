"""The running service: telemetry in, diagnosis out, over one MQTT session.

It subscribes to `sensors/plant` and publishes `insights/diagnosis` and its own availability;
its broker account may do nothing else. There is no client for the PLC or the plant in this
package, so advice cannot turn into a command. Whoever wants to act on it is a person.

The diagnosis is retained: a gateway that connects later starts from the last word.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from collections.abc import Coroutine
from typing import Any

import cogniboiler_pb2 as pb
from aiomqtt import Client, Will
from cogniboiler_observability import MQTT_PUBLISHED, MQTT_RECEIVED, start_metrics_server
from cogniboiler_runtime import (
    DEFAULT_RECONNECT_DELAY_S,
    LivenessFile,
    MqttSession,
    OutageLog,
    consume,
    now_ms,
)
from cogniboiler_runtime.contracts import DiagnosisMessage
from cogniboiler_runtime.topics import TOPIC_DIAGNOSIS, TOPIC_PLANT, TOPIC_STATUS_INSIGHT
from google.protobuf.message import DecodeError

from insight.messages import to_message
from insight.metrics import FINDINGS, JUDGE_SECONDS, JUDGEMENTS, SUSPICION, UNUSABLE
from insight.model import DiagnosisModel
from insight.monitor import Diagnosis, Monitor, State
from insight.observation import UnusableTelemetryError, observe

logger = logging.getLogger("insight")

SUBSCRIPTIONS: tuple[tuple[str, int], ...] = ((TOPIC_PLANT, 0),)
RECONNECT_DELAY_S: float = DEFAULT_RECONNECT_DELAY_S
QOS = 1
# While nothing changes the diagnosis is repeated this often, so its age stays small.
REPEAT_EVERY_S = 5.0
# Telemetry comes up to fifty times a second; what waits longer than this is stale anyway.
INCOMING_QUEUE_LIMIT = 500


class DiagnosisService:
    """Watches one unit and says what looks wrong."""

    def __init__(
        self,
        model: DiagnosisModel,
        mqtt_host: str = "localhost",
        mqtt_port: int = 1883,
        *,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self._monitor = Monitor(model)
        self._card = model.card
        self._host = mqtt_host
        self._port = mqtt_port
        self._username = username
        self._password = password
        self._since: tuple[float, int] | None = None
        self._last_said: tuple[State, str | None, str] | None = None
        self._last_published_at = float("-inf")
        self._unusable = OutageLog(logger, "Usable telemetry")
        self._session: MqttSession[Client] = MqttSession(
            self._open_client,
            name="Insight",
            reconnect_delay_s=RECONNECT_DELAY_S,
            logger=logger,
        )

    @property
    def connected(self) -> bool:
        """True while subscribed to the broker; the liveness file follows it."""
        return self._session.connected

    # ─── One message ─────────────────────────────────────────────────────────

    def take(self, payload: bytes) -> DiagnosisMessage | None:
        """Take in one telemetry message; the diagnosis to publish, if there is one."""
        started = time.perf_counter()
        try:
            message = pb.PlantStatusMsg()
            message.ParseFromString(payload)
            observation = observe(message)
        except (DecodeError, UnusableTelemetryError) as exc:
            UNUSABLE.inc()
            self._unusable.failed(exc)
            return None
        self._unusable.recovered()
        diagnosis = self._monitor.update(observation)
        JUDGE_SECONDS.observe(time.perf_counter() - started)
        return None if diagnosis is None else self._report(diagnosis)

    def _report(self, diagnosis: Diagnosis) -> DiagnosisMessage | None:
        JUDGEMENTS.labels(diagnosis.state.value).inc()
        SUSPICION.set(diagnosis.suspicion or 0.0)
        self._follow(diagnosis)
        said = (diagnosis.state, diagnosis.label, diagnosis.reason)
        now = time.monotonic()
        if said == self._last_said and now - self._last_published_at < REPEAT_EVERY_S:
            return None
        self._last_said, self._last_published_at = said, now
        since_ms = None if self._since is None else self._since[1]
        return to_message(diagnosis, self._card, since_ms=since_ms, now_ms=now_ms())

    def _follow(self, diagnosis: Diagnosis) -> None:
        """Remember when a finding came up on the clock, and log its beginning and end."""
        if diagnosis.since_s is None:
            if self._since is not None:
                logger.info("Finding over: the unit is %s", diagnosis.state.value)
            self._since = None
            return
        if self._since is None or self._since[0] != diagnosis.since_s:
            self._since = (diagnosis.since_s, now_ms())
            FINDINGS.labels(diagnosis.label).inc()
            logger.warning(
                "Finding: %s (confidence %.2f), because %s",
                diagnosis.label,
                diagnosis.confidence or 0.0,
                "; ".join(item.text for item in diagnosis.evidence) or "of the whole picture",
            )

    # ─── The session ─────────────────────────────────────────────────────────

    def _open_client(self) -> Client:
        return Client(
            hostname=self._host,
            port=self._port,
            identifier="insight",
            username=self._username,
            password=self._password,
            will=Will(TOPIC_STATUS_INSIGHT, payload="offline", qos=QOS, retain=True),
            max_queued_incoming_messages=INCOMING_QUEUE_LIMIT,
        )

    async def _serve(self, client: Client) -> None:
        await client.publish(TOPIC_STATUS_INSIGHT, "online", qos=QOS, retain=True)

        async def handle(topic: str, payload: bytes) -> None:
            MQTT_RECEIVED.labels(topic).inc()
            message = self.take(payload)
            if message is not None:
                await client.publish(TOPIC_DIAGNOSIS, message.encode(), qos=QOS, retain=True)
                MQTT_PUBLISHED.labels(TOPIC_DIAGNOSIS).inc()

        try:
            await consume(client, SUBSCRIPTIONS, handle)
        except asyncio.CancelledError:
            # A clean stop sends no will, so the service says goodbye itself.
            await client.publish(TOPIC_STATUS_INSIGHT, "offline", qos=QOS, retain=True)
            raise

    async def run(self) -> None:
        """Watch across as many broker sessions as it takes."""
        await self._session.run(self._serve)


async def main(args: argparse.Namespace) -> None:
    model = DiagnosisModel.load(args.model)
    service = DiagnosisService(
        model,
        args.mqtt_host,
        args.mqtt_port,
        username=os.environ.get("MQTT_USERNAME", "insight"),
        password=os.environ.get("MQTT_PASSWORD") or None,
    )
    start_metrics_server(args.metrics_port, args.metrics_host)
    logger.info(
        "Starting Insight: mqtt=%s:%d model=%s", args.mqtt_host, args.mqtt_port, model.version
    )
    tasks: list[Coroutine[Any, Any, None]] = [service.run()]
    if args.liveness_file is not None:
        tasks.append(LivenessFile(args.liveness_file).run(lambda: service.connected))
    await asyncio.gather(*tasks)
