"""The running service: what it publishes, when, and what it does without a broker."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import pytest
from aiomqtt import MqttError
from cogniboiler_runtime.contracts import DiagnosisMessage
from insight import service
from insight.advice import INSTRUMENTS, VALVES, advise
from insight.observation import SENSORS
from insight.observation import VALVES as VALVE_NAMES
from insight.service import SUBSCRIPTIONS, DiagnosisService
from insight_harness import LEAK, STEADY, model, telemetry

LEAKING = {"feedwater_flow": STEADY["feedwater_flow"] + 20.0}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The wall clock in the test's hands: monotonic seconds and epoch milliseconds."""
    now = SimpleNamespace(s=1000.0)
    monkeypatch.setattr(service.time, "monotonic", lambda: now.s)
    monkeypatch.setattr(service, "now_ms", lambda: 1_790_000_000_000 + int(now.s * 1000))
    return now


def feed(
    watch: DiagnosisService, clock: SimpleNamespace, start: int, stop: int, **changes: float
) -> list[DiagnosisMessage]:
    """Telemetry of [start, stop) at 10x: ten seconds of plant time a second."""
    heard = []
    for second in range(start, stop):
        clock.s += 0.1
        message = watch.take(telemetry(float(second), **changes).SerializeToString())
        if message is not None:
            heard.append(message)
    return heard


def test_it_only_reads_the_plant_telemetry() -> None:
    assert SUBSCRIPTIONS == (("sensors/plant", 0),)


def test_an_unchanged_diagnosis_is_repeated_every_five_seconds(clock: SimpleNamespace) -> None:
    heard = feed(DiagnosisService(model()), clock, 0, 400)
    assert list(dict.fromkeys(m.state for m in heard)) == ["standby", "healthy"]
    healthy = [m.timestamp_ms for m in heard if m.state == "healthy"]
    assert len(healthy) == 7
    assert all(5_000 <= later - sooner <= 6_000 for sooner, later in pairwise(healthy))


def test_a_finding_is_published_at_once_and_in_words(clock: SimpleNamespace) -> None:
    watch = DiagnosisService(model())
    feed(watch, clock, 0, 100)
    heard = feed(watch, clock, 100, 300, **LEAKING)
    first, last = next(m for m in heard if m.state == "suspected"), heard[-1]
    assert (first.label, first.title) == (LEAK, "Steam leak")
    assert first.advice is not None and "drum" in first.advice
    assert first.since_ms == first.timestamp_ms == last.since_ms
    assert last.timestamp_ms > first.timestamp_ms
    assert last.evidence[0].text == "more water enters the drum than leaves it as steam"
    assert last.model == {"version": "test-model", "episodes": 10, "found": 9}
    # What goes out is what the contract lets in.
    assert DiagnosisMessage.parse(last.encode()) == last


def test_the_finding_is_logged_when_it_comes_and_when_it_goes(
    clock: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    watch = DiagnosisService(model())
    with caplog.at_level(logging.INFO, logger="insight"):
        feed(watch, clock, 0, 100)
        feed(watch, clock, 100, 300, **LEAKING)
        after = feed(watch, clock, 300, 500)
    assert after[-1].since_ms is None
    messages = [record.getMessage() for record in caplog.records]
    assert sum(text.startswith("Finding: steam_leak") for text in messages) == 1
    assert sum(text.startswith("Finding over") for text in messages) == 1


def test_a_broken_message_is_dropped_and_logged_once(
    clock: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    watch = DiagnosisService(model())
    with caplog.at_level(logging.WARNING, logger="insight"):
        assert watch.take(b"\xff\xff\xff") is None
        assert watch.take(telemetry(1.0, steam_flow=float("nan")).SerializeToString()) is None
    assert len(caplog.records) == 1
    assert feed(watch, clock, 0, 80)[-1].state == "healthy"


class FakeBroker:
    """aiomqtt.Client stand-in: delivers its messages, then waits or drops the link."""

    def __init__(self, payloads: list[bytes], *, drops: bool = False) -> None:
        self._payloads = payloads
        self._drops = drops
        self.published: list[tuple[str, Any, int, bool]] = []
        self.subscribed: list[str] = []
        self.delivered = asyncio.Event()

    async def __aenter__(self) -> FakeBroker:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def subscribe(self, topic: str, qos: int) -> None:
        self.subscribed.append(topic)

    async def publish(self, topic: str, payload: Any, *, qos: int, retain: bool) -> None:
        self.published.append((topic, payload, qos, retain))

    @property
    def messages(self) -> AsyncIterator[SimpleNamespace]:
        async def deliver() -> AsyncIterator[SimpleNamespace]:
            for payload in self._payloads:
                yield SimpleNamespace(topic="sensors/plant", payload=payload)
            self.delivered.set()
            if self._drops:
                raise MqttError("connection lost")
            await asyncio.Event().wait()

        return deliver()


async def test_a_session_says_hello_diagnoses_and_says_goodbye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeBroker([telemetry(float(s)).SerializeToString() for s in range(80)])
    options: dict[str, Any] = {}

    def connect(**given: Any) -> FakeBroker:
        options.update(given)
        return broker

    monkeypatch.setattr(service, "Client", connect)
    watch = DiagnosisService(model(), "broker", 1883, username="insight", password="secret")
    task = asyncio.create_task(watch.run())
    await asyncio.wait_for(broker.delivered.wait(), timeout=5.0)
    assert watch.connected
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert broker.subscribed == ["sensors/plant"]
    assert broker.published[0] == ("status/insight", "online", 1, True)
    assert broker.published[-1] == ("status/insight", "offline", 1, True)
    diagnoses = [entry for entry in broker.published if entry[0] == "insights/diagnosis"]
    # Retained: a gateway that connects later starts from the last word.
    assert diagnoses and all((qos, retain) == (1, True) for _, _, qos, retain in diagnoses)
    assert json.loads(diagnoses[-1][1])["state"] == "healthy"
    assert options["username"] == "insight"
    assert (options["will"].topic, options["will"].payload) == ("status/insight", "offline")


async def test_a_lost_broker_is_found_again(monkeypatch: pytest.MonkeyPatch) -> None:
    brokers = [FakeBroker([], drops=True), FakeBroker([])]
    second = brokers[1]
    monkeypatch.setattr(service, "RECONNECT_DELAY_S", 0.0)
    monkeypatch.setattr(service, "Client", lambda **_: brokers.pop(0))
    task = asyncio.create_task(DiagnosisService(model()).run())
    await asyncio.wait_for(second.delivered.wait(), timeout=5.0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert second.published[0][:2] == ("status/insight", "online")


class TestAdvice:
    def test_every_fault_of_the_shipped_model_has_words_of_its_own(self) -> None:
        labels = [name for name in service.DiagnosisModel.load().labels if name != "healthy"]
        titles = [advise(label).title for label in labels]
        assert len(set(titles)) == len(labels) == 16
        for label in labels:
            assert "_" not in advise(label).title
            assert advise(label).check

    def test_every_valve_and_instrument_has_a_name(self) -> None:
        assert set(VALVES) == set(VALVE_NAMES)
        assert set(INSTRUMENTS) == set(SENSORS)

    def test_an_unknown_label_is_still_readable(self) -> None:
        assert advise("tube_rupture").title == "Tube rupture"
