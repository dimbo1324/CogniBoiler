"""The early diagnosis at the gateway: a service that may be missing, and its past findings."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from aiomqtt import MqttError
from api_gateway.historian_query import build_findings_query
from api_gateway.insight_state import InsightState
from api_gateway.realtime import sources
from api_gateway.realtime.hub import Channel, RealtimeHub
from cogniboiler_runtime import MILLISECONDS_PER_DAY
from cogniboiler_runtime.contracts import (
    ContractError,
    DiagnosisCandidate,
    DiagnosisEvidence,
    DiagnosisMessage,
)
from fastapi import FastAPI
from gateway_fakes import TIMESTAMP_MS, bearer
from httpx import AsyncClient

FINDING = DiagnosisMessage(
    state="suspected",
    reason="",
    suspicion=0.99,
    label="steam_leak",
    title="Steam leak",
    advice="Look along the drum.",
    confidence=0.8,
    since_ms=TIMESTAMP_MS - 60_000,
    evidence=(DiagnosisEvidence("drum_water_balance", 6.2, "more water enters than leaves"),),
    candidates=(DiagnosisCandidate("steam_leak", "Steam leak", 0.8),),
    model={"version": "test", "episodes": 146, "found": 140, "median_delay_s": 71.0},
    run_id=3,
    scenario="steady_state",
    simulation_time_s=640.0,
    timestamp_ms=TIMESTAMP_MS,
)


class TestState:
    def test_nothing_is_known_at_first(self) -> None:
        assert InsightState().view.model_dump() == {"available": False, "diagnosis": None}

    def test_the_last_word_stands_while_the_service_does(self) -> None:
        state = InsightState()
        state.presence(b"online")
        state.heard(FINDING)
        assert state.view.available
        assert state.view.diagnosis is not None
        assert state.view.diagnosis.title == "Steam leak"
        assert state.view.diagnosis.model.median_delay_s == 71.0
        # A model card may leave figures out; that is not an error.
        assert state.view.diagnosis.model.false_alarms is None
        state.presence(b"offline")
        assert state.view.model_dump() == {"available": False, "diagnosis": None}

    def test_without_a_broker_the_service_is_out_of_sight(self) -> None:
        state = InsightState()
        state.presence(b"online")
        state.lost_sight()
        assert not state.view.available

    def test_an_unreadable_presence_is_refused(self) -> None:
        with pytest.raises(ContractError):
            InsightState().presence(b"maybe")


class TestRoutes:
    async def test_the_platform_answers_without_the_service(
        self, client: AsyncClient, operator_tokens: dict[str, str]
    ) -> None:
        response = await client.get("/api/v1/insights", headers=bearer(operator_tokens))
        assert response.status_code == 200
        assert response.json() == {"available": False, "diagnosis": None}

    async def test_a_viewer_reads_the_diagnosis(
        self, app: FastAPI, client: AsyncClient, viewer_tokens: dict[str, str]
    ) -> None:
        app.state.insight_state.presence(b"online")
        app.state.insight_state.heard(FINDING)
        body = (await client.get("/api/v1/insights", headers=bearer(viewer_tokens))).json()
        assert body["available"] is True
        assert body["diagnosis"]["label"] == "steam_leak"
        assert body["diagnosis"]["evidence"][0]["deviation"] == 6.2
        assert body["diagnosis"]["since_ms"] == TIMESTAMP_MS - 60_000

    @pytest.mark.parametrize("path", ["/api/v1/insights", "/api/v1/insights/findings"])
    async def test_nobody_reads_it_unsigned(self, client: AsyncClient, path: str) -> None:
        assert (await client.get(path)).status_code == 401

    async def test_nothing_here_takes_a_command(
        self, client: AsyncClient, operator_tokens: dict[str, str]
    ) -> None:
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            response = await client.request(
                method, "/api/v1/insights", headers=bearer(operator_tokens)
            )
            assert response.status_code == 405

    async def test_past_findings_come_from_the_historian(
        self, app: FastAPI, client: AsyncClient, operator_tokens: dict[str, str]
    ) -> None:
        app.state.historian_client.rows = [
            {
                "timestamp_ms": TIMESTAMP_MS,
                "label": "steam_leak",
                "title": "Steam leak",
                "confidence": 0.8,
                "evidence": "more water enters than leaves",
                "run_id": 3.0,
                "last_seen_ms": float(TIMESTAMP_MS + 90_000),
                "scenario": "steady_state",
            },
            # A point of an older writer: what is missing has a plain default.
            {"timestamp_ms": TIMESTAMP_MS - 5, "label": "burner_fouling"},
        ]
        response = await client.get(
            "/api/v1/insights/findings",
            params={"start_ms": 1000, "end_ms": 2000, "limit": 7},
            headers=bearer(operator_tokens),
        )
        assert response.status_code == 200
        newest, older = response.json()
        assert newest["last_seen_ms"] == TIMESTAMP_MS + 90_000
        assert (newest["run_id"], newest["title"]) == (3, "Steam leak")
        assert (older["title"], older["last_seen_ms"]) == ("burner_fouling", TIMESTAMP_MS - 5)
        assert app.state.historian_client.calls[-1] == ("fetch_findings", (1000, 2000, 7))

    async def test_the_last_day_is_the_default_range(
        self, app: FastAPI, client: AsyncClient, operator_tokens: dict[str, str]
    ) -> None:
        await client.get("/api/v1/insights/findings", headers=bearer(operator_tokens))
        _, (start, end, limit) = app.state.historian_client.calls[-1]
        assert (end - start, limit) == (MILLISECONDS_PER_DAY, 50)

    async def test_a_historian_that_is_down_is_an_upstream_problem(
        self, app: FastAPI, client: AsyncClient, operator_tokens: dict[str, str]
    ) -> None:
        app.state.historian_client.error = ConnectionRefusedError("influxdb is away")
        response = await client.get("/api/v1/insights/findings", headers=bearer(operator_tokens))
        assert response.status_code == 503


def test_the_query_reads_findings_newest_first() -> None:
    flux = build_findings_query(bucket="sensors", start_ms=1, end_ms=2, limit=9)
    assert 'r._measurement == "findings"' in flux
    assert "range(start: time(v: 1000000), stop: time(v: 2000000))" in flux
    assert "desc: true" in flux and "limit(n: 9)" in flux


class OneSession:
    """aiomqtt.Client stand-in: one delivery of messages, then the link drops."""

    def __init__(self, deliveries: list[tuple[str, bytes]]) -> None:
        self._deliveries = deliveries

    async def __aenter__(self) -> OneSession:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def subscribe(self, topic: str, qos: int) -> None:
        return None

    @property
    def messages(self) -> AsyncIterator[SimpleNamespace]:
        async def deliver() -> AsyncIterator[SimpleNamespace]:
            for topic, payload in self._deliveries:
                yield SimpleNamespace(topic=topic, payload=payload)
            raise MqttError("connection lost")

        return deliver()


async def test_the_live_channel_shows_the_service_come_speak_and_vanish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_card = replace(FINDING, model={"episodes": 1})
    session = OneSession(
        [
            ("status/insight", b"online"),
            ("insights/diagnosis", FINDING.encode()),
            ("insights/diagnosis", b"garbage"),
            ("insights/diagnosis", broken_card.encode()),
            ("status/insight", b"maybe"),
        ]
    )
    monkeypatch.setattr(sources, "Client", lambda **_: session)
    monkeypatch.setattr(sources, "RECONNECT_DELAY_S", 60.0)
    hub = RealtimeHub(queue_size=8, max_rate_hz=10.0)
    subscriber = hub.register()
    hub.subscribe(subscriber, {Channel.INSIGHTS})
    state = InsightState()
    task = asyncio.create_task(sources.run_mqtt_events(hub, "broker", 1883, insights=state))
    seen: list[dict[str, Any]] = []
    try:
        for _ in range(3):
            frame = json.loads(await asyncio.wait_for(subscriber.queue.get(), timeout=2.0))
            assert (frame["channel"], frame["kind"]) == ("insights", "state")
            seen.append(frame["data"])
    finally:
        task.cancel()
    # Present, then speaking; the three unreadable messages change nothing; then the broker
    # is gone, and with it everything the gateway knew.
    assert [(data["available"], data["diagnosis"] is not None) for data in seen] == [
        (True, False),
        (True, True),
        (False, False),
    ]
    assert subscriber.queue.empty()
    # A console that connects later starts from the same state.
    late = hub.register()
    hub.subscribe(late, {Channel.INSIGHTS})
    assert json.loads(late.queue.get_nowait())["data"]["available"] is False
