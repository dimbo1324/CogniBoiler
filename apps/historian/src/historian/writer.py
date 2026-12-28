"""
InfluxDB writer for CogniBoiler sensor telemetry.

Converts protobuf messages into InfluxDB Points and writes them
via the official influxdb-client-python library.

Data model (one Point per MQTT message, multiple fields, SI units):
    boiler_sensors measurement:
        tags:   quality (good | uncertain | bad), scenario
        fields: every numeric field of BoilerStateMsg except timestamp_ms
        time:   BoilerStateMsg.timestamp_ms -> nanoseconds

    turbine_sensors measurement:
        tags:   scenario
        fields: every numeric field of TurbineStateMsg except timestamp_ms
        time:   TurbineStateMsg.timestamp_ms -> nanoseconds

The scenario tag is the scenario of the latest plant status; it is omitted until the
first plant status arrives. A message time outside the plausible window (from 2000 to a
day ahead of this clock) is replaced by the receive time: InfluxDB refuses a line it
cannot place, and with it the whole batch. Plant status, KPIs and events are built in historian.points.

Writing one multi-field Point per message (vs one Point per field)
gives atomic writes and faster range queries.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Protocol, cast

import cogniboiler_pb2 as pb
from cogniboiler_runtime import NANOSECONDS_PER_MILLISECOND, now_ms
from google.protobuf.message import Message
from influxdb_client.client.influxdb_client import InfluxDBClient as _InfluxDBClient
from influxdb_client.client.write.point import Point as _Point
from influxdb_client.client.write_api import SYNCHRONOUS
from influxdb_client.domain.write_precision import WritePrecision

from historian.metrics import (
    FIELDS_DROPPED,
    POINTS_FAILED,
    POINTS_WRITTEN,
    WRITE_SECONDS,
)

logger = logging.getLogger(__name__)

# ─── Measurement names ────────────────────────────────────────────────────────

MEASUREMENT_BOILER: str = "boiler_sensors"
MEASUREMENT_TURBINE: str = "turbine_sensors"

# ─── Quality enum -> tag string ────────────────────────────────────────────────

_QUALITY_TAG: dict[int, str] = {
    pb.SensorQuality.GOOD: "good",
    pb.SensorQuality.UNCERTAIN: "uncertain",
    pb.SensorQuality.BAD: "bad",
}

_NOT_FIELDS: frozenset[str] = frozenset({"timestamp_ms", "quality"})

DEFAULT_TIMEOUT_MS: int = 10_000
MIN_PLAUSIBLE_MS: int = 946_684_800_000  # 2000-01-01T00:00:00Z
MAX_FUTURE_SKEW_MS: int = 86_400_000


class PointLike(Protocol):
    """Typed subset of the fluent Point API used in this module."""

    def tag(self, key: str, value: str) -> PointLike: ...

    def field(self, key: str, value: bool | int | float | str) -> PointLike: ...

    def time(self, time_value: int, write_precision: object) -> PointLike: ...


class WriteApiLike(Protocol):
    """Minimal synchronous write API surface used by InfluxWriter."""

    def write(self, *, bucket: str, record: PointLike | list[PointLike]) -> object: ...


class InfluxDBClientLike(Protocol):
    """Minimal client surface used by InfluxWriter."""

    def write_api(self, *, write_options: object) -> WriteApiLike: ...

    def close(self) -> None: ...


def new_point(measurement: str) -> PointLike:
    """Create a Point while containing the untyped third-party constructor."""
    return cast(PointLike, _Point(measurement))  # type: ignore[no-untyped-call]


def _new_client(url: str, token: str, org: str, timeout_ms: int) -> InfluxDBClientLike:
    """Create an InfluxDB client while containing the untyped constructor."""
    return cast(
        InfluxDBClientLike,
        _InfluxDBClient(url=url, token=token, org=org, timeout=timeout_ms),
    )


def timestamp_ns(timestamp_ms: int) -> int:
    return timestamp_ms * NANOSECONDS_PER_MILLISECOND


def plausible_timestamp_ms(value: object) -> int | None:
    """UTC epoch milliseconds between 2000 and a day ahead of this clock, else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if MIN_PLAUSIBLE_MS <= value <= now_ms() + MAX_FUTURE_SKEW_MS:
        return value
    return None


def add_numeric_fields(
    point: PointLike,
    message: Message,
    *,
    prefix: str = "",
    skip: frozenset[str] = _NOT_FIELDS,
) -> PointLike:
    """Every scalar numeric field of a flat message as a float field.

    A field that is NaN or infinite is left out rather than written: the line protocol
    has no spelling for either, so InfluxDB refuses the whole batch — with a batch of
    fifty, one diverging value would cost forty-nine good points, again and again. The
    gap is visible in the data and counted in `historian_fields_dropped_total`.
    """
    for descriptor in message.DESCRIPTOR.fields:
        if descriptor.name in skip or descriptor.type == descriptor.TYPE_MESSAGE:
            continue
        name = f"{prefix}{descriptor.name}"
        value = getattr(message, descriptor.name)
        if isinstance(value, bool):
            point = point.field(name, 1.0 if value else 0.0)
        elif isinstance(value, int | float):
            number = float(value)
            if not math.isfinite(number):
                FIELDS_DROPPED.labels(name).inc()
                continue
            point = point.field(name, number)
    return point


# ─── Point builders ───────────────────────────────────────────────────────────


def build_boiler_point(msg: pb.BoilerStateMsg, scenario: str | None = None) -> PointLike:
    """
    Build an InfluxDB Point from a BoilerStateMsg protobuf message.

    Every sensor, flow and heat-duty field is written on a single Point.
    The quality enum is stored as a tag for fast filtering.
    """
    point = new_point(MEASUREMENT_BOILER).tag("quality", _QUALITY_TAG.get(msg.quality, "unknown"))
    if scenario:
        point = point.tag("scenario", scenario)
    point = add_numeric_fields(point, msg)
    return point.time(_telemetry_time_ns(msg.timestamp_ms), WritePrecision.NS)


def _telemetry_time_ns(timestamp_ms: int) -> int:
    return timestamp_ns(plausible_timestamp_ms(timestamp_ms) or now_ms())


def build_turbine_point(msg: pb.TurbineStateMsg, scenario: str | None = None) -> PointLike:
    """Build an InfluxDB Point from a TurbineStateMsg protobuf message."""
    point = new_point(MEASUREMENT_TURBINE)
    if scenario:
        point = point.tag("scenario", scenario)
    point = add_numeric_fields(point, msg)
    return point.time(_telemetry_time_ns(msg.timestamp_ms), WritePrecision.NS)


# ─── Writer ───────────────────────────────────────────────────────────────────


class InfluxWriter:
    """
    Thin wrapper around InfluxDB write API.

    Usage:
        writer = InfluxWriter(url="http://localhost:8086",
                              token="...", org="cogniboiler",
                              bucket="sensors")
        writer.write_point(point)
        writer.close()

    In tests, inject a mock write_api instead of a real client.

    Writes run in worker threads, so the counters sit behind a lock. An outage is
    logged once as a warning, repeats at debug, and the first success after it says
    how many points were lost.
    """

    def __init__(
        self,
        url: str,
        token: str,
        org: str,
        bucket: str,
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        self._bucket = bucket
        self._org = org
        self._client: InfluxDBClientLike = _new_client(
            url=url, token=token, org=org, timeout_ms=timeout_ms
        )
        self._write_api = self._client.write_api(write_options=SYNCHRONOUS)
        self._written: int = 0
        self._errors: int = 0
        self._lost_in_outage: int = 0
        self._failing = False
        self._counters = threading.Lock()

    @property
    def written(self) -> int:
        return self._written

    @property
    def errors(self) -> int:
        return self._errors

    def write_point(self, point: PointLike) -> int:
        """Write one point; how many InfluxDB accepted (0 or 1)."""
        return self.write_points([point])

    def write_points(self, points: list[PointLike]) -> int:
        """Write a batch in one call; how many points InfluxDB accepted.

        Errors are counted and logged, never raised.
        """
        if not points:
            return 0
        started = time.perf_counter()
        try:
            self._write_api.write(bucket=self._bucket, record=points)
        except Exception as exc:  # noqa: BLE001 - counted, logged and reported in health
            self._record_failure(len(points), exc)
            return 0
        finally:
            WRITE_SECONDS.observe(time.perf_counter() - started)
        self._record_success(len(points))
        return len(points)

    def _record_failure(self, count: int, exc: Exception) -> None:
        POINTS_FAILED.inc(count)
        with self._counters:
            self._errors += count
            self._lost_in_outage += count
            first = not self._failing
            self._failing = True
        log = logger.warning if first else logger.debug
        log("InfluxDB write error, %d points lost: %s", count, exc)

    def _record_success(self, count: int) -> None:
        POINTS_WRITTEN.inc(count)
        with self._counters:
            self._written += count
            recovered = self._failing
            lost = self._lost_in_outage
            self._failing = False
            self._lost_in_outage = 0
        if recovered:
            logger.info("InfluxDB writes succeed again (%d points lost)", lost)

    def close(self) -> None:
        """Flush and close the InfluxDB client."""
        self._client.close()
