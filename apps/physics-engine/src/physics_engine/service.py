"""The running service: the live plant, its gRPC server and the MQTT mirror of its state."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os

from cogniboiler_observability import start_metrics_server

from physics_engine import properties
from physics_engine.metrics import observe_runtime
from physics_engine.mqtt_publisher import MQTTConfig, MQTTPublisher
from physics_engine.runtime import PhysicsRuntime, PhysicsRuntimeConfig
from physics_engine.scenarios import ScenarioName
from physics_engine.server import serve

logger = logging.getLogger("physics_engine")


async def main(args: argparse.Namespace) -> None:
    """Run the live plant, its gRPC service and the optional MQTT mirror."""
    properties.warm_up()
    runtime = PhysicsRuntime(
        PhysicsRuntimeConfig(
            scenario=ScenarioName(args.scenario),
            speed_factor=args.speed,
            dt=args.step_s,
            start_paused=args.paused,
            instrument_noise=args.instrument_noise,
        )
    )
    observe_runtime(runtime)
    start_metrics_server(args.metrics_port, args.metrics_host)
    mqtt = "disabled" if args.disable_mqtt else f"{args.mqtt_host}:{args.mqtt_port}"
    logger.info(
        "Starting Physics Engine: scenario=%s speed=%g× step=%gs paused=%s grpc=%s:%d mqtt=%s",
        *(args.scenario, args.speed, args.step_s, args.paused),
        *(args.grpc_host, args.grpc_port, mqtt),
    )

    mirror: asyncio.Task[None] | None = None
    if not args.disable_mqtt:
        publisher = MQTTPublisher(
            MQTTConfig(
                host=args.mqtt_host,
                port=args.mqtt_port,
                client_id="physics-engine",
                username=os.environ.get("MQTT_USERNAME", "physics-engine"),
                password=os.environ.get("MQTT_PASSWORD") or None,
            )
        )
        mirror = asyncio.create_task(publisher.mirror_runtime(runtime), name="physics-mqtt-mirror")

    try:
        await serve(runtime, host=args.grpc_host, port=args.grpc_port)
    finally:
        if mirror is not None:
            mirror.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await mirror
