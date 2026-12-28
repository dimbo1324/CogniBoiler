"""The physics engine's command line: its options, and the start of the service.

uv run --package physics-engine python -m physics_engine
uv run --package physics-engine python -m physics_engine --scenario hot_start
uv run --package physics-engine python -m physics_engine --speed 10 --paused
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# The generated stubs are not a package: a run from the host finds them here, a container
# through PYTHONPATH.
sys.path.insert(0, str(Path(__file__).parents[4] / "shared" / "generated"))

from cogniboiler_observability import configure_logging
from cogniboiler_runtime import run_service

from physics_engine.scenarios import ScenarioName
from physics_engine.server import DEFAULT_HOST, DEFAULT_PORT
from physics_engine.service import main

DEFAULT_METRICS_PORT = 9101


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CogniBoiler Physics Engine")
    add = parser.add_argument
    add("--scenario", choices=[s.value for s in ScenarioName], default="steady_state")
    add("--speed", type=float, default=1.0, help="speed vs real time")
    add("--step-s", type=float, default=1.0, help="simulation step [s]")
    add("--paused", action="store_true", help="start paused")
    add("--instrument-noise", type=float, default=1.0, help="scatter of readings, 0 for none")
    add("--mqtt-host", default="localhost", help="MQTT broker host")
    add("--mqtt-port", type=int, default=1883, help="MQTT broker port")
    add("--grpc-host", default=DEFAULT_HOST, help="0.0.0.0 only in a private network")
    add("--grpc-port", type=int, default=DEFAULT_PORT)
    add("--disable-mqtt", action="store_true", help="gRPC only")
    add("--metrics-port", type=int, default=DEFAULT_METRICS_PORT, help="0 disables")
    add("--metrics-host", default="127.0.0.1", help="interface for /metrics")
    return parser.parse_args(argv)


def run(argv: Sequence[str] | None = None) -> int:
    """Run the plant until stopped; the exit code says how it ended."""
    configure_logging("physics-engine")
    args = parse_args(argv)
    return run_service(lambda: main(args))
