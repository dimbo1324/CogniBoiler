"""The diagnosis service's command line: its options, then insight.service until stopped.

uv run --package insight python -m insight --mqtt-host localhost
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

from insight.service import main

DEFAULT_METRICS_PORT = 9106


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CogniBoiler early fault diagnosis")
    parser.add_argument("--mqtt-host", default="localhost")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument(
        "--model", type=Path, default=None, help="another model file than the one that ships"
    )
    parser.add_argument(
        "--liveness-file",
        type=Path,
        default=None,
        help="refresh this file while connected to the broker (container healthcheck)",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=DEFAULT_METRICS_PORT,
        help="Prometheus /metrics port, 0 to disable",
    )
    parser.add_argument("--metrics-host", default="127.0.0.1", help="interface for /metrics")
    return parser.parse_args(argv)


def run(argv: Sequence[str] | None = None) -> int:
    """Watch until stopped; the exit code says how it ended."""
    configure_logging("insight")
    args = parse_args(argv)
    return run_service(lambda: main(args))
