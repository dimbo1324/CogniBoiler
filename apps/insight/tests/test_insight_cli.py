"""The command line: safe defaults, and the options a container passes."""

from __future__ import annotations

from pathlib import Path

from insight.cli import parse_args


def test_a_host_run_listens_on_loopback_and_uses_the_shipped_model() -> None:
    args = parse_args([])
    assert (args.mqtt_host, args.mqtt_port) == ("localhost", 1883)
    assert (args.metrics_host, args.metrics_port) == ("127.0.0.1", 9106)
    assert args.model is None
    assert args.liveness_file is None


def test_the_options_of_the_container() -> None:
    args = parse_args([
        "--mqtt-host", "mosquitto",
        "--liveness-file", "/tmp/alive",
        "--metrics-host", "0.0.0.0",
        "--metrics-port", "9100",
    ])  # fmt: skip
    assert args.mqtt_host == "mosquitto"
    assert args.liveness_file == Path("/tmp/alive")
    assert (args.metrics_host, args.metrics_port) == ("0.0.0.0", 9100)
