"""The exposure rules of the Compose model that review alone used to guard: `stack check`.

They read the effective model from ``docker compose config --no-interpolate``, so no .env
value is ever rendered. A published port that is not bound to 127.0.0.1 is a problem, and so
are a published gRPC port (50051-50053), a long-running service without a healthcheck, a
secret variable that falls back to a non-empty default, and a container that is not a caller
but shares a network with physics-engine or plc-controller.
"""

from __future__ import annotations

import re
from typing import Any

GRPC_PORTS = {50051, 50052, 50053}
ONE_SHOT = {"migrate"}
SECRET_NAME = re.compile(r"PASSWORD|TOKEN|SECRET|KEY")
DEFAULTED = re.compile(r"\$\{(?P<name>[A-Z0-9_]+):?-(?P<default>[^}]*)\}")

# Who may share a network with each gRPC server: its callers, plus the broker and
# Prometheus, which reach the same containers for MQTT and /metrics.
ALLOWED_PEERS = {
    "physics-engine": {"plc-controller", "api-gateway", "mosquitto", "prometheus"},
    "plc-controller": {
        "physics-engine",
        "api-gateway",
        "opcua-server",
        "mosquitto",
        "prometheus",
    },
}


def port_problems(name: str, service: dict[str, Any]) -> list[str]:
    problems = []
    for port in service.get("ports", []):
        if port.get("host_ip") != "127.0.0.1":
            problems.append(f"{name}: port {port.get('target')} is not bound to 127.0.0.1")
        published = {int(port["target"])}
        if port.get("published"):
            published.add(int(str(port["published"]).split("-")[0]))
        if published & GRPC_PORTS:
            problems.append(f"{name}: gRPC port {port.get('target')} is published")
    return problems


def healthcheck_problems(name: str, service: dict[str, Any]) -> list[str]:
    if name in ONE_SHOT:
        return []
    check = service.get("healthcheck") or {}
    if check.get("disable") or not check.get("test"):
        return [f"{name}: a long-running service without a healthcheck"]
    return []


def secret_default_problems(name: str, service: dict[str, Any]) -> list[str]:
    problems = []
    for key, value in (service.get("environment") or {}).items():
        for match in DEFAULTED.finditer(str(value or "")):
            secret = SECRET_NAME.search(match["name"]) or SECRET_NAME.search(key)
            if secret and match["default"]:
                problems.append(f"{name}: {key} falls back to a default secret")
    return problems


def network_problems(services: dict[str, Any]) -> list[str]:
    networks = {
        name: set(service.get("networks") or {"default": None})
        for name, service in services.items()
    }
    problems = []
    for server, allowed in ALLOWED_PEERS.items():
        if server not in networks:
            problems.append(f"{server}: missing from the Compose model")
            continue
        peers = {
            name
            for name, joined in networks.items()
            if name != server and joined & networks[server]
        }
        problems.extend(
            f"{intruder}: shares a network with {server}'s gRPC port"
            for intruder in sorted(peers - allowed)
        )
    return problems


def problems(services: dict[str, Any]) -> list[str]:
    """Every broken rule of the model, service by service."""
    found: list[str] = []
    for name, service in sorted(services.items()):
        found += port_problems(name, service)
        found += healthcheck_problems(name, service)
        found += secret_default_problems(name, service)
    return found + network_problems(services)
