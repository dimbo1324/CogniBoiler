"""Advice only, in code: nothing in this package can reach a valve (invariants I2 and I7).

The broker's ACL lets the account read one topic and write two (`shared/runtime/tests`), and
no network of the Compose model connects it to the PLC (`stack check`). This test reads the
source, so a client for the PLC or the plant fails the gate before either of them is asked.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import insight
import pytest

PACKAGE = Path(insight.__file__).resolve().parent
SERVICES = PACKAGE.parents[2]
FORBIDDEN = frozenset(
    {
        "grpc",
        "cogniboiler_pb2_grpc",
        "ControlCommandMsg",
        "ApplyControlCommand",
        "SendCommand",
        "SetLoadDemand",
        "ResetEmergencyStop",
    }
)


def names_in(source: str) -> set[str]:
    """Imports, attributes and string constants: every way to name a remote call."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.update(node.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.update(node.module.split("."))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
    return names


def test_no_module_names_a_command() -> None:
    modules = sorted(PACKAGE.rglob("*.py"))
    assert len(modules) > 5
    for path in modules:
        assert names_in(path.read_text(encoding="utf-8")) & FORBIDDEN == set(), path.name


@pytest.mark.parametrize(
    "source",
    [
        "import grpc.aio",
        "from cogniboiler_pb2_grpc import PLCServiceStub",
        "await stub.SendCommand(message)",
        "getattr(stub, 'ApplyControlCommand')",
        "pb.ControlCommandMsg(fuel_valve=0.0)",
    ],
)
def test_the_scan_catches_every_way_of_naming_one(source: str) -> None:
    assert names_in(source) & FORBIDDEN


def test_no_service_depends_on_the_diagnosis() -> None:
    """The platform starts and passes its tests without it."""
    manifests = [p for p in SERVICES.glob("*/pyproject.toml") if p.parent.name != "insight"]
    assert len(manifests) >= 6
    for path in manifests:
        project = tomllib.loads(path.read_text(encoding="utf-8"))
        wanted = [*project["project"]["dependencies"]]
        for group in project.get("dependency-groups", {}).values():
            wanted += group
        assert not [name for name in wanted if str(name).startswith("insight")], path.parent.name
