"""Run every query of the provisioned Grafana dashboards, the way a panel does.

Grafana draws a panel whose query fails as an empty panel, and nobody is told: five panels
stayed empty for weeks over a number Flux cannot read. Here each dashboard's queries go to
Grafana's own query endpoint with its data sources and variables, and an error, or no data
where telemetry always flows, fails the smoke check.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts._toolkit.gateway import GatewayUnreachableError, call, dig

QUERY_PATH = "/api/ds/query"
# What a panel some 800 px wide asks for over the last fifteen minutes.
TIME_FROM, TIME_TO = "now-15m", "now"
INTERVAL_MS = 2_000
MAX_DATA_POINTS = 450
QUERY_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class Query:
    """One target of one panel, with the dashboard's variables filled in."""

    panel: str
    model: Mapping[str, Any]


@dataclass(frozen=True)
class DashboardOutcome:
    name: str
    passed: bool
    detail: str


def dashboard_queries(dashboard: Mapping[str, Any]) -> list[Query]:
    """The queries of a dashboard file, in panel order, each with a refId of its own."""
    variables = {
        str(variable["name"]): str(dig(variable, "current", "value"))
        for variable in dig(dashboard, "templating", "list") or []
    }
    queries: list[Query] = []
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            model = json.loads(_filled(json.dumps(target), variables))
            model |= {
                "refId": f"Q{len(queries)}",
                "intervalMs": INTERVAL_MS,
                "maxDataPoints": MAX_DATA_POINTS,
            }
            queries.append(Query(str(panel["title"]), model))
    return queries


def _filled(text: str, variables: Mapping[str, str]) -> str:
    for name, value in variables.items():
        text = text.replace("${" + name + "}", value)
    return text


def judge(queries: Iterable[Query], body: Any, needs_data: bool) -> tuple[bool, str]:
    """Whether Grafana answered every query, and which panels it did not."""
    broken = []
    total = 0
    for query in queries:
        total += 1
        result = dig(body, "results", query.model["refId"])
        problem = _problem(result, needs_data)
        if problem:
            broken.append(f"{query.panel!r}: {problem}")
    if broken:
        return False, f"{len(broken)} of {total} queries failed; {'; '.join(broken)}"
    return True, f"{total} queries answered"


def _problem(result: Any, needs_data: bool) -> str:
    if not isinstance(result, dict):
        return "no answer"
    error = result.get("error")
    if error:
        return " ".join(str(error).split())[:160]
    if needs_data and not any(_rows(frame) for frame in result.get("frames") or []):
        return "no data"
    return ""


def _rows(frame: Any) -> int:
    columns = dig(frame, "data", "values")
    return max((len(column) for column in columns), default=0) if columns else 0


def check_dashboards(
    config: Mapping[str, Any], root: Path, env: Mapping[str, str]
) -> list[DashboardOutcome]:
    """One outcome per dashboard file."""
    url = str(config["grafana_url"]).rstrip("/")
    login = (env.get("GRAFANA_ADMIN_USER", ""), env.get("GRAFANA_ADMIN_PASSWORD", ""))
    outcomes = []
    for path in sorted((root / str(config["dashboards_dir"])).glob("*.json")):
        queries = dashboard_queries(json.loads(path.read_text(encoding="utf-8")))
        payload = {
            "from": TIME_FROM,
            "to": TIME_TO,
            "queries": [dict(query.model) for query in queries],
        }
        try:
            reply = call(
                url,
                "POST",
                QUERY_PATH,
                basic=login,
                payload=payload,
                timeout=QUERY_TIMEOUT_S,
            )
        except GatewayUnreachableError as error:
            return [DashboardOutcome("reachable", False, str(error))]
        if dig(reply.body, "results") is None:
            passed, detail = False, reply.refusal
        else:
            needs_data = path.name in config["dashboards_with_data"]
            passed, detail = judge(queries, reply.body, needs_data)
        outcomes.append(DashboardOutcome(path.name, passed, detail))
    return outcomes
