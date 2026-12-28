"""Check a running stack end to end through the API gateway.

Every check runs even after one fails, and each names the data path it proves. The only
write is a setpoint update with nominal values, which the PLC accepts idempotently.
Credentials are read from .env, the same file the stack was started with.

Then every query of every Grafana dashboard is run through Grafana (dashboards.py): a panel
with a broken query draws nothing and says so to nobody. ``--skip-dashboards`` leaves it out
when the stack runs without the ``observability`` profile.

The last step reads PostgreSQL directly, through docker compose: the gateway role must be
refused any rewrite of the audit log, and the append-only triggers must refuse even the
owner (audit_log.py; everything there is rolled back). ``--skip-database`` leaves it out
for a gateway that is not this machine's Compose stack.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail, heading, ok, summary
from scripts._toolkit.envfile import EnvFileError
from scripts._toolkit.gateway import (
    GatewayUnreachableError,
    call,
    dig,
    load_env,
    sign_in,
)
from scripts.smoke.audit_log import check_append_only
from scripts.smoke.dashboards import check_dashboards

SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class Report:
    rows: list[tuple[str, str]] = field(default_factory=list)
    failed: bool = False

    def record(self, name: str, passed: bool, detail: str) -> None:
        if passed:
            ok(f"{name} — {detail}")
            self.rows.append((name, "ok"))
            return
        fail(f"{name} — {detail}")
        self.rows.append((name, f"FAILED ({detail})"))
        self.failed = True


# Only this recent a point proves telemetry is flowing: a stalled pipeline (physics, MQTT,
# historian, InfluxDB) still has older points in the history's default 15-minute range.
FRESH_TELEMETRY_S = 30


def history_path(now_ms: int, fresh_s: float = FRESH_TELEMETRY_S) -> str:
    start_ms = now_ms - int(fresh_s * 1000)
    return f"/api/v1/history?measurement=boiler_sensors&start_ms={start_ms}&limit=5"


def wait_for_history(base_url: str, token: str, wait_s: float) -> tuple[bool, str]:
    deadline = time.monotonic() + wait_s
    while True:
        path = history_path(int(time.time() * 1000))
        reply = call(base_url, "GET", path, token=token)
        points = dig(reply.body, "points")
        if reply.status == 200 and isinstance(points, list) and points:
            return True, f"{len(points)} points from the last {FRESH_TELEMETRY_S} s"
        if time.monotonic() >= deadline:
            return False, (
                f"HTTP {reply.status}, no point from the last {FRESH_TELEMETRY_S} s "
                f"after waiting {wait_s:.0f} s"
            )
        time.sleep(3)


def login_all(
    base_url: str, users: dict[str, dict[str, str]], env: dict[str, str], report: Report
) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for role, user in users.items():
        password = env.get(user["password_env"], "")
        if not password:
            report.record(f"login as {role}", False, f"{user['password_env']} is empty")
            continue
        token, reply = sign_in(base_url, user["username"], password)
        report.record(
            f"login as {role}",
            reply.status == 200 and token is not None,
            f"HTTP {reply.status}",
        )
        if token is not None:
            tokens[role] = token
    return tokens


def run_checks(base_url: str, config: dict[str, Any], env: dict[str, str], wait_s: float) -> Report:
    report = Report()
    setpoints = config["nominal_setpoints"]

    health = call(base_url, "GET", "/health")
    report.record(
        "gateway health",
        health.status == 200 and dig(health.body, "status") == "running",
        f"HTTP {health.status}",
    )

    ready = call(base_url, "GET", "/ready")
    components = dig(ready.body, "components")
    down = (
        [c.get("name") for c in components if c.get("state") != "up"]
        if isinstance(components, list)
        else ["?"]
    )
    report.record(
        "gateway ready with every upstream",
        ready.status == 200 and dig(ready.body, "status") == "ready",
        f"HTTP {ready.status}, down: {', '.join(map(str, down)) or 'none'}",
    )

    tokens = login_all(base_url, config["users"], env, report)

    anonymous = call(base_url, "GET", "/api/v1/status")
    report.record(
        "status refuses an anonymous caller",
        anonymous.status == 401,
        f"HTTP {anonymous.status}",
    )

    operator = tokens.get("operator")
    if operator:
        status = call(base_url, "GET", "/api/v1/status", token=operator)
        pressure = dig(status.body, "boiler", "pressure_pa")
        report.record(
            "live state through physics-engine gRPC",
            status.status == 200 and isinstance(pressure, int | float) and pressure > 0,
            f"HTTP {status.status}, drum pressure {pressure} Pa",
        )
        denied = call(
            base_url,
            "POST",
            "/api/v1/commands/setpoint",
            token=operator,
            payload=setpoints,
        )
        report.record(
            "setpoints refuse the operator role",
            denied.status == 403,
            f"HTTP {denied.status}",
        )
        alarms = call(base_url, "GET", "/api/v1/alarms?limit=10", token=operator)
        report.record(
            "alarm events from PostgreSQL",
            alarms.status == 200 and isinstance(alarms.body, list),
            f"HTTP {alarms.status}",
        )
        insight = call(base_url, "GET", "/api/v1/insights", token=operator)
        watch = dig(insight.body, "diagnosis", "state")
        report.record(
            "early diagnosis watches the unit",
            dig(insight.body, "available") is True and watch is not None,
            f"HTTP {insight.status}, {watch or 'silent'}",
        )
        passed, detail = wait_for_history(base_url, operator, wait_s)
        report.record("telemetry history from InfluxDB", passed, detail)
        kpi = call(base_url, "GET", "/api/v1/kpi", token=operator)
        samples = dig(kpi.body, "samples")
        report.record(
            "KPIs from recorded plant status",
            kpi.status == 200 and isinstance(samples, int) and samples > 0,
            f"HTTP {kpi.status}, {samples} samples, "
            f"net efficiency {dig(kpi.body, 'net_efficiency')}",
        )

    engineer = tokens.get("engineer")
    if engineer:
        accepted = call(
            base_url,
            "POST",
            "/api/v1/commands/setpoint",
            token=engineer,
            payload=setpoints,
        )
        report.record(
            "setpoints accepted by plc-controller gRPC",
            accepted.status == 200 and dig(accepted.body, "accepted") is True,
            f"HTTP {accepted.status}, reason {dig(accepted.body, 'reason')!r}",
        )

    admin = tokens.get("admin")
    if admin:
        audit = call(base_url, "GET", "/api/v1/audit?endpoint=/auth/login&limit=20", token=admin)
        entries = dig(audit.body, "items")
        count = len(entries) if isinstance(entries, list) else 0
        report.record(
            "audit log records sign-ins",
            audit.status == 200 and count > 0,
            f"HTTP {audit.status}, {count} entries",
        )
    return report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="smoke",
        description="Check a running stack end to end through the API gateway.",
    )
    parser.add_argument("--base-url", help="gateway URL (default from config)")
    parser.add_argument("--grafana-url", help="Grafana URL (default from config)")
    parser.add_argument(
        "--history-wait-s",
        type=float,
        help="how long to wait for the first telemetry in InfluxDB",
    )
    parser.add_argument(
        "--skip-dashboards",
        action="store_true",
        help="do not run the queries of the Grafana dashboards "
        "(for a stack without the observability profile)",
    )
    parser.add_argument(
        "--skip-database",
        action="store_true",
        help="do not check the audit log on PostgreSQL through docker compose "
        "(for a gateway that is not this machine's Compose stack)",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config = load_config(SCRIPT_DIR, "smoke.json")
    if args.grafana_url:
        config["grafana_url"] = args.grafana_url
    base_url = str(args.base_url or config["base_url"]).rstrip("/")
    wait_s = float(
        args.history_wait_s if args.history_wait_s is not None else config["history_wait_s"]
    )

    try:
        env = load_env(root, str(config["env_file"]))
    except EnvFileError as error:
        fail(str(error))
        return 1

    heading(f"smoke — {base_url}")
    try:
        report = run_checks(base_url, config, env, wait_s)
    except GatewayUnreachableError as error:
        report = Report()
        report.record("gateway reachable", False, str(error))

    if args.skip_dashboards:
        report.rows.append(("Grafana dashboard queries", "skipped"))
    else:
        for board in check_dashboards(config, root, env):
            report.record(f"Grafana dashboard {board.name}", board.passed, board.detail)

    if args.skip_database:
        report.rows.append(("audit log append-only on PostgreSQL", "skipped"))
    else:
        for outcome in check_append_only(config, root):
            report.record(f"audit log append-only: {outcome.name}", outcome.passed, outcome.detail)

    summary("smoke", report.rows)
    return 1 if report.failed else 0
