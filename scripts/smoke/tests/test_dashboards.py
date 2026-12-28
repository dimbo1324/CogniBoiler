"""The dashboard check: what it sends, what it calls a failure, and the files themselves."""

from __future__ import annotations

import contextlib
import io
import json
import re
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from scripts._toolkit.config import load_config, repo_root
from scripts.smoke import __main__ as smoke
from scripts.smoke.dashboards import DashboardOutcome, dashboard_queries, judge

DASHBOARDS = repo_root() / "infrastructure" / "grafana" / "dashboards"
CONFIG = load_config(Path(__file__).resolve().parents[1], "smoke.json")

BOARD: dict[str, Any] = {
    "templating": {"list": [{"name": "bucket", "current": {"value": "sensors"}}]},
    "panels": [
        {"title": "a row", "type": "row"},
        {"title": "Pressure", "targets": [{"refId": "A", "query": 'x "${bucket}"'}]},
        {"title": "Steps", "targets": [{"refId": "A", "expr": "steps"}, {"expr": "s"}]},
    ],
}


def frames(*columns: list[float]) -> dict[str, Any]:
    return {"frames": [{"data": {"values": list(columns)}}]}


class DashboardQueriesTest(unittest.TestCase):
    def test_every_target_gets_its_own_name_and_the_variables(self) -> None:
        queries = dashboard_queries(BOARD)
        self.assertEqual([q.panel for q in queries], ["Pressure", "Steps", "Steps"])
        self.assertEqual([q.model["refId"] for q in queries], ["Q0", "Q1", "Q2"])
        self.assertEqual(queries[0].model["query"], 'x "sensors"')


class JudgeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.queries = dashboard_queries(BOARD)

    def answer(self, **results: Any) -> dict[str, Any]:
        full = {"Q0": frames([1.0], [2.0]), "Q1": frames([1.0]), "Q2": frames([1.0])}
        return {"results": full | results}

    def test_answers_with_data_pass(self) -> None:
        self.assertEqual(
            judge(self.queries, self.answer(), True), (True, "3 queries answered")
        )

    def test_an_error_names_its_panel(self) -> None:
        body = self.answer(Q0={"error": "undefined\n identifier e", "status": 400})
        passed, detail = judge(self.queries, body, False)
        self.assertFalse(passed)
        self.assertIn("1 of 3 queries failed", detail)
        self.assertIn("'Pressure': undefined identifier e", detail)

    def test_an_empty_answer_fails_only_where_telemetry_always_flows(self) -> None:
        for empty in ({"frames": []}, frames([], []), {"frames": [{"data": {}}]}):
            body = self.answer(Q1=empty)
            self.assertTrue(judge(self.queries, body, False)[0])
            passed, detail = judge(self.queries, body, True)
            self.assertFalse(passed)
            self.assertIn("'Steps': no data", detail)

    def test_a_missing_answer_fails(self) -> None:
        body = {"results": {"Q0": frames([1.0])}}
        self.assertIn("2 of 3", judge(self.queries, body, False)[1])


class SmokeMainTest(unittest.TestCase):
    def _main(self, *argv: str, outcomes: list[DashboardOutcome]) -> tuple[int, bool]:
        with (
            mock.patch.object(smoke, "load_env", return_value={}),
            mock.patch.object(smoke, "run_checks", return_value=smoke.Report()),
            mock.patch.object(smoke, "check_append_only", return_value=[]),
            mock.patch.object(
                smoke, "check_dashboards", return_value=outcomes
            ) as checked,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return smoke.main(list(argv)), checked.called

    def test_a_dashboard_with_a_broken_query_fails_the_smoke(self) -> None:
        good = DashboardOutcome("alarms.json", True, "7 queries answered")
        bad = DashboardOutcome("process.json", False, "1 of 14 queries failed")
        self.assertEqual(self._main(outcomes=[good]), (0, True))
        self.assertEqual(self._main(outcomes=[good, bad]), (1, True))

    def test_the_dashboards_can_be_left_out(self) -> None:
        self.assertEqual(self._main("--skip-dashboards", outcomes=[]), (0, False))


class ProvisionedDashboardsTest(unittest.TestCase):
    def test_flux_numbers_have_no_exponent(self) -> None:
        # Flux reads 1e-06 as an integer and an identifier, and the panel stays empty.
        for path in sorted(DASHBOARDS.glob("*.json")):
            board = json.loads(path.read_text(encoding="utf-8"))
            for query in dashboard_queries(board):
                flux = str(query.model.get("query", ""))
                with self.subTest(dashboard=path.name, panel=query.panel):
                    self.assertIsNone(re.search(r"\b\d+(\.\d+)?[eE][-+]?\d+", flux))

    def test_every_variable_is_filled_in(self) -> None:
        for path in sorted(DASHBOARDS.glob("*.json")):
            board = json.loads(path.read_text(encoding="utf-8"))
            for query in dashboard_queries(board):
                with self.subTest(dashboard=path.name, panel=query.panel):
                    self.assertNotIn("${", json.dumps(dict(query.model)))

    def test_the_configured_dashboards_exist(self) -> None:
        for name in CONFIG["dashboards_with_data"]:
            self.assertTrue((DASHBOARDS / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
