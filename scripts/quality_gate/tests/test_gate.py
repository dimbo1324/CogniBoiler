"""Which steps the quality gate runs, full and --quick.

The gate is the one verification path CI runs, so its step lists are tested as data: a
section dropped from the JSON would otherwise disappear from CI without a sign.

Run with:  python -m unittest discover -s scripts -t .
"""

from __future__ import annotations

import itertools
import tomllib
import unittest
from typing import Any
from unittest import mock

from scripts._toolkit.config import load_config
from scripts.quality_gate import cli as gate

CONFIG = load_config(gate.SCRIPT_DIR, "steps.json")


def _labels(steps: list[dict[str, Any]]) -> list[str]:
    return [str(step["label"]) for step in steps]


def _find(steps: list[dict[str, Any]], *argv_part: str) -> dict[str, Any] | None:
    for step in steps:
        argv = list(step["argv"])
        if all(part in argv for part in argv_part):
            return step
    return None


class StepListTest(unittest.TestCase):
    def test_every_step_has_a_label_an_argv_and_is_required(self) -> None:
        for step in CONFIG["steps"]:
            with self.subTest(step=step.get("label")):
                self.assertIsInstance(step["label"], str)
                self.assertTrue(step["argv"])
                self.assertIs(step.get("required", True), True)

    def test_labels_are_unique(self) -> None:
        labels = _labels(CONFIG["steps"])
        self.assertEqual(len(labels), len(set(labels)))

    def test_the_environment_is_synchronised_before_anything_runs_beside_it(self) -> None:
        first = CONFIG["steps"][0]
        self.assertIn("sync", first["argv"])
        self.assertNotIn("group", first)

    def test_a_group_is_one_run_of_neighbours(self) -> None:
        groups = [step["group"] for step in CONFIG["steps"] if "group" in step]
        self.assertEqual(len([name for name, _ in itertools.groupby(groups)]), len(set(groups)))

    def test_the_full_gate_runs_every_kind_of_check(self) -> None:
        steps = CONFIG["steps"]
        for argv_part in (
            ("sync", "--locked"),
            ("scripts.format_code", "--check"),
            ("ruff", "check"),
            ("mypy",),
            ("scripts.check_test_names",),
            ("pytest",),
            ("scripts.generate_proto", "--check"),
            ("scripts.generate_openapi", "--check"),
            ("scripts.sync_agents", "--check"),
            ("unittest", "discover"),
        ):
            with self.subTest(argv_part=argv_part):
                self.assertIsNotNone(_find(steps, *argv_part))

    def test_the_quick_gate_skips_the_test_suites(self) -> None:
        with mock.patch.object(gate, "run_steps", return_value=0) as run_steps:
            gate.main(["--quick"])
        quick = run_steps.call_args.args[0]
        self.assertIsNone(_find(quick, "pytest"))
        for part in ("mypy", "scripts.format_code", "scripts.sync_agents"):
            self.assertIsNotNone(_find(quick, part), part)

    def test_the_scripts_tests_run_in_the_project_environment(self) -> None:
        step = _find(CONFIG["steps"], "unittest", "discover")
        assert step is not None
        self.assertEqual(step["argv"][:3], ["uv", "run", "--no-sync"])
        self.assertIn("error", step["argv"])


class CoverageFloorTest(unittest.TestCase):
    """Coverage was measured by nobody: the gate passed --no-cov, and the bare --cov in
    the root addopts turned any --cov=<pkg> into "measure everything"."""

    def setUp(self) -> None:
        step = _find(CONFIG["steps"], "pytest")
        assert step is not None
        self.argv: list[str] = list(step["argv"])
        pyproject = gate.repo_root() / "pyproject.toml"
        self.settings = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    def test_the_test_step_measures_coverage(self) -> None:
        self.assertNotIn("--no-cov", self.argv)
        self.assertIn("--cov", self.argv)

    def test_the_test_step_enforces_a_floor_of_at_least_95_percent(self) -> None:
        floors = [
            float(arg.split("=", 1)[1]) for arg in self.argv if arg.startswith("--cov-fail-under=")
        ]
        self.assertEqual(len(floors), 1, self.argv)
        self.assertGreaterEqual(floors[0], 95.0)

    def test_the_measured_code_is_every_service_and_shared_package(self) -> None:
        sources = self.settings["tool"]["coverage"]["run"]["source"]
        self.assertEqual(
            set(sources),
            {
                "physics_engine",
                "plc_controller",
                "api_gateway",
                "historian",
                "alert_manager",
                "opcua_server",
                "insight",
                "cogniboiler_observability",
                "cogniboiler_runtime",
            },
        )

    def test_an_explicit_cov_option_is_not_overridden_by_the_defaults(self) -> None:
        addopts = str(self.settings["tool"]["pytest"]["ini_options"].get("addopts", "")).split()
        self.assertNotIn("--cov", addopts)


class MainTest(unittest.TestCase):
    def _run(self, *argv: str) -> mock.Mock:
        with mock.patch.object(gate, "run_steps", return_value=0) as run_steps:
            self.assertEqual(gate.main(list(argv)), 0)
        return run_steps

    def _selected(self, run_steps: mock.Mock) -> set[str]:
        call = run_steps.call_args
        return set(_labels(call.args[0])) | {label for label, _ in call.kwargs["skipped"]}

    def test_the_full_gate_keeps_going_after_a_failure(self) -> None:
        run_steps = self._run()
        self.assertTrue(run_steps.call_args.kwargs["keep_going"])
        self.assertEqual(run_steps.call_args.kwargs["title"], "quality-gate (full)")
        self.assertEqual(self._selected(run_steps), set(_labels(CONFIG["steps"])))

    def test_quick_selects_the_quick_list(self) -> None:
        run_steps = self._run("--quick")
        self.assertEqual(run_steps.call_args.kwargs["title"], "quality-gate (quick)")
        quick = [step for step in CONFIG["steps"] if step.get("quick")]
        self.assertEqual(self._selected(run_steps), set(_labels(quick)))


if __name__ == "__main__":
    unittest.main()
