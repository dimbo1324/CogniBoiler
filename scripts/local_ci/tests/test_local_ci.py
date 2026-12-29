"""A CI run sees only the commit, stops where going on is pointless, and leaves a verdict."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from scripts._toolkit.ci_record import record_path
from scripts._toolkit.config import load_config, repo_root
from scripts.local_ci import cli as local_ci

CONFIG = load_config(local_ci.SCRIPT_DIR, "ci.json")


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class ConfigurationTest(unittest.TestCase):
    def test_the_stack_of_a_run_is_never_the_developers(self) -> None:
        self.assertEqual(CONFIG["stack_env"]["COMPOSE_PROJECT_NAME"], "cogniboiler-ci")
        started = [p for p in CONFIG["phases"] if "stack up" in json.dumps(p).replace('", "', " ")]
        self.assertTrue(started)
        for phase in started:
            self.assertTrue(phase["stack"], phase["name"])

    def test_the_run_needs_no_volume_wiped(self) -> None:
        self.assertNotIn("--volumes", json.dumps(CONFIG))
        override = (repo_root() / "docker-compose.ci.yml").read_text(encoding="utf-8")
        base = (repo_root() / "docker-compose.yml").read_text(encoding="utf-8")
        declared = re.findall(
            r"^  (\w+):$", base.split("\nvolumes:\n")[1].split("\n\n")[0], re.MULTILINE
        )
        self.assertTrue(declared)
        for volume in declared:
            self.assertIn(f"  {volume}: *in-memory", override)

    def test_its_ports_are_on_loopback_and_beside_the_usual_ones(self) -> None:
        override = (repo_root() / "docker-compose.ci.yml").read_text(encoding="utf-8")
        ports = re.findall(r'- "(.*)"', override)
        self.assertTrue(ports)
        for port in ports:
            self.assertRegex(port, r"^127\.0\.0\.1:1\d{4}:\d+$")


class RunTest(unittest.TestCase):
    """The whole script over a small real repository, with harmless steps."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "--quiet", "--initial-branch", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        (self.root / "committed.txt").write_text("yes", encoding="utf-8")
        self.git("add", "committed.txt")
        self.git("commit", "--quiet", "--message", "test: a commit")
        self.commit = self.git("rev-parse", "HEAD")
        (self.root / "forgotten.txt").write_text("never added", encoding="utf-8")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def config(self, *steps: str, stack: str = "pass") -> dict[str, Any]:
        """One phase of sources, one with a stack, and a teardown that leaves a trace."""
        return {
            "directory": ".ci",
            "env": {"CI": "true"},
            "stack_env": {"COMPOSE_PROJECT_NAME": "of-the-run"},
            "phases": [
                {
                    "name": "sources",
                    "keep_going": True,
                    "steps": [{"label": code[:30], "argv": python(code)} for code in steps],
                },
                {"name": "stack", "stack": True, "steps": [{"label": "up", "argv": python(stack)}]},
            ],
            "teardown": [
                {"label": "down", "argv": python("open('../../down.txt', 'w').write('down')")}
            ],
        }

    def run_ci(
        self, config: dict[str, Any], *argv: str, of_the_commit: dict[str, Any] | None = None
    ) -> tuple[int, str]:
        """`config` lies in this folder, and in the commit too unless it has another one."""

        def load(folder: Path, _: str) -> dict[str, Any]:
            if folder == local_ci.SCRIPT_DIR:
                return config
            self.assertTrue(folder.is_relative_to(self.root / ".ci"), folder)
            return of_the_commit or config

        buffer = io.StringIO()
        with (
            mock.patch.object(local_ci, "repo_root", return_value=self.root),
            mock.patch.object(local_ci, "load_config", side_effect=load),
            mock.patch.dict(os.environ),
            contextlib.redirect_stdout(buffer),
            contextlib.redirect_stderr(buffer),
        ):
            os.environ.pop("COMPOSE_PROJECT_NAME", None)
            code = local_ci.main(list(argv))
        return code, buffer.getvalue()

    def verdict(self) -> dict[str, Any] | None:
        path = record_path(self.root, self.commit)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def test_only_what_is_committed_is_checked(self) -> None:
        sees = "import os; assert sorted(os.listdir()) == ['.git', 'committed.txt']"
        code, output = self.run_ci(self.config(sees))
        self.assertEqual(code, 0, output)
        self.assertIn("uncommitted changes are not part of", output)

    def test_a_commit_is_held_to_its_own_list_of_checks(self) -> None:
        """Started from `main`, a run of a branch must not skip the check the branch adds."""
        here = self.config("raise SystemExit('the list of this folder')")
        code, output = self.run_ci(here, of_the_commit=self.config("pass"))
        self.assertEqual(code, 0, output)
        code, output = self.run_ci(self.config("pass"), of_the_commit=here)
        self.assertEqual(code, 1, output)

    def test_a_commit_without_a_list_is_refused(self) -> None:
        with (
            mock.patch.object(local_ci, "repo_root", return_value=self.root),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(local_ci.main([]), 1)
        self.assertIn("missing config file", errors.getvalue())

    def test_a_green_run_leaves_its_verdict_and_no_checkout(self) -> None:
        code, output = self.run_ci(self.config("pass"))
        self.assertEqual(code, 0, output)
        record = self.verdict()
        assert record is not None
        self.assertTrue(record["passed"])
        self.assertEqual(record["commit"], self.commit)
        self.assertRegex(record["finished_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")
        self.assertEqual(list((self.root / ".ci").iterdir()), [])
        self.assertTrue((self.root / "down.txt").exists())

    def test_a_failure_names_every_problem_of_its_phase_and_ends_the_run(self) -> None:
        code, output = self.run_ci(self.config("raise SystemExit(3)", "raise SystemExit(4)"))
        self.assertEqual(code, 1)
        for part in ("FAILED (3)", "FAILED (4)", "not run"):
            self.assertIn(part, output)
        record = self.verdict()
        assert record is not None
        self.assertFalse(record["passed"])
        self.assertTrue((self.root / ".ci" / self.commit[:12] / "committed.txt").exists())
        self.assertFalse((self.root / "down.txt").exists(), "no stack of the run to stop")

    def test_a_stack_that_failed_is_still_stopped(self) -> None:
        code, _ = self.run_ci(self.config("pass", stack="raise SystemExit(1)"))
        self.assertEqual(code, 1)
        self.assertTrue((self.root / "down.txt").exists())

    def test_the_stack_steps_get_a_project_of_their_own(self) -> None:
        own = "import os; assert os.environ['COMPOSE_PROJECT_NAME'] == 'of-the-run'"
        none = "import os; assert 'COMPOSE_PROJECT_NAME' not in os.environ"
        code, output = self.run_ci(self.config(none, stack=own))
        self.assertEqual(code, 0, output)

    def test_sources_alone_are_no_verdict(self) -> None:
        code, output = self.run_ci(self.config("pass"), "--no-stack")
        self.assertEqual(code, 0, output)
        self.assertIsNone(self.verdict())
        self.assertFalse((self.root / "down.txt").exists())

    def test_an_unknown_commit_is_refused(self) -> None:
        code, output = self.run_ci(self.config("pass"), "no-such-branch")
        self.assertEqual(code, 1)
        self.assertIn("rev-parse failed", output)

    def test_a_second_run_starts_from_a_fresh_checkout(self) -> None:
        self.run_ci(self.config("open('left.txt', 'w').close(); raise SystemExit(1)"))
        code, output = self.run_ci(self.config("import os; assert not os.path.exists('left.txt')"))
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
