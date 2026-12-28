"""What a push may do to ``main``, on real repositories in a temporary directory."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit.ci_record import record_path
from scripts.git_hooks import cli as git_hooks
from scripts.git_hooks import pushes

ZERO = "0" * 40


class PushTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "--quiet", "--initial-branch", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.first = self.commit("first")
        self.second = self.commit("second")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def commit(self, text: str) -> str:
        (self.root / "file.txt").write_text(text, encoding="utf-8")
        self.git("add", "file.txt")
        self.git("commit", "--quiet", "--message", text)
        return self.git("rev-parse", "HEAD")

    def record(self, commit: str, text: str) -> None:
        path = record_path(self.root, commit)
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def problem(self, commit: str, known: str, target: str = pushes.MAIN) -> str:
        return pushes.problem(self.root, pushes.Update(commit, target, known)) or ""

    def test_a_tested_commit_on_top_of_the_server_may_go(self) -> None:
        self.record(self.second, json.dumps({"passed": True}))
        self.assertEqual(self.problem(self.second, self.first), "")
        self.assertEqual(self.problem(self.second, ZERO), "")

    def test_an_untested_or_failed_commit_may_not(self) -> None:
        self.assertIn("has not been through CI", self.problem(self.second, self.first))
        self.record(self.second, json.dumps({"passed": False}))
        self.assertIn("CI failed", self.problem(self.second, self.first))
        self.record(self.second, "not json")
        self.assertIn("cannot be read", self.problem(self.second, self.first))

    def test_main_is_neither_rewritten_nor_deleted(self) -> None:
        self.record(self.first, json.dumps({"passed": True}))
        self.assertIn("rewrite main", self.problem(self.first, self.second))
        self.assertIn("rewrite main", self.problem(self.first, "1" * 40))
        self.assertIn("never deleted", self.problem(ZERO, self.second))

    def test_other_branches_are_free(self) -> None:
        self.assertEqual(self.problem(self.first, self.second, "refs/heads/feat/tiles"), "")
        self.assertEqual(self.problem(ZERO, self.second, "refs/heads/feat/tiles"), "")

    def test_the_hook_reads_gits_lines_and_runs_the_quick_gate(self) -> None:
        line = f"refs/heads/feat/x {self.second} refs/heads/feat/x {ZERO}"
        with mock.patch.object(git_hooks, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(git_hooks.pre_push(self.root, [line, ""]), 0)
        self.assertIn("--quick", run.call_args.args[0])

    def test_a_refused_push_and_a_deleted_branch_run_no_gate(self) -> None:
        with mock.patch.object(git_hooks, "run") as run:
            refused = f"refs/heads/main {self.second} refs/heads/main {self.first}"
            self.assertEqual(git_hooks.pre_push(self.root, [refused]), 1)
            deleted = f"(delete) {ZERO} refs/heads/feat/x {self.second}"
            self.assertEqual(git_hooks.pre_push(self.root, [deleted]), 0)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
