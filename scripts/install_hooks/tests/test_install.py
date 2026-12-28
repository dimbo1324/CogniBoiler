"""install-hooks points a clone at the committed hooks."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.install_hooks import cli as install_hooks


class InstallHooksTest(unittest.TestCase):
    def test_git_finds_the_committed_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
            (root / ".githooks").mkdir()
            (root / ".githooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch.object(install_hooks, "repo_root", return_value=root):
                self.assertEqual(install_hooks.main([]), 0)
            answer = subprocess.run(
                ["git", "config", "core.hooksPath"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertEqual(answer.stdout.strip(), ".githooks")

    def test_outside_a_repository_it_says_so(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            mock.patch.object(install_hooks, "repo_root", return_value=Path(temp)),
        ):
            self.assertEqual(install_hooks.main([]), 1)


if __name__ == "__main__":
    unittest.main()
