"""train-diagnosis hands over to the training package, options and exit code included."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from scripts._toolkit.config import repo_root
from scripts._toolkit.processes import NOT_FOUND
from scripts.train_diagnosis import cli


class TrainDiagnosisTest(unittest.TestCase):
    def run_with(self, returncode: int, *argv: str) -> tuple[int, list[str]]:
        with mock.patch.object(
            cli, "run", return_value=SimpleNamespace(returncode=returncode)
        ) as run:
            code = cli.main(list(argv))
        return code, run.call_args.args[0]

    def test_the_options_reach_the_training(self) -> None:
        code, command = self.run_with(0, "--reuse", "--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual(command[-4:], ["-m", "ml.diagnosis", "--reuse", "--dry-run"])

    def test_a_failed_training_fails_the_script(self) -> None:
        self.assertEqual(self.run_with(3)[0], 3)

    def test_a_missing_uv_is_said_in_words(self) -> None:
        with mock.patch.object(cli, "fail") as fail:
            self.assertEqual(self.run_with(NOT_FOUND)[0], 1)
        self.assertIn("uv", fail.call_args.args[0])

    def test_the_package_it_names_is_there(self) -> None:
        self.assertTrue((repo_root() / "ml" / "diagnosis" / "__main__.py").is_file())
