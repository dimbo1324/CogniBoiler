"""What the orchestrator does with its argv.

Both were changed after review found them wrong, and both were verified by hand — in a
task whose own lesson was that unverified logic under `scripts/` reaches `main` green.
These are the tests that make the gate able to check them.

Run with:  python -m unittest discover -s scripts -t .
"""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.runner.main import CliApp

ROOT = Path(__file__).resolve().parents[2].parent


class RecordingRunner:
    """Stands in for `ScriptRunner` so dispatch can be asserted without launching a
    subprocess — the point is which script was chosen, not what it does."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def run(self, script, argv: list[str]) -> int:
        self.calls.append((script.title, list(argv)))
        return 0


class DispatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = CliApp(ROOT)
        self.runner = RecordingRunner()
        self.app.runner = self.runner

    def test_a_named_script_runs_with_its_own_arguments(self) -> None:
        self.assertEqual(self.app.main(["doctor", "--verbose"]), 0)
        self.assertEqual(self.runner.calls, [("doctor", ["--verbose"])])

    def test_an_alias_resolves_to_the_same_script(self) -> None:
        self.app.main(["gate"])
        self.assertEqual(self.runner.calls[0][0], "quality-gate")

    def test_leading_flags_reach_the_default_script(self) -> None:
        """`... --quick` without naming quality-gate is the reason this path exists."""
        self.assertEqual(self.app.main(["--quick"]), 0)
        self.assertEqual(self.runner.calls, [("quality-gate", ["--quick"])])

    def test_a_misspelled_script_name_is_an_error_not_the_default_script(self) -> None:
        """`gat` used to run the entire quality gate. A typo must not be
        indistinguishable from a deliberate choice."""
        self.assertEqual(self.app.main(["gat"]), 2)
        self.assertEqual(self.runner.calls, [])

    def test_list_and_help_do_not_launch_anything(self) -> None:
        for argv in (["list"], ["help"], ["--help"]):
            with self.subTest(argv=argv), redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(self.app.main(argv), 0)
                self.assertIn("quality-gate", captured.getvalue())
        self.assertEqual(self.runner.calls, [])

    def test_an_unknown_script_name_is_reported_on_stderr(self) -> None:
        with redirect_stderr(io.StringIO()) as captured:
            self.app.main(["gat"])
        self.assertIn("gat", captured.getvalue())


class HelpTest(unittest.TestCase):
    def ask(self, *names: str) -> tuple[int, str, str]:
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            code = CliApp(ROOT).main(["help", *names])
        return code, out.getvalue(), err.getvalue()

    def test_a_named_script_gets_its_manual(self) -> None:
        code, out, _ = self.ask("quality-gate")
        self.assertEqual(code, 0)
        self.assertIn("python -m scripts.quality_gate", out)
        self.assertIn("When to run:", out)

    def test_an_unknown_name_gets_the_catalog_and_an_error(self) -> None:
        code, out, err = self.ask("gat")
        self.assertEqual(code, 2)
        self.assertIn("Script catalog", out)
        self.assertIn("'gat'", err)


if __name__ == "__main__":
    unittest.main()
