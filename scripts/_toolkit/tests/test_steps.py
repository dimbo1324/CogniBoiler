"""Tests for the shared step runner's honesty about what it did and did not run."""

from __future__ import annotations

import contextlib
import io
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit import steps
from scripts._toolkit.processes import CommandResult

_HERE = Path(__file__).resolve().parent


@contextlib.contextmanager
def _fake_runs(results: dict[str, int]):
    """Make every step return a canned exit code, keyed by its first argv token."""

    def run(argv: list[str], _root: Path) -> CommandResult:
        return CommandResult(argv=argv, returncode=results.get(argv[0], 0))

    def run_captured(argv: list[str], root: Path) -> tuple[CommandResult, str]:
        return run(argv, root), f"output of {argv[0]}\n"

    with (
        mock.patch.object(steps, "run", run),
        mock.patch.object(steps, "run_captured", run_captured),
    ):
        yield


def _run(step_list: list[dict], results: dict[str, int]) -> tuple[int, str]:
    """Run the steps with both streams captured.

    stderr is captured too, not just stdout: `console.fail` writes there on purpose, and
    an expected failure printing across the test run reads like a broken suite.
    """
    buffer = io.StringIO()
    with (
        _fake_runs(results),
        contextlib.redirect_stdout(buffer),
        contextlib.redirect_stderr(buffer),
    ):
        code = steps.run_steps(step_list, _HERE, title="test")
    return code, buffer.getvalue()


class RunStepsTest(unittest.TestCase):
    def test_every_step_passing_is_a_zero_exit(self) -> None:
        code, output = _run([{"label": "one", "argv": ["a"]}, {"label": "two", "argv": ["b"]}], {})
        self.assertEqual(code, 0)
        self.assertIn("one", output)

    def test_a_required_failure_stops_the_run(self) -> None:
        code, _ = _run([{"label": "one", "argv": ["a"]}, {"label": "two", "argv": ["b"]}], {"a": 3})
        self.assertEqual(code, 1)

    def test_the_steps_that_never_ran_are_named_in_the_summary(self) -> None:
        # Omitting them made a failing summary shorter than the run was declared to be,
        # so a reader could not tell a skipped step from a deleted one.
        _code, output = _run(
            [
                {"label": "first", "argv": ["a"]},
                {"label": "second", "argv": ["b"]},
                {"label": "third", "argv": ["c"]},
            ],
            {"a": 3},
        )
        self.assertIn("second", output)
        self.assertIn("third", output)
        self.assertIn("not run", output)

    def test_an_optional_failure_does_not_stop_the_run(self) -> None:
        code, output = _run(
            [
                {"label": "optional", "argv": ["a"], "required": False},
                {"label": "after", "argv": ["b"]},
            ],
            {"a": 1},
        )
        self.assertEqual(code, 0)
        self.assertIn("after", output)

    def test_a_missing_required_tool_is_reported_as_missing_not_as_a_failure(
        self,
    ) -> None:
        _code, output = _run([{"label": "needs a tool", "argv": ["a"]}], {"a": steps.NOT_FOUND})
        self.assertIn("MISSING", output)

    def test_a_group_reports_every_step_with_its_own_output(self) -> None:
        code, output = _run(
            [
                {"label": "one", "argv": ["a"], "group": "g"},
                {"label": "two", "argv": ["b"], "group": "g"},
                {"label": "three", "argv": ["c"], "group": "g"},
                {"label": "later", "argv": ["d"]},
            ],
            {"b": 4},
        )
        self.assertEqual(code, 1)
        for name in ("a", "b", "c"):
            self.assertIn(f"output of {name}", output)
        summary = output[output.rindex("test\n") :]
        self.assertRegex(summary, r"one +ok")
        self.assertRegex(summary, r"two +FAILED \(4\)")
        self.assertRegex(summary, r"three +ok")
        self.assertRegex(summary, r"later +not run")

    def test_a_group_really_runs_side_by_side(self) -> None:
        nap = [sys.executable, "-c", "import time; time.sleep(1); print('rested')"]
        buffer = io.StringIO()
        started = time.perf_counter()
        with contextlib.redirect_stdout(buffer):
            code = steps.run_steps(
                [{"label": f"nap {n}", "argv": nap, "group": "naps"} for n in range(4)],
                _HERE,
                title="test",
            )
        self.assertEqual(code, 0)
        self.assertEqual(buffer.getvalue().count("rested\n"), 4)
        self.assertLess(time.perf_counter() - started, 3.5)

    def test_only_neighbours_share_a_group(self) -> None:
        entries = [{"label": n, "group": g} for n, g in (("a", "g"), ("b", "g"), ("c", None))]
        self.assertEqual([e["label"] for e in steps._next_batch(entries)], ["a", "b"])
        self.assertEqual([e["label"] for e in steps._next_batch(entries[2:])], ["c"])

    def test_a_duration_reads_like_one(self) -> None:
        self.assertEqual(steps.duration(0.4), "0 s")
        self.assertEqual(steps.duration(59.4), "59 s")
        self.assertEqual(steps.duration(125.2), "2 min 05 s")


if __name__ == "__main__":
    unittest.main()
