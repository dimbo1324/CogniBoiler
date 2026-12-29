"""Tests for tool resolution, timeouts, and raw output capture."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit import processes

_HERE = Path(__file__).resolve().parent


class FindToolTest(unittest.TestCase):
    def test_the_running_interpreter_is_found_by_absolute_path(self) -> None:
        self.assertIsNotNone(processes.find_tool(sys.executable))

    def test_a_tool_that_does_not_exist_is_none(self) -> None:
        self.assertIsNone(processes.find_tool("cogniboiler-no-such-tool-xyz"))

    def test_the_shim_suffixes_hold_no_unreachable_entry(self) -> None:
        # An empty entry was skipped by the loop that consumes this tuple, so it looked
        # like coverage of the bare-name case that it did not provide.
        self.assertTrue(all(suffix for suffix in processes._WINDOWS_SHIM_SUFFIXES))


class InPackageTest(unittest.TestCase):
    def test_pnpm_starts_inside_the_package_it_names(self) -> None:
        # Corepack reads the pnpm pin from the working directory: from the repository
        # root it ran another version, and every frontend step of the gate failed.
        root = Path("/repository")
        self.assertEqual(
            processes.in_package(["pnpm", "--dir", "apps/web", "run", "lint"], root),
            (["pnpm", "run", "lint"], root / "apps/web"),
        )

    def test_every_other_command_is_left_alone(self) -> None:
        root = Path("/repository")
        for argv in (["uv", "--dir", "x"], ["pnpm", "--version"], ["pnpm", "--dir"]):
            self.assertEqual(processes.in_package(argv, root), (argv, root))

    def test_a_command_runs_where_the_package_is(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(processes, "find_tool", return_value="/bin/pnpm"),
            mock.patch.object(processes.subprocess, "run") as started,
            contextlib.redirect_stdout(io.StringIO()) as said,
        ):
            started.return_value = mock.Mock(returncode=0, stdout=b"", stderr=b"")
            processes.run(["pnpm", "--dir", "web", "audit"], Path(folder))
            processes.capture_bytes(["pnpm", "--dir", "web", "audit"], Path(folder))
        for call in started.call_args_list:
            self.assertEqual(call.args[0], ["/bin/pnpm", "audit"])
            self.assertEqual(call.kwargs["cwd"], Path(folder) / "web")
        self.assertIn("$ pnpm --dir web audit", said.getvalue())


class CaptureTest(unittest.TestCase):
    def test_a_missing_tool_reports_not_found_rather_than_raising(self) -> None:
        code, out, err = processes.capture_bytes(["cogniboiler-no-such-tool-xyz"], _HERE)
        self.assertEqual(code, processes.NOT_FOUND)
        self.assertEqual((out, err), (b"", b""))

    def test_a_hung_tool_times_out_instead_of_blocking_forever(self) -> None:
        # The Windows Store's `python` stub is the real-world case: it resolves, opens a
        # shop window, and never answers. Before the timeout this hung `doctor`.
        code, _out, _err = processes.capture_bytes(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            _HERE,
            timeout=0.5,
        )
        self.assertEqual(code, processes.TIMED_OUT)

    def test_raw_bytes_are_returned_undecoded(self) -> None:
        # The deletion planner needs the exact bytes: a lossy decode would hand the
        # protection rules a name that is not the real one.
        code, out, _err = processes.capture_bytes(
            [sys.executable, "-c", r"import sys; sys.stdout.buffer.write(b'\xff\xfe')"],
            _HERE,
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, b"\xff\xfe")

    def test_a_variable_is_added_to_the_environment_not_put_in_its_place(self) -> None:
        shown = "import os; print(os.environ['ADDED'], 'PATH' in os.environ)"
        argv = [sys.executable, "-c", shown]
        code, out, _ = processes.capture_streams(argv, _HERE, env={"ADDED": "yes"})
        self.assertEqual((code, out.split()), (0, ["yes", "True"]))

    def test_text_capture_replaces_undecodable_bytes_instead_of_raising(self) -> None:
        code, out = processes.capture(
            [sys.executable, "-c", r"import sys; sys.stdout.buffer.write(b'ok\xff')"],
            _HERE,
        )
        self.assertEqual(code, 0)
        self.assertIn("ok", out)


class RunPipedTest(unittest.TestCase):
    def test_stdin_and_stdout_are_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source, sink = Path(temp) / "in.sql", Path(temp) / "out.sql"
            source.write_bytes(b"-- dump")
            echo = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
            with contextlib.redirect_stdout(io.StringIO()):
                result = processes.run_piped(
                    [sys.executable, "-c", echo], _HERE, stdin=source, stdout=sink
                )
            self.assertTrue(result.ok)
            self.assertEqual(sink.read_bytes(), b"-- dump")

    def test_a_failing_command_reports_its_exit_code(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            result = processes.run_piped([sys.executable, "-c", "raise SystemExit(3)"], _HERE)
        self.assertEqual(result.returncode, 3)

    def test_a_missing_tool_is_not_found_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sink = Path(temp) / "out.sql"
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                result = processes.run_piped(["cogniboiler-no-such-tool-xyz"], _HERE, stdout=sink)
            self.assertEqual(result.returncode, processes.NOT_FOUND)
            self.assertFalse(sink.exists())


if __name__ == "__main__":
    unittest.main()
