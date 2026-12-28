"""What the demo script decides on its own: its clock, its audit lines and the log scan.

The gateway client's replies are tested with it: _toolkit/tests/test_gateway.py.

Run with:  python -m unittest discover -s scripts -t .
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit.gateway import Reply
from scripts.demo import cli as demo_module
from scripts.demo.cli import (
    Demo,
    audit_line,
    clock,
    error_lines,
    power_mw,
    severities,
    silent_services,
)


class ClockTest(unittest.TestCase):
    def test_elapsed_time_reads_like_a_demo_script(self) -> None:
        self.assertEqual(clock(0), "0:00")
        self.assertEqual(clock(9.7), "0:09")
        self.assertEqual(clock(140), "2:20")
        self.assertEqual(clock(3601), "60:01")


class AuditLineTest(unittest.TestCase):
    def test_a_row_names_the_moment_to_the_second_the_user_and_the_outcome(
        self,
    ) -> None:
        line = audit_line(
            {
                "timestamp_ms": 1_789_840_051_080,
                "username": "operator",
                "method": "POST",
                "endpoint": "/api/v1/commands/load",
                "outcome": "accepted",
            }
        )
        self.assertIn("2026-09-19T17:47:31+00:00", line)
        self.assertIn("operator", line)
        self.assertIn("POST /api/v1/commands/load → accepted", line)

    def test_a_row_without_an_outcome_falls_back_to_the_status(self) -> None:
        line = audit_line({"timestamp_ms": 0, "response_status": 403})
        self.assertIn("1970-01-01T00:00:00+00:00", line)
        self.assertIn("403", line)


class SignInTest(unittest.TestCase):
    def test_a_refused_account_ends_the_demo_with_the_reason(self) -> None:
        refused = Reply(401, {"detail": "Invalid credentials"})
        with mock.patch.object(demo_module, "_sign_in", return_value=(None, refused)):
            with self.assertRaisesRegex(RuntimeError, "operator.*Invalid credentials"):
                demo_module.sign_in("http://localhost:8080", "operator", "wrong")


class PlantReadingTest(unittest.TestCase):
    def test_power_is_read_in_megawatts_and_survives_a_missing_field(self) -> None:
        self.assertAlmostEqual(power_mw({"turbine": {"electrical_power_w": 250_400_000.0}}), 250.4)
        self.assertNotEqual(power_mw({"turbine": {}}), power_mw({"turbine": {}}))

    def test_severities_are_collected_from_the_open_alarms(self) -> None:
        self.assertEqual(
            severities([{"severity": "warning"}, {"severity": "critical"}]),
            {"warning", "critical"},
        )
        self.assertEqual(severities([]), set())


class ErrorLinesTest(unittest.TestCase):
    def _write(self, directory: Path, name: str, records: list[dict[str, object]]) -> None:
        text = "\n".join(json.dumps(record) for record in records)
        (directory / name).write_text(text + "\n", encoding="utf-8")

    def test_only_errors_written_during_the_demo_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            logs = Path(temp)
            self._write(
                logs,
                "plc-controller.log",
                [
                    {
                        "timestamp": "2026-09-20T03:00:00Z",
                        "level": "error",
                        "event": "old",
                    },
                    {
                        "timestamp": "2026-09-20T04:10:00Z",
                        "level": "warning",
                        "event": "EMERGENCY STOP triggered",
                    },
                    {
                        "timestamp": "2026-09-20T04:11:00Z",
                        "level": "error",
                        "event": "queue full",
                    },
                ],
            )
            self._write(
                logs,
                "historian.log",
                [
                    {
                        "timestamp": "2026-09-20T04:12:00Z",
                        "level": "critical",
                        "event": "lost",
                    }
                ],
            )
            (logs / "notes.txt").write_text("not a log", encoding="utf-8")

            found = error_lines(logs, "2026-09-20T04:00:00")

        self.assertEqual(
            [(service, record["event"]) for service, record in found],
            [("historian", "lost"), ("plc-controller", "queue full")],
        )

    def test_a_broken_line_and_an_empty_directory_are_tolerated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            logs = Path(temp)
            (logs / "api-gateway.log").write_text("{ not json\n[]\n", encoding="utf-8")
            self.assertEqual(error_lines(logs, "2026-09-20T00:00:00"), [])
            self.assertEqual(error_lines(logs / "missing", "2026-09-20T00:00:00"), [])

    def test_a_service_without_a_log_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            logs = Path(temp)
            (logs / "historian.log").write_text("{}\n", encoding="utf-8")
            (logs / "opcua-server.log").touch()
            names = ["historian", "opcua-server", "api-gateway"]
            self.assertEqual(silent_services(logs, names), ["opcua-server", "api-gateway"])


class DemoNarratorTest(unittest.TestCase):
    def test_a_failed_step_marks_the_run_and_keeps_its_reason(self) -> None:
        demo = Demo("http://localhost:8080")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            demo.step("the operator asks for 300 MW", True, "accepted by the PLC")
            demo.step("the unit comes back", False, "PLC estop")
        self.assertTrue(demo.failed)
        self.assertEqual([name for name, _ in demo.rows][1], "the unit comes back")
        self.assertIn("FAILED (PLC estop)", demo.rows[1][1])
        self.assertIn("the unit comes back", errors.getvalue())

    def test_waiting_ends_as_soon_as_the_plant_is_ready(self) -> None:
        demo = Demo("http://localhost:8080")
        readings = iter([200.0, 260.0, 301.0])
        with contextlib.redirect_stdout(io.StringIO()):
            passed = demo.wait_for(
                "the regulators bring the unit up",
                lambda: next(readings),
                lambda mw: mw >= 295.0,
                lambda mw: f"{mw:.1f} MW",
                timeout_s=30.0,
            )
        self.assertTrue(passed)
        self.assertFalse(demo.failed)

    def test_waiting_gives_up_and_says_what_it_last_saw(self) -> None:
        demo = Demo("http://localhost:8080")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            passed = demo.wait_for(
                "the interlock trips the unit",
                lambda: 250.0,
                lambda mw: mw > 400.0,
                lambda mw: f"{mw:.1f} MW",
                timeout_s=0.0,
            )
        self.assertFalse(passed)
        self.assertTrue(demo.failed)
        self.assertIn("250.0 MW", demo.rows[0][1])


class QuietFaultTest(unittest.TestCase):
    """The part of the diagnosis: optional, and honest about what the PLC saw."""

    FAULT = {"kind": "burner_fouling", "severity": 0.1}
    FOUND = {
        "available": True,
        "diagnosis": {
            "state": "suspected",
            "label": "burner_fouling",
            "title": "Burner fouling",
            "confidence": 0.97,
            "evidence": [{"text": "the unit burns more fuel than a healthy one at this load"}],
        },
    }

    def play(self, insights: dict[str, object], alarms: list[dict[str, str]]) -> tuple[Demo, list]:
        calls: list[tuple[str, str]] = []

        def gateway(base_url: str, method: str, path: str, **_: object) -> Reply:
            calls.append((method, path))
            if path == "/api/v1/insights":
                return Reply(200, insights)
            if path.startswith("/api/v1/alarms"):
                return Reply(200, alarms)
            return Reply(200, {"accepted": True})

        demo = Demo("http://gateway")
        with (
            mock.patch.object(demo_module, "call", side_effect=gateway),
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            demo_module.quiet_fault(demo, "operator", "engineer", self.FAULT, 0.0)
        self.printed = printed.getvalue()
        return demo, calls

    def test_it_is_found_named_and_repaired(self) -> None:
        demo, calls = self.play(self.FOUND, [])
        self.assertFalse(demo.failed)
        self.assertEqual([verdict for _, verdict in demo.rows], ["ok"] * 3)
        self.assertIn("Burner fouling, 97% sure: the unit burns more fuel", self.printed)
        self.assertEqual(calls[-1], ("DELETE", "/api/v1/simulation/faults"))

    def test_without_the_service_the_demo_goes_on(self) -> None:
        demo, calls = self.play({"available": False, "diagnosis": None}, [])
        self.assertFalse(demo.failed)
        self.assertEqual(demo.rows, [])
        self.assertEqual(calls, [("GET", "/api/v1/insights")])

    def test_another_name_is_not_accepted(self) -> None:
        wrong = {"available": True, "diagnosis": {"state": "healthy", "label": None}}
        demo, _ = self.play(wrong, [])
        self.assertTrue(demo.failed)
        self.assertIn("the watch says healthy", demo.rows[1][1])

    def test_an_alarm_of_the_plc_spoils_the_point(self) -> None:
        demo, _ = self.play(self.FOUND, [{"severity": "warning"}])
        self.assertTrue(demo.failed)


class ReleaseLatchTest(unittest.TestCase):
    """A unit left tripped by the last session is reset once the PLC sees it is safe."""

    def release(self, latched: list[bool], resets: list[bool]) -> tuple[bool, int]:
        states = iter(latched)
        answers = iter(resets)
        with (
            mock.patch.object(
                demo_module,
                "plc",
                side_effect=lambda *_: {"emergency_stop_active": next(states)},
            ),
            mock.patch.object(
                demo_module,
                "call",
                side_effect=lambda *_, **__: Reply(200, {"accepted": next(answers)}),
            ) as called,
            mock.patch.object(demo_module, "RESET_RETRY_S", 0.0),
        ):
            done = demo_module.release_latch("http://gateway", "t-1", patience_s=0.05)
        return done, called.call_count

    def test_an_open_latch_needs_no_reset(self) -> None:
        self.assertEqual(self.release([False], []), (True, 0))

    def test_a_reset_refused_before_the_next_scan_is_tried_again(self) -> None:
        self.assertEqual(self.release([True, True], [False, True]), (True, 2))

    def test_a_cause_that_stays_ends_the_wait(self) -> None:
        released, tries = self.release([True] * 10**6, [False] * 10**6)
        self.assertFalse(released)
        self.assertGreater(tries, 0)


class ArgumentTest(unittest.TestCase):
    def test_a_speed_of_zero_reaches_the_gateway_instead_of_the_default(self) -> None:
        # `0 or default` quietly ran the demo at 10x; the gateway is the one that
        # knows whether 0 is acceptable, and says so.
        with (
            mock.patch.object(demo_module, "load_env", return_value={}),
            mock.patch.object(
                demo_module, "play", return_value=Demo("http://localhost:8080")
            ) as played,
            mock.patch.object(demo_module, "sign_in", return_value="t-1"),
            mock.patch.object(demo_module, "restore"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            demo_module.main(["--speed", "0", "--keep-logs-unread"])
        self.assertEqual(played.call_args.args[3], 0.0)


if __name__ == "__main__":
    unittest.main()
