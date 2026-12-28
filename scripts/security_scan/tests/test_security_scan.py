"""What each scanner may see, and which findings fail the run."""

from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit.config import load_config
from scripts.security_scan import cli as security_scan

CONFIG = load_config(security_scan.SCRIPT_DIR, "scanners.json")
ROOT = Path("/work/repo")
OURS = "cogniboiler/api-gateway:ci"
THEIRS = "grafana/grafana:13.4.1@sha256:abc"


class SourceScanTest(unittest.TestCase):
    def test_every_scanner_is_pinned_and_reads_the_repository_only(self) -> None:
        for scan in CONFIG["sources"]:
            with self.subTest(scan["label"]):
                self.assertRegex(scan["image"], r":v?\d.*@sha256:[0-9a-f]{64}$")
                argv = security_scan.source_step(scan, ROOT)["argv"]
                mounts = [argv[i + 1] for i, word in enumerate(argv) if word == "--volume"]
                self.assertEqual(mounts, [f"{ROOT}:/repo:ro"])
                self.assertNotIn("docker.sock", " ".join(argv))

    def test_only_the_advisory_scanner_gets_a_network(self) -> None:
        online = [
            scan["label"]
            for scan in CONFIG["sources"]
            if "none" not in security_scan.source_step(scan, ROOT)["argv"]
        ]
        self.assertEqual(online, ["vulnerable dependencies (osv-scanner)"])


class ImageScanTest(unittest.TestCase):
    def scan(self, verdicts: dict[str, bool]) -> tuple[int, str]:
        buffer = io.StringIO()
        with (
            mock.patch.object(security_scan, "images_of", return_value=list(verdicts)),
            mock.patch.object(
                security_scan,
                "scan_image",
                side_effect=lambda image, *_: (verdicts[image], "CVE-2026-1"),
            ),
            contextlib.redirect_stdout(buffer),
        ):
            code = security_scan.scan_images(security_scan.repo_root(), CONFIG)
        return code, buffer.getvalue()

    def test_a_finding_in_our_image_fails(self) -> None:
        code, output = self.scan({OURS: False, THEIRS: True})
        self.assertEqual(code, 1)
        self.assertIn("CVE-2026-1", output)

    def test_a_finding_in_a_third_party_image_is_only_reported(self) -> None:
        code, output = self.scan({OURS: True, THEIRS: False})
        self.assertEqual(code, 0)
        self.assertIn("report only", output)

    def test_our_image_reaches_the_scanner_as_a_file_and_theirs_from_the_registry(self) -> None:
        calls: list[list[str]] = []

        def capture(argv: list[str], *_: object, **__: object) -> tuple[int, str]:
            calls.append(argv)
            return 0, ""

        with mock.patch.object(security_scan, "capture", capture):
            security_scan.scan_image(OURS, CONFIG, ROOT)
            security_scan.scan_image(THEIRS, CONFIG, ROOT)
        self.assertEqual([call[1] for call in calls], ["save", "run", "run"])
        self.assertIn("--input", calls[1])
        self.assertIn("remote", calls[2])
        self.assertNotIn("docker.sock", " ".join(word for call in calls for word in call))

    def test_without_docker_the_scan_fails(self) -> None:
        with mock.patch.object(security_scan, "images_of", return_value=None):
            self.assertEqual(security_scan.scan_images(ROOT, CONFIG), 1)


if __name__ == "__main__":
    unittest.main()
