"""The language check: what counts as a foreign letter, and what never does."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts._toolkit.config import load_config
from scripts.check_language.cli import SCRIPT_DIR, check, foreign_lines

ALPHABETS = tuple(load_config(SCRIPT_DIR, "language.json")["alphabets"])
CYRILLIC = "\u0434\u0430"
ARABIC = "\u0646\u0639\u0645"
CHINESE = "\u662f"


class ForeignLinesTest(unittest.TestCase):
    def found(self, text: str) -> list[tuple[int, str]]:
        return list(foreign_lines(text, ALPHABETS))

    def test_a_letter_of_another_alphabet_is_found_with_its_line(self) -> None:
        self.assertEqual(self.found(f"yes\n# {CYRILLIC}\n"), [(2, CYRILLIC)])
        self.assertEqual(self.found(ARABIC), [(1, ARABIC)])
        self.assertEqual(self.found(CHINESE), [(1, CHINESE)])

    def test_a_repeated_letter_is_named_once(self) -> None:
        self.assertEqual(self.found(CYRILLIC * 5), [(1, CYRILLIC)])

    def test_signs_units_and_the_symbols_of_physics_pass(self) -> None:
        self.assertEqual(self.found("540 °C ± 1σ → ΔT, CO₂, m³, 2 µm, η = 0.37 — naïve, café"), [])


class CheckTest(unittest.TestCase):
    def test_every_file_is_read_and_a_picture_is_no_text(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "good.md").write_text("fine\n", encoding="utf-8")
            (root / "bad.py").write_text(f"x = 1  # {CYRILLIC}\n", encoding="utf-8")
            (root / "picture.png").write_bytes(b"\x89PNG\xff\xfe")
            files = ["good.md", "bad.py", "picture.png", "deleted.txt"]
            self.assertEqual(check(root, files, ALPHABETS), [f"bad.py:1: {CYRILLIC}"])
