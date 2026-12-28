"""Which commit subjects the hook lets through."""

from __future__ import annotations

import unittest

from scripts.git_hooks.message import problem


class MessageTest(unittest.TestCase):
    def test_a_subject_that_says_what_and_why_passes(self) -> None:
        for subject in (
            "fix: hold the valves when a reading is not finite",
            "feat(console): show the diagnosis next to the alarm",
            "refactor!: the PLC answers in SI units",
            "Merge branch 'main' into feat/tiles",
            'Revert "fix: hold the valves"',
            "fixup! fix: hold the valves",
        ):
            with self.subTest(subject):
                self.assertIsNone(problem(subject + "\n\nBody.\n"))

    def test_a_subject_without_a_known_type_or_a_meaning_is_refused(self) -> None:
        for subject in ("", "update", "Fix the valves", "feature: tiles", "fix: update", "fix:"):
            with self.subTest(subject):
                self.assertIsNotNone(problem(subject))

    def test_an_endless_subject_is_refused(self) -> None:
        self.assertIsNotNone(problem("fix: " + "a" * 100))

    def test_comment_lines_of_the_editor_are_not_the_subject(self) -> None:
        self.assertIsNone(problem("# Please enter a message\nfix: hold the valves\n"))


if __name__ == "__main__":
    unittest.main()
