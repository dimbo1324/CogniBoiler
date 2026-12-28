"""What the pre-commit hook refuses, formats and leaves alone."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts._toolkit.config import load_config
from scripts.git_hooks import staged
from scripts.git_hooks.cli import SCRIPT_DIR

CONFIG = load_config(SCRIPT_DIR, "hooks.json")
KEY = b"-----BEGIN RSA PRIVATE KEY-----\nMIIE\n"
UGLY = "import sys\nimport os\nx = {  'a':1 }\nprint(os, sys, x)\n"


class ProblemsTest(unittest.TestCase):
    def problems(self, path: str, blob: bytes, added: bool = True) -> list[str]:
        change = staged.Change({path: blob}, added=frozenset([path] if added else []))
        return staged.problems(change, CONFIG)

    def test_a_private_key_is_refused_wherever_it_is(self) -> None:
        self.assertIn("private key", self.problems("docs/note.md", b"text\n" + KEY)[0])
        self.assertIn("private key", self.problems("a.pem", KEY.replace(b"RSA ", b""), False)[0])

    def test_a_test_that_only_names_the_header_is_let_through(self) -> None:
        self.assertEqual(self.problems("apps/opcua-server/tests/test_security.py", KEY), [])

    def test_a_merge_marker_is_refused(self) -> None:
        blob = b"a\n<<<<<<< HEAD\nb\n=======\nc\n>>>>>>> other\n"
        self.assertIn("merge conflict", self.problems("a.py", blob, added=False)[0])
        self.assertEqual(self.problems("a.md", b"Heading\n=======\n"), [])

    def test_only_a_new_file_is_held_to_the_size_limit(self) -> None:
        big = b"x" * 600 * 1024
        self.assertIn("600 KiB", self.problems("docs/film.gif", big)[0])
        self.assertEqual(self.problems("docs/film.gif", big, added=False), [])
        self.assertEqual(self.problems("uv.lock", big), [])


class FormattingTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "--quiet")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, encoding="utf-8", check=True
        )
        return done.stdout

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    def format(self) -> int:
        return staged.format_files(self.root, staged.read(self.root), CONFIG)

    def test_the_index_is_read_with_its_content_and_kinds(self) -> None:
        self.write("a.txt", "one\n")
        self.write("\u0438\u043c\u044f with a space.txt", "\u0434\u0432\u0430\n")
        self.git("add", ".")
        change = staged.read(self.root)
        self.assertEqual(change.blobs["a.txt"], b"one\n")
        self.assertEqual(
            change.blobs["\u0438\u043c\u044f with a space.txt"], "\u0434\u0432\u0430\n".encode()
        )
        self.assertEqual(change.added, {"a.txt", "\u0438\u043c\u044f with a space.txt"})
        self.assertEqual(change.partial, frozenset())

    def test_a_staged_python_file_is_formatted_and_staged_again(self) -> None:
        self.write("a.py", UGLY)
        self.git("add", "a.py")
        self.assertEqual(self.format(), 0)
        self.assertEqual(
            self.git("show", ":a.py"),
            'import os\nimport sys\n\nx = {"a": 1}\nprint(os, sys, x)\n',
        )

    def test_a_file_staged_in_part_is_left_alone(self) -> None:
        self.write("a.py", UGLY)
        self.git("add", "a.py")
        self.write("a.py", UGLY + "y = 2\n")
        self.assertEqual(self.format(), 0)
        self.assertEqual(self.git("show", ":a.py"), UGLY)
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), UGLY + "y = 2\n")

    def test_generated_code_is_not_formatted(self) -> None:
        self.write("shared/generated/a_pb2.py", UGLY)
        self.git("add", ".")
        self.assertEqual(self.format(), 0)
        self.assertEqual(self.git("show", ":shared/generated/a_pb2.py"), UGLY)

    def test_without_the_node_tools_a_document_is_committed_as_it_is(self) -> None:
        self.write("a.md", "* item\n")
        self.git("add", "a.md")
        self.assertEqual(self.format(), 0)
        self.assertEqual(self.git("show", ":a.md"), "* item\n")


if __name__ == "__main__":
    unittest.main()
