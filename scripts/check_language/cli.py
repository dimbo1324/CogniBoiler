"""Fail when a tracked file holds a letter of another alphabet.

The project is written in English: documents, comments, messages, test data. A sentence in
another Latin-script language is for a reviewer to notice; a letter of another alphabet is
for a machine, and this is it. A test that needs one spells it as an escape, "\\u0416", which
also says that the letter is the point.

Standard library only: it runs on the orchestrator's interpreter.
"""

from __future__ import annotations

import argparse
import unicodedata
from collections.abc import Iterator
from pathlib import Path

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail, ok
from scripts._toolkit.processes import capture_streams

SCRIPT_DIR = Path(__file__).resolve().parent
SHOWN = 20


def tracked_files(root: Path) -> list[str]:
    code, out, err = capture_streams(["git", "ls-files", "-z"], root)
    if code != 0:
        raise RuntimeError(f"git ls-files failed: {err.strip()}")
    return [name for name in out.split("\0") if name]


def is_foreign(letter: str, alphabets: tuple[str, ...]) -> bool:
    if letter.isascii() or not letter.isalpha():
        return False
    return not unicodedata.name(letter, "").startswith(alphabets)


def foreign_lines(text: str, alphabets: tuple[str, ...]) -> Iterator[tuple[int, str]]:
    """The numbers of the lines that hold a foreign letter, with the letters themselves."""
    if text.isascii():
        return
    for number, line in enumerate(text.splitlines(), start=1):
        letters = "".join(dict.fromkeys(c for c in line if is_foreign(c, alphabets)))
        if letters:
            yield number, letters


def check(root: Path, files: list[str], alphabets: tuple[str, ...]) -> list[str]:
    problems = []
    for name in files:
        try:
            text = (root / name).read_text(encoding="utf-8")
        except UnicodeDecodeError, FileNotFoundError, IsADirectoryError:
            # An image, or a file deleted but not committed yet.
            continue
        problems += [
            f"{name}:{number}: {letters}" for number, letters in foreign_lines(text, alphabets)
        ]
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="language", description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    root = repo_root()
    alphabets = tuple(load_config(SCRIPT_DIR, "language.json")["alphabets"])
    files = tracked_files(root)
    problems = check(root, files, alphabets)
    if problems:
        for line in problems[:SHOWN]:
            print(f"  {line}")
        fail(f"{len(problems)} line(s) with letters of another alphabet; the project is in English")
        return 1
    ok(f"{len(files)} tracked files, English letters only")
    return 0
