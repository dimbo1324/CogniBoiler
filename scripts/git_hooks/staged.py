"""The staged files: what must never be committed, and the formatting of the rest."""

from __future__ import annotations

import fnmatch
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Any

from scripts._toolkit.console import fail, warn
from scripts._toolkit.processes import run

PRIVATE_KEY = re.compile(rb"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")
MERGE_MARKER = re.compile(rb"^(?:<{7}|>{7}) ", re.MULTILINE)
# Windows allows about 32,000 characters on a command line.
FILES_PER_COMMAND = 100


@dataclass(frozen=True)
class Change:
    """What the commit would record."""

    #: Staged content by path; deleted files are not here.
    blobs: Mapping[str, bytes]
    #: Paths git does not know yet.
    added: frozenset[str] = frozenset()
    #: Paths that also differ between the index and the working tree.
    partial: frozenset[str] = field(default_factory=frozenset)


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=root, input=stdin, capture_output=True, check=True
    ).stdout


def _names(raw: bytes) -> list[str]:
    return [name.decode("utf-8") for name in raw.split(b"\0") if name]


def read(root: Path) -> Change:
    status = _names(
        _git(root, "diff", "--cached", "--name-status", "--no-renames", "--diff-filter=ACM", "-z")
    )
    kinds = dict(zip(status[1::2], status[::2], strict=True))
    return Change(
        blobs=_blobs(root, kinds),
        added=frozenset(path for path, kind in kinds.items() if kind == "A"),
        partial=frozenset(_names(_git(root, "diff", "--name-only", "-z"))),
    )


def _blobs(root: Path, paths: Iterable[str]) -> dict[str, bytes]:
    """The staged content of every path, from one git process."""
    wanted = list(paths)
    if not wanted:
        return {}
    request = "".join(f":{path}\n" for path in wanted).encode("utf-8")
    answer = _git(root, "cat-file", "--batch", stdin=request)
    blobs: dict[str, bytes] = {}
    position = 0
    for path in wanted:
        end = answer.index(b"\n", position)
        size = int(answer[position:end].split()[-1])
        blobs[path] = answer[end + 1 : end + 1 + size]
        position = end + 1 + size + 1
    return blobs


def problems(change: Change, config: Mapping[str, Any]) -> list[str]:
    """Every reason not to record this change."""
    limit_kib = int(config["max_new_file_kib"])
    found: list[str] = []
    for path, blob in change.blobs.items():
        if (
            path in change.added
            and len(blob) > limit_kib * 1024
            and not _any(path, config, "large")
        ):
            found.append(f"{path} is {len(blob) // 1024} KiB; a new file stays under {limit_kib}")
        if PRIVATE_KEY.search(blob) and not _any(path, config, "names_key_headers"):
            found.append(f"{path} holds a private key; keys live only in .env and certs/")
        if MERGE_MARKER.search(blob) and b"\0" not in blob:
            found.append(f"{path} still has a merge conflict marker")
    return found


def _any(path: str, config: Mapping[str, Any], key: str) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in config.get(key, ()))


def format_files(root: Path, change: Change, config: Mapping[str, Any]) -> int:
    """Format the staged files in place and stage the result.

    A file staged only in part is left alone and named: formatting the working copy and
    staging it again would pull the other half into the commit.
    """
    for formatter in config["formatters"]:
        files = [path for path in change.blobs if _handles(formatter, path)]
        partial = [path for path in files if path in change.partial]
        for path in partial:
            warn(f"{path} is staged in part, so it is not formatted")
        files = [path for path in files if path not in change.partial]
        if not files:
            continue
        needs = formatter.get("needs")
        if needs and not (root / needs).exists():
            warn(f"{formatter['label']}: {len(files)} files not formatted, no {needs}")
            continue
        if not _format(root, formatter, files):
            return 1
    return 0


def _handles(formatter: Mapping[str, Any], path: str) -> bool:
    under = str(formatter.get("under", ""))
    if not path.startswith(under) or path.startswith(tuple(formatter.get("not_under", ()))):
        return False
    return path.endswith(tuple(formatter["suffixes"]))


def _program(root: Path, name: str) -> str:
    """The interpreter of this process, or a tool named from the repository root."""
    return sys.executable if name == "python" else str(root / name)


def _format(root: Path, formatter: Mapping[str, Any], files: list[str]) -> bool:
    under = str(formatter.get("under", ""))
    for chunk in batched(files, FILES_PER_COMMAND, strict=False):
        for command in formatter["commands"]:
            inside = [path.removeprefix(under) for path in chunk]
            argv = [_program(root, str(command[0])), *map(str, command[1:]), *inside]
            if not run(argv, root / under, echo=False).ok:
                fail(f"{formatter['label']} could not format the staged files")
                return False
        _git(root, "add", "--", *chunk)
    return True
