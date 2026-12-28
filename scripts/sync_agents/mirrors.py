"""The Codex side of the assistants' workspaces, written from the Claude side.

An agent is one Markdown file with a small header in ``.claude/agents``; Codex wants the same
text as TOML. A skill is a folder both assistants read as it is. So ``.claude`` is edited and
``.codex`` is generated, and a file there without a source is stale.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .render import SyncError, normalize

COMMAND = "python dev_tools_scripts_runner.py sync-agents"


def split_header(text: str, name: str) -> tuple[dict[str, str], str]:
    """The ``key: value`` header between two ``---`` lines, and the text after it."""
    opening, header, body = (*normalize(text).split("---\n", 2), "", "")[:3]
    if opening.strip() or not header or not body:
        raise SyncError(f"{name} has no header between two --- lines")
    fields = dict(line.split(": ", 1) for line in header.strip().splitlines() if ": " in line)
    for key in ("name", "description"):
        if not fields.get(key):
            raise SyncError(f"{name} has no {key} in its header")
    return fields, body.strip()


def codex_agent(text: str, source: str) -> str:
    """One Claude agent as the TOML Codex reads. A JSON string is a valid TOML string."""
    fields, body = split_header(text, source)
    if "'''" in body:
        raise SyncError(f"{source} contains ''', which ends the TOML string it becomes")
    return (
        f"# GENERATED from {source} by `{COMMAND}`. Do not edit.\n"
        f"name = {json.dumps(fields['name'], ensure_ascii=False)}\n"
        f"description = {json.dumps(fields['description'], ensure_ascii=False)}\n"
        f"developer_instructions = '''\n{body}\n'''\n"
    )


def expected(root: Path, mirrors: Mapping[str, Mapping[str, str]]) -> dict[Path, str]:
    """Every generated file and its content."""
    files: dict[Path, str] = {}
    agents = mirrors["agents"]
    for path in sorted((root / agents["from"]).glob("*.md")):
        source = f"{agents['from']}/{path.name}"
        target = root / agents["to"] / f"{path.stem}.toml"
        files[target] = codex_agent(path.read_text(encoding="utf-8"), source)
    skills = mirrors["skills"]
    for path in sorted((root / skills["from"]).rglob("*")):
        if path.is_file():
            target = root / skills["to"] / path.relative_to(root / skills["from"])
            files[target] = normalize(path.read_text(encoding="utf-8"))
    if not files:
        raise SyncError("no agents and no skills found under .claude/")
    return files


def stale(
    root: Path, mirrors: Mapping[str, Mapping[str, str]], files: Mapping[Path, str]
) -> list[Path]:
    """Files on the generated side that no longer have a source."""
    present = (path for mirror in mirrors.values() for path in (root / mirror["to"]).rglob("*"))
    return sorted(path for path in present if path.is_file() and path not in files)


def differing(files: Mapping[Path, str]) -> list[Path]:
    """Generated files that are missing or say something else."""
    return [
        path
        for path, content in files.items()
        if not path.is_file() or normalize(path.read_text(encoding="utf-8")) != content
    ]


def write(files: Mapping[Path, str]) -> None:
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
