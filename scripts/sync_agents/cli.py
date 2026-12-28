"""Regenerate what the other assistants read from the one source Claude Code reads.

``AGENTS.md`` is assembled from the rule modules in ``.ai/``, and ``.codex/agents`` and
``.codex/skills`` are written from ``.claude/``. None of them is edited by hand. The quality
gate runs ``--check``, so a source changed without its generated side fails the build.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import display_path, fail, ok
from scripts.sync_agents import mirrors
from scripts.sync_agents.render import SyncError, collect_modules, render, size_kib

SCRIPT_DIR = Path(__file__).resolve().parent


def entry_point(root: Path, config: dict[str, Any]) -> str:
    """The text of ``AGENTS.md``, within the budget of what Codex reads."""
    content = render(collect_modules(root, config["groups"]), "\n".join(config["banner"]))
    size, limit = size_kib(content), float(config["size_limit_kib"])
    if size > limit:
        raise SyncError(
            f"assembled AGENTS.md is {size:.1f} KiB; the budget is {limit:.0f} KiB. "
            "Tighten a module, or mark a situational one with "
            "`<!-- tier: extended -->` and give it a `> **Essence.**` line."
        )
    return content


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="sync-agents",
        description="Regenerate AGENTS.md and .codex/ from their sources, or verify them.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when a generated file is out of date instead of rewriting it",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config = load_config(SCRIPT_DIR, "sync.json")
    try:
        text = entry_point(root, config)
        files = {
            root / str(config["target"]): text,
            **mirrors.expected(root, config["mirrors"]),
        }
    except SyncError as error:
        fail(str(error))
        return 1

    outdated = mirrors.differing(files)
    orphans = mirrors.stale(root, config["mirrors"], files)
    size = f"AGENTS.md is {size_kib(text):.1f} KiB of {config['size_limit_kib']:.0f}"
    if not outdated and not orphans:
        ok(f"{len(files)} generated files match their sources; {size}")
        return 0
    if args.check:
        names = ", ".join(display_path(path, root) for path in [*outdated, *orphans])
        fail(f"out of date: {names} — run: {mirrors.COMMAND}")
        return 1
    mirrors.write(files)
    for path in orphans:
        path.unlink()
    ok(f"{len(outdated)} files regenerated, {len(orphans)} removed; {size}")
    return 0
