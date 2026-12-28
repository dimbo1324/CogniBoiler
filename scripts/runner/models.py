"""Immutable value objects for the orchestrator.

Pure data: no I/O, no knowledge of where config comes from. ``ConfigLoader`` is the
only place that turns raw JSON into these.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

#: A script is launched as ``python -m <module>``, and the module must live under the
#: ``scripts`` package. Validating the shape here is what stops a hand-edited catalog
#: from pointing the launcher at an arbitrary importable module.
MODULE_PATTERN = re.compile(r"^scripts\.[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$")


@dataclass(frozen=True)
class Category:
    """A menu grouping. Scripts reference one by ``key``; the loader proves every
    reference resolves before the menu can render."""

    key: str
    title: str
    blurb: str


@dataclass(frozen=True)
class ScriptInfo:
    """One entry in the catalog.

    ``platforms`` is the set of ``sys.platform`` prefixes a script is *useful* on —
    empty means "anywhere". It never blocks a launch: the orchestrator is
    cross-platform on purpose, so it prints the mismatch and lets the script itself
    give the precise refusal, which is the only place that knows why.
    """

    title: str
    module: str
    category: str
    summary: str
    description: str
    cadence: str
    aliases: tuple[str, ...] = field(default_factory=tuple)
    examples: tuple[str, ...] = field(default_factory=tuple)
    platforms: tuple[str, ...] = field(default_factory=tuple)
    destructive: bool = False

    @property
    def identifiers(self) -> frozenset[str]:
        """Every string a user could type to pick this script — case-folded, since
        lookups normalise to lowercase before matching."""
        return frozenset({self.title.lower(), *(a.lower() for a in self.aliases)})

    @property
    def package_dir(self) -> Path:
        """Where this script's own files live, relative to the repository root."""
        return Path(*self.module.split("."))
