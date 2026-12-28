"""The shape of a commit subject: ``type: what and why``."""

from __future__ import annotations

import re

TYPES = ("feat", "fix", "refactor", "test", "chore", "docs", "ci", "perf", "security")
SUBJECT = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9-]+\))?!?: (?P<what>\S.*)$")
# Subjects git writes itself.
BY_GIT = ("Merge ", 'Revert "', "fixup! ", "squash! ")
SAYS_NOTHING = {"fix", "fixes", "update", "updates", "wip", "changes", "final", "misc"}
MAX_SUBJECT = 100


def problem(text: str) -> str | None:
    """What is wrong with a commit message, or None."""
    subject = next((line for line in text.splitlines() if not line.startswith("#")), "").rstrip()
    if subject.startswith(BY_GIT):
        return None
    match = SUBJECT.match(subject)
    if match is None:
        return f"the subject must be `type: what and why`, with one of the types {', '.join(TYPES)}"
    if match["what"].strip(" .!").casefold() in SAYS_NOTHING:
        return f"{match['what']!r} does not say what changed"
    if len(subject) > MAX_SUBJECT:
        return f"the subject is {len(subject)} characters long; keep it within {MAX_SUBJECT}"
    return None
