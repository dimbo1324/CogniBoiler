"""Every ``print`` the orchestrator does.

This module never reads input and ``interactive.py`` never formats a menu, so both
stay testable on their own.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .models import Category, ScriptInfo
from .registry import ScriptRegistry

_RULE = "=" * 78
_THIN = "-" * 78


def unknown_choice_message(choice: str) -> str:
    return f"Unknown choice: {choice!r}. Type 'h' for help or 'q' to quit."


def platform_note(script: ScriptInfo) -> str | None:
    """Warn when a script is not meant for this host, and return ``None`` otherwise.

    A warning rather than a refusal: the orchestrator runs everywhere by design, and
    the script itself is the only thing that knows precisely why it cannot proceed
    and what to do instead. Blocking here would replace a good message with a vague
    one.
    """
    if not script.platforms or sys.platform.startswith(script.platforms):
        return None
    supported = ", ".join(script.platforms)
    return f"NOTE: {script.title} targets {supported}; this host is {sys.platform}."


class MenuRenderer:
    TOP_PROMPT = "Category number, script name, or Enter for the default: "
    CATEGORY_PROMPT = "Script number or name ('b' back, 'q' quit): "
    HELP_PROMPT = "Entry number or script name ('b' back): "

    def __init__(self, registry: ScriptRegistry, root_dir: Path) -> None:
        self._registry = registry
        self._root_dir = root_dir

    # -- menus --------------------------------------------------------------

    def print_top_menu(self) -> None:
        default = self._registry.default_script()
        print(f"\n{_RULE}")
        print("CogniBoiler dev tools")
        print(_RULE)
        print(f"  {self._root_dir}")
        print(f"  python {sys.version.split()[0]} on {sys.platform}")
        print(_THIN)

        for index, category in enumerate(self._registry.categories, start=1):
            count = len(self._registry.scripts_in(category.key))
            print(f"  {index}. {category.title}  ({count})")
            print(f"       {category.blurb}")

        print(_THIN)
        print(f"  Enter — run the default: {default.title}")
        print("  h — help catalog     q — quit")
        print(_RULE)

    def print_category_menu(self, category: Category, scripts: list[ScriptInfo]) -> None:
        print(f"\n{_RULE}")
        print(category.title)
        print(_RULE)
        print(f"  {category.blurb}")
        print(_THIN)
        for index, script in enumerate(scripts, start=1):
            marks = []
            if script.destructive:
                marks.append("DELETES FILES")
            if platform_note(script):
                marks.append(sys.platform + "?")
            suffix = f"   [{', '.join(marks)}]" if marks else ""
            print(f"  {index}. {script.title}{suffix}")
            print(f"       {script.summary}")
        print(_THIN)
        print("  b — back     h — show manuals     q — quit")
        print(_RULE)

    # -- help ---------------------------------------------------------------

    def print_help_catalog(self) -> None:
        print(f"\n{_RULE}")
        print("Script catalog")
        print(_RULE)
        number = 0
        for category in self._registry.categories:
            scripts = self._registry.scripts_in(category.key)
            if not scripts:
                continue
            print(f"\n{category.title}")
            for script in scripts:
                number += 1
                print(f"  {number:>2}. {script.title}")
                print(f"      {script.summary}")
        print(f"\n{_THIN}")
        print("  Pick a number for the full manual. 'b' — back.")
        print(_RULE)

    def print_manual(self, script: ScriptInfo) -> None:
        category = self._registry.category_for(script)
        print(f"\n{_RULE}")
        print(script.title)
        print(_RULE)
        print(f"  Category:  {category.title}")
        print(f"  Module:    python -m {script.module}")
        print(f"  Files:     {script.package_dir}/")
        if script.platforms:
            print(f"  Platforms: {', '.join(script.platforms)}")
        if script.destructive:
            print("  WARNING:   deletes files — read its own --help before running")
        print(_THIN)
        print(f"  {script.description}")
        print(_THIN)
        print(f"  When to run: {script.cadence}")
        if script.examples:
            print(_THIN)
            print("  Examples:")
            for example in script.examples:
                print(f"    python dev_tools_scripts_runner.py {script.title} {example}")
        note = platform_note(script)
        if note:
            print(_THIN)
            print(f"  {note}")
        print(_RULE)
