"""The interactive shell: top menu → category → launch, plus the help browser.

Every ``input`` call in the orchestrator lives here.
"""

from __future__ import annotations

from .execution import ScriptRunner
from .models import Category, ScriptInfo
from .registry import ScriptRegistry
from .rendering import MenuRenderer, platform_note, unknown_choice_message

_BACK_WORDS = ("b", "back")
_QUIT_WORDS = ("q", "quit", "exit")
_HELP_WORDS = ("h", "help")

#: Returned by ``_ask`` when the input stream ends. A distinct sentinel rather than an
#: empty string, because empty means "the user pressed Enter" and that is a real choice
#: here — it runs the default script.
_EOF = object()


def _ask(prompt: str) -> str | object:
    """Read one answer, or ``_EOF`` if the stream ended.

    Ctrl+Z on Windows and Ctrl+D elsewhere are ordinary ways to leave a menu, and they
    used to end the session with an ``EOFError`` traceback across the terminal.
    """
    try:
        return input(prompt).strip()
    except EOFError:
        print()
        return _EOF


class InteractiveShell:
    def __init__(
        self,
        registry: ScriptRegistry,
        renderer: MenuRenderer,
        runner: ScriptRunner,
    ) -> None:
        self._registry = registry
        self._renderer = renderer
        self._runner = runner

    def run(self) -> int:
        while True:
            self._renderer.print_top_menu()
            answer = _ask(self._renderer.TOP_PROMPT)
            if answer is _EOF:
                return 0
            raw = str(answer)
            lowered = raw.lower()

            if not raw:
                return self._launch(self._registry.default_script())
            if lowered in _QUIT_WORDS:
                return 0
            if lowered in _HELP_WORDS:
                self._run_help_browser()
                continue

            script = self._registry.find_script(raw)
            if script is not None:
                return self._launch(script)

            categories = self._registry.categories
            category = (
                categories[int(raw) - 1]
                if raw.isdigit() and 1 <= int(raw) <= len(categories)
                else self._registry.find_category(raw)
            )
            if category is not None:
                outcome = self._run_category(category)
                if outcome is not None:
                    return outcome
                continue

            print(unknown_choice_message(raw))

    def _launch(self, script: ScriptInfo) -> int:
        """Print the platform note, if any, before handing over.

        Deliberately not a refusal — see ``rendering.platform_note``.
        """
        note = platform_note(script)
        if note:
            print(f"\n{note}")
        return self._runner.launch(script)

    def _run_help_browser(self) -> None:
        # scripts_by_category_order(), not registry.scripts: this has to match what
        # print_help_catalog numbered on screen, or a typed digit opens the wrong
        # manual.
        catalog_order = self._registry.scripts_by_category_order()
        while True:
            self._renderer.print_help_catalog()
            answer = _ask(self._renderer.HELP_PROMPT)
            if answer is _EOF:
                return
            raw = str(answer)
            lowered = raw.lower()

            if not raw or lowered in _BACK_WORDS:
                return

            script: ScriptInfo | None = None
            if raw.isdigit():
                index = int(raw)
                if 1 <= index <= len(catalog_order):
                    script = catalog_order[index - 1]
            if script is None:
                script = self._registry.find_script(raw)

            if script is None:
                print(unknown_choice_message(raw))
                continue
            self._renderer.print_manual(script)

    def _run_category(self, category: Category) -> int | None:
        """Returns an exit code once something ran or the user quit, or ``None`` to
        go back to the top menu."""
        scripts = self._registry.scripts_in(category.key)
        while True:
            self._renderer.print_category_menu(category, scripts)
            answer = _ask(self._renderer.CATEGORY_PROMPT)
            if answer is _EOF:
                return 0
            raw = str(answer)
            lowered = raw.lower()

            if not raw or lowered in _BACK_WORDS:
                return None
            if lowered in _QUIT_WORDS:
                return 0
            if lowered in _HELP_WORDS:
                for entry in scripts:
                    self._renderer.print_manual(entry)
                continue

            if raw.isdigit():
                index = int(raw)
                if 1 <= index <= len(scripts):
                    return self._launch(scripts[index - 1])
                print(unknown_choice_message(raw))
                continue

            script = self._registry.find_script(raw)
            if script is not None:
                return self._launch(script)

            print(unknown_choice_message(raw))
