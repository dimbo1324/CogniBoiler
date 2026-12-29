"""The demo that needs no installation: record its incidents, look at it, check it, publish it.

The page is the console itself with recordings instead of a gateway (`apps/web/src/recorded`).

``record`` plays the incidents on a running stack and writes them into the repository, three to
five minutes each. ``serve`` builds the page and hands it out on this computer. ``check`` looks at
the built page in a browser, without a stack. ``publish`` builds it and commits it to the branch
GitHub Pages serves; it asks first, because what it pushes is public.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from scripts._toolkit.config import load_config, repo_root, resolve_inside
from scripts._toolkit.console import confirm, fail, heading, ok
from scripts._toolkit.processes import run
from scripts.recorded_demo.publish import PublishError, publish

SCRIPT_DIR = Path(__file__).resolve().parent


def pnpm(config: dict[str, Any], *args: str) -> list[str]:
    return ["pnpm", "--dir", str(config["web_dir"]), *args]


def record_command(config: dict[str, Any], stories: list[str]) -> list[str]:
    """Playwright's runner plays the stories; each is a test named after its incident."""
    only = ["--grep", "|".join(stories)] if stories else []
    return pnpm(
        config, "exec", "playwright", "test", "--config", str(config["recorder_config"]), *only
    )


def check_commands(config: dict[str, Any], install: bool) -> list[list[str]]:
    """The configuration builds the page and hands it out by itself."""
    browser = [pnpm(config, "exec", "playwright", "install", "chromium")] if install else []
    checks = pnpm(config, "exec", "playwright", "test", "--config", str(config["checks_config"]))
    return [*browser, checks]


def _run_all(root: Path, commands: list[list[str]], env: dict[str, str] | None = None) -> int:
    for command in commands:
        result = run(command, root, env=env)
        if not result.ok:
            return result.returncode
    return 0


def _publish(root: Path, config: dict[str, Any], assume_yes: bool) -> int:
    remote, branch = str(config["remote"]), str(config["branch"])
    if not confirm(
        f"Push the recorded demo to {remote}/{branch}? It is public there.", assume_yes=assume_yes
    ):
        return 1
    code = _run_all(root, [pnpm(config, "run", "build:recorded")])
    if code != 0:
        return code
    try:
        pushed = publish(root, resolve_inside(root, str(config["site_dir"])), remote, branch)
    except PublishError as error:
        fail(str(error))
        return 1
    ok(f"{remote}/{branch} holds the demo" + ("" if pushed else " already; nothing to push"))
    return 0


def _parser(config: dict[str, Any]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recorded-demo", description="The demo that needs no installation."
    )
    actions = parser.add_subparsers(dest="action", required=True)
    record = actions.add_parser("record", help="play the incidents on a running stack, keep them")
    record.add_argument("stories", nargs="*", help="only these, for example pump-failure")
    record.add_argument("--url", default=str(config["url"]), help="the console of the stack")
    actions.add_parser("serve", help="build the page and hand it out on this computer")
    check = actions.add_parser("check", help="look at the built page in a browser")
    check.add_argument("--no-install", action="store_true", help="do not install Chromium first")
    push = actions.add_parser("publish", help="put the page on the branch GitHub Pages serves")
    push.add_argument("--yes", action="store_true", help="do not ask before pushing")
    return parser


def main(argv: list[str]) -> int:
    root = repo_root()
    config = load_config(SCRIPT_DIR, "recorded_demo.json")
    args = _parser(config).parse_args(argv)
    if not (root / str(config["web_dir"]) / "node_modules").is_dir():
        fail("apps/web/node_modules is missing — run: pnpm --dir apps/web install")
        return 1
    heading(f"recorded-demo {args.action}")
    if args.action == "record":
        return _run_all(root, [record_command(config, args.stories)], {"CONSOLE_URL": args.url})
    if args.action == "check":
        return _run_all(root, check_commands(config, not args.no_install))
    if args.action == "publish":
        return _publish(root, config, args.yes)
    return _run_all(
        root, [pnpm(config, "run", "build:recorded"), pnpm(config, "run", "preview:recorded")]
    )
