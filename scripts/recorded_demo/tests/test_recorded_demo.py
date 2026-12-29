"""The commands of recorded-demo, and the commit it publishes, in a repository of its own.

Run with:  python -m unittest discover -s scripts -t .
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts._toolkit.config import load_config, repo_root
from scripts.recorded_demo import cli
from scripts.recorded_demo.publish import make_commit, publish

CONFIG = {
    "web_dir": "apps/web",
    "recorder_config": "recorder.ts",
    "checks_config": "checks.ts",
    "url": "http://127.0.0.1:8080",
    "remote": "origin",
    "branch": "gh-pages",
    "site_dir": "site",
}


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


class CommandsTest(unittest.TestCase):
    def test_a_recording_can_be_limited_to_some_incidents(self) -> None:
        everything = cli.record_command(CONFIG, [])
        self.assertEqual(everything[-2:], ["--config", "recorder.ts"])
        some = cli.record_command(CONFIG, ["pump-failure", "burner-fouling"])
        self.assertEqual(some[-2:], ["--grep", "pump-failure|burner-fouling"])

    def test_the_browser_is_installed_before_the_checks_unless_told_otherwise(self) -> None:
        install, checks = cli.check_commands(CONFIG, True)
        self.assertIn("install", install)
        self.assertEqual(checks[-2:], ["--config", "checks.ts"])
        self.assertEqual(cli.check_commands(CONFIG, False), [checks])

    def test_the_configurations_named_exist(self) -> None:
        config = load_config(cli.SCRIPT_DIR, "recorded_demo.json")
        web = repo_root() / str(config["web_dir"])
        for key in ("recorder_config", "checks_config"):
            self.assertTrue((web / str(config[key])).is_file(), key)

    def test_nothing_is_built_or_pushed_without_a_yes(self) -> None:
        with (
            mock.patch.object(cli, "confirm", return_value=False) as asked,
            mock.patch.object(cli, "run") as ran,
            mock.patch.object(cli, "publish") as pushed,
        ):
            self.assertEqual(cli._publish(Path(), CONFIG, assume_yes=False), 1)
        self.assertIn("public", asked.call_args.args[0])
        ran.assert_not_called()
        pushed.assert_not_called()


class PublishTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.remote = Path(folder.name) / "remote.git"
        self.root = Path(folder.name) / "clone"
        self.site = self.root / "site"
        git(Path(folder.name), "init", "--quiet", "--bare", str(self.remote))
        git(Path(folder.name), "init", "--quiet", "--initial-branch=main", str(self.root))
        for key, value in (("user.name", "test"), ("user.email", "test@example.invalid")):
            git(self.root, "config", key, value)
        # The files of the site are compared byte for byte below.
        git(self.root, "config", "core.autocrlf", "false")
        git(self.root, "remote", "add", "origin", str(self.remote))
        (self.root / "source.txt").write_text("source\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("site\n", encoding="utf-8")
        git(self.root, "add", ".")
        git(self.root, "commit", "--quiet", "-m", "chore: the sources")
        (self.site / "assets").mkdir(parents=True)
        (self.site / "index.html").write_text("one", encoding="utf-8")
        (self.site / "assets" / "old.js").write_text("old", encoding="utf-8")

    def publish(self) -> bool:
        return publish(self.root, self.site, "origin", "gh-pages")

    def on_the_branch(self) -> list[str]:
        return git(self.remote, "ls-tree", "-r", "--name-only", "gh-pages").splitlines()

    def test_the_branch_holds_the_site_and_nothing_of_the_sources(self) -> None:
        self.assertTrue(self.publish())
        self.assertEqual(self.on_the_branch(), [".nojekyll", "assets/old.js", "index.html"])

    def test_the_next_one_stands_on_the_last_and_drops_what_is_gone(self) -> None:
        self.publish()
        first = git(self.remote, "rev-parse", "gh-pages")
        (self.site / "assets" / "old.js").unlink()
        (self.site / "assets" / "new.js").write_text("new", encoding="utf-8")
        self.assertTrue(self.publish())
        self.assertEqual(git(self.remote, "rev-parse", "gh-pages^"), first)
        self.assertEqual(self.on_the_branch(), [".nojekyll", "assets/new.js", "index.html"])

    def test_the_same_site_again_is_no_commit(self) -> None:
        self.publish()
        before = git(self.remote, "rev-parse", "gh-pages")
        self.assertFalse(self.publish())
        self.assertEqual(git(self.remote, "rev-parse", "gh-pages"), before)

    def test_the_working_tree_and_its_index_stay_as_they_were(self) -> None:
        (self.root / "staged.txt").write_text("mine\n", encoding="utf-8")
        git(self.root, "add", "staged.txt")
        make_commit(self.root, self.site, None)
        self.assertEqual(git(self.root, "status", "--porcelain"), "A  staged.txt")
        self.assertEqual(git(self.root, "branch", "--show-current"), "main")


if __name__ == "__main__":
    unittest.main()
