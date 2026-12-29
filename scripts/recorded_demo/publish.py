"""Put the built page on the branch GitHub Pages serves, as one ordinary commit.

The commit is made from the files of the build alone, in an index of its own: neither the
working tree nor the branch somebody works on is touched, and nothing of the sources reaches the
site. It stands on what the branch already holds, so the push only adds and never rewrites.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripts._toolkit.processes import capture_streams, run

#: GitHub Pages runs a site through Jekyll unless this file is there; ours is ready as it is.
NO_JEKYLL = ".nojekyll"

#: Git answers these questions at once; the index of a small site takes a moment more.
_GIT_TIMEOUT_S = 60.0


class PublishError(RuntimeError):
    """The site could not be published; nothing has left this computer."""


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    code, out, err = capture_streams(["git", *args], root, timeout=_GIT_TIMEOUT_S, env=env)
    if code != 0:
        raise PublishError(f"git {args[0]}: {err.strip() or f'exit code {code}'}")
    return out.strip()


def _published(root: Path, remote: str, branch: str) -> str | None:
    """The commit the branch stands on now, or None when there is no such branch yet."""
    if not _git(root, "ls-remote", "--heads", remote, f"refs/heads/{branch}"):
        return None
    _git(root, "fetch", "--quiet", remote, f"refs/heads/{branch}")
    return _git(root, "rev-parse", "FETCH_HEAD")


def _tree(root: Path, site: Path) -> str:
    """The files of the site as a git tree."""
    with tempfile.TemporaryDirectory() as directory:
        env = {"GIT_INDEX_FILE": str(Path(directory) / "index")}
        # --force: the build lies in a folder git ignores.
        _git(root, f"--work-tree={site}", "add", "--all", "--force", ".", env=env)
        return _git(root, "write-tree", env=env)


def make_commit(root: Path, site: Path, parent: str | None) -> str | None:
    """A commit holding exactly the site, on top of `parent`; None when nothing has changed."""
    (site / NO_JEKYLL).touch()
    tree = _tree(root, site)
    if parent is not None and _git(root, "rev-parse", f"{parent}^{{tree}}") == tree:
        return None
    source = _git(root, "rev-parse", "--short", "HEAD")
    onto = ["-p", parent] if parent is not None else []
    return _git(root, "commit-tree", tree, *onto, "-m", f"docs: the recorded demo of {source}")


def publish(root: Path, site: Path, remote: str, branch: str) -> bool:
    """Commit and push the site; False when the branch already holds it."""
    commit = make_commit(root, site, _published(root, remote, branch))
    if commit is None:
        return False
    if not run(["git", "push", remote, f"{commit}:refs/heads/{branch}"], root).ok:
        raise PublishError("the push was refused")
    return True
