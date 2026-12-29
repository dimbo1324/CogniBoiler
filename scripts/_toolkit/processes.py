"""Launching external tools, portably.

The whole reason this module exists is that "run a command" is not portable, and every
script needs it. Getting it wrong once, here, is far better than getting it wrong seven
times in seven scripts.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

#: Tools that are not a plain executable on Windows. npm-installed CLIs land as
#: ``<name>.CMD`` shims, and ``CreateProcess`` only ever appends ``.exe`` when resolving
#: a bare name — so a bare "pnpm" is reported as missing on a machine that has it.
#:
#: The bare-name case is handled by the ``shutil.which`` call that runs first, so it is
#: not repeated here — an empty entry in this tuple was skipped by the loop and only
#: looked like coverage it did not provide.
_WINDOWS_SHIM_SUFFIXES = (".cmd", ".bat", ".exe")

#: Seconds a *captured* command may take before it is abandoned. Capturing means the
#: caller is waiting on output it intends to parse, so a tool that never answers hangs
#: the script with no sign of why. The classic on Windows is the Store's ``python``
#: stub, which opens a shop window and never returns.
#:
#: Streaming commands (``run``) deliberately have no timeout: those are builds and test
#: suites, where "slow" is normal and the user can see progress and interrupt.
DEFAULT_CAPTURE_TIMEOUT = 30.0

#: Synthetic exit codes, following the shell conventions so they are not mistaken for a
#: tool's own. 127 is "command not found" everywhere; 124 is what GNU ``timeout`` returns.
NOT_FOUND = 127
TIMED_OUT = 124


class ToolNotFoundError(RuntimeError):
    """A required external tool is not on PATH."""


def find_tool(name: str) -> str | None:
    """Absolute path to ``name``, or ``None``.

    On Windows this tries the shim suffixes explicitly rather than trusting a bare
    lookup, because that is where npm-installed CLIs live.
    """
    direct = shutil.which(name)
    if direct:
        return direct
    if os.name == "nt":
        for suffix in _WINDOWS_SHIM_SUFFIXES:
            found = shutil.which(name + suffix)
            if found:
                return found
    return None


def _locate(name: str, cwd: Path) -> str | None:
    """[`find_tool`], with a name that is a path taken from the command's own directory."""
    return find_tool(str(cwd / name) if "/" in name else name)


def require_tool(name: str, purpose: str) -> str:
    resolved = find_tool(name)
    if resolved is None:
        raise ToolNotFoundError(f"{name!r} is not on PATH, and it is needed to {purpose}.")
    return resolved


def in_package(argv: list[str], cwd: Path) -> tuple[list[str], Path]:
    """``pnpm --dir <package> …`` as the same command started inside the package.

    Corepack picks the pnpm version from the ``package.json`` of the working directory,
    not of ``--dir``. Started from the repository root it runs whatever version it used
    last, and pnpm then refuses a package that pins another one. Other commands come back
    unchanged.
    """
    if argv[:2] != ["pnpm", "--dir"] or len(argv) < 3:
        return argv, cwd
    return ["pnpm", *argv[3:]], cwd / argv[2]


@dataclass(frozen=True)
class CommandResult:
    argv: list[str]
    returncode: int

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run(
    argv: list[str],
    cwd: Path,
    *,
    echo: bool = True,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run ``argv`` and stream its output straight through.

    Always a list, never ``shell=True``: these argv lists are assembled from JSON
    config, and a shell would turn a config value into shell syntax.

    A missing executable comes back as a normal failing result rather than an
    exception, so a caller running several steps can report "this one is missing" in
    the same shape as "this one failed".
    """
    resolved = _locate(argv[0], cwd)
    if echo:
        print(f"$ {' '.join(argv)}", flush=True)
    argv, cwd = in_package(argv, cwd)
    real_argv = [resolved or argv[0], *argv[1:]]
    if resolved is None:
        print(f"  not found on PATH: {argv[0]}", file=sys.stderr, flush=True)
        return CommandResult(argv=real_argv, returncode=NOT_FOUND)

    merged_env = None
    if env:
        merged_env = {**os.environ, **env}
    completed = subprocess.run(real_argv, cwd=cwd, check=False, env=merged_env)
    return CommandResult(argv=real_argv, returncode=completed.returncode)


def run_captured(argv: list[str], cwd: Path) -> tuple[CommandResult, str]:
    """Like [`run`], with everything the command prints returned instead of streamed.

    For commands that run side by side: their live output would interleave into noise.
    There is no timeout, for the same reason ``run`` has none.
    """
    code, out, err = capture_streams([*argv], cwd, timeout=None, merge=True)
    if code == NOT_FOUND:
        err = f"  not found on PATH: {argv[0]}\n"
    return CommandResult(argv=list(argv), returncode=code), out + err


def run_piped(
    argv: list[str],
    cwd: Path,
    *,
    stdin: Path | None = None,
    stdout: Path | None = None,
) -> CommandResult:
    """Like [`run`], with stdin read from a file and/or stdout written to one.

    For moving a database dump in or out of a container. stderr still streams to the
    terminal, so a failing tool explains itself. A missing tool writes nothing and comes
    back as ``NOT_FOUND``.
    """
    resolved = _locate(argv[0], cwd)
    real_argv = [resolved or argv[0], *argv[1:]]
    print(f"$ {' '.join(argv)}", flush=True)
    if resolved is None:
        print(f"  not found on PATH: {argv[0]}", file=sys.stderr, flush=True)
        return CommandResult(argv=real_argv, returncode=NOT_FOUND)
    with contextlib.ExitStack() as files:
        source = files.enter_context(stdin.open("rb")) if stdin is not None else None
        sink = files.enter_context(stdout.open("wb")) if stdout is not None else None
        completed = subprocess.run(real_argv, cwd=cwd, check=False, stdin=source, stdout=sink)
    return CommandResult(argv=real_argv, returncode=completed.returncode)


def capture(
    argv: list[str], cwd: Path, *, timeout: float | None = DEFAULT_CAPTURE_TIMEOUT
) -> tuple[int, str]:
    """Run ``argv`` and return ``(returncode, stdout)``, stderr folded in.

    For reading a tool's answer where the two streams are interchangeable — a version
    string, a diagnostic banner. ``errors="replace"`` because a banner in an unexpected
    encoding must not crash a diagnostic command.

    Do **not** use this to parse machine-readable output: see [`capture_streams`].
    """
    code, out, err = capture_streams(argv, cwd, timeout=timeout)
    return code, out + err


def capture_streams(
    argv: list[str],
    cwd: Path,
    *,
    timeout: float | None = DEFAULT_CAPTURE_TIMEOUT,
    merge: bool = False,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run ``argv`` and return ``(returncode, stdout, stderr)`` kept apart, as text.

    Required whenever stdout is parsed: a warning written to stderr, folded into
    stdout, silently corrupts a machine-readable record.

    Decoding is lossy (``errors="replace"``), which is right for a diagnostic banner and
    wrong for anything whose exact bytes matter. Use [`capture_bytes`] for those.
    """
    code, out, err = capture_bytes(argv, cwd, timeout=timeout, merge=merge, env=env)
    return (
        code,
        out.decode("utf-8", errors="replace"),
        err.decode("utf-8", errors="replace"),
    )


def capture_bytes(
    argv: list[str],
    cwd: Path,
    *,
    timeout: float | None = DEFAULT_CAPTURE_TIMEOUT,
    merge: bool = False,
    env: dict[str, str] | None = None,
) -> tuple[int, bytes, bytes]:
    """Run ``argv`` and return its raw output, undecoded.

    The caller decides what a byte sequence that is not valid UTF-8 means. ``merge`` puts
    stderr into stdout in the order the command wrote them; ``env`` adds to the environment.

    ``TIMED_OUT`` is returned rather than raised so a caller that runs several probes
    reports a hung tool in the same shape as a missing or failing one.
    """
    resolved = _locate(argv[0], cwd)
    argv, cwd = in_package(argv, cwd)
    if resolved is None:
        return NOT_FOUND, b"", b""
    try:
        completed = subprocess.run(
            [resolved, *argv[1:]],
            cwd=cwd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge else subprocess.PIPE,
            timeout=timeout,
            env={**os.environ, **env} if env else None,
        )
    except subprocess.TimeoutExpired as expired:
        return TIMED_OUT, expired.stdout or b"", b""
    return completed.returncode, completed.stdout or b"", completed.stderr or b""
