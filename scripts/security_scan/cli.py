"""Look for secrets, known vulnerabilities and unsafe configuration.

By default the sources: gitleaks reads the whole history for secrets, osv-scanner both lock
files for known vulnerabilities, zizmor the GitHub workflows, hadolint the Dockerfiles. With
``--images`` the images a stack was started from: Trivy fails on a HIGH or CRITICAL finding
in one of ours that has a fix, and only reports on the third-party ones.

Every scanner is a pinned container that sees the repository read-only; none gets the
Docker socket, and only the ones that must fetch advisories get a network. An accepted
finding is written down with its reason in the scanner's own file: .gitleaksignore,
osv-scanner.toml, .hadolint.yaml.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts._toolkit.compose import compose_argv
from scripts._toolkit.config import load_config, repo_root
from scripts._toolkit.console import fail, info, ok, summary, warn
from scripts._toolkit.processes import NOT_FOUND, capture, capture_streams
from scripts._toolkit.steps import run_steps

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY = "/repo"
# git refuses a repository that belongs to another user, which a bind mount always does.
TRUST_THE_MOUNT = {
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "safe.directory",
    "GIT_CONFIG_VALUE_0": REPOSITORY,
}
SCAN_TIMEOUT_S = 600


def source_step(scan: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """One scanner over the repository, as a step of a run."""
    network = [] if scan.get("network") else ["--network", "none"]
    variables = [
        word for name, value in TRUST_THE_MOUNT.items() for word in ("--env", f"{name}={value}")
    ]
    return {
        "label": scan["label"],
        "group": "sources",
        "argv": [
            "docker", "run", "--rm", *network, *variables,
            "--volume", f"{root}:{REPOSITORY}:ro", "--workdir", REPOSITORY,
            str(scan["image"]), *map(str, scan["argv"]),
        ],
    }  # fmt: skip


def images_of(root: Path, config: Mapping[str, Any]) -> list[str] | None:
    """Every image of the full Compose model, or None when Compose cannot say."""
    argv = compose_argv(config, "config", "--images", profile="full")
    code, out, err = capture_streams(argv, root, timeout=60)
    if code != 0:
        fail("docker is not on PATH" if code == NOT_FOUND else err.strip())
        return None
    return sorted(set(out.split()))


def scan_image(image: str, config: Mapping[str, Any], workspace: Path) -> tuple[bool, str]:
    """Trivy over one image; (whether it holds nothing fixable and serious, the report)."""
    trivy = config["trivy"]
    mount = ["--volume", f"{trivy['cache_volume']}:/root/.cache/trivy"]
    if image.startswith(str(config["own_prefix"])):
        # A saved file, so the scanner needs no Docker socket to reach a local image.
        archive = workspace / "image.tar"
        code, out = capture(
            ["docker", "save", "--output", str(archive), image], workspace, timeout=300
        )
        if code != 0:
            return False, out.strip()
        mount += ["--volume", f"{workspace}:/in:ro"]
        target = ["--input", "/in/image.tar"]
    else:
        target = ["--image-src", "remote", image]
    code, out = capture(
        ["docker", "run", "--rm", *mount, str(trivy["image"]), *map(str, trivy["argv"]), *target],
        workspace,
        timeout=SCAN_TIMEOUT_S,
    )
    return code == 0, out.strip()


def scan_images(root: Path, config: Mapping[str, Any]) -> int:
    images = images_of(root, config)
    if images is None:
        return 1
    rows: list[tuple[str, str]] = []
    failed = False
    with tempfile.TemporaryDirectory(prefix="image-scan-", dir=root) as temp:
        for image in images:
            name = image.partition("@")[0]
            own = image.startswith(str(config["own_prefix"]))
            info(f"scanning {name}")
            clean, report = scan_image(image, config, Path(temp))
            if clean:
                rows.append((name, "clean"))
                continue
            print(report, flush=True)
            failed = failed or own
            rows.append((name, "FAILED" if own else "findings (report only)"))
            if not own:
                warn(f"{name} is built by others: raise its pin when a fixed image is out")
    summary("security-scan (images)", rows)
    if not failed:
        ok("no fixable HIGH or CRITICAL finding in our images")
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="security-scan",
        description="Look for secrets, known vulnerabilities and unsafe configuration.",
    )
    parser.add_argument(
        "--images", action="store_true", help="scan the images of the stack instead of the sources"
    )
    args = parser.parse_args(argv)

    root = repo_root()
    config = load_config(SCRIPT_DIR, "scanners.json")
    if args.images:
        return scan_images(root, config)
    steps = [source_step(scan, root) for scan in config["sources"]]
    return run_steps(steps, root, title="security-scan (sources)", keep_going=True)
