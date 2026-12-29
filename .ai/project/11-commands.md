# Project Commands and Quality Gates

All commands run from the repository root: PowerShell or Git Bash on Windows, any POSIX
shell elsewhere.

## The script orchestrator — start here

```powershell
python dev_tools_scripts_runner.py          # interactive menu
python dev_tools_scripts_runner.py list     # the catalog — use this, not the menu
python dev_tools_scripts_runner.py <name>   # run one; `help` prints the manuals
```

The orchestrator is stdlib-only on any Python 3.14 or newer; a script needing a project package
hands itself to `uv run`.

- `quality-gate` (`--quick`) — the one list of checks, side by side
- `ci` (`--no-stack`) — the whole check of one commit in a clean clone; its verdict opens `main`
- `format-code` (`--check`) — ruff, Biome, dprint and buf, each for its own files
- `security-scan` (`--images`) — secrets, vulnerable dependencies, workflows, Dockerfiles; images
- `sync-agents` (`--check`) — `AGENTS.md` and `.codex/` from `.ai/` and `.claude/`
- `stack up` / `status` / `logs` / `check` / `down` — the Docker Compose stack
- `dev-secrets` — `.env` with generated secrets
- `smoke` — end-to-end check of a running stack
- `demo` — plays the VISION §7 scenario; fails on an `error` in `logs/`
- `backup` / `restore` — the databases; `restore` asks first
- `console-e2e` (`--url`) — Playwright checks of the console
- `readme-media` — README screenshots and GIF
- `recorded-demo` (`record`, `serve`, `check`, `publish`) — the demo page without a stack
- `generate-proto`, `generate-openapi` (`--check`) — gRPC stubs; OpenAPI and console types
- `train-diagnosis` — the model of `insight` and its figures
- `doctor` — read-only toolchain check
- `install-hooks` — the git hooks, once per clone
- `clean-caches` (`--apply`) — **deletes files**; a dry run unless `--apply`
- `selftest` — the scripts' own tests
- `test-names`, `language` — unique test module names; English only

**Standing duty — keep the scripts true.** A task that changes how the project is built,
checked, formatted, run or cleaned updates the matching script in the same task, and runs
`selftest` after touching `scripts/`. A new routine job is a new directory under
`scripts/` plus one entry in `scripts/runner/config/scripts.json` — never new Python in
`scripts/runner/`.

## Direct commands, one layer at a time

```powershell
uv sync --all-packages                    # the environment of uv.lock
uv run pytest apps/plc-controller/tests   # one service's tests
uv run ruff check . ; uv run mypy
pnpm --dir apps/web install               # once
```

Run commands per service, ports, topics and platform notes: `14-command-reference.md`.

## CI and publishing

- CI runs on the local computer (owner decision 2026-12-28): `ci` checks one commit in a clean
  clone, from the lock files to the console in a browser. GitHub runs nothing by itself; its
  workflows are started by hand.
- No pull requests (owner decision 2026-09-15). A task branch is merged into `main`
  locally with `git merge --ff-only` after a green `ci` of its last commit, then published with
  `git push origin main`. Agents push only when the owner asked for it in the current task.
- `pre-push` refuses a commit of `main` without a green `ci` verdict on this computer.
- If GitHub or a hook declines a push to `main`, stop and tell the owner — do not route around
  it with a side branch.

## Gate policy

- The full gate (`ci` contains it) is green before any merge to `main`; `--quick` is the minimum
  before a push, and `pre-push` runs it. Docs- and config-only changes still run it.
- The gate runs every section even after a failure and ends with one summary.
- A source edited without regenerating its artifact breaks the build (the `--check` modes).
- Frontend sections are skipped without `apps/web/node_modules`, and fail when `CI` is set.
- The pre-commit hook only formats and checks file hygiene. Lint, strict typing and tests
  are never commit-time checks, and never skipped at merge time.
- An accepted finding of a scanner is written down with its reason and, where the format has one,
  an expiry date: `.gitleaksignore`, `osv-scanner.toml`, `.hadolint.yaml`.
- `xfail(strict=True)` marks a recorded known defect, allowed only by an owner decision in
  `docs/__arch__/open-questions.md`; never a way to get green.
