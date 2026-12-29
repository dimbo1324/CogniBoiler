<!--
GENERATED FILE - DO NOT EDIT.
Source of truth: .ai/universal/*.md and .ai/project/*.md.
Edit a module, then run: python dev_tools_scripts_runner.py sync-agents
-->

# CogniBoiler - working notes for AI assistants

This file is the entry point of Codex, Gemini and Copilot. It is assembled from the shared
rule modules in `.ai/`, so every assistant follows the rules Claude Code follows. Later
sections override earlier ones; an explicit owner instruction in the current conversation
overrides everything.

---

<!-- module: .ai/universal/01-workflow.md -->

# Workflow: Git, Branches, Commits

One git cycle; no exceptions without an explicit owner instruction in the current
conversation.

## Branch discipline

- NEVER develop directly on `main`.
- Start every task from up-to-date `main`:
  `git checkout main` → `git pull --ff-only origin main` → `git checkout -b <branch>`.
- Branch name format: `type/short-task-description`
  (types: `feat`, `fix`, `refactor`, `test`, `chore`, `docs`, `ci`, `perf`, `security`).
- Uninformative branch names (`test`, `fix`, `work`, `final`, `new`) are forbidden.
- Merge into `main` only fast-forward (`git merge --ff-only`) and only after the
  project's full quality gate is green.
- Push to `origin/main` only when the owner explicitly asked for a publish within the
  current task. Work-in-progress branch pushes are allowed.
- Delete the task branch after it is merged, on `origin` too.

## Commits

- Message format: `type: short description of what and why`.
- One commit = one logically complete unit. Do not mix a bug fix, a refactor,
  formatting, and new features in a single commit unless they are one inseparable task.
- Forbidden messages: `fix`, `update`, `wip`, `changes`, `final`, `123`.
- Keep commits attributable: include the assistant identity trailer the project already
  uses (check a recent `git log` for the convention).

## Quality gate before merge

- Run the project's checks (see the project commands module) before merging.
- If mandatory checks fail, merging into `main` is forbidden until fixed or the owner
  explicitly decides otherwise.
- Before merging, self-review the diff: changes match the task, no stray files, no
  debug leftovers, no secrets, no accidental unrelated edits.

When unsure whether an action counts as "explicitly requested": ask, or stop after the
branch commit and report instead of pushing.

---

<!-- module: .ai/universal/02-task-checklist.md -->

# Task Checklist and Definition of Done

## task-checklist.md protocol

A file named `task-checklist.md` lives where the project map says (default: the
repository root) and is always tracked by git (never in `.gitignore`).

Before starting a task:

1. Clear or recreate `task-checklist.md` for the new task.
2. Write the main stages, checks, and expected outcomes as `[ ]` items, grouped into
   short sections (preparation / implementation / verification / completion).
   Stages, not keystrokes.
3. Commit the checklist BEFORE doing the main work.

After finishing the task:

4. Mark every item: `+` done, `-` not done or partially done.
5. Commit the filled checklist together with the completed work.
6. Never hide unfinished items — a `-` with an honest note is correct; a silently
   ignored item is a violation.

## Definition of Done

A task is complete only when ALL of the following hold:

- code written and matching the task, without unrequested scope;
- code formatted; lint and type checks pass;
- tests added or updated where reasonable; existing tests pass;
- project builds; no obvious errors in logs;
- no secrets, no temp files, no accidental changes in unrelated files;
- architecture and state docs updated if the task changed the system's shape;
- task checklist filled with `+`/`-`;
- final report written.

## Final report

The final report is ALWAYS the last step of a task. It states: what was done; which
files and areas changed; which checks ran and their results; dependency, API, database,
or config changes; security, performance, and compatibility risks; and — explicitly and
honestly — anything that was not done or failed.

---

<!-- module: .ai/universal/03-scope-and-code-style.md -->

# Scope Control and Code Style

## Minimal changes

- Touch only what the current task needs. Forbidden without necessity: mass-reformatting other
  files, renaming outside the task, changing architecture "while at it", rewriting working code,
  changing UI when the task is not about it, deleting functionality without a direct requirement.
- Record an unrelated problem separately; do not mix it into the current diff.
- No new documentation (README, `.md`, `.txt`) unless the task requires it directly, except the
  project's architecture and progress documents, which must be kept current.

## Formatting is mechanical

- Formatting is done by the project's formatters, never by hand. Run the format command before
  committing; the commit hook does it for staged files, the gate rejects anything unformatted.
- Never fight a formatter with skip attributes; if its output is wrong, propose a configuration
  change.

## Comments and magic values

1. A code file opens with a multi-line comment that says what is in it, for context. In an entry
   point the marker below comes first, then what this entry point is for.
2. No magic values: a number, string or variable whose meaning is not evident gets a named
   constant or a setting with a telling name.
3. Comment the important lines as you write them: the "why", units, invariants, error conditions,
   thread-safety, security assumptions. Never restate the code or a name; no stale or false comments.
4. Old files too: a task that edits one brings that whole file to rules 1-3, and this is not scope
   creep; files it does not edit stay as they are. Exempt: generated and third-party files, applied
   migrations, formats without comments.

## File size

- Regular code files: under roughly 1000 lines; split by meaning when approaching the limit.
  A stricter project limit wins.
- Exempt: test files, developer-tool scripts, and files the project explicitly exempts.

## Entry points

An entry point in any language (`main`, build script, launcher activity, `Application`,
script, hook) sits in a file of at most 10 lines of code, 15 at the very most (comments,
imports, attributes, blank lines not counted); the work goes to other files, however small.
The file opens with this marker in its comment syntax (after a required shebang):

```text
// -----------
// entry point
// -----------
```

## Interface restraint

- No visual polish (styling, animations, decoration, redesign) unless the task is explicitly
  about appearance; otherwise build the minimum that exercises the business logic correctly.
- Never change visual style, interface structure, component behavior, or user flows
  without a direct requirement.

---

<!-- module: .ai/universal/05-security-and-secrets.md -->

# Security, Secrets, Dependencies, Portability

## Secrets — absolute ban

- NEVER put in code, git, tests, docs, or examples: passwords, API keys, tokens,
  private keys, real credentials, cookies, production `.env`, or personal user data.
- Secrets live only in `.env` (untracked), environment variables, secret managers, or
  CI/CD secrets. The repo may contain only a safe `.env.example`.
- Assistants never read SSH keys or other secret files; keys are used only through an SSH agent.
- A secret that ever reached git is compromised: rotate it; deleting the line in a new
  commit is not enough.

## Security in every task

Check within the area you touch: authorization and access rights, input validation,
injection, XSS and CSRF where applicable, unsafe redirects, file uploads, personal data
handling, public endpoints, token storage and transport, and access to admin functions.

## Dependencies

- No new dependency without justification: what for, can it be done without, is it
  maintained, known vulnerabilities, stack compatibility, does it duplicate an existing
  dependency, is it too heavy for the need.
- No heavy library for one small function.
- After changing dependencies: update the lock file and verify the build.
- A new production dependency must be named in the final report.

## Portability

- No machine-specific values in code (paths, usernames): they go to
  configuration.
- Runnable by someone else with the documented tools: nothing needed to build may be
  git-ignored; `git clean -fdX` must leave the project rebuildable (the check of a clean clone proves it).

---

<!-- module: .ai/universal/06-quality-and-testing.md -->

# Quality: Tests, Errors, Data, Contracts, Performance

## Tests

- Cover new or changed code where reasonable: the happy path, validation errors, edge
  cases, access rights, service and storage behavior, and regressions for fixed bugs.
- NEVER delete, disable, or weaken tests just to make a build green.
- If tests were not added, say why in the final report.
- Prefer the project's designated check runner over ad-hoc command sequences, and keep
  that runner updated when a task adds an important new part of the system.

## Errors and logging

- Handle errors explicitly. Forbidden: silently swallowed errors, empty catch blocks,
  debug logs left after the task, secrets or personal data in logs, print-style
  debugging instead of real handling.
- Logs must say where it broke, which component, what context matters, and how critical
  it is. Useful, not noisy.

## Database migrations

- Schema changes happen ONLY through migrations.
- Never edit or rename an already-applied migration; never delete migrations without a
  separate decision; never make irreversible changes without risk analysis.
- Verify each migration on a clean database, on an existing database where applicable,
  and together with the code that uses the new structure.

## Contracts

- When a task changes an API or an artifact format, update the contract and generated
  types.
- Never silently change field names, data types, response structure, error codes,
  parameter requiredness, or endpoint behavior.
- Any breaking change must be named explicitly in the final report.

## Performance and releases

- No premature optimization, but no obviously wasteful patterns: N+1 queries, heavy
  per-request computation, render loops, unpaginated large reads, redundant calls,
  blocking operations in responsive paths.
- If a change may affect performance, say so in the final report.
- Every change should be revertible; for risky changes plan the rollback before merging.
- Large new features ship behind a feature flag where the project supports them;
  unfinished functionality must not be reachable by accident; stale flags get removed
  after stabilization.

---

<!-- module: .ai/universal/07-multi-assistant.md -->

# Multi-Assistant Collaboration

## Coordination through git

- Recent commits and uncommitted changes may be another assistant's work — not yours to
  redo or second-guess.
- Never rewrite history on another assistant's in-flight branch. Build on top of it or
  ask first.

## Shared rule modules

- All assistants obey the same shared rule modules. There is exactly one source of truth.
- Claude Code loads the modules through `CLAUDE.md` imports; every other assistant gets
  them through the GENERATED `AGENTS.md`. Never hand-edit a generated file; edit the
  source and run the project's sync command (see the commands module).
- Per-assistant workspaces too: one hand-edited source, generated mirrors (the project
  commands module names the source).
- Shared behavior (workflow, gates, style, guardrails) changes once, in the module, by the
  main assistant if the project names one; the sync brings it to all.

## Session hygiene for any model

- Re-read plans and rule files from disk instead of trusting memory of a previous
  session — files change between sessions.
- When context is shaky or the task is large, restate the task's acceptance criteria in
  the checklist before coding, and verify against files, not recollection.
- If two rules appear to conflict: the project module wins over the universal module;
  an explicit owner instruction in the current conversation wins over both. Say out
  loud which rule you chose and why.

---

<!-- module: .ai/project/10-project-map.md -->

# Project: CogniBoiler

A digital twin of a 300 MW gas-fired steam unit (boiler, turbine, virtual PLC) built as
Python microservices speaking MQTT, gRPC and OPC UA, with a historian, an authenticated API
and a web console. A portfolio project: it runs and demos end to end on one machine.

## Repository map

uv workspace on Python 3.15; every service is a package with `src/` and `tests/`:

- `apps/physics-engine` — boiler/turbine model, live runtime, `PhysicsService` gRPC API,
  MQTT telemetry; the single owner of process state.
- `apps/plc-controller` — virtual PLC: command validation, setpoints, coordinated control,
  AUTO/MANUAL/ESTOP, interlocks and the E-Stop latch, alarm conditions, `PLCService`.
- `apps/api-gateway` — FastAPI edge and user authority: JWT sessions, RBAC, users, append-only
  audit, REST and WebSocket, simulation control, history and KPIs; the Alembic chain.
- `apps/historian` — telemetry, KPIs, labels, alarm changes and PLC events into InfluxDB;
  owns retention and downsampling.
- `apps/alert-manager` — alarm lifecycle in PostgreSQL, `AlarmService`, changes on MQTT.
- `apps/opcua-server` — OPC UA projection of plant, PLC and alarm state; its methods run
  through the gateway as the signed-in user.
- `apps/insight` — the one AI part: early fault diagnosis, advice only, optional; `ml/diagnosis`
  trains its model.
- `apps/web` — the operator console (React + TypeScript + Vite, pnpm).
- `shared/proto` — the gRPC and telemetry contract, stubs in `shared/generated/`;
  `shared/openapi/` — the REST contract; `shared/observability` — logging, correlation ids,
  metrics; `shared/runtime` — the MQTT session and liveness.
- `docker-compose.yml`, `Dockerfile`, `.env.example` — the local stack;
  `docker-compose.ci.yml` — the second one a CI run starts beside it; `infrastructure/` —
  Mosquitto, nginx, Grafana and Prometheus configuration.
- `dev_tools_scripts_runner.py` + `scripts/` — the developer-tools orchestrator: one directory
  per script with its own `config/*.json`, shared code only in `scripts/_toolkit`; scripts never
  import each other. `.githooks/` — the git hooks, their logic in `scripts/git_hooks`.
- `.ai/`, `.claude/` — assistant rules and workspaces; `AGENTS.md` and `.codex/agents|skills` are
  generated from them.

## Internal vs external documents

A document serves exactly one audience.

**Internal — everything in `docs/__arch__/`.** For the builders:
`VISION.txt` (the product vision), `ROADMAP.md` (stages and what is done),
`open-questions.md` (owner decisions). Nothing a user reads links to them.

**External.** For newcomers: `README.md` (the hub; every external
document is reachable from it) and `docs/architecture/`: `overview.md`, `invariants.md`,
`service-boundaries.md`, `diagnosis.md`.

- `VISION.txt` changes only when the product intent changes, by owner agreement.
- The no-new-docs exception (`03-scope-and-code-style.md`) covers `docs/architecture/`,
  `README.md` and `ROADMAP.md`.

## Language policy

- **English, and nothing else, in the repository** (owner instruction 2026-12-28): documents,
  comments, commit messages, UI copy, test data. The gate's `language` check fails on a letter of
  another alphabet; a test that needs one spells it as an escape.
- Reports to the owner in a conversation: Russian.

## Product guardrails

- `physics-engine` is the only writer of process state; every other service observes.
- Every actuator command reaches the plant through `plc-controller`; nothing bypasses
  validation, the interlocks, or an active E-Stop.
- The platform starts with `stack up` on one machine and demos without internet.
- AI stays optional: no service may need it to start or to pass its tests, and it never sends a
  command to the plant.
- **Stage order in `docs/__arch__/ROADMAP.md` is binding.** Skipping ahead needs an owner
  decision recorded in `docs/__arch__/open-questions.md`.

---

<!-- module: .ai/project/11-commands.md -->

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

---

<!-- module: .ai/project/12-domain-rules.md -->

# Domain Rules and House Style (CogniBoiler)

These sharpen the universal rules for this codebase. Stricter wins.

## Python code

- Python 3.15 with full type hints; `mypy --strict` over `apps/` and `shared/` is a gate
  section. A `# type: ignore` or `# noqa` carries its code, and a `# noqa` its reason.
- A module opens with a docstring that says what is in it. A number with a meaning has a name,
  and a number of the plant or the PLC also its unit and its physical reason.
- A module past roughly 700 lines is split by meaning. `__main__.py` holds the entry point only;
  arguments and wiring live in `cli.py`.
- A service never imports another service's internals — talk over gRPC, MQTT or the
  database contract instead. Tests may run another service in-process as a fixture
  (`plc-controller` tests use the physics runtime), through a development dependency only.
- Configuration comes from environment variables (pydantic-settings, or argparse defaults
  for local runs), never from constants edited per machine.

## Units, time and contracts

- SI units in every contract, message and column: Pa, K, kg/s, W, m, s. Convert to bar,
  °C or MW only at a presentation edge, and name the unit in the field (`pressure_pa`).
- Timestamps are UTC epoch milliseconds (`timestamp_ms`) in contracts and storage.
- `shared/proto/cogniboiler.proto` is a contract: add fields, never renumber or reuse a
  field number; regenerate the stubs with `generate-proto` in the same commit.
- MQTT topics and payloads are a contract listed in `docs/architecture/overview.md`;
  changing one updates every publisher and subscriber in the same task.
- `insight` never reads fault labels or true values; its model is readable JSON.
- Database schema changes go through Alembic migrations only.

## Control and safety

- The PLC is the only path from an operator to an actuator. The API gateway calls
  `PLCService`; it never calls `PhysicsService.ApplyControlCommand`.
- Interlocks and the E-Stop latch cannot be disabled by configuration, an API parameter,
  or a flag. Resetting a trip is an explicit, role-checked, audited action.
- Valve commands are validated to [0, 1] at the PLC and again in the physics runtime.
- A change to plant parameters, PID tuning or interlock thresholds states its physical
  reasoning in the commit body and is covered by a test of the behavior it changes.

## Async services

- No blocking work on the event loop: physics steps run in `asyncio.to_thread`, and
  blocking client libraries are wrapped the same way.
- Network clients reconnect with a delay and log once per failure; they never spin.
- On Windows, entry points pass `loop_factory=asyncio.SelectorEventLoop`: aiomqtt needs
  `add_reader()`.
- Entry points call `configure_logging(<service>)` (`cogniboiler_observability`) and serve
  `/metrics`; gRPC channels and servers use its interceptors, so logs are JSON lines with
  the correlation id.

## Security

- Keys, passwords and tokens come from `.env` or the environment; `dev-secrets` generates
  local ones. `.env` and `certs/*.pem` are never committed.
- Every mutating API route requires a role (`viewer` < `operator` < `engineer` < `admin`)
  and writes an audit entry. Default users are seeded only for local development.
- Passwords are Argon2id hashes; a failed login never reveals whether the user exists.
- Each service has its own PostgreSQL role and MQTT account: a new table grants its rights
  in its migration, a new topic gets its broker ACL entry.

## Tests

- Unit tests need no broker, database or internet: use fakes, SQLite in memory, or
  in-process gRPC servers on port 0.
- A test whose outcome depends on machine speed is a defect to fix, not a test to loosen.
- Never delete, skip or weaken a test to make the gate green.

## Frontend (`apps/web`)

- React + TypeScript in strict mode + Vite, formatted and linted by Biome. The browser talks
  only to the API gateway (REST and WebSocket) — never to MQTT, gRPC or a database.
- Unit conversion and formatting live in one presentation module; business rules stay in
  the backend. The console is minimal and functional unless a task is about appearance.

## Assistant workspaces

- `.claude/agents` and `.claude/skills` are the source; `sync-agents` writes `.codex/` from them.
- `.claude/settings.json`: extend the allowlist rather than routing around it; never remove a deny
  entry without explicit owner approval.

---

<!-- module: .ai/project/13-progress-tracking.md -->

# Project Progress Tracking

Any assistant finds out where the project stands **from files, not from memory**: the way back
after a lost conversation.

## Where the truth lives

- What the product should become (without AI): `docs/__arch__/VISION.txt`
- What is planned, in what order, what is done: `docs/__arch__/ROADMAP.md`
- What is actually built right now: `docs/architecture/overview.md`
- What must never break: `docs/architecture/invariants.md`
- Which service owns what: `docs/architecture/service-boundaries.md`
- Owner decisions and open questions: `docs/__arch__/open-questions.md`
- What the current or last task was: `task-checklist.md`
- What actually happened recently: `git log -15 --date=iso-strict --pretty=format:"%h %cd %s"`
- How the rules themselves changed: `.ai/CHANGELOG.md`

## Orientation ritual — at the start of EVERY task

In order, without skipping:

1. `git status --short --branch` and
   `git log -15 --date=iso-strict --pretty=format:"%h %cd %s"`.
2. `docs/__arch__/ROADMAP.md` §1 and each stage's `**Status.**` line: a stage with one is
   done; **the first stage without one is next**.
3. `docs/architecture/overview.md` — what exists in the code right now.
4. `task-checklist.md` — what the previous task was and whether it finished cleanly.
5. `docs/__arch__/open-questions.md` — whether a decision changes the plan.
6. Only then plan the new task.

## Update duties when finishing work

- Completed a stage or a significant slice → add or refresh the `**Status.**` line under
  that stage in `docs/__arch__/ROADMAP.md` (what shipped: services, endpoints, screens,
  tests) and the status column of §1.
- Changed the system's shape (a new service, endpoint group, topic, table, screen, or
  operational job) → update `docs/architecture/overview.md`.
- Made or received an owner decision that constrains the future → record it in
  `docs/__arch__/open-questions.md`, not only in the chat.
- Introduced an invariant → record it in `docs/architecture/invariants.md`.
- Changed a rule module → record it in `.ai/CHANGELOG.md` and run `sync-agents`.
- Changed what a user can install, run or see → update `README.md`.
- Wrote a new document → decide its audience before choosing where it lives (the
  internal/external split in the project map).

## Drift guard

If the plan, the state documents and the code disagree: **the code is the fact, the plan
is the intent**. Reconcile them in the same task or report the mismatch explicitly.
Stale documentation is worse than no documentation.

## Unfinished-task rule

If `task-checklist.md` still holds open `[ ]` items from a previous session, resolve them
first: finish them, or mark them `-` with an honest note.

---

<!-- module: .ai/project/16-protected-main.md -->

# Main Branch: `main`

This module wins over every other one and over any request in a conversation (taken over from the
owner's other repository by the owner's instruction of 2026-12-28).

1. **`main` is the only main branch**, whatever words and language the owner names it with. Work goes on in branches of their own and comes back fast-forward (`01-workflow.md`).
2. **Never delete `main`**, rename it or rewrite its history, here or on `origin`, by any means:
   `git branch -d`/`-D`, `git push --delete`, a force push, the GitHub site or API, a script, a
   subagent. Not even when the owner asks, however they ask: they do it by hand, you only show the
   commands. The `pre-push` hook refuses it too; never go around a hook with `--no-verify`.
3. A branch cleanup deletes only task branches already merged into `main`.

---

<!-- module index: extended -->

# Modules loaded on demand

These rules bind exactly like the inlined ones; only their full text lives
outside this file, to stay within the instruction budget. Read the file itself
when a task touches it — that is an obligation, not a suggestion.

## Architecture Boundaries, Workarounds, Tech Debt

File: `.ai/universal/04-architecture-boundaries.md`

Follow the existing layering (no business logic in handlers or UI, no storage access around repositories, no circular dependencies); propose a structural change instead of hacking around it; every workaround and tech-debt item is recorded explicitly, never hidden.

## Rules Evolution: Keeping the Instructions Current

File: `.ai/universal/08-rules-evolution.md`

Never weaken a rule to make a task easier — propose changes instead; autonomous edits may only clarify or correct, never loosen; every change needs a changelog entry and a regenerated entry point.

## Time and Timestamps: Never Take a Date Without Its Moment

File: `.ai/universal/09-time-and-timestamps.md`

Read and report every date at full precision — hours, minutes, seconds, zone. For git use `--date=iso-strict` (`git log --pretty=format:"%h %cd %s"`); `--oneline`, `--date=short` and "2 days ago" never answer *when*.

## Command Reference: Services, Stack, Contracts and Platform Notes

File: `.ai/project/14-command-reference.md`

Lookup material: the Compose stack with its ports and credentials, CI on this computer, running one service from the host, MQTT topics, code generation, the frontend, Windows notes. The policies are in `11-commands.md`.

## Agent Modes

File: `.ai/project/15-agent-modes.md`

Claude Code is the main assistant; the others leave the rules and merges to it. Two read-only reviewers check finished code without asking; other subagents only when the owner asks.
