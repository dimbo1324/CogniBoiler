# Rule Changes Changelog

History of changes to the AI assistant rule system (`.ai/`, `CLAUDE.md`, `AGENTS.md`,
`.claude/`, `.codex/`). Every rule change gets an entry here — see
`universal/08-rules-evolution.md` for the protocol.

Format: date, what changed, why, who decided. Newest first.

## 2026-12-29 — The recorded demo

**What changed.** `project/11-commands.md` lists the script `recorded-demo`;
`project/14-command-reference.md` says how incidents are recorded, looked at, checked and published,
and that agents publish the page only on the owner's word.
It also says that `ci` runs the list of checks of the commit it checks, and how to run it with less
memory.

**Why.** Stage S19 adds a demo that needs no installation, with a script of its own.

**Decided by.** Claude Code, a new command; publishing by the owner's word is the standing rule.

## 2026-12-28 — The README capture after the new console

**What changed.** `project/14-command-reference.md`: `readme-media` takes eight pictures, not seven.

**Why.** Stage S17 rebuilt the console; the early diagnosis has a picture of its own.

**Decided by.** Claude Code, a factual correction.

## 2026-12-28 — One language: English

**What changed.** `project/10-project-map.md`: the language policy is English for everything in the
repository, internal documents included; only reports to the owner in a conversation are in Russian.
`project/13-progress-tracking.md`, the maintainer agent and two skills no longer ask for Russian;
`project/15-agent-modes.md` and `project/16-protected-main.md` describe the owner's words instead of
quoting them in Russian. New check `language` in the gate and in `project/11-commands.md`. The script
catalog lost its second language and the `--lang` switch of `help`.

**Why.** The owner wants no language but English in the project, comments included.

**Decided by.** Owner, 2026-12-28.

## 2026-12-28 — The early diagnosis joins the map

**What changed.** `project/10-project-map.md`: `apps/insight` and `ml/diagnosis` instead of the
placeholders. `project/11-commands.md`, `project/14-command-reference.md`: `train-diagnosis`, the
topic `insights/diagnosis`, the metrics port 9106, the demo's quiet fault, and a way to rebuild a
`.venv` that VS Code holds. `project/12-domain-rules.md`, a new constraint: the diagnosis never
reads the simulation's answers, and its model is readable and comes with honest figures.

**Why.** Stage S15 is built; the constraint keeps its figures worth something.

**Decided by.** Owner (decision log, 2026-12-28): AI comes back, a simple one that only advises;
recorded by Claude Code.

## 2026-12-28 — The rules and workspaces of the owner's other repository

**What changed.**

- The portable modules `universal/01`–`09` are the newer versions from the owner's sample
  repository. New in `03`: formatting is the formatters' work; a file opens with what is in it;
  no number without a name; important lines say why; a file a task edits is brought to these
  rules whole; an entry point has at most ten lines and a marker. New in `05`: assistants never
  read SSH keys or other secret files; a clean clone must build. `04`, `08` and `09` moved to
  the extended tier to make room in `AGENTS.md`; they bind as before.
- `project/15-agent-modes.md`: Claude Code is the main assistant; two read-only reviewers check
  finished code without asking; other subagents only when the owner asks; models and effort.
- `project/16-protected-main.md`: `main` is never deleted, renamed or rewritten, whoever asks.
- `project/11-commands.md`: CI is the local command `ci`, and `pre-push` asks for its verdict;
  `security-scan` replaces `audit-deps`; accepted findings carry a reason. The rule that GitHub's
  `main` stays closed to force pushes is now part of module 16.
- `project/12-domain-rules.md`: Python 3.15, a reason in every `# noqa`, arguments and wiring in
  `cli.py`, Biome. `project/14-command-reference.md`: the CI run, `stack check`, PostgreSQL 18
  with a volume of its own, two Windows notes.
- `.claude/agents` and `.claude/skills` are the only source; `sync-agents` writes
  `.codex/agents/*.toml` and `.codex/skills` from them, and the gate compares. The security
  agent became a read-only reviewer. New entry points: `GEMINI.md`,
  `.github/copilot-instructions.md`.
- `.claude/settings.json`: all deny entries stay, and each now holds for PowerShell too. New
  ones: going around a hook, `git stash`, deleting or renaming `main`, reading `.env`, keys and
  `~/.ssh`. New `ask` list: installing foreign code, `restore`, `clean-caches --apply`. More
  read-only commands are allowed.

**Why.** The owner wants one way of working in both repositories.

**Decided by.** Owner (decision log, 2026-12-28): "take over the code style and the assistants'
configuration"; recorded by Claude Code.

## 2026-12-28 — The command reference and the physics agent after D17

**What changed.** `project/14-command-reference.md` no longer describes the slow restart of
`demo` and the reset-before-reload order of `readme-media`: both were workarounds of defect
D17, which is fixed. It names the dashboard step of `smoke` with `--skip-dashboards`, and the
volume that keeps a latched E-Stop. The physics-control agent (`.claude/agents/`, mirrored in
`.codex/agents/`) replaces the note on that debt with how to judge a tuning under late
commands and which way the latch fails.

**Why.** The facts changed with the code (roadmap stage S16).

**Decided by.** Owner (decision log, 2026-12-28); recorded by Claude Code.

## 2026-10-01 — The command rules after the audit fixes

**What changed.** `project/11-commands.md` lists the new gate check `test-names`; one
sentence that explained why the bare orchestrator runs `quality-gate` was dropped to keep
`AGENTS.md` inside its budget (1 byte to spare now). `project/14-command-reference.md`
(extended tier, so only its essence reaches `AGENTS.md`) describes the transactional
`restore` with its manifest check and `--force`, the database step of `smoke` and
`--skip-database`, owner-only `.env` and backups, the seven Compose networks, container
hardening, digest-pinned images, Grafana 13 with its alert rules, the pinned `/docs`
assets, the host-run `--host`/`--grpc-host` defaults, the required `DATABASE_URL` and the
SIGTERM shutdown. `.claude/agents/cogniboiler-physics-control.md` and its mirror
`.codex/agents/physics-control.toml` replace a stale debt note (an `xfail` and PID code in
physics, both long gone) with the current debt: D17 and the E-Stop latch that does not
survive a PLC restart. `.claude/settings.json` narrows the allowed `docker compose config`
to `--no-interpolate`/`--services` (the unrestricted form rendered every `.env` value into
the transcript) and adds deny entries; none was removed.

**Why.** Facts that changed in the audit remediation of 2026-09-27…2026-10-01 (owner
instruction of 2026-09-27); stale facts and a new routine job are corrections
`universal/08-rules-evolution.md` allows without approval. Tightening a permission is not a
loosening.

**Decided by.** Agent, as part of the owner-requested audit remediation.

## 2026-09-26 — `readme-media` in the commands module, D17 in the command reference

**What changed.** `project/11-commands.md` lists `readme-media` (the README's screenshots
and GIF, taken from a running stack); two cells of its table were shortened without
changing a rule to stay inside the `AGENTS.md` budget, which now has 7 bytes to spare.
`project/14-command-reference.md` describes the script, and says that `demo` restarts the
unit at three times speed and that a latched trip is reset before a scenario is reloaded —
both workarounds of known defect D17.

**Why.** A new routine job must be in the rules, and a workaround every presenter needs
must be where the next session looks for commands. Factual additions, which
`universal/08-rules-evolution.md` allows without approval.

**Decided by.** Agent, as part of the owner-requested S13 step 6 of 2026-09-26.

## 2026-09-24 — The gate runs its checkers as modules, and the note that says why

**What changed.** `scripts/quality_gate/config/steps.json` runs ruff, mypy and pytest as
`python -m <tool>` instead of the `.exe` shims, and `project/14-command-reference.md`
records why in the platform notes.

**Why.** Windows App Control refuses to spawn the shims from `.venv/Scripts` at random
(`os error 4551`), failing a gate whose code is fine — it did exactly that during this
task. A correction of fact and of a command that no longer worked reliably, which
`universal/08-rules-evolution.md` allows without approval. The extended-tier module costs
nothing against the `AGENTS.md` budget, which is still spent to the byte.

**Decided by.** Agent, as part of the owner-requested sanitation work of 2026-09-20.

## 2026-09-20 — `shared/models` out of the project map, `shared/runtime` in

**What changed.** `project/10-project-map.md` replaces the line about `shared/models/`
(a package nothing imported, deleted in the same task) with one about `shared/runtime` —
the MQTT session loop and the liveness file every service now shares. The line was written
to the byte length of the one it replaced.

**Why.** The map named a package that no longer exists and did not name one every service
depends on: a factual correction, which `universal/08-rules-evolution.md` allows without
approval. **The 30 KiB budget of `AGENTS.md` is still spent to the byte** — this entry
cost nothing only because a line left as another arrived. The next always-apply addition
still needs a module moved to the extended tier, which is the owner's decision.

**Decided by.** Agent, as part of the owner-requested sanitation work of 2026-09-20.

## 2026-09-20 — `backup` and `restore` in the commands module; the budget is spent

**What changed.** `project/11-commands.md` lists `backup` / `restore` in the script table
and `project/14-command-reference.md` describes both, including that credentials never
reach a command line and that an InfluxDB `--full` restore belongs to the `.env` its backup
was taken with. Nine more cells and sentences of `11-commands.md` were shortened without
changing a rule.

**Why.** Two new routine jobs must be in the rules, or the next session will not know they
exist. **The 30 KiB budget of `AGENTS.md` is now spent to the byte:** the next always-apply
addition needs a module moved to the extended tier, which `universal/08-rules-evolution.md`
reserves for the owner. Raised with the owner in the report of 2026-09-20.

**Decided by.** Agent, as part of the owner-requested S13 work of 2026-09-20.

## 2026-09-20 — The `demo` script in the commands module

**What changed.** `project/11-commands.md` lists `demo` in the script table, and
`project/14-command-reference.md` describes what it plays, that it leaves the unit at its
starting state and that it fails on an `error` line in `logs/`. To stay inside the 30 KiB
budget of `AGENTS.md`, five table cells and two paragraphs of `11-commands.md` were
shortened without changing a rule; the file now assembles at 30703 of 30720 bytes, so the
next always-apply addition will need a module moved to the extended tier.

**Why.** A new routine job must be in the catalog and in the rules, or the next session
will not know it exists. A factual addition, which `universal/08-rules-evolution.md` allows
without approval.

**Decided by.** Agent, as part of the owner-requested S13 work of 2026-09-20.

## 2026-09-19 — A `.venv` without `pyvenv.cfg` in the platform notes

**What changed.** The note on a `.venv` held by VS Code in
`project/14-command-reference.md` now also describes the silent variant: a rebuild that
races VS Code leaves `.venv` without `pyvenv.cfg`, the interpreter runs as the base Python,
and the commit hook fails with `No module named pre_commit` while `uv sync` reports nothing
to do. The module's essence is unchanged, so `AGENTS.md` is not affected.

**Why.** It cost time in the 1.0 readiness check: the existing note named only the loud
failure. A clarification of an existing rule, which `universal/08-rules-evolution.md`
allows without approval.

**Decided by.** Agent, during the owner-requested readiness check of 2026-09-19.

## 2026-09-19 — Service log files in the command reference

**What changed.** `project/14-command-reference.md` describes `LOG_DIR` (a JSON file per
service, rotated by `LOG_FILE_MAX_BYTES` and `LOG_FILE_BACKUPS`), the repository's `logs/`
directory that the Compose stack mounts and `stack up` creates, and `LOG_DIR=logs` for a
service run from the host. The module's essence is unchanged, so `AGENTS.md` is not
affected.

**Why.** The owner asked for service logs to be kept in a project folder; the reference
must say where they are and how a host-run service joins them. A factual addition, which
`universal/08-rules-evolution.md` allows without approval.

**Decided by.** Agent, as part of the owner-requested logging work of 2026-09-19.

## 2026-09-18 — Delivery in the command reference (S12)

**What changed.** `project/14-command-reference.md` describes the Compose profiles
(`infra`, `core`, `observability`, `full`), `stack up --profile`, the per-service image
names `${COGNIBOILER_REGISTRY:-cogniboiler}/<service>:${COGNIBOILER_TAG:-dev}`, running a
published release with `stack up --no-build`, and that CI publishes images on `main` and
`v*` tags. Prometheus is listed under the profiles `observability` and `full`. The module's
essence is unchanged, so `AGENTS.md` is not affected.

**Why.** S12 changed how the stack is started and where its images come from; the old line
"(and Prometheus)" and the single-image assumption were no longer true. Factual
corrections, which `universal/08-rules-evolution.md` allows without approval.

**Decided by.** Agent, as part of the owner-requested S12 work of 2026-09-18.

## 2026-09-18 — Hardening in the project rules (S11)

**What changed.** `project/12-domain-rules.md` gains the rule that each service has its own
PostgreSQL role and MQTT account, so a new table grants its rights in its migration and a
new topic gets its broker ACL entry. `project/11-commands.md` lists `audit-deps`.
`project/14-command-reference.md` describes the authenticated broker without a WebSocket
listener, the database roles, the OPC UA endpoints, the nginx entry on 8080/8443, the
gateway without a host port, and how host-run services pass `MQTT_USERNAME`,
`MQTT_PASSWORD` and `GATEWAY_URL`. To stay within the 30 KiB budget of `AGENTS.md`, the
descriptive lines of `project/10-project-map.md` (the summary, the AI note and the service
list) were condensed without changing a rule; the budget now has almost no room left, which
is raised with the owner.

**Why.** S11 changed how services authenticate and how the stack is reached; without these
lines the next table or topic would silently lack its grant or ACL entry. Additions and
factual corrections, which `universal/08-rules-evolution.md` allows without approval.

**Decided by.** Agent, as part of the owner-requested S11 work of 2026-09-18.

## 2026-09-18 — Observability in the project rules (S9)

**What changed.** `project/12-domain-rules.md` gains the rule that entry points call
`configure_logging` and serve `/metrics`, and that gRPC channels and servers carry the
shared interceptors. `project/10-project-map.md` lists `shared/openapi` and the new workspace
package `shared/observability`, and Prometheus under `infrastructure/`.
`project/14-command-reference.md` lists Prometheus, the gateway's `/metrics`, the metrics
ports, `LOG_FORMAT` and `LOG_LEVEL`, the correlation header and `python -m api_gateway`.
To keep `AGENTS.md` within its 30 KiB budget, service descriptions in the project map and
the MQTT contract rule were shortened: the topic list lives in the architecture overview,
which the rule still names; no rule changed what it permits.

**Why.** S9 changed how every service starts and logs; a new service written without these
lines would log plain text and stay invisible to Prometheus. Additions and clarifications,
which `universal/08-rules-evolution.md` allows without approval.

**Decided by.** Agent, as part of the owner-requested S9 work of 2026-09-18.

## 2026-09-18 — Commands follow S6: the OpenAPI contract and the console checks

**What changed.** `project/11-commands.md` lists the new scripts `console-e2e` and
`generate-openapi` and names `generate-openapi --check` among the gate sections that fail
when an artifact is not regenerated. `project/14-command-reference.md` says how to regenerate
the gateway contract and the console types, how the Playwright checks run and read the demo
passwords, that their demo check trips and resets the running unit, that the Vite dev server binds 127.0.0.1, and that a session of the Claude desktop
app reaches only IPv4 loopback and keeps Playwright's browsers outside AppData. The frontend
agent on both sides (`.claude/agents`, `.codex/agents`) points at the client modules, the
generated types, the token storage decision and `console-e2e`, and says that only Playwright
types a demo password into a page.

**Why.** S6 added a contract check to the gate and two scripts; without these lines the next
session would hand-write gateway types or not know how to verify the console. The IPv4 note
records friction met in this task. Factual additions and clarifications, which
`universal/08-rules-evolution.md` allows without approval; no rule was loosened. To keep
`AGENTS.md` within its 30 KiB budget, a few table cells and the gateway line of
`project/10-project-map.md` were shortened without changing what they say.

**Decided by.** Agent, as part of the owner-requested S6 work of 2026-09-18.

## 2026-09-16 — Project modules follow S5, S8 and S10

**What changed.** `project/10-project-map.md` describes the gateway as the user authority
(sessions, users, append-only audit, WebSocket channels, simulation control, KPIs), the
historian's retention and downsampling, and OPC UA methods running through the gateway.
`project/14-command-reference.md` replaces `/ws/realtime` with `/ws`, lists `/ready`, the
aggregate bucket, the Grafana dashboards, the REST simulation routes and the new MQTT
subscribers, and notes that Docker Desktop must be started by the owner when an agent runs
inside the Claude desktop app. The frontend agent on both sides (`.claude/agents`,
`.codex/agents`) names `/ws`.

**Why.** The S5, S8 and S10 implementation made those statements false, and starting Docker
Desktop from a session crashed its backend. These are factual corrections, which
`universal/08-rules-evolution.md` allows without approval; no rule was loosened.

**Decided by.** Agent, as factual corrections to the owner-requested work of 2026-09-16.

## 2026-09-15 — Project modules follow S2–S4

**What changed.** `project/10-project-map.md` describes the PLC's coordinated control and
alert-manager's alarm lifecycle and `AlarmService`. `project/12-domain-rules.md` no longer
lists `plc-controller` → `physics_engine` and `api-gateway` → `alert_manager.models` as
existing import exceptions — both are gone — and says a test may run another service
in-process through a development dependency; it names `plc/events` and `alarms/changes`
among the MQTT contracts. `project/14-command-reference.md` gains the `AlarmService` port,
the new topics, the physics run flags and how simulation control is reached.

**Why.** The S2–S4 implementation made those statements false. These are factual
corrections, which `universal/08-rules-evolution.md` allows without approval; no rule was
loosened.

**Decided by.** Agent, as factual corrections to the owner-requested S2–S4 work of
2026-09-15.

## 2026-09-15 — Publishing without pull requests

**What changed.** `project/11-commands.md` gains a Publishing section: a task branch is
merged into `main` locally with `git merge --ff-only` after a green gate and pushed; no pull
requests; a push declined by a GitHub rule is reported to the owner, not worked around with
a side branch.

**Why.** Publishing this project's first task hit a GitHub ruleset requiring pull requests
for `main`, and the commits went to a side branch as a workaround. The owner decided to work
with pushes and merges only.

**Decided by.** Owner, 2026-09-15 (recorded in `docs/__arch__/open-questions.md`).

## 2026-09-14 — The rule system arrives, adapted from codepack

**What changed.** CogniBoiler gains the assistant rule system the owner already runs in
`codepack`:

- `.ai/universal/01–09` copied from codepack. Two wording fixes keep them portable: the
  sync command in `07-multi-assistant.md` is now "the project's sync command" instead of
  `cargo xtask sync-agents`, and `08-rules-evolution.md` says "package" where it said
  "crate".
- `.ai/project/10–14` written for this project: the repository map with the deferred-AI
  guardrail, the orchestrator commands and gate policy, domain rules (SI units, epoch-ms
  UTC timestamps, contract discipline, PLC-only actuator path, safety interlocks, async
  and Windows event-loop rules), progress tracking, and a command reference marked
  `tier: extended`.
- `CLAUDE.md` imports every module; `AGENTS.md` is generated by
  `python dev_tools_scripts_runner.py sync-agents`, a Python port of codepack's
  `cargo xtask sync-agents` with the same 30 KiB budget and tier rules.
- `.claude/` and `.codex/` carry mirrored project agents and skills.

**Why.** The owner asked for the project's evolution to be visible to AI agents as well
as to people, by analogy with codepack: rules, checklists, and state documents that
survive a lost conversation.

**Adapted, not copied.** Codepack's gate lives in a Rust `xtask`; here the gate is the
`quality-gate` script itself, so the orchestrator is the single implementation rather
than a door to one. Codepack's legacy-reference module has no counterpart — there is no
previous implementation to reproduce — and its place is taken by the command reference.

**Decided by.** Owner, 2026-09-14 (recorded in `docs/__arch__/open-questions.md`).
