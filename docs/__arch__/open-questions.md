# Decisions of the owner and open questions

> The log of decisions that constrain the future of the project. A decision taken in a conversation
> and not written here does not exist: the next session will not know of it.
>
> The form of an entry: date, decision, reason, consequences. New entries go on top of their section.

## Decisions

### 2026-12-29 — How the recorded demo is built (S19)

**Decision.** The demo page is the console itself, unchanged, in front of a recording.

- **Real incidents, not invented numbers.** Three are recorded on a running stack: a feedwater pump
  failure with the trip and the way back, a burner that fouls quietly, an instrument that lies. The
  texts beside them state only what the plant, the PLC and the diagnosis do.
- **The recording stands in for the network**, below the console's own HTTP and WebSocket modules, so
  the page cannot drift away from the product: whatever the console learns, the page shows.
- **Never mistaken for a plant.** The player's bar is always there, and a command is refused with the
  reason.
- **GitHub Pages from the branch `gh-pages`**, filled by `recorded-demo publish` from this computer;
  no workflow of GitHub is needed for it.
- **Order of publishing:** the page first, then `main`: the README links to the page.
- **The notes of a release come from `CHANGELOG.md`.** GitHub writes its generated ones from pull
  requests, and this repository has none.

**Reason.** The approved plan of 2026-12-28 asks for a demo by link without installation; the way is
the assistant's choice.

### 2026-12-28 — How the new console is built (S17)

**Decision.** The mechanics follow the owner's sample; the code, the palette and the look are our own.

- **Tailwind 4 and zustand** come from the sample's stack; IBM Plex is served by the console itself.
- **No library that injects styles while running** (the sample's command list and notices): the
  policy of nginx allows styles from files only. Both are written by hand; dialogs are native.
- **Graphite with verdigris and a little copper.** Red and amber belong to alarms alone. Every text
  pair has a contrast of at least 4.5:1 in both themes.
- **Tiles change places on a full board** instead of refusing, and every move has a key.
- **`Ctrl K` never reaches the plant.** A command is given where its consequences are on screen.
- **An unacknowledged critical alarm flashes even with less motion asked for**: it is information.
- **Audit and Users became one workspace, Access;** the early diagnosis has one of its own.

**Reason.** Direct instruction of the owner, 2026-12-28 ("no full copy: change the palette, adjust the
look, keep the mechanics"); the way is the assistant's choice.

### 2026-12-28 — One language: English

**Decision.** Nothing in the repository is written in another language: documents, comments, the
catalog of the scripts, the assistants' rules, test data. The internal documents in
`docs/__arch__/` are translated and brought up to date. Reports to the owner in a conversation stay
in the owner's language.

**Reason.** Direct instruction of the owner, 2026-12-28.

**Consequences.** The script catalog has lost its Russian half and the switch between languages. The
gate has a check, `language`, that fails on a letter of another alphabet. The language policy of the
project map says the same. The status lines of finished stages in `ROADMAP.md` were condensed on the
way; their full text is in the history up to commit `4b24835`.

### 2026-12-28 — How the early diagnosis is built (S15)

**Decision.**

- **The live instruments scatter** like real ones, by a fraction of a percent. Exact readings made
  every comparison trivial and every figure about the diagnosis worthless. `--instrument-noise 0`
  gives the exact ones back.
- **The slow loops of the PLC read through input filters** of 4 to 10 s: without them the feedwater
  and spray valves trembled more than one full stroke a minute. Interlocks, the pressure guard and
  the turbine master read the instruments as they are.
- **The model is small and readable**: thirteen physical balances, a healthy baseline by least
  squares, a softmax. Boosted trees on the same numbers were no better in any way that matters.
- **It would rather be late than wrong**: its caution is set so that no healthy episode of the
  tuning set raises a finding, with a margin on top.
- **No gRPC `InsightService`.** The vision had reserved the name; one MQTT topic, one REST group and
  one WebSocket channel are enough, and a service without a gRPC client cannot call the PLC.
- **It never sees the answers.** Fault labels, true performance and wear travel in the same message
  and are not read; a test changes them all and expects the same observation.

**Reason.** The owner wants AI back, "a simple one" (2026-12-28); the way is the assistant's choice.

### 2026-12-28 — The end of the project: five steps, AI comes back, a console after a sample

**Decision.** The customer of the project has closed it, and the owner brings CogniBoiler to its
logical end as a portfolio piece. The approved plan:

1. Fix what the review of 2026-12-28 found: the swinging loops and the restart (D17), the E-Stop
   latch lost with a restart of the PLC (closes Q9), empty Grafana panels, outdated dependencies.
   Version 1.0.0 follows.
2. Bring AI back, a simple one: a small service of early fault diagnosis. It only advises; the PLC
   alone still leads to the actuators (I2, I7). Stage S15 is open.
3. Rebuild the console on the mechanics of the owner's sample repository: workspaces change
   sideways, a workspace is laid out in tiles, the page does not scroll. No full copy: a palette, a
   look and code of its own.
4. Take over from the same sample the code style, the configuration of the AI agents and the
   infrastructure that fits. Raise the whole stack to its newest versions.
5. Run CI on the developer's computer: the limits of GitHub are used up.

The story of the project, the work with AI agents and what may be said about the real site come at the
very end. For now the business logic and the look matter most.

**Reason.** Direct instruction of the owner, 2026-12-28.

**Consequences.** The local CI is a script and not a runner of GitHub on the owner's computer: the
repository is public, and somebody's pull request could run its code on such a runner. The rule "a
minimal console without decoration" does not bind stage S17, whose task is the look. The decisions of
2026-09-14 "AI is put off" and "The stack of the console" are replaced by this one.

### 2026-12-28 — The stack, the checks and the assistants' settings of S18

**Decision.** Taken while carrying out "take over from the sample, renew the stack, CI locally":

- **The local CI** is the command `ci`: a clean clone of one commit, the gate, the security scan, a
  Compose stack beside the usual one, checks in a browser. Its verdict lies in
  `.git/cogniboiler-ci/`, and the hook `pre-push` does not let `main` out without a green one. The
  workflows of GitHub are started by hand.
- **PostgreSQL 18** keeps its data in a new volume, `postgresql_18_data`: it cannot read the files of
  another version. The old volume `postgresql_data` is not deleted and stays as a spare.
- **Mosquitto 2.1 and InfluxDB 2.10** are the newest of their lines. There is no move to InfluxDB 3: it
  has no Flux, in which history, aggregates and dashboards are written.
- **ESLint, Prettier and the pre-commit framework** gave way to Biome, dprint, buf and hooks of our
  own. Most of the 102 known vulnerabilities in the Python lock file came with pre-commit.
- **Packages younger than a day are not installed**: pnpm 12 holds them back by itself, so "newest"
  here means "newest that is more than a day old".
- Not taken from the sample: a runner of GitHub on this computer, opengrep with its rules for Go and
  Kotlin, the owner's separate package of assignments.

**Reason.** Direct instruction of the owner, 2026-12-28; the way is the assistant's choice.

### 2026-09-27 — The audit is carried out whole, in waves, before D17

**Decision.** The project is corrected by the audit `docs/__arch__/AUDIT.md` (224 findings) without new
functions, by several agents in waves, each in a git worktree and a branch of its own; shared files are
changed by the lead alone, and every wave is merged after a full green gate. Findings marked as a
decision of the owner are done only in their safe part.

**Reason.** Direct instruction of the owner, 2026-09-27.

**Consequences.** Done 2026-10-02; what is left for the owner is Q10 to Q16. The audit itself had been
committed straight to `main` (`557bdcd`), past the branch rule; the owner chose not to rewrite history.

### 2026-09-26 — D17 is fixed before 1.0

**Decision.** The superheater and the restart after a trip are fixed before version 1.0; the way
around ("no faster than 3x after a reset") then leaves `demo` and the recording of the README.

**Reason.** Direct instruction of the owner, 2026-09-26. The demo of VISION §7 goes through this
restart.

**Consequences.** Closed in S16. The study at its start found a fourth sign: commands that reach the
plant one step late tripped the unit even at a steady load.

### 2026-09-20 — Backup and restore belong to 1.0

**Decision.** `backup` and `restore` are made before version 1.0. A copy is a folder
`backups/<UTC stamp>/` with a dump of PostgreSQL and a backup of InfluxDB; both commands run inside
their containers, so no password or token reaches a command line; a restore asks first and stops the
services that hold connections.

**Reason.** Direct instruction of the owner, 2026-09-20.

**Consequences.** `backups/` is not tracked. InfluxDB is restored with `--full`, so a copy belongs to
the `.env` it was taken with.

### 2026-09-19 — A trip is a warning; error is for failures only

**Decision.** A trip by an interlock or by hand and the latching of the E-Stop are the normal work of
the protection, and the PLC logs them as `warning`. `error` is for failures of the platform: lost
messages, an unwritten audit record, a dead loop, an unhandled exception.

**Reason.** VISION §10 asks for a demo without one error in the logs, and the demo ends in a trip.
Proposed by the agent, accepted by the owner.

**Consequences.** `demo` and the readiness checks treat every `error` line in `logs/*.log` as a defect.

### 2026-09-19 — As many tests as possible, logs in the project folder

**Decision.** Tests are written to the full (this lifts the decisions "no new tests" of 2026-09-15 and
2026-09-16; D11 and D2 are closed). Logs are kept in `logs/` of the repository: one JSON file per
service, rotated at 10 MiB, five files, switched on by `LOG_DIR`.

**Reason.** Direct instruction of the owner, 2026-09-19.

**Consequences.** New code comes with tests by the Definition of Done.

### 2026-09-18 — Delivery: an image per service, GHCR, a scan before publishing

**Decision.** Every Python service has its own target in `Dockerfile`, the console `apps/web/Dockerfile`;
images are named `ghcr.io/<owner>/cogniboiler/<service>`. A vulnerability that is HIGH or CRITICAL and
has a fix stops the publication. The images take the security updates of their system and hold no pip.

**Reason.** The owner's instruction to do S12; details by the agent.

**Consequences.** A new vulnerability in a base image can stop a publication until the image is
rebuilt; that is on purpose. Since S18 the checks run locally and publishing is started by hand.

### 2026-09-18 — The gateway only through nginx; OPC UA keeps an open endpoint

**Decision.** Port 8000 of the gateway is not published: browsers and tools go through nginx on 8080 and
8443, services through the Compose network. The gateway trusts `X-Forwarded-For` from private addresses
only. OPC UA keeps the endpoint `None` for anonymous reading, but takes a password there only encrypted
with the server's key; client certificates are accepted without a trust list, because the gateway
authenticates users by password. MQTT has no WebSocket listener.

**Reason.** The owner's instruction to do S11 (nginx and TLS, D13, D14); the variants are the agent's.

### 2026-09-18 — Two new invariants, and D15

**Decision.** `docs/architecture/invariants.md` gains I10 (the audit log only grows) and I11 (every write
from a protocol edge goes through the gateway). Emissions are made to match the fuel the model burns,
and net efficiency no longer rises at part load.

**Reason.** Direct instruction of the owner, 2026-09-18.

**Consequences.** The registry of invariants changes only by a decision of the owner. The calibration of
the unit did not move: only pairs of values changed whose products enter the balances. Sliding pressure
(Q5) remains a possible development.

### 2026-09-16 — Q1: the refresh token in an httpOnly cookie, and in the body

**Decision.** Every answer that issues a refresh token sets the cookie `cogniboiler_refresh` (httpOnly,
SameSite=Strict, Secure, Path=/auth). `/auth/refresh` and `/auth/logout` take the token from the body or,
without it, from the cookie. The body keeps it for clients that are not browsers. The console holds the
access token in memory and never stores the field of the body.

**Reason.** The question had to be closed before S5; by the agent, open to review by the owner.

**Consequences.** With several tabs, a token repeated within 5 s is only refused; the family is not
revoked.

### 2026-09-16 — OPC UA writes through the gateway as the user

**Decision.** The OPC UA server reads `PLCService` and `AlarmService` directly and runs its methods
through the REST API of the gateway with the token of the session's user. An anonymous session only
browses and reads.

**Reason.** One place that checks roles and writes the audit log: OPC UA must not become a second way to
the actuators.

**Consequences.** Writing over OPC UA needs a running gateway.

### 2026-09-16 — Holding the nominal state in AUTO is tested step by step

**Decision.** The test pauses the model, makes one step over gRPC and waits for the PLC's scan of that
step, for 600 s of plant time and with the old tolerances.

**Reason.** At 250x a slow computer skipped steps and the result depended on its speed (D2).

### 2026-09-15 — Q2: the alarm schema in the one Alembic chain

**Decision.** The chain stays in `api-gateway` and is applied by the service `migrate`. alert-manager
owns the alarm data, creates no schema and does not start without its tables.

**Consequences.** The gateway does not import `alert_manager` and works with alarms only through
`AlarmService`.

### 2026-09-15 — Q5: the load is controlled at constant pressure

**Decision.** The turbine master moves the turbine valve; the fuel holds the drum pressure with
feedforward from the load target; the pressure is constant (140 bar).

**Consequences.** Sliding pressure is a possible development after 1.0.

### 2026-09-15 — No pull requests: pushes and merges

**Decision.** A task is done in a branch of its own; after a green gate it is merged into `main` locally
with `git merge --ff-only`, and `main` is pushed to `origin`. An agent pushes only when the owner asked
for it in the current task.

**Reason.** Direct instruction of the owner, 2026-09-15.

**Consequences.** Force pushes to `main` stay closed on GitHub. The order of publishing is in
`.ai/project/11-commands.md`.

### 2026-09-14 — Rules for AI agents as a part of the repository

**Decision.** `.ai/` with universal and project modules, `CLAUDE.md`, a generated `AGENTS.md`, workspaces
for the assistants, `task-checklist.md`, internal documents in `docs/__arch__/` and an orchestrator of
scripts.

**Reason.** The evolution of the project must be visible to AI agents as well as to people.

### 2026-09-14 — Unfinished work merged, remote branches removed

**Decision.** `origin/helper` was merged into `main` as one commit without `certs/dev-jwt-*.pem`; the
condenser, emissions and wear models came over from `feature/phase-2-3-logic`; every remote branch but
`main` was deleted.

**Consequences.** A bundle of all of them is in `.git/backup/remote-branches-2026-09-14.bundle`. The keys
once committed to `helper` count as compromised and are used nowhere.

### Decisions that later ones replaced

| Date | Decision | Replaced by |
| - | - | - |
| 2026-09-18 | S6, S7, S9, S11 and S12 are built in this order, with tests | done |
| 2026-09-18 | Q3: the console draws its charts with uPlot | still true; S17 keeps it |
| 2026-09-16 | S5, S8 and S10 without new tests | 2026-09-19 |
| 2026-09-16 | asyncua 2.0.1, because 1.1.8 does not run on Python 3.14 | S18: asyncua 3 |
| 2026-09-15 | S2 to S4 without new tests | 2026-09-19 |
| 2026-09-14 | AI is put off; `ai-predictor` leaves the workspace | 2026-12-28 |
| 2026-09-14 | Python 3.14 everywhere | S18: Python 3.15 |
| 2026-09-14 | The work of that day goes straight into `main` | the branch rule |
| 2026-09-14 | The known AUTO defect is marked `xfail(strict=True)` | fixed in S2 and S3 |
| 2026-09-14 | The console on React, TypeScript 6 and Vite | S18: TypeScript 7, Biome |

## Open questions

Q1, Q2, Q3, Q5, Q6, Q7, Q8 and Q9 are closed by the decisions above; Q7 (are the packages in GHCR
public?) by a fact: they are, since the first publication of 2026-09-19.

### Q4 — Kubernetes in version 1.0

The candidate holds: 1.0 is Compose, Helm on kind is the optional stage S14.

### Q10 — Callers inside the platform are not authenticated (ARCH-01, PLC-06, PHY-05, ALM-02)

`PhysicsService`, `PLCService` and `AlarmService` do not check who calls them, and take `operator_id` on
the caller's word. What separates them is the Compose networks (only the PLC, the gateway, the broker and
Prometheus share `plant` with the physics) and the loopback binding of host runs. Candidates: a server
interceptor with a secret per service in the metadata, or mutual TLS. Both change the secrets and the way
to start.

### Q11 — A read-only InfluxDB token (PLAT-02, GW-API-08, HIST-02, ARCH-06)

The gateway, Grafana and the historian use one token with full rights, although the first two only read.
InfluxDB makes the value of a token itself, so it needs a way to be handed out. The scheme proposed: a
one-shot service creates a read-only authorization for the two buckets and writes it to a named volume;
Grafana reads it with `$__file{}`, the gateway through a setting `INFLUX_TOKEN_FILE`; `backup`, `restore`
and `dev-secrets` change with it.

### Q12 — Changes of contracts that were not made

Each one touches `cogniboiler.proto` or the MQTT messages, and so every consumer at once: fields outside
SI (hours, percent, kg/MWh: PHY-15, ARCH-10); four enums whose zero has a meaning, so that a field nobody
set reads as GOOD, AUTO, OPERATOR or RUNNING (SHR-07); shared labels of enums (DUP-09); a
`schema_version` in the JSON messages, and an end to alarm conditions without a `key` (ARCH-04, ALM-11);
the removal of `PLCService.StreamCommands`, which nobody uses (PLC-15).

### Q13 — Corrections in the registry of invariants

`docs/architecture/invariants.md` changes only by a decision of the owner. With the documentation
brought up to date on 2026-12-28 the "Enforced by" passages name what holds each invariant today; no
invariant itself was touched. Left for the owner: say in I3 that the write RPCs trust the network
(Q10), and decide whether `scenario_runs` belongs to the tables nobody may rewrite.

### Q14 — Behaviour left as it is

Each point would be new behaviour and not a correction: should a stopped physics loop end the process so
that Compose restarts it (PHY-02); an upper bound of the model step (PHY-07); should a failed instrument
outside the protection trip the unit (PLC-17); should commands be blocked while the live channel is away
(WEB-18); should `/ready` stay public (GW-API-07); `limit_conn` for `/ws` in nginx (GW-API-06);
`--forwarded-allow-ips` for nginx alone (GW-AUTH-10); should a lost alarm be raised from a snapshot
(ALM-01); a keyed digest of the body in the audit log instead of an empty field (GW-AUTH-01). The gateway
computes ratios of means over a range, although the table of boundaries forbids it KPI formulas
(ARCH-11): the candidate is to name this aggregation as its duty.

### Q15 — Infrastructure

Docker secrets and `*_FILE` instead of environment variables (PLAT-16); a shared package of test helpers
(TST-21, TST-23); `shared/generated` as a workspace package, so that the services need no
`sys.path.insert` (DUP-03). `AGENTS.md` fills its budget of 30 KiB: a longer rule needs another module to
move to the extended tier.

### Q16 — What only the owner can do

- Change the demo passwords (`dev-secrets`, then `stack down --volumes`): until GW-AUTH-01 was fixed, the
  audit log kept an unsalted SHA-256 of sign-in bodies, and the log only grows.
- Remove volumes left over from checks: `c1test-graf-data` and `mosquitto_log`.
- Switch on "Private vulnerability reporting" in the settings of the repository: `SECURITY.md` points to
  it.
- The scan of the history found one made-up InfluxDB password in commit `a5bd1a4` of 2026-09-14. It is
  accepted in `.gitleaksignore`; if it was ever used anywhere else, change it there.
