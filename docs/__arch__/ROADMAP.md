# ROADMAP: the stages that bring CogniBoiler to version 1.0

> **What this file is for.** The plan: **what** is built, **in which order** and **what is done**.
> The intent of the product is in [VISION.txt](VISION.txt), the rules for AI agents in `AGENTS.md`
> and `CLAUDE.md`, the owner's decisions in [open-questions.md](open-questions.md).
>
> **This file is the source of truth about progress.** An agent in a new session finds out here where
> the project stands.

- **Project:** CogniBoiler, a digital twin of a 300 MW power unit (a portfolio project)
- **Stack:** Python 3.15 (uv workspace) · FastAPI · gRPC · MQTT · OPC UA · PostgreSQL · InfluxDB ·
  Grafana · React + TypeScript + Vite · Docker Compose · CI on the developer's computer
- **AI:** one small optional service, stage S15 (owner decision 2026-12-28)

---

## 0. How to use this file

### Status lines

A stage may carry a status under its heading:

```text
**Status.** <what was delivered: services, endpoints, screens, tests>, <date and time>
```

- A stage **with a `**Status.**` line** is done.
- **The first stage without one, in the order below,** is next.
- A part of a stage is noted the same way, with an honest list of what is **not** in it.

### The order is binding

`S0 → S1 → … → S13`, then the finale `S16 → S18 → S15 → S17 → S19` (decision of 2026-12-28). A
later stage starts before what it depends on only by a decision of the owner in `open-questions.md`.

### What "done" means

Every point of "Done when" holds, the full gate and `ci` are green, `docs/architecture/overview.md`
is up to date, and the `**Status.**` line is here.

---

## 1. The stages at a glance

| # | Stage | Depends on | Status |
| - | - | - | - |
| S0 | Foundation: rules for agents, the script orchestrator, the gate | — | done |
| S1 | A working stack: secrets, images, migrations, health, smoke, a console shell, CI | S0 | done |
| S2 | Physics: balance, virtual time, scenarios and faults | S1 | done |
| S3 | The PLC: control and safety of its own, load following | S2 | done |
| S4 | Alarms: lifecycle, AlarmService | S3 | done |
| S5 | API gateway: tokens, users, audit, WebSocket channels | S4 | done |
| S6 | Console: sign-in, mimic, trends, alarms | S5 | done |
| S7 | Console: control, engineer, audit, users; Playwright | S6 | done |
| S8 | Historian and Grafana: aggregation, KPIs, dashboards | S2 | done |
| S9 | Observability: JSON logs, correlation ids, metrics, Prometheus | S5 | done |
| S10 | OPC UA: the whole address space, methods | S4 | done |
| S11 | Security and hardening | S7 | done |
| S12 | Delivery: images, end-to-end checks, GHCR, release by tag | S7 | done; no release by tag yet |
| S13 | Demo and documentation | S8–S12 | closes with the publishing of S19 |
| S16 | A stable unit, the E-Stop latch, the dashboards | S3, S8 | done 2026-12-28 |
| S18 | The newest stack, code style, assistants' rules, CI on this computer | S16 | done 2026-12-28 |
| S15 | A simple AI: early fault diagnosis | S16 | done 2026-12-28 |
| S17 | The console: workspaces side by side, tiles | S15, S18 | done |
| S19 | A demo without installation, documentation, version 1.0.0 | S17 | built; publishing and the story wait for the owner |
| S14 | Kubernetes and Helm | S12 | optional, after 1.0 (decision 2026-12-28) |

---

## 2. The stages

The status lines of S0 to S13 are condensed; the full records of their checks are in the history of
this file up to commit `4b24835`.

### S0 — Foundation

**Goal.** A repository in which people and AI agents work by one set of rules and one check.

**Status.** Work from the remote branches merged and the branches removed (a bundle of them in
`.git/backup/`); rule modules in `.ai/`, `CLAUDE.md`, a generated `AGENTS.md`, agents and skills;
the orchestrator with ten scripts and their tests; `VISION.txt`, this file, `open-questions.md` and
`docs/architecture/` — 2026-09-14.

---

### S1 — A working stack

**Goal.** One command starts the whole platform; a developer and CI check it the same way.

**Status.** `docker-compose.yml` without a secret in it (`dev-secrets` writes `.env`), images that run
without root from the lock file, a one-shot `migrate`, a healthcheck on every long-running service,
ports on 127.0.0.1 only, the `smoke` script, the shell of the console in the gate. The first run found
two defects of the history endpoint and a broken log of the historian. Checked on clean volumes
2026-09-15T03:55:37-03:00; CI green on GitHub 2026-09-15T12:46:08-03:00.

---

### S2 — Physics: balance, time, scenarios

**Goal.** A stable and repeatable model (defects D1 and D2).

**Done when.** The nominal state stands for 8 h of plant time at nominal valves; every fault moves the
unit the right way; no test depends on the speed of the computer.

**Status.** The model conserves energy and is calibrated on the design heat balance of a 300 MW unit
(19.5 kg/s of gas, 245 kg/s of steam at 140 bar and 811 K, stack gas at 443 K, condenser at 6 kPa):
furnace, superheater, evaporator bank, economizer, a drum with the heat of its metal, spray, a choked
turbine valve, drum safety valves. Properties of water and steam come from IAPWS-IF97 tables, a step
takes 0.6 ms instead of 66. A solver finds the balance: 8 h without drift. A deterministic
`PlantSimulator` under a runtime with pause, single steps, speed and scenarios; six scenarios, six
kinds of fault with labels; condenser, emissions and wear in the live loop —
2026-09-15T13:58:49-03:00 (`039329e`, `c43d66a`).

**Corrected 2026-09-18 (D15).** One definition of the fuel: natural gas (92 % CH₄) with inerts, 42
MJ/kg, 14.44 kg of air and 2.343 kg of CO₂ per kg. CO₂ per unit of electricity went from 642 to 547
kg/MWh. The turbine valve throttles (Stodola) and the cylinder loses efficiency at part load: the heat
rate is 9803 kJ/kWh at 300 MW, 9781 at its best (275 MW) and 9994 at 180 MW.

---

### S3 — The PLC: the only way to control

**Goal.** Honest control of the unit (D3, D6).

**Status.** Control and safety moved into `plc_controller`, which does not import `physics_engine`. One
scan per published plant state. Coordinated control: the turbine master on power with a pressure
guard, the boiler master on fuel with feedforward and a firing limit, a three-element drum level,
spray, ramped targets (30 MW/min, 5 bar/min), bumpless takeover. AUTO, MANUAL and ESTOP, interlocks
armed by operating state, a response to a trip that depends on its cause, a reset only once the cause
is gone. Alarm conditions with a deadband, snapshots and events on MQTT. 250→300 MW with a dip of 1.2
bar and ±0.01 m of level — 2026-09-15T17:27:34-03:00 (`c43d66a`).

---

### S4 — Alarms

**Status.** ACTIVE_UNACK → ACTIVE_ACK → CLEARED, and CLEARED_UNACK; one open alarm per condition (a
partial unique index), a hold of 3 s against chatter, reconciliation from snapshots, a history of
transitions; revision 0002; `AlarmService` on :50053, changes on `alarms/changes`. The gateway does not
import `alert_manager` any more (D4). The demo ran end to end on the stack 2026-09-15T17:50:17-03:00
(`4e6fbe0`).

---

### S5 — API gateway

**Status.** Sessions are families of refresh tokens with rotation: a used token that comes back closes
the family. Every request is checked against the database, so a blocked account, a changed role or
password and a sign-out act at once. The refresh token also travels in an httpOnly cookie (Q1).
Throttled sign-in with one answer for every refusal; user administration; an audit log of every change,
sign-in and refusal that triggers keep append-only (D5); Problem Details; `/ready`; `/ws` with channels
and a token in the first frame; the simulation for engineers and the log of runs; history at automatic
resolution — 2026-09-16T16:32:57-03:00 (`6a5e5d0`), checked on the stack 2026-09-18T04:40:00-03:00.

---

### S6 — Console: watching

**Status.** The gateway's contract is committed and the console's types come from it (D12). One HTTP
module, one WebSocket client; sign-in, a live SVG mimic, trends of 18 parameters with history and KPIs,
alarms with acknowledgement and a horn; one module of units; light and dark —
2026-09-18T09:54:35-03:00 (`c38205f`). Stage S17 replaces the look and the navigation of this console.

---

### S7 — Console: control and administration

**Status.** Control with a confirmation and the PLC's answer for every command; the engineer's screen;
audit, users, platform. What a role may not do is hidden, and the gateway refuses it anyway. Sixteen
Playwright checks, the demo among them, played by three users at once —
2026-09-18T10:21:40-03:00 (`174dc0b`).

---

### S8 — Historian and Grafana

**Status.** `PerformanceMsg`: efficiencies, heat rates and CO₂ from the heat balance of the step. The
historian records plant status, all boiler and turbine values, simulation events, alarm changes, PLC
events and availability; 7 days of raw data, 90 days of one-minute aggregates. Four dashboards,
`GET /api/v1/kpi` — 2026-09-16T16:48:51-03:00 (`13a5314`).

---

### S9 — Observability

**Status.** The package `shared/observability`: one JSON line per record, a correlation id that follows
a request through gRPC, interceptors, metrics on every service, Prometheus in Compose, the Platform
dashboard — 2026-09-18T14:36:18-03:00 (`4c21876`). Log files in `logs/`, rotated by size —
2026-09-19T09:25:54-03:00.

---

### S10 — OPC UA

**Status.** 84 read-only variables in ten folders with units and instrument quality as status codes; PLC
and alarm folders; six methods that run through the gateway as the signed-in user, with their role and
in the audit log (D9) — 2026-09-16T17:00:49-03:00 (`eb15633`).

---

### S11 — Security and hardening

**Status.** A broker account and an ACL for every service; nginx in front of the console and the API
with a strict CSP and HTTPS; database roles for the gateway and alert-manager that may not touch the
audit log (D13, revision 0004); OPC UA with a certificate and Basic256Sha256, a password in clear is
refused (D14); 30 vulnerable packages updated; images without root and without a secret —
2026-09-18T15:17:25-03:00 (`4b6600e`, `8901c59`).

---

### S12 — Delivery

**Status.** One Dockerfile with a target per service, built by uv from the lock file alone; Compose
profiles; images as `${COGNIBOILER_REGISTRY}/<service>:${COGNIBOILER_TAG}`. The first publication:
seven images in GHCR, 2026-09-19T07:24:05Z (Q7). Since S18 the checks run on this computer and the
workflows of GitHub are started by hand. There has been no release by a tag `v*`.

---

### S13 — Demo and documentation

**Goal.** The script `demo`, a README with pictures, an architecture that is up to date, the criteria of
VISION §10 checked.

**Progress; not a status: the stage closes with the publishing of S19.**

- 2026-09-19, readiness: 4 min 34 s from a clean clone to a green `smoke` on an empty Docker;
  restarts of the stack and of each database survived; physics-engine now reconnects after a restart
  of the broker; `smoke` asks for telemetry of the last 30 s.
- 2026-09-20, `demo`, `backup` and `restore`; the package `shared/runtime`; `plc_controller` split by
  meaning; names in Flux queries escaped where the query is built.
- 2026-09-26, the README rewritten for a stranger; screenshots and a GIF taken by `readme-media`.
- 2026-09-27 to 2026-10-02, the audit `AUDIT.md`: of 224 findings 188 fixed, 26 in part, 10 left to
  the owner (Q9 to Q16). A NaN in a measurement trips the unit instead of opening the fuel valve;
  seven Compose networks; containers without capabilities on a read-only root; typed MQTT payloads.
  Tests of the services 1034 → 1994, coverage 97.4 → 98.9 %.

---

### S16 — A stable unit, the E-Stop latch, the dashboards

**Goal.** The unit behaves like a real one on any computer, and the latch survives a restart of the PLC.

**Done when.** The valves stand still at a steady load; commands up to four steps late do not trip the
unit; the restart after a reset runs at the full speed of the demo; a restarted PLC stays latched;
`smoke` runs the query of every panel.

**Status.** Done 2026-12-28 (`15df385`).

- **The superheater** has two masses of metal, before the spray and after it: 255 t of steel, a time
  constant of about 100 s each at nominal flow. Main steam is measured after the spray and before the
  turbine valve.
- **The turbine** expands along interpolated isobars: a steady point exists at any cooling water, and a
  step of a transient takes 0.4 ms instead of 10.
- **The loops** are tuned with a margin for lateness (a gain per scan of 0.3 instead of 1.25 to 1.9).
  The load ramp waits for the boiler while the pressure guard holds the valve.
- **The E-Stop latch** and its cause live in a file on the volume `plc_state`; a damaged file counts as
  a latched trip (Q9).
- **Grafana**: five panels had been broken since 2026-09-16 by numbers Flux cannot read.
- **The demo** runs its restart at full speed: 2 min 10 s instead of 3 min 37 s (D17).

---

### S18 — Stack, code style, assistants' rules, CI on this computer

**Done when.** `security-scan` finds nothing but what is written down with a reason; the full gate and
the local CI are green.

**Status.** Done 2026-12-28 (branch `chore/stack-and-tooling`):

- **Stack.** Python 3.15, asyncua 3, SQLAlchemy 2.1, FastAPI 0.170; TypeScript 7, Vite 8.4, React
  Router 8.5; PostgreSQL 18 (a new volume, `postgresql_18_data`), InfluxDB 2.10, Mosquitto 2.1,
  Grafana 13.4, Prometheus 3.17, Node 26, Debian trixie. Images pinned by digest.
- **Vulnerabilities.** 102 in the Python lock file, one left: Pillow, without a fix so far, accepted
  until 2027-03-31. None that can be fixed, HIGH or CRITICAL, in our images.
- **Style.** Lines of 100, ruff with rules about security and complexity, Biome instead of ESLint and
  Prettier, dprint for documents and configuration, buf for the contract. Entry points only start.
- **The gate** takes 2 min 10 s instead of 8 min 11 s.
- **CI** (`ci`): a clean clone, the gate, the scans, a stack beside the usual one, 22 checks in a
  browser, the demo; under nine minutes. The hook `pre-push` lets `main` out only with its green
  verdict.
- **Assistants.** Rule modules, working modes and the protection of `main` as in the owner's sample;
  `.codex/` generated from `.claude/`.

---

### S15 — A simple AI: early fault diagnosis

**Goal.** The name stops being a promise: the platform notices a fault before the PLC has a reason for
an alarm, and says what it looks like.

**Done when.** A report shows how many faults are found, how soon and with how many false alarms on
episodes the model never saw; without the service the platform works as before (I7).

**Status.** Done 2026-12-28 (branch `feat/insight-service`):

- **Service `insight`.** Every ten seconds of plant time it judges the last minute of telemetry,
  names one of sixteen faults with its reasons and says what to check first. MQTT
  `insights/diagnosis`, REST `/api/v1/insights` and `/findings`, WebSocket channel `insights`,
  history in InfluxDB, two Grafana panels, metrics. No client for the PLC or the plant.
- **Figures** on 284 episodes the model had never seen: 159 of 164 faults found, half of them
  within 86 s; 150 named right at once, 157 five minutes later; no false alarm in 80.5 hours of
  healthy running with load changes, new targets, work by hand and restarts. In 134 of 164 episodes
  it was earlier than the PLC, or the PLC raised no alarm at all. The page for readers is
  `docs/architecture/diagnosis.md`.
- **Plant and PLC.** Instruments scatter like real ones; the slow loops read them through input
  filters, protection does not.
- **Tools.** `train-diagnosis` repeats the whole training in ten minutes; `demo` shows a fault the
  PLC cannot see; `smoke` checks the service. mypy now follows the imports inside every service.

---

### S17 — The console: workspaces side by side, tiles

**Goal.** The mechanics of the owner's sample, with a look and code of its own.

**Contents.** Workspaces on a horizontal ring; tiles on a grid that can be moved, resized, put on a
shelf and opened full; a map of the workspaces; a command palette; a curtain between two panes;
settings. Every function of the old console, and the diagnosis of S15. Values and events in the words
of an operator.

**Done when.** No workspace makes the page scroll from 1024×768 to 1920×1080; the demo runs in a
browser; Playwright is green.

**Status.** Done 2026-12-28 (branch `feat/tile-console`): eight workspaces (Overview, Trends, Alarms,
Diagnosis, Control, Engineer, Access, Platform) on a ring; a 12 × 8 board whose tiles move, change
places, push, go to a shelf and open full, by hand and by key; map, command list, settings, curtain,
bars that fold away; a new process mimic. Layouts and looks are kept in the browser. 400 unit tests
and 33 Playwright checks, among them five window sizes, the policy of nginx, less motion, focus in
dialogs and the demo played by three users.

---

### S19 — A demo without installation, documentation, version 1.0.0

**Contents.** A build of the console that plays recorded incidents, for GitHub Pages. README,
architecture, screenshots and GIF from the new console. The criteria of VISION §10 checked. The story
of the project at the very end, by a separate word of the owner.

**Status.** Built 2026-12-29 (branch `feat/recorded-demo`); publishing and the story wait for the
owner's word.

- **The recorded demo.** The console in front of a recording instead of a gateway
  (`apps/web/src/recorded/`): three incidents recorded from the running platform, a player with the
  story, no network at all. Script `recorded-demo` (`record`, `serve`, `check`, `publish`); its browser
  checks are a step of `ci`.
- **Found while recording.** In the live stack the diagnosis called the pump failure of the demo a
  drifting flow meter, every time: the plant publishes the moment of a fault twice, and the second
  message was taken. Fixed, with a replay test. The PLC logged a standing condition ten times a second;
  now it does so once.
- **Version 1.0.0** in every package, one home for the number, `CHANGELOG.md` as the notes of the
  release.

| Criterion of VISION §10 | How it was checked |
| - | - |
| A clean clone comes up healthy | `ci`: a fresh clone, both lock files, `dev-secrets`, `stack up`, `smoke` |
| The demo by hand and by script, no error in the logs | Playwright plays it with three users; `demo` fails on an `error` line of any service |
| Nominal stable for 8 hours, AUTO holds the load | `test_eight_hours_at_nominal_end_where_they_began`: 250 MW within 1 %, level within 4 cm, no alarm |
| Everything of §5.7 works with roles | Playwright, 33 checks with four roles; the gateway's tests of every role |
| The audit log cannot be rewritten, no secret in repository or images | `smoke` tries it as the gateway and as the owner; gitleaks over the whole history; `.dockerignore` |
| Gate, smoke and Playwright green, images ready | `ci`, with a scan of every image |
| A stranger understands the project in 15 minutes | README: five commands to a running stack, or the recorded demo without any |
| Every known defect closed or carried over | §3 below: D16 is open until the gateway is scaled; Q10 to Q13 in `open-questions.md` wait for the owner |

---

### S14 — Kubernetes and Helm (optional, after 1.0)

**Contents.** A Helm chart and a deployment on kind with the same images.

---

## 3. Known defects and debt

| # | Defect | Where | Closed in |
| - | - | - | - |
| D1 | The nominal state was not in balance; AUTO did not hold it | physics-engine, plc-controller | S2, S3 |
| D2 | Integration tests ran on real time | `apps/plc-controller/tests` | 2026-09-19: the plant steps with the scan |
| D3 | Control and safety lived in `physics_engine` | plc-controller | S3 |
| D4 | The gateway imported `alert_manager.models`; `create_all` instead of migrations | api-gateway, alert-manager | S4 |
| D5 | The audit log was not protected in the database | PostgreSQL | S5 |
| D6 | Nobody controlled the load in AUTO | plc-controller | S3 |
| D7 | Secrets in Compose; MQTT without authentication | infrastructure | S1, S11 |
| D8 | No console, no Playwright | apps/web, CI | S6, S7, S12 |
| D9 | OPC UA without valves, PLC mode, alarms and methods | opcua-server | S10 |
| D10 | Unstructured logs, no metrics | every service | S9 |
| D11 | The logic of S2 to S5, S8 and S10 without tests | every service, web | 2026-09-19: 367 → 998 tests |
| D12 | The OpenAPI contract was neither committed nor checked | api-gateway, scripts | S6 |
| D13 | Services connected to PostgreSQL as the owner of the tables | PostgreSQL, Compose | S11 |
| D14 | OPC UA without a security policy. Client certificates are still accepted without a trust list | opcua-server | S11 |
| D15 | Emissions did not match the fuel; efficiency rose at part load | physics-engine | 2026-09-18 |
| D16 | **Open.** Sign-in throttling lives in one gateway process: several workers would count apart | api-gateway | when the gateway is scaled |
| D17 | The superheater at low steam flow, an unstable restart after a trip | physics-engine, plc-controller | S16 |
