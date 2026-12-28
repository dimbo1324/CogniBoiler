# Project: CogniBoiler

A digital twin of a 300 MW gas-fired steam unit (boiler, turbine, virtual PLC) built as
Python microservices speaking MQTT, gRPC and OPC UA, with a historian, an authenticated API
and a web console. A portfolio project: it runs and demos end to end on one machine.

**AI is one small, optional part** (owner decision 2026-12-28): an advisory fault diagnosis,
roadmap stage S15.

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
- `apps/web` — the operator console (React + TypeScript + Vite, pnpm).
- `apps/ai-predictor`, `ml/` — placeholders until stage S15, **not** workspace members.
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

**Internal — everything in `docs/__arch__/`, written in Russian.** For the builders:
`VISION.txt` (the product vision), `ROADMAP.md` (stages and what is done),
`open-questions.md` (owner decisions). Nothing a user reads links to them.

**External — written in English.** For newcomers: `README.md` (the hub; every external
document is reachable from it) and `docs/architecture/`: `overview.md`, `invariants.md`,
`service-boundaries.md`.

- `VISION.txt` changes only when the product intent changes, by owner agreement.
- The no-new-docs exception (`03-scope-and-code-style.md`) covers `docs/architecture/`,
  `README.md` and `ROADMAP.md`.

## Language policy

- **English**: `.ai/`, `.claude/`, `.codex/`, `CLAUDE.md`, `AGENTS.md`,
  `task-checklist.md`, code, comments, commit messages, test names, UI copy, and every
  external document.
- **Russian**: the internal documents in `docs/__arch__/`, and reports to the owner.
- Do not mix languages inside one file.

## Product guardrails

- `physics-engine` is the only writer of process state; every other service observes.
- Every actuator command reaches the plant through `plc-controller`; nothing bypasses
  validation, the interlocks, or an active E-Stop.
- The whole platform starts with `stack up` on one machine and demos without internet.
- AI stays optional: no service may need it to start or to pass its tests, and it never sends a
  command to the plant.
- **Stage order in `docs/__arch__/ROADMAP.md` is binding.** Skipping ahead needs an owner
  decision recorded in `docs/__arch__/open-questions.md`.
