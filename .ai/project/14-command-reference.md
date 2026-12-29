<!-- tier: extended -->

# Command Reference: Services, Stack, Contracts and Platform Notes

> **Essence.** Lookup material: the Compose stack with its ports and credentials, CI on this computer, running one service from the host, MQTT topics, code generation, the frontend, Windows notes. The policies are in `11-commands.md`.

## The local stack

```powershell
python dev_tools_scripts_runner.py dev-secrets        # once: .env with generated secrets
python dev_tools_scripts_runner.py stack up           # build and start profile `full`, wait for health
python dev_tools_scripts_runner.py stack up --profile core   # or infra (= --infra-only), observability
python dev_tools_scripts_runner.py stack status
python dev_tools_scripts_runner.py stack logs api-gateway
python dev_tools_scripts_runner.py stack check        # exposure rules of the Compose model
python dev_tools_scripts_runner.py smoke              # end-to-end check through the gateway
python dev_tools_scripts_runner.py demo               # plays the VISION §7 scenario, console can stay open
python dev_tools_scripts_runner.py stack down         # --volumes also wipes the databases
python dev_tools_scripts_runner.py backup             # databases into backups/<UTC stamp>/
python dev_tools_scripts_runner.py restore --list     # ... --from <stamp> puts one back
```

`backup` dumps PostgreSQL with `pg_dump` and InfluxDB with `influx backup`, each inside its
own container, so no password or token reaches a command line; the folder holds
`postgres.sql`, `influxdb/` and a manifest, and `backups/` is untracked. `restore` replaces
the live data and asks first (`--yes` skips the question): it stops api-gateway,
alert-manager, historian and opcua-server, restores both databases and starts them again —
run `smoke` afterwards. The PostgreSQL restore is one transaction: a failing step rolls it
back, skips the rest and restarts the services. A folder without its manifest, or one that
names another project, is refused unless `--force` is given. The InfluxDB restore is
`--full`, so the backup's tokens must match the `.env` the stack runs with; a backup and a
`dev-secrets` rerun do not mix. `.env` and backups are written for their owner only (0600,
0700) on POSIX.

`smoke` ends with a database step: inside the PostgreSQL container, in a transaction that
is rolled back, it proves the gateway role cannot update, delete or truncate `audit_log`
and that the triggers refuse even the owner. `--skip-database` leaves it out (a stack that
is not the local `cogniboiler` project). Before it, every query of every Grafana dashboard
runs through Grafana; `--skip-dashboards` leaves that out for a stack without the
`observability` profile.

The gateway seeds demo users `admin`, `engineer`, `operator` and `viewer` with the
`DEMO_*_PASSWORD` values from `.env`. A one-shot `migrate` service applies Alembic before
the gateway starts. InfluxDB and PostgreSQL read credentials only on first start: after
regenerating secrets, run `stack down --volumes`. PostgreSQL keeps its data in a volume named
after its major version (`postgresql_18_data`), because no version reads the files of another:
to carry data over a major upgrade, `backup` before it and `restore` after it. A latched E-Stop is kept on the volume
`plc_state` (from the host: `state/plc-controller`), so a unit left tripped is still tripped
after `stack down` and `stack up`: an engineer resets it.

Profiles: `infra` is Mosquitto, PostgreSQL and InfluxDB; `core` adds every service, `migrate`
and the console; `observability` is Prometheus, Grafana and InfluxDB; `full` is everything.
`status`, `logs` and `down` always use `full`. Images are
`${COGNIBOILER_REGISTRY:-cogniboiler}/<service>:${COGNIBOILER_TAG:-dev}` — one `Dockerfile`
target per Python service, `apps/web/Dockerfile` for the console. With
`COGNIBOILER_REGISTRY=ghcr.io/dimbo1324/cogniboiler` and `COGNIBOILER_TAG=vX.Y.Z`,
`stack up --no-build` pulls a published release instead of building. The release workflow,
started by hand on a tag `v*`, pushes the images by digest, scans them, then tags them and
makes the GitHub release. Base and third-party images are pinned by digest, so the first
`stack up` after a pin changes needs the internet once.

Seven Compose networks keep each container next to what it talks to; only plc-controller,
the gateway, the broker and Prometheus share `plant` with physics-engine. Every container
runs with `no-new-privileges` and memory and process limits; the services, the console,
Grafana and Prometheus drop every capability and run on a read-only root with a `tmpfs`
`/tmp`. The physics healthcheck requires the runtime status `running`.
`stack check` (a step of `ci`) and the scripts' tests check that every published port binds
127.0.0.1, no gRPC port is published and every long-running service has a healthcheck. Each asyncio service stops on SIGTERM through `run_service` and logs
`Stopping on SIGTERM`.

| Component | Host port | Notes |
| - | - | - |
| Mosquitto (MQTT) | 1883 | one account per service (`MQTT_<SERVICE>_PASSWORD` in `.env`) and a topic ACL; no anonymous clients, no WebSocket listener |
| InfluxDB 2 | 8086 | org and raw bucket (7 days) from `.env`; `sensors_1m` one-minute aggregates (90 days), set up by the historian |
| PostgreSQL 18 | 5432 | users, roles, sessions, append-only audit log, scenario runs; alarm lifecycle tables owned by alert-manager; the services connect as `cogniboiler_gateway` and `cogniboiler_alarms`, only `migrate` as the owner |
| Grafana 13 | 3000 | read-only provisioned datasources InfluxDB (uid `influxdb`) and Prometheus (uid `prometheus`); dashboards Process, Efficiency and emissions, Alarms, Platform; alert rules for a failed audit write and a reused refresh token; no calls to grafana.com |
| Prometheus | 9090 | profiles `observability` and `full`; scrapes `/metrics` of every service, 7 days |
| physics-engine gRPC | — | `PhysicsService` on :50052 inside the `plant` network only: publishing it would open a path to the valves around the PLC; it authenticates no caller |
| plc-controller gRPC | — | `PLCService` on :50051 inside the `plant` and `control` networks only; it authenticates no caller |
| alert-manager gRPC | — | `AlarmService` on :50053 inside the `services` network only |
| opcua-server | 4840 | `opc.tcp://localhost:4840/cogniboiler`; endpoints `None` (anonymous read; a password only encrypted with the server certificate) and `Basic256Sha256/SignAndEncrypt`; methods need a gateway user |
| web (nginx) | 8080 / 8443 | the console and the gateway's `/api`, `/auth`, `/health`, `/ready`, `/ws`, `/docs`; HTTPS with the self-signed `WEB_TLS_*` certificate; strict CSP without `unsafe-inline`; `/docs` and `/redoc` load pinned CDN files with SRI and need the internet |
| api-gateway | — | :8000 inside the network only (and its `/metrics`); reach it through nginx |
| web console | 5173 (dev) | Vite dev server on 127.0.0.1 proxies `/api`, `/auth`, `/health` and `/ws` to the gateway |

## CI on this computer

```powershell
python dev_tools_scripts_runner.py ci              # HEAD; or a branch, a tag, a commit
python dev_tools_scripts_runner.py ci --no-stack   # the sources only, no verdict
```

`ci` clones the commit into `.ci/<commit>/`, installs both lock files there and runs, phase by
phase, what `scripts/local_ci/config/ci.json` of that commit lists: the gate beside
`security-scan`; then the images, `stack check` and a stack of its own; then `smoke`, the
Playwright checks beside the scan of the images, `demo` beside the checks of the recorded demo, and
the log files of every service. Its stack is the Compose project `cogniboiler-ci` with
`docker-compose.ci.yml` laid over the usual file: console on 18080, Grafana on 13000, no other port,
all data in memory, images tagged `ci`. So it runs beside a developer's stack and leaves nothing to
wipe; two stacks at once need about 5 GB of memory. On a computer short of memory
`PYTEST_XDIST_AUTO_NUM_WORKERS=4` halves the test processes and leaves out no test. The verdict is
`.git/cogniboiler-ci/<commit>.json`. A failed run leaves its checkout in `.ci/`, with `logs/` and
Playwright's report. `COMPOSE_PROJECT_NAME` and `COGNIBOILER_COMPOSE_OVERRIDE` do the same for any
script by hand.

`security-scan` needs Docker and, for the advisories, the internet. Its scanners are pinned by
digest in `scripts/security_scan/config/scanners.json`; Trivy keeps its database in the volume
`cogniboiler-trivy-cache`.

## Running a service from the host

Start the infrastructure with `stack up --infra-only`, then, each in its own terminal:

```powershell
uv run --package physics-engine python -m physics_engine --speed 1   # --scenario hot_start, --paused
uv run --package plc-controller python -m plc_controller --physics-target localhost:50052
uv run --package historian python -m historian
uv run --package alert-manager python -m alert_manager               # AlarmService on :50053
uv run --package opcua-server python -m opcua_server                 # --gateway-url http://localhost:8080
uv run --package insight python -m insight                           # --model another.json
uv run --package api-gateway python -m api_gateway --port 8000         # or: uvicorn api_gateway.main:app --reload
```

Every service logs one JSON object per line (`timestamp` in UTC, `level`, `service`,
`logger`, `event`, `correlation_id`); `LOG_FORMAT=console` gives readable lines and
`LOG_LEVEL` the threshold. `LOG_DIR` adds a JSON file `<LOG_DIR>/<service>.log`, rotated by
size (`LOG_FILE_MAX_BYTES`, `LOG_FILE_BACKUPS`): the Compose stack sets it and mounts the
repository's `logs/`, which `stack up` creates (mode 1777 on POSIX); from the host, run a service with
`LOG_DIR=logs` to write there too. Each serves Prometheus metrics: the gateway at `/metrics` on its
own port, the others on `--metrics-port` (host defaults 9101 physics, 9102 PLC, 9103
historian, 9104 alert-manager, 9105 OPC UA, 9106 insight, bound to 127.0.0.1; 9100 on all interfaces in
Compose). A caller's `X-Correlation-ID` (or a new id) follows a request through gRPC
metadata and comes back in the response header.

A host-run service signs in to the broker with `MQTT_USERNAME` (default: its name) and
`MQTT_PASSWORD` from its environment; the gateway reads `.env` for its settings and needs
`DATABASE_URL` (there is no default). Host runs listen on 127.0.0.1 unless told otherwise:
physics-engine `--grpc-host`, opcua-server `--opc-host`, plc-controller and the gateway `--host`;
Compose passes `0.0.0.0` inside its private networks. A host-run
gateway listens on :8000, so point the console at it with `GATEWAY_URL=http://127.0.0.1:8000`. alert-manager refuses to
start until the migrations have created its tables (`stack up --infra-only` runs `migrate`
only with the full stack; from the host, apply `alembic upgrade head` first).

Simulation control for engineers is REST: `/api/v1/simulation/pause`, `/resume`, `/speed`,
`/step`, `/scenario`, `/faults` (the gateway calls the `PhysicsService` RPCs and records
scenario loads and fault changes in `scenario_runs`). Errors are Problem Details with a
stable `code`.

## MQTT topics

| Topic | Payload | Publisher → subscribers |
| - | - | - |
| `sensors/plant` | protobuf `PlantStatusMsg`, first in each step | physics-engine → historian, opcua-server, insight |
| `sensors/boiler` | protobuf `BoilerStateMsg` (measured values) | physics-engine → historian, opcua-server |
| `sensors/turbine` | protobuf `TurbineStateMsg` (measured values) | physics-engine → historian, opcua-server |
| `sensors/system/heartbeat` | text timestamp | physics-engine → nobody subscribes |
| `alerts/warning`, `alerts/critical` | JSON alarm condition, `state` active/cleared | plc-controller → alert-manager |
| `alerts/snapshot` | JSON active condition keys, every 10 s | plc-controller → alert-manager |
| `plc/events` | JSON PLC event | plc-controller → api-gateway (`/ws` plc), historian |
| `alarms/changes` | JSON alarm state change | alert-manager → api-gateway (`/ws` alarms), historian, opcua-server |
| `insights/diagnosis` | retained JSON diagnosis, on change and every 5 s | insight → api-gateway (`/ws` insights), historian |
| `status/physics-engine`, `status/plc-controller`, `status/insight` | retained `online`/`offline` | the service itself (MQTT will) → historian; `status/insight` also → api-gateway |

## Contracts and code generation

- Edit `shared/proto/cogniboiler.proto`, then `generate-proto`; commit both together. Its
  `--check` also has buf lint the contract (`shared/proto/buf.yaml`) and compare it with `main`:
  a field that is renumbered, retyped or removed fails the gate.
- Change a gateway route or schema, then `generate-openapi`: it rewrites
  `shared/openapi/api-gateway.json` and the console types `apps/web/src/api/schema.gen.ts`;
  commit them with the change. The console never declares a gateway shape by hand.
- Schema change: add an Alembic revision under `apps/api-gateway/migrations/versions/`,
  then `uv run --package api-gateway alembic -c apps/api-gateway/alembic.ini upgrade head`.

## The model of the early diagnosis

`train-diagnosis` runs about a thousand labelled episodes of the plant under the real PLC
(ten minutes on twelve processes), fits, sets the caution on a second set, tests on a third,
and writes `apps/insight/src/insight/model.json` and the figures of
`docs/architecture/diagnosis.md`: commit both together. `--reuse` trains on the episodes of the
last run in `ml/datasets/`, `--dry-run` changes nothing. A change of the plant model, the PLC's
loops, the instruments or the signals calls for it; `ml/diagnosis/tests/test_diagnosis_replay.py`
fails when the committed model no longer fits.

## Frontend

```powershell
pnpm --dir apps/web install
pnpm --dir apps/web dev          # http://localhost:5173
pnpm --dir apps/web run lint ; pnpm --dir apps/web run typecheck ; pnpm --dir apps/web run test
python dev_tools_scripts_runner.py console-e2e   # Playwright against the running stack
```

`demo` plays the five-minute scenario of VISION §7 through the gateway at `--speed` (10 by
default): nominal scenario, 300 MW, a quiet fault the early diagnosis finds (left out when
`insight` does not run), feedwater pump failure, warning and critical, trip,
acknowledgement, repair, E-Stop reset, back on load, then the audit log. It sets and leaves
the same starting state (nominal scenario, 250 MW demand, no fault, no latched trip, real
time), so two runs in a row tell the same story, and it fails when any service wrote an
`error` line into `logs/` while it ran.

`readme-media` takes the README's pictures from a running stack: the Playwright spec in
`apps/web/readme/` (its own `playwright.readme.config.ts`; neither `console-e2e` nor CI runs
it) plays the same demo, captures eight pictures and a frame of the operator's overview
every 1.5 s, and leaves the unit at nominal in real time. The script then writes
indexed-colour PNGs and `demo.gif` into `docs/images/`, trying the sizes in its
configuration until each file fits the 500 KiB large-file limit; `--skip-capture`
re-encodes the last capture. It needs Pillow from the development group and hands itself to
`uv run`.

`recorded-demo` is the demo that needs no installation: the console as plain files, with recorded
incidents in place of a gateway (`apps/web/src/recorded/`, built by `vite.recorded.config.ts` into
`dist-recorded/`). `record [incident …]` plays the stories of `apps/web/recorder/stories.ts` on a
running stack, three to five minutes each, and writes one file per incident; commit them with
the change that called for them: a new field of the contract (a test of the console fails), another
behaviour of the plant or of the diagnosis. `serve` shows the page on http://127.0.0.1:4174, `check`
runs its Playwright checks without a stack, as `ci` does. `publish` asks, then adds one commit with
the built files to `gh-pages`; GitHub Pages serves that branch once it is chosen in the settings of
the repository. Agents publish only on the owner's word.

`console-e2e` installs Playwright's Chromium on first use (`--no-install` skips it) and starts
the Vite dev server when no `--url` is given. Its demo check reloads the nominal scenario, runs
the simulation at 10×, trips and resets the unit, then restores real time. The checks sign in with the demo passwords from
`.env`; they never print them. The access token stays in memory and the refresh token in the
gateway's httpOnly cookie, so the console needs the gateway on the same origin (the Vite proxy,
or nginx in the stack).

## Platform notes

- **Windows event loop.** aiomqtt needs `add_reader()`; entry points pass
  `loop_factory=asyncio.SelectorEventLoop` on Windows. A new entry point must do the same.
- **A `.venv` held by VS Code.** Python extensions (Black Formatter, Pylance) run the
  project interpreter and restart it the moment it is killed, so `uv sync` cannot
  recreate `.venv` while VS Code is open. Close VS Code for the rebuild (found 2026-09-14).
  A rebuild that races VS Code can also leave `.venv` without `pyvenv.cfg`: the
  interpreter then runs as the base Python, and the commit hook fails with
  `No module named ruff` although `uv sync` reports nothing to do. Close VS Code
  and run `uv sync --all-packages` again (found 2026-09-19). Without closing it: Windows lets
  the running `.venv/Scripts/python.exe` be renamed, then `uv venv --allow-existing` and
  `uv sync --all-packages` rebuild the environment beside it (found 2026-12-28).
- **`localhost` is slow on Windows.** A client that tries `::1` first waits about two seconds
  before it falls back to IPv4, so scripts and configuration say `127.0.0.1` (found 2026-12-28).
- **Corepack picks pnpm by the working directory.** `pnpm --dir apps/web …` from the root runs
  whatever version was used last; the scripts start pnpm inside the package (found 2026-12-28).
- **Claude desktop app on Windows.** Commands an agent runs from the desktop app write to
  `%APPDATA%` and `%LOCALAPPDATA%` inside the app's package container, invisible outside
  it. Per-user tooling therefore goes outside AppData (`UV_PYTHON_INSTALL_DIR`,
  `UV_CACHE_DIR` in the user environment; `PLAYWRIGHT_BROWSERS_PATH` for Playwright's
  browsers). Such a session reaches only IPv4 loopback, which is why every dev server and
  published port binds 127.0.0.1. Docker Desktop started from such a session
  runs inside the container and its backend crashes on its AppData sockets: the owner
  starts Docker Desktop (found 2026-09-16).
- **App Control blocks the console scripts.** On this machine Windows App Control
  refuses to spawn `pytest.exe`, `ruff.exe` and `mypy.exe` from `.venv/Scripts`
  (`os error 4551`), at random and in the middle of a run. The same tool started as a
  module is allowed, so every gate step runs `uv run --no-sync python -m <tool>`; a step
  added later should do the same (found 2026-09-24).
- **Git Bash path conversion.** `git show origin/branch:path` gets mangled into a Windows
  path; prefix the command with `MSYS_NO_PATHCONV=1`.
- **Line endings.** The repository normalizes to LF (`.gitattributes`, `.editorconfig`, and every
  formatter).
