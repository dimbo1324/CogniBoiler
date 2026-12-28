# CogniBoiler Service Boundaries

Which service owns which responsibility. New logic goes to the owning service and is never
duplicated across services. Invariants I1–I3 in `invariants.md` rest on this table.

## Ownership

| Service | Owns | Must not own |
| - | - | - |
| `physics-engine` | Process state, the integration step, the live runtime and simulation control (pause, speed, scenarios), faults and instrument behaviour, MQTT telemetry, `PhysicsService` | Control policy, operator auth, alarm routing |
| `plc-controller` | Control intent: load demand, setpoints, AUTO/MANUAL/ESTOP, coordinated control loops, safety interlocks, E-Stop latch and reset permission, validated command forwarding, alarm condition detection, PLC events | Canonical process state, HTTP/auth, alarm lifecycle, telemetry storage |
| `alert-manager` | Alarm lifecycle: activation, acknowledgement, return to normal, history; the `alarm_events` and `alarm_transitions` data; `AlarmService` | Process state, authentication, control, deciding what is an alarm condition |
| `historian` | Time-series recording in InfluxDB: telemetry, KPIs, scenario and fault labels, alarm changes and PLC events as history; the retention and downsampling policy | Control decisions, alarm policy, computing KPIs (physics owns the heat balance) |
| `opcua-server` | Projection of plant, PLC and alarm state to OPC UA clients; OPC UA methods, forwarded to the gateway as the signed-in user | Authorization decisions and audit (the gateway's), direct commands to the PLC or the alarm service, persistence |
| `insight` | The early diagnosis: how the readings of the unit fit each other, the finding, its reasons and the advice in words; the model file it ships with | Anything that acts: no command, no client for the PLC or the plant, no alarm; reading fault labels or true values of the simulation; persistence (the historian's) |
| `api-gateway` | The edge for people and the authority for users: sessions, RBAC, audit, users, scenario-run records, REST and WebSocket channels, orchestration of calls; the Alembic migration chain | The integration step, PLC internals, alarm state, KPI formulas |
| `web` (`apps/web`, served by nginx) | Presentation: screens, unit conversion for display; the edge for browsers: static files, the proxy to the gateway's public routes, security headers, TLS | Business rules, authorization decisions |

## Command and state flow

1. `api-gateway` authenticates and authorizes the caller, audits the request, and forwards a
   control request to `plc-controller`.
2. `plc-controller` validates it, applies the interlocks, and forwards the accepted command
   to `physics-engine`.
3. `physics-engine` applies it on the next step and publishes the resulting state through
   `PhysicsService` and MQTT.
4. `plc-controller` scans every published state; `historian` and `opcua-server` consume
   telemetry as observers only.
5. `plc-controller` publishes alarm conditions; `alert-manager` owns the alarms they become,
   and the gateway reads and acknowledges them only through `AlarmService`. Nobody but the
   physics engine mutates the simulator; the gateway reaches its simulation controls
   (pause, speed, scenarios, faults) for engineers, never its valves.
6. `insight` stands beside this flow, not in it: it reads telemetry and publishes advice. What
   follows from it goes through a person and steps 1–3.
7. An OPC UA method is not a second path: `opcua-server` signs its user in at the gateway and
   calls the same REST routes as the console, so steps 1–3 and the audit apply unchanged.

## Recorded boundary notes

- The migration chain for every PostgreSQL table, alarm tables included, lives in
  `apps/api-gateway/migrations` and is applied by the `migrate` job; alert-manager owns the
  alarm data but not the chain (decision in the internal decision log, Q2). Only that job
  connects as the owner of the tables: the gateway and alert-manager have roles limited to
  their own tables (migration 0004), and a new table grants its rights in its migration.
- Each service speaks MQTT under its own account and may publish only its contract topics
  (the broker's ACL); a new topic needs its ACL entry in the same change.
- `plc-controller` imports `physics_engine` only in its tests, as an in-process plant; the
  dependency is a development group, not a runtime dependency. `ml/diagnosis`, which trains the
  model of `insight`, runs the plant and the PLC in process too; nothing of it is shipped.
- `opcua-server` reads `PLCService` and `AlarmService` directly (observation) but writes only
  through the gateway (decision 2026-09-16 in the internal decision log).
- The internal gRPC services trust their network: `PhysicsService`, `PLCService` and
  `AlarmService` authenticate no caller, and the `operator_id` in a request is what the
  caller asserts. What keeps other containers away is the Compose networks — only
  plc-controller, the gateway, the broker and Prometheus share the `plant` network with
  physics-engine — and the rule that only the gateway, after its role check and audit,
  calls a write RPC. Caller authentication is an open owner decision.
