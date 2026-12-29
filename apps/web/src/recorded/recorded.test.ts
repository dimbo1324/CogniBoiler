// The recorded demo without its page: packed frames, the clock, what was known at a moment, and the
// gateway and the WebSocket as the console finds them. The recording here is forty seconds long and
// made up, so that every number in it can be told in advance.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as endpoints from "@/api/endpoints";
import type { ApiError } from "@/api/http";
import { RealtimeClient } from "@/api/realtime";
import type { AlarmDetail, AuditEntry, DataFrame, PlantState } from "@/api/types";
import { alarm, diagnosis, plantState, plcStatus } from "@/test/fixtures";
import { answer, newVisitor, READ_ONLY } from "./gateway";
import { install } from "./install";
import { pack, type Timed, unpack } from "./packed";
import { alarmThen, findingsThen, historyThen, kpiThen } from "./past";
import { type Opened, open, RECORDING_VERSION, type Recording } from "./recording";
import { catchUp } from "./socket";
import { Tape } from "./tape";

const T0 = 1_789_700_000_000;
const SECOND = 1000;

function at(second: number): number {
  return T0 + second * SECOND;
}

/** A unit that gains a megawatt a second. */
function state(second: number): PlantState {
  const plant = plantState({ timestamp_ms: at(second) });
  const powerW = (250 + second) * 1e6;
  return {
    ...plant,
    turbine: { ...plant.turbine, electrical_power_w: powerW },
    performance: {
      ...plant.performance,
      electrical_power_w: powerW,
      fuel_heat_input_w: 625e6,
      heat_to_cycle_w: 500e6,
    },
    emissions: { ...plant.emissions, nox_ppmv: 40 + second, co2_kg_s: 40 },
  };
}

function each<T>(seconds: readonly number[], make: (second: number) => T): Timed<T>[] {
  return seconds.map((second) => ({ atMs: at(second), data: make(second) }));
}

// Raised at 10 s, acknowledged at 20 s, over at 30 s.
const raised: AlarmDetail = {
  alarm: alarm({
    id: 7,
    severity: "critical",
    state: "CLEARED",
    value: 0.46,
    raised_at_ms: at(10),
    acknowledged: true,
    acknowledged_at_ms: at(20),
    acknowledged_by: "operator",
    cleared: true,
    cleared_at_ms: at(30),
    updated_at_ms: at(30),
  }),
  transitions: [
    { id: 1, from_state: null, to_state: "ACTIVE_UNACK", at_ms: at(10), value: 0.46 },
    { id: 2, from_state: "ACTIVE_UNACK", to_state: "ACTIVE_ACK", at_ms: at(20), value: 0.46 },
    { id: 3, from_state: "ACTIVE_ACK", to_state: "CLEARED", at_ms: at(30), value: 0.6 },
  ].map((item) => ({
    alarm_id: 7,
    actor: "x",
    comment: null,
    ...item,
  })) as AlarmDetail["transitions"],
};

function audited(id: number, second: number, overrides: Partial<AuditEntry> = {}): AuditEntry {
  return {
    id,
    user_id: 2,
    username: "operator",
    role: "operator",
    ip_address: "172.18.0.1",
    method: "POST",
    endpoint: "/api/v1/commands/load",
    request_body_hash: null,
    response_status: 200,
    duration_ms: 12,
    timestamp_ms: at(second),
    detail: null,
    outcome: "accepted",
    ...overrides,
  };
}

const SECONDS = Array.from({ length: 41 }, (_, second) => second);

function recording(overrides: Partial<Recording> = {}): Recording {
  return {
    version: RECORDING_VERSION,
    id: "test",
    title: "A test",
    summary: "Forty seconds",
    commit: "abc1234",
    startMs: at(0),
    opensAtMs: at(5),
    endMs: at(40),
    moments: [
      { atMs: at(5), title: "Quiet.", text: "Nothing happens.", look: "/" },
      { atMs: at(10), title: "An alarm.", text: "Look at it.", look: "/alarms" },
    ],
    events: [
      {
        atMs: at(12),
        data: {
          event_id: "e1",
          kind: "mode_changed",
          source_service: "plc-controller",
          operator_id: "operator",
          detail: { to: "manual" },
          timestamp_ms: at(12),
        },
      },
    ],
    alarmChanges: [],
    alarms: [raised],
    findings: [
      {
        label: "burner_fouling",
        title: "Burner fouling",
        confidence: 0.9,
        evidence: "colder",
        since_ms: at(15),
        last_seen_ms: at(35),
        run_id: 1,
        scenario: "steady_state",
      },
    ],
    runs: [
      {
        id: 1,
        kind: "scenario",
        scenario: "steady_state",
        run_id: 1,
        fault_id: null,
        fault_label: null,
        severity: null,
        simulation_time_s: 0,
        user_id: 3,
        username: "engineer",
        at_ms: at(1),
      },
    ],
    audit: [
      audited(1, 2),
      audited(2, 8, { username: "engineer", endpoint: "/api/v1/simulation/faults" }),
      audited(3, 9, { response_status: 403, outcome: "refused" }),
      audited(4, 25),
    ],
    users: [
      {
        id: 1,
        username: "admin",
        role: "admin",
        is_active: true,
        created_at_ms: 1,
        last_login_at_ms: null,
        open_sessions: 1,
      },
    ],
    scenarios: { scenarios: [], current: "steady_state" },
    platform: {
      readiness: { status: "ready", components: [], checked_at_ms: at(0) },
      telemetry_age_s: 0.4,
      websocket_clients: 1,
    },
    plant: pack(each(SECONDS, state)),
    plc: pack(each([0, 11], (second) => plcStatus({ mode: second > 0 ? "manual" : "auto" }))),
    insight: pack(
      each([0, 15, 30], (second) => ({
        available: true,
        diagnosis: diagnosis({
          suspicion: second > 0 ? 0.9 : 0.01,
          since_ms: second > 0 ? at(15) : null,
          confidence: second > 0 ? (second < 30 ? 0.57 : 0.9) : null,
        }),
      })),
    ),
    ...overrides,
  };
}

/** A tape whose wall clock the test turns by hand. */
function tapeAt(second: number, opened: Opened = open(recording())) {
  const wall = { ms: 0 };
  const tape = new Tape(opened, () => wall.ms);
  tape.jump(at(second));
  return { tape, wall };
}

describe("packed frames", () => {
  it("come out as they went in", () => {
    const frames = each(SECONDS, state);
    const back = unpack<PlantState>(pack(frames));
    expect(back).toHaveLength(frames.length);
    expect(back.map((frame) => frame.atMs)).toEqual(frames.map((frame) => frame.atMs));
    const last = back.at(-1)?.data;
    expect(last?.turbine.electrical_power_w).toBe(290e6);
    expect(last?.boiler.pressure_pa).toBe(14_000_000);
    expect(last?.timestamp_ms).toBe(at(40));
  });

  it("keep five digits of a measurement and every digit of a whole number", () => {
    const [frame] = unpack(
      pack([{ atMs: 0, data: { level: 4.809437, pressure: 13_989_214.6, at: T0 } }]),
    );
    expect(frame?.data).toEqual({ level: 4.8094, pressure: 13_989_000, at: T0 });
  });

  it("keep only what changed", () => {
    const { paths, next } = pack(each(SECONDS, state));
    expect(paths.map((path) => path.join(".")).sort()).toEqual([
      "emissions.nox_ppmv",
      "performance.electrical_power_w",
      "timestamp_ms",
      "turbine.electrical_power_w",
    ]);
    expect(next[0]?.[0]).toBe(SECOND);
  });

  it("replace a list that grew, and a value that became something else", () => {
    const frames = [
      { atMs: 0, data: { list: [1], cause: null as unknown } },
      { atMs: 1, data: { list: [1, 2], cause: { value: 0.46 } } },
      { atMs: 2, data: { list: [], cause: null } },
    ];
    expect(unpack(pack(frames))).toEqual(frames);
  });

  it("do not share anything: a frame stays what it was when the next one is made", () => {
    const [first, second] = unpack<{ a: { b: number } }>(
      pack([
        { atMs: 0, data: { a: { b: 1 } } },
        { atMs: 1, data: { a: { b: 2 } } },
      ]),
    );
    expect([first?.data.a.b, second?.data.a.b]).toEqual([1, 2]);
  });

  it("may be none", () => {
    expect(unpack(pack([]))).toEqual([]);
  });
});

describe("a recording", () => {
  it("of another version is refused instead of misread", () => {
    expect(() => open(recording({ version: RECORDING_VERSION + 1 }))).toThrow("version 2");
  });

  it("has all channels in one row, in the order they were sent", () => {
    const { frames } = open(recording());
    expect(frames.map((frame) => frame.ts_ms)).toEqual(
      [...frames.map((frame) => frame.ts_ms)].sort((a, b) => a - b),
    );
    expect(new Set(frames.map((frame) => frame.channel))).toEqual(
      new Set(["telemetry", "plc", "insights"]),
    );
  });
});

describe("the tape", () => {
  it("stands where a visitor comes in, runs with the wall clock, and stops at the end", () => {
    const wall = { ms: 0 };
    const tape = new Tape(open(recording()), () => wall.ms);
    wall.ms = 3 * SECOND;
    expect(tape.now()).toBe(at(5));
    tape.play();
    wall.ms = 5 * SECOND;
    expect(tape.now()).toBe(at(7));
    wall.ms = 3600 * SECOND;
    expect(tape.now()).toBe(at(40));
    expect(tape.over).toBe(true);
  });

  it("changes its speed without a jump", () => {
    const { tape, wall } = tapeAt(10);
    tape.play();
    wall.ms = 2 * SECOND;
    tape.setSpeed(2);
    expect(tape.now()).toBe(at(12));
    wall.ms = 3 * SECOND;
    expect(tape.now()).toBe(at(14));
    tape.pause();
    wall.ms = 9 * SECOND;
    expect(tape.now()).toBe(at(14));
  });

  it("jumps within its bounds, and counts the jumps", () => {
    const { tape } = tapeAt(10);
    const seen = vi.fn();
    tape.subscribe(seen);
    const { run } = tape.snapshot();
    tape.jump(at(999));
    expect(tape.now()).toBe(at(40));
    // The past before the opening fills the charts, but is not played.
    tape.jump(at(0));
    expect(tape.now()).toBe(at(5));
    expect(tape.snapshot().run).toBe(run + 2);
    expect(seen).toHaveBeenCalledTimes(2);
  });
});

describe("what was known then", () => {
  it("tells an alarm from its transitions", () => {
    expect(alarmThen(raised, at(9))).toBeNull();
    expect(alarmThen(raised, at(12))?.alarm).toMatchObject({
      state: "ACTIVE_UNACK",
      acknowledged: false,
      acknowledged_by: null,
      cleared: false,
      cleared_at_ms: null,
    });
    const seen = alarmThen(raised, at(22));
    expect(seen?.alarm).toMatchObject({ state: "ACTIVE_ACK", acknowledged_by: "operator" });
    expect(seen?.transitions).toHaveLength(2);
    expect(alarmThen(raised, at(30))?.alarm).toEqual(raised.alarm);
  });

  it("tells a finding as sure as the diagnosis was then, not as it was in the end", () => {
    const opened = open(recording());
    expect(findingsThen(opened, at(14))).toEqual([]);
    expect(findingsThen(opened, at(20))).toMatchObject([
      { label: "burner_fouling", confidence: 0.57, last_seen_ms: at(20) },
    ]);
    expect(findingsThen(opened, at(40))).toMatchObject([{ confidence: 0.9, last_seen_ms: at(35) }]);
  });

  it("has a history no further than the range, and thins it to what was asked for", () => {
    const opened = open(recording());
    const ask = (limit: number) =>
      historyThen(opened, "turbine_sensors", ["electrical_power_w"], at(10), at(19), limit).points;
    expect(ask(600).map((point) => point.values?.electrical_power_w)).toEqual(
      [260, 261, 262, 263, 264, 265, 266, 267, 268, 269].map((mw) => mw * 1e6),
    );
    expect(ask(5)).toHaveLength(5);
    const suspicion = historyThen(opened, "diagnosis", ["suspicion"], at(0), at(40), 600);
    expect(suspicion.points.map((point) => point.values?.suspicion)).toEqual([0.01, 0.9, 0.9]);
  });

  it("forms the KPIs as the gateway does: ratios of means", () => {
    const kpi = kpiThen(open(recording()), at(0), at(40));
    // 250 to 290 MW, 270 on the average.
    expect(kpi.samples).toBe(41);
    expect(kpi.mean_electrical_power_w).toBeCloseTo(270e6);
    expect(kpi.net_efficiency).toBeCloseTo(270 / 625);
    expect(kpi.boiler_efficiency).toBeCloseTo(0.8);
    expect(kpi.plant_heat_rate_j_per_j).toBeCloseTo(625 / 270);
    expect(kpi.co2_intensity_kg_per_j).toBeCloseTo(40 / 270e6);
    expect(kpi.peak_nox_ppmv).toBe(80);
  });

  it("has no KPI where there is nothing, or where the unit did not generate", () => {
    expect(kpiThen(open(recording()), at(100), at(200))).toMatchObject({
      samples: 0,
      mean_electrical_power_w: null,
      net_efficiency: null,
      peak_nox_ppmv: null,
    });
    const idle = each([0, 1], (second) => {
      const plant = state(second);
      return { ...plant, performance: { ...plant.performance, electrical_power_w: 0 } };
    });
    const kpi = kpiThen(open(recording({ plant: pack(idle) })), at(0), at(1));
    expect(kpi.net_efficiency).toBeNull();
    expect(kpi.boiler_efficiency).toBeCloseTo(0.8);
  });
});

describe("the recorded gateway", () => {
  let restore: () => void = () => undefined;
  const visitor = newVisitor();

  function goLive(second: number) {
    const { tape, wall } = tapeAt(second);
    restore = install(() => tape, visitor);
    return { tape, wall };
  }

  beforeEach(() => {
    visitor.setState({ role: "admin" });
  });

  afterEach(() => {
    restore();
    vi.useRealTimers();
  });

  it("puts the page into the time of the recording, and back again", () => {
    const before = Date.now;
    goLive(12);
    expect(Date.now()).toBe(at(12));
    restore();
    expect(Date.now).toBe(before);
  });

  it("lives in the present until something plays, and lets other files through", async () => {
    const file = vi.fn(() => Promise.resolve(new Response("file")));
    const browser = window.fetch;
    window.fetch = file;
    restore = install(() => null, visitor);
    expect(Math.abs(Date.now() - (performance.timeOrigin + performance.now()))).toBeLessThan(
      SECOND,
    );
    restore();
    const { tape } = tapeAt(0);
    restore = install(() => tape, visitor);
    expect(await (await fetch("/assets/pump-failure.json")).text()).toBe("file");
    expect(file).toHaveBeenCalledTimes(1);
    restore();
    window.fetch = browser;
  });

  it("answers every question the console can ask", async () => {
    goLive(25);
    const page = { limit: 50, offset: 0 };
    const active = await endpoints.fetchActiveAlarms();
    expect(active.map((item) => [item.id, item.state])).toEqual([[7, "ACTIVE_ACK"]]);
    expect((await endpoints.fetchAlarmHistory(page)).total).toBe(1);
    expect((await endpoints.fetchAlarmHistory({ ...page, severity: "warning" })).total).toBe(0);
    expect((await endpoints.fetchAlarm(7)).transitions).toHaveLength(2);
    const history = await endpoints.fetchHistory("plant_status", ["nox_ppmv"], 0, at(99), 600);
    expect(history.points.at(-1)?.timestamp_ms).toBe(at(25));
    expect((await endpoints.fetchKpi(0, at(99))).samples).toBe(26);
    const [finding] = await endpoints.fetchFindings(0, at(99), 50);
    // It still stands, so it was last seen now.
    expect(finding?.last_seen_ms).toBe(at(25));
    expect((await endpoints.fetchScenarios()).current).toBe("steady_state");
    expect((await endpoints.fetchScenarioRuns(20, 0)).items).toHaveLength(1);
    expect((await endpoints.fetchUsers(50, 0)).total).toBe(1);
    expect((await endpoints.fetchPlatform()).readiness.checked_at_ms).toBe(at(25));
  });

  it("does not know the future", async () => {
    goLive(5);
    expect(await endpoints.fetchActiveAlarms()).toEqual([]);
    expect(await endpoints.fetchFindings(0, at(99), 50)).toEqual([]);
    expect((await endpoints.fetchAudit({ limit: 50, offset: 0 })).items.map((e) => e.id)).toEqual([
      1,
    ]);
    await expect(endpoints.fetchAlarm(7)).rejects.toMatchObject({ code: "alarms.not_found" });
  });

  it("filters the audit log as the gateway does, the newest first", async () => {
    goLive(30);
    const ids = async (filter: Partial<endpoints.AuditFilter>) =>
      (await endpoints.fetchAudit({ limit: 50, offset: 0, ...filter })).items.map((e) => e.id);
    expect(await ids({})).toEqual([4, 3, 2, 1]);
    expect(await ids({ username: "engineer" })).toEqual([2]);
    expect(await ids({ endpoint: "/api/v1/commands" })).toEqual([4, 3, 1]);
    expect(await ids({ minStatus: 400 })).toEqual([3]);
    expect(await ids({ fromMs: at(5), toMs: at(10) })).toEqual([3, 2]);
    expect(await ids({ limit: 2, offset: 1 })).toEqual([3, 2]);
  });

  it("refuses every command and says why", async () => {
    goLive(5);
    const commands = [
      endpoints.setLoadDemand(1),
      endpoints.resetEmergencyStop(),
      endpoints.acknowledgeAllAlarms(),
      endpoints.pauseSimulation(),
      endpoints.clearAllFaults(),
      endpoints.updateUser(1, { is_active: false }),
    ];
    for (const outcome of await Promise.allSettled(commands)) {
      expect(outcome.status).toBe("rejected");
      const { reason } = outcome as PromiseRejectedResult;
      expect((reason as ApiError).problem.detail).toBe(READ_ONLY);
    }
  });

  it("says so when it was asked something nobody recorded", () => {
    const { tape } = goLive(5);
    const reply = answer(tape, visitor, "GET", new URL("http://x/api/v1/new-route"), null);
    expect(reply.status).toBe(404);
  });

  it("lets anybody in by the name of a role, and out again", async () => {
    goLive(5);
    expect(await endpoints.refreshSession()).toMatchObject({ username: "visitor", role: "admin" });
    await endpoints.signOut(null);
    await expect(endpoints.refreshSession()).rejects.toMatchObject({
      code: "auth.refresh_missing",
    });
    await expect(endpoints.signIn("nobody", "x")).rejects.toMatchObject({
      code: "auth.invalid_credentials",
    });
    expect((await endpoints.signIn("operator", "whatever")).role).toBe("operator");
    expect((await endpoints.refreshSession()).role).toBe("operator");
  });

  it("plays the live channels through the console's own client", async () => {
    vi.useFakeTimers();
    const { tape, wall } = goLive(12);
    const frames: DataFrame[] = [];
    const states: string[] = [];
    const client = new RealtimeClient({
      url: "ws://recorded/ws",
      channels: ["telemetry", "plc"],
      maxRateHz: 2,
      token: () => "recorded",
      handlers: {
        frame: (frame) => frames.push(frame),
        state: (state) => states.push(state),
        unauthorized: () => Promise.resolve("ended"),
        resync: () => undefined,
      },
    });
    client.start();
    await vi.advanceTimersByTimeAsync(0);
    expect(states).toEqual(["connecting", "live"]);
    // The state of the moment, and what the PLC had done until then; nothing of a channel nobody
    // asked for.
    expect(frames.map((frame) => [frame.channel, frame.kind, frame.ts_ms])).toEqual([
      ["plc", "event", at(12)],
      ["telemetry", "state", at(12)],
      ["plc", "status", at(11)],
    ]);
    tape.play();
    wall.ms += 3 * SECOND;
    await vi.advanceTimersByTimeAsync(100);
    expect(frames.slice(3).map((frame) => frame.ts_ms)).toEqual([at(13), at(14), at(15)]);
    client.stop();
    wall.ms += 9 * SECOND;
    await vi.advanceTimersByTimeAsync(SECOND);
    expect(frames).toHaveLength(6);
  });

  it("starts nobody with an empty console", () => {
    const { frames } = open(recording());
    expect(catchUp(frames, at(40)).map((frame) => frame.kind)).toEqual([
      "event",
      "state",
      "status",
      "state",
    ]);
  });
});
