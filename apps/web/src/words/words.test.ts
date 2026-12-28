import { describe, expect, it } from "vitest";

import type { PlcEvent } from "@/api/types";
import { plcStatus } from "@/test/fixtures";
import { alarmReading, alarmTitle, resetBlockers, tripReason } from "./alarms";
import { eventLine } from "./events";
import { loopName, parameterName, scenarioName, targetName } from "./instruments";

function event(kind: string, detail: Record<string, unknown> = {}, by = "operator"): PlcEvent {
  return {
    event_id: `${kind}:1`,
    kind,
    source_service: "plc-controller",
    operator_id: by,
    detail,
    timestamp_ms: 1_789_700_000_000,
  };
}

describe("names", () => {
  it("are the operator's, and a name nobody foresaw is still readable", () => {
    expect(parameterName("water_level_m")).toBe("drum level");
    expect(parameterName("drum_level_quality")).toBe("drum level instrument");
    expect(parameterName("bearing_temp_k")).toBe("bearing temp");
    expect(targetName("steam")).toBe("turbine valve");
    expect(targetName("steam_temp")).toBe("main steam temperature");
    expect(scenarioName("steady_state")).toBe("Nominal load");
    expect(scenarioName("night_shift")).toBe("Night shift");
    expect(loopName("fuel_flow")).toBe("Fuel flow");
  });
});

describe("alarms", () => {
  it("say what is wrong in the units of the instruments", () => {
    const alarm = { parameter: "pressure_pa", direction: "high", value: 18.2e6, threshold: 18e6 };
    expect(alarmTitle(alarm)).toBe("Drum pressure high");
    expect(alarmReading({ ...alarm, unit: "Pa" })).toBe("182.00 bar, limit 180.00 bar");
  });

  it("speak of an instrument as of an instrument", () => {
    const doubt = { parameter: "drum_level_quality", direction: "high", unit: "", threshold: 1 };
    expect(alarmTitle(doubt)).toBe("Drum level instrument in doubt");
    expect(alarmReading({ ...doubt, value: 1 })).toBe("uncertain");
    expect(alarmReading({ ...doubt, value: 2 })).toBe("failed, its reading is frozen");
  });
});

describe("a trip", () => {
  const cause = { parameter: "water_level_m", value: 0.42, threshold: 0.5, timestamp_ms: 1 };

  it("names its cause", () => {
    expect(tripReason(plcStatus())).toBeNull();
    const tripped = plcStatus({ emergency_stop_active: true, trip_cause: cause });
    expect(tripReason(tripped)).toBe("Drum level at 0.42 m, limit 0.50 m");
    expect(tripReason({ ...tripped, trip_cause: null })).toBe("Tripped by hand");
    expect(tripReason({ ...tripped, trip_cause: { ...cause, parameter: "manual_trip" } })).toBe(
      "Tripped by hand",
    );
    expect(
      tripReason({ ...tripped, trip_cause: { ...cause, parameter: "latch_memory" } }),
    ).toContain("could not be read");
  });

  it("names what a reset waits for: the state to reach, once per value", () => {
    const condition = (parameter: string, direction: string, value: number, threshold: number) => ({
      key: `plc-controller:${parameter}:${direction}:${String(threshold)}`,
      parameter,
      severity: "critical",
      direction,
      value,
      threshold,
      message: `${parameter} ${direction}: ${String(value)} against ${String(threshold)}`,
      since_ms: 1,
    });
    const conditions = [
      condition("water_level_m", "low", 0.42, 0.5),
      condition("water_level_m", "low", 0.42, 2),
      condition("pressure_pa", "high", 18.5e6, 18e6),
      condition("pressure_pa", "high", 18.5e6, 16e6),
      condition("drum_level_quality", "high", 2, 2),
    ];
    const plc = plcStatus({
      emergency_stop_active: true,
      reset_blockers: [...conditions.map((item) => item.message), "no plant state received yet"],
      active_conditions: conditions,
    });
    expect(resetBlockers(plc)).toEqual([
      "Drum level above 2.00 m, now 0.42 m",
      "Drum pressure below 160.00 bar, now 185.00 bar",
      "Drum level instrument in order again",
      "No plant state received yet",
    ]);
  });
});

describe("events of the PLC", () => {
  it("read as sentences with units", () => {
    expect(
      eventLine(event("load_demand_changed", { load_w: 300e6, previous_load_w: 250e6 })),
    ).toEqual({ text: "Load demand 300.0 MW, was 250.0 MW", by: "operator", tone: "accent" });
    expect(
      eventLine(
        event("setpoints_changed", { pressure_pa: 14e6, water_level_m: 4.8, steam_temp_k: 811.15 }),
      ).text,
    ).toBe("New setpoints: drum pressure 140.00 bar, drum level 4.80 m, main steam 538.0 °C");
    expect(
      eventLine(
        event("interlock_tripped", { parameter: "water_level_m", value: 0.4, threshold: 0.5 }),
      ).text,
    ).toBe("The interlock tripped the unit. Drum level at 0.40 m, limit 0.50 m");
    expect(eventLine(event("mode_changed", { from: "auto", to: "manual" })).text).toBe(
      "Mode MANUAL",
    );
  });

  it("cover every kind the PLC knows, and survive one it does not", () => {
    for (const kind of [
      "manual_trip",
      "estop_restored",
      "estop_reset",
      "estop_reset_refused",
      "run_changed",
    ]) {
      expect(eventLine(event(kind)).text).not.toContain("_");
    }
    expect(eventLine(event("something_new")).text).toBe("Something new");
  });

  it("leave out names that are no person", () => {
    expect(eventLine(event("run_changed", {}, "physics-engine")).by).toBe("");
  });
});
