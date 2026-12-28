import { cleanup, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useActiveAlarms } from "@/alarms/queries";
import { fetchHistory } from "@/api/endpoints";
import type { Alarm, PlantState, PlcEvent } from "@/api/types";
import { useLive, useLiveStore } from "@/live/LiveProvider";
import { type LiveSnapshot, LiveStore } from "@/live/store";
import { useDeck } from "@/store/deck";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { alarm, diagnosis, live, plantState, plcStatus } from "@/test/fixtures";
import { button, region, renderWorkspace } from "@/test/page";
import { equipmentInAlarm, severityOn } from "./equipment";
import { Overview } from "./Overview";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return { ...original, fetchHistory: vi.fn() };
});

vi.mock("@/alarms/queries", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/alarms/queries")>();
  return { ...original, useActiveAlarms: vi.fn() };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn(), useLiveStore: vi.fn() }));

function condition(parameter: string, severity: "warning" | "critical", threshold = 0) {
  return {
    key: `k:${parameter}:${severity}`,
    parameter,
    severity,
    direction: "low",
    value: 0,
    threshold,
    message: `${parameter} ${severity}`,
    since_ms: 0,
  };
}

function renderOverview(
  snapshot: Partial<LiveSnapshot> = {},
  { alarms = [], isError = false }: { alarms?: Alarm[]; isError?: boolean } = {},
) {
  vi.mocked(useLive).mockReturnValue(live(snapshot));
  vi.mocked(useActiveAlarms).mockReturnValue({ data: alarms, isError } as unknown as ReturnType<
    typeof useActiveAlarms
  >);
  return renderWorkspace(<Overview />);
}

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useDeck.getState().reset();
  vi.mocked(useLiveStore).mockReturnValue(new LiveStore());
  vi.mocked(fetchHistory).mockResolvedValue({
    measurement: "boiler_sensors",
    start_ms: 0,
    end_ms: 1,
    window_s: 0,
    points: [],
  });
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("the mimic", () => {
  const text = (id: string) => screen.getByTestId(`mimic-${id}`).textContent;

  it("shows live values in the units an operator reads", () => {
    renderOverview({ plant: plantState(), plc: plcStatus() });
    expect(text("power")).toContain("300.0 MW");
    expect(text("drum-pressure")).toContain("140.0 bar");
    expect(text("drum-level")).toContain("4.80 m");
    expect(text("steam-temperature")).toContain("537.8 °C");
    expect(text("steam-flow")).toContain("882 t/h");
    expect(text("turbine-valve")).toContain("85 %");
    expect(text("fuel")).toContain("70.0 t/h");
  });

  it("marks a value whose instrument is not good", () => {
    const plant = plantState({
      sensors: [{ sensor_id: "drum_level", quality: "bad", measured_value: 0 }],
    });
    renderOverview({ plant, plc: plcStatus() });
    const level = screen.getByTestId("mimic-drum-level");
    expect(level.querySelector(".quality-bad")).not.toBeNull();
    expect(level.querySelector("title")?.textContent).toBe("The instrument is bad");
    expect(screen.getByTestId("mimic-drum-pressure").querySelector("title")).toBeNull();
  });

  it("marks the value and the equipment an alarm is about", () => {
    const { container } = renderOverview({
      plant: plantState(),
      plc: plcStatus({ active_conditions: [condition("water_level_m", "critical")] }),
    });
    const level = screen.getByTestId("mimic-drum-level");
    expect(level.querySelector(".tag-alarm")?.getAttribute("class")).toContain("critical");
    expect(container.querySelectorAll(".mimic .equipment.alarm-critical")).toHaveLength(1);
  });

  it("stands still when nothing flows, and burns only while there is fuel", () => {
    const { container } = renderOverview({ plant: plantState(), plc: plcStatus() });
    expect(container.querySelectorAll(".mimic .flame")).toHaveLength(3);
    expect(container.querySelectorAll(".mimic .flow").length).toBeGreaterThan(3);
    cleanup();
    const state = plantState();
    const stopped: PlantState = {
      ...state,
      boiler: { ...state.boiler, fuel_flow_kg_s: 0, feedwater_flow_kg_s: 0, spray_flow_kg_s: 0 },
      turbine: { ...state.turbine, steam_flow_kg_s: 0 },
      condenser: { ...state.condenser, heat_rejected_w: 0 },
    };
    const still = renderOverview({ plant: stopped, plc: plcStatus() });
    expect(still.container.querySelectorAll(".mimic .flame, .mimic .flow")).toHaveLength(0);
  });

  it("says when the unit is tripped", () => {
    renderOverview({
      plant: plantState(),
      plc: plcStatus({ emergency_stop_active: true, mode: "estop" }),
    });
    expect(screen.getByText("E-STOP: the fuel is shut off")).toBeDefined();
  });

  it("leads from a reading to its trend", async () => {
    renderOverview({ plant: plantState(), plc: plcStatus() });
    await userEvent.click(screen.getByRole("link", { name: "Drum level 4.80 m, open its trend" }));
    expect(screen.getByTestId("address").textContent).toBe("/trends");
    expect(useDeck.getState().wanted).toEqual({ board: "trends", tile: "drum_level" });
  });
});

describe("equipment in alarm", () => {
  it("is found by the PLC's conditions, critical over warning", () => {
    const conditions = [
      condition("water_level_m", "warning"),
      condition("pressure_pa", "critical"),
      condition("steam_temp_k", "warning"),
      condition("unknown_parameter", "critical"),
    ];
    expect(equipmentInAlarm(conditions)).toEqual({ drum: "critical", superheater: "warning" });
    expect(equipmentInAlarm([...conditions].reverse())).toEqual({
      drum: "critical",
      superheater: "warning",
    });
  });

  it("is told from the value the alarm is about", () => {
    const conditions = [
      condition("water_level_m", "warning", 2),
      condition("water_level_m", "critical"),
    ];
    expect(severityOn(conditions, "water_level_m")).toBe("critical");
    expect(severityOn(conditions, "pressure_pa")).toBeUndefined();
  });
});

describe("the overview", () => {
  const event: PlcEvent = {
    event_id: "mode_changed:1",
    kind: "mode_changed",
    source_service: "plc-controller",
    operator_id: "operator1",
    detail: { from: "auto", to: "manual", nested: { ignored: true } },
    timestamp_ms: 1_789_700_000_000,
  };

  it("waits for the first state of the plant", () => {
    renderOverview();
    expect(within(region("Process")).getByRole("status").textContent).toBe(
      "Waiting for the first state of the plant…",
    );
    expect(region("PLC").textContent).toContain("Waiting for the PLC…");
    expect(region("Active alarms").textContent).toContain("No alarm stands.");
  });

  it("shows the unit, its faults and the instruments in doubt", () => {
    const plant = plantState({
      faults: [
        {
          fault_id: "F1",
          kind: "sensor_drift",
          target: "drum_level",
          severity: 0.05,
          ramp_s: 0,
          started_at_s: 1,
          intensity: 1,
          label: "sensor_drift:drum_level",
        },
      ],
      sensors: [{ sensor_id: "drum_level", quality: "uncertain", measured_value: 4.9 }],
    });
    renderOverview({ plant, plc: plcStatus() });
    expect(screen.getByTestId("scenario").textContent).toBe("Nominal load");
    expect(screen.getByTestId("active-faults").textContent).toBe("Instrument drifts");
    expect(region("Unit").textContent).toContain("Instrumentsdrum level uncertain");
    expect(region("Unit").textContent).toContain("3:09:42, 1× real time");
    expect(screen.getByTestId("plc-load-demand").textContent).toBe("300.0 MW");
  });

  it("lists the alarms, the gravest first, and flashes the one nobody has seen", () => {
    renderOverview(
      { plant: plantState(), plc: plcStatus() },
      {
        alarms: [
          alarm({ id: 1 }),
          alarm({
            id: 2,
            severity: "critical",
            parameter: "pressure_pa",
            direction: "high",
            unit: "Pa",
            value: 190e5,
            threshold: 180e5,
          }),
        ],
      },
    );
    const lines = within(region("Active alarms")).getAllByRole("listitem");
    expect(lines[0]?.textContent).toBe(
      "Drum pressure high, 190.00 bar, limit 180.00 bar. Not acknowledged",
    );
    expect(lines[0]?.className).toContain("flashing");
    expect(lines[1]?.className).not.toContain("flashing");
  });

  it("says when the alarms cannot be read, and never that there are none", () => {
    renderOverview({}, { isError: true });
    expect(within(region("Active alarms")).getByRole("alert").textContent).toContain(
      "The alarms are missing",
    );
    expect(screen.queryByText("No alarm stands.")).toBeNull();
  });

  it("says why the unit is tripped and what a reset waits for", () => {
    const blocker = condition("water_level_m", "critical", 0.5);
    renderOverview({
      plc: plcStatus({
        mode: "estop",
        emergency_stop_active: true,
        trip_cause: { parameter: "water_level_m", value: 0.48, threshold: 0.5, timestamp_ms: 1 },
        active_conditions: [{ ...blocker, value: 0.3 }],
        reset_blockers: [blocker.message],
      }),
    });
    expect(within(region("PLC")).getAllByRole("status").at(-1)?.textContent).toBe(
      "Drum level at 0.48 m, limit 0.50 m. A reset waits for: Drum level above 0.50 m, now 0.30 m.",
    );
  });

  it("carries the early diagnosis in short", () => {
    renderOverview({ insight: { available: true, diagnosis: diagnosis() } });
    const early = region("Early diagnosis");
    expect(early.textContent).toContain("Burner fouling94 % sure");
    expect(within(early).queryByRole("meter")).toBeNull();
    expect(within(early).getByRole("link", { name: "why" })).toBeDefined();
  });

  it("keeps the events of the PLC on the shelf until they are wanted", async () => {
    renderOverview({ plant: plantState(), plc: plcStatus(), events: [event] });
    await userEvent.click(button(screen.getByRole("list", { name: "Shelf" }), "PLC events"));
    expect(region("PLC events").textContent).toContain("Mode MANUAL");
    expect(region("PLC events").textContent).toContain("operator1");
  });
});
