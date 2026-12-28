import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  resetEmergencyStop,
  sendValveCommand,
  setControlMode,
  setLoadDemand,
  updateSetpoints,
} from "@/api/endpoints";
import { ApiError } from "@/api/http";
import type { CommandAck, PlcStatus, Role } from "@/api/types";
import { forgetCommands } from "@/commands/log";
import { useLive } from "@/live/LiveProvider";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { live, plcStatus } from "@/test/fixtures";
import { answer, button, region, renderWorkspace, retype } from "@/test/page";
import { Control } from "./Control";
import { LIMITS, readInRange } from "./limits";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return {
    ...original,
    resetEmergencyStop: vi.fn(),
    sendValveCommand: vi.fn(),
    setControlMode: vi.fn(),
    setLoadDemand: vi.fn(),
    updateSetpoints: vi.fn(),
  };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn() }));

const session = vi.hoisted(() => ({ role: "operator" as Role }));

vi.mock("@/session/SessionProvider", async () => {
  const roles = await import("@/session/roles");
  return {
    useCan: (permission: Parameters<typeof roles.can>[1]) => roles.can(session.role, permission),
  };
});

const accepted: CommandAck = { accepted: true, reason: "", timestamp_ms: 1 };
const TRIPPED = { emergency_stop_active: true, mode: "estop" } as const;

function renderControl(role: Role, plc: PlcStatus | null = plcStatus()) {
  session.role = role;
  vi.mocked(useLive).mockReturnValue(live({ plc }));
  return renderWorkspace(<Control />);
}

const dialogGone = () =>
  waitFor(() => {
    expect(screen.queryByRole("dialog")).toBeNull();
  });

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  forgetCommands();
  for (const command of [
    setLoadDemand,
    setControlMode,
    sendValveCommand,
    updateSetpoints,
    resetEmergencyStop,
  ]) {
    vi.mocked(command).mockResolvedValue(accepted);
  }
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("command limits", () => {
  it("match the gateway's validation in display units", () => {
    expect(readInRange("300", LIMITS.loadMw)).toBe(300);
    expect(readInRange("300.1", LIMITS.loadMw)).toBeNull();
    expect(readInRange("49.9", LIMITS.pressureBar)).toBeNull();
    expect(readInRange("185", LIMITS.pressureBar)).toBe(185);
    expect(readInRange("0.5", LIMITS.levelM)).toBe(0.5);
    // 848 K, the gateway's ceiling for the steam temperature setpoint.
    expect(readInRange("574.85", LIMITS.steamTempC)).toBe(574.85);
    expect(readInRange("575", LIMITS.steamTempC)).toBeNull();
  });

  it("refuse what is not a number", () => {
    for (const text of ["", "  ", "abc", "Infinity"]) {
      expect(readInRange(text, LIMITS.valvePct)).toBeNull();
    }
  });
});

describe("who may do what", () => {
  it("waits for the PLC before offering commands", () => {
    renderControl("operator", null);
    expect(screen.getByRole("status").textContent).toBe("Waiting for the PLC…");
    expect(screen.queryByRole("region")).toBeNull();
  });

  it("gives an operator load, mode, trip and valves, but no setpoints or reset", () => {
    renderControl("operator", plcStatus(TRIPPED));
    for (const name of ["Load", "Mode", "Emergency stop", "Manual valves", "Control loops"]) {
      expect(region(name)).toBeDefined();
    }
    expect(screen.queryByRole("region", { name: "Setpoints" })).toBeNull();
    expect(screen.queryByRole("button", { name: /Reset E-Stop/u })).toBeNull();
    expect(region("Emergency stop").textContent).toContain("An engineer resets the trip.");
  });

  it("gives an engineer the setpoints, and the reset only while tripped", () => {
    renderControl("engineer");
    expect(region("Setpoints")).toBeDefined();
    expect(screen.queryByRole("button", { name: /Reset E-Stop/u })).toBeNull();
    cleanup();
    renderControl("engineer", plcStatus(TRIPPED));
    expect(button(region("Emergency stop"), "Reset E-Stop…")).toBeDefined();
  });
});

describe("the load", () => {
  it("is changed after a question, in watts; a cancel sends nothing", async () => {
    renderControl("operator");
    const load = region("Load");
    await retype(within(load).getByLabelText("New demand [MW]"), "250");
    await userEvent.click(button(load, "Set load…"));
    const dialog = screen.getByRole("dialog", { name: "Set the load to 250.0 MW" });
    expect(dialog.textContent).toContain("The demand is 300.0 MW now.");
    await answer("Cancel");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(setLoadDemand).not.toHaveBeenCalled();

    await userEvent.click(button(load, "Set load…"));
    await answer("Set 250.0 MW");
    expect(setLoadDemand).toHaveBeenCalledWith(250e6);
    await dialogGone();
    expect(region("Commands").textContent).toContain("Set the load to 250.0 MWAccepted.");
  });

  it("offers the usual loads and never more than the gateway takes", async () => {
    renderControl("operator");
    const load = region("Load");
    const field = within(load).getByLabelText<HTMLInputElement>("New demand [MW]");
    await userEvent.click(button(load, "180 MW"));
    expect(field.value).toBe("180");
    await retype(field, "301");
    expect(button(load, "Set load…").disabled).toBe(true);
    expect(load.textContent).toContain("0–300 MW");
  });
});

describe("a cleared field", () => {
  it("is never sent as zero", async () => {
    renderControl("engineer");
    const load = region("Load");
    await retype(within(load).getByLabelText("New demand [MW]"), "");
    expect(button(load, "Set load…").disabled).toBe(true);

    const valves = region("Manual valves");
    const feedwater = within(valves).getByLabelText("Feedwater [%]");
    await retype(feedwater, "");
    expect(feedwater.getAttribute("aria-invalid")).toBe("true");
    expect(button(valves, "Send positions…").disabled).toBe(true);
    await retype(feedwater, "12,5");
    expect(button(valves, "Send positions…").disabled).toBe(true);

    const setpoints = region("Setpoints");
    await retype(within(setpoints).getByLabelText("Drum level [m]"), "");
    expect(button(setpoints, "Apply…").disabled).toBe(true);
  });
});

describe("the mode", () => {
  it("is switched after a question; the present one asks nothing", async () => {
    renderControl("operator", plcStatus({ mode: "manual" }));
    const mode = region("Mode");
    await userEvent.click(button(mode, "MANUAL"));
    expect(screen.queryByRole("dialog")).toBeNull();
    await userEvent.click(button(mode, "AUTO"));
    await answer("Switch to AUTO");
    expect(setControlMode).toHaveBeenCalledWith("auto");
  });

  it("cannot be switched while the trip is latched, nor can the valves be moved", () => {
    renderControl("operator", plcStatus(TRIPPED));
    const mode = region("Mode");
    expect(button(mode, "AUTO").disabled).toBe(true);
    expect(button(mode, "MANUAL").disabled).toBe(true);
    expect(button(region("Manual valves"), "Send positions…").disabled).toBe(true);
    expect(screen.queryByRole("button", { name: "Emergency stop…" })).toBeNull();
  });
});

describe("the emergency stop", () => {
  it("trips the unit only after a question", async () => {
    renderControl("operator");
    await userEvent.click(button(region("Emergency stop"), "Emergency stop…"));
    expect(screen.getByRole("dialog", { name: "Trip the unit" })).toBeDefined();
    expect(setControlMode).not.toHaveBeenCalled();
    await answer("Trip now");
    expect(setControlMode).toHaveBeenCalledWith("estop");
  });

  it("says what tripped the unit and what a reset waits for, and resets after a question", async () => {
    renderControl(
      "engineer",
      plcStatus({
        ...TRIPPED,
        trip_cause: { parameter: "water_level_m", value: 0.48, threshold: 0.5, timestamp_ms: 1 },
        reset_blockers: ["no plant state received yet"],
      }),
    );
    const stop = region("Emergency stop");
    expect(within(stop).getByRole("status").textContent).toBe("Drum level at 0.48 m, limit 0.50 m");
    expect(within(stop).getByRole("listitem").textContent).toBe("No plant state received yet");
    await userEvent.click(button(stop, "Reset E-Stop…"));
    await answer("Reset E-Stop");
    expect(resetEmergencyStop).toHaveBeenCalledTimes(1);
  });

  it("says when nothing stands in the way of a reset", () => {
    renderControl("engineer", plcStatus({ ...TRIPPED, reset_permitted: true }));
    expect(region("Emergency stop").textContent).toContain("the unit may be reset");
  });
});

describe("the valves", () => {
  it("are sent as fractions after a question", async () => {
    renderControl("operator");
    const valves = region("Manual valves");
    await retype(within(valves).getByLabelText("Fuel [%]"), "50");
    await retype(within(valves).getByLabelText("Feedwater [%]"), "40");
    await retype(within(valves).getByLabelText("Turbine [%]"), "60");
    await retype(within(valves).getByLabelText("Spray [%]"), "0");
    await userEvent.click(button(valves, "Send positions…"));
    expect(screen.getByRole("dialog").textContent).toContain(
      "Fuel 50.0 %, Feedwater 40.0 %, Turbine 60.0 %, Spray 0.0 %",
    );
    await answer("Send and go to MANUAL");
    expect(sendValveCommand).toHaveBeenCalledWith({
      fuel_valve: 0.5,
      feedwater_valve: 0.4,
      steam_valve: 0.6,
      spray_valve: 0,
    });
  });

  it("start from the present commands and go back to them", async () => {
    renderControl("operator");
    const valves = region("Manual valves");
    const fuel = within(valves).getByLabelText<HTMLInputElement>("Fuel [%]");
    expect(fuel.value).toBe("77.8");
    await retype(fuel, "10");
    await userEvent.click(button(valves, "Take the present ones"));
    expect(fuel.value).toBe("77.8");
  });
});

describe("the setpoints", () => {
  it("are sent in pascals and kelvin", async () => {
    renderControl("engineer");
    const setpoints = region("Setpoints");
    await retype(within(setpoints).getByLabelText("Drum pressure [bar]"), "160");
    await retype(within(setpoints).getByLabelText("Drum level [m]"), "5");
    await retype(within(setpoints).getByLabelText("Main steam temperature [°C]"), "540");
    await userEvent.click(button(setpoints, "Apply…"));
    await answer("Apply setpoints");
    expect(updateSetpoints).toHaveBeenCalledTimes(1);
    const sent = vi.mocked(updateSetpoints).mock.calls[0]?.[0];
    expect(sent?.pressure_pa).toBeCloseTo(16e6);
    expect(sent?.water_level_m).toBe(5);
    expect(sent?.steam_temp_k).toBeCloseTo(813.15);
  });
});

describe("a refusal", () => {
  const lastCommand = () => within(region("Commands")).getAllByRole("listitem")[0];

  it("of the PLC stands in the log with its reason", async () => {
    vi.mocked(setControlMode).mockResolvedValue({
      accepted: false,
      reason: "Emergency stop is active.",
      timestamp_ms: 1,
    });
    renderControl("operator", plcStatus({ mode: "manual" }));
    await userEvent.click(button(region("Mode"), "AUTO"));
    await answer("Switch to AUTO");
    await dialogGone();
    expect(lastCommand()?.textContent).toContain("Refused: Emergency stop is active.");
  });

  it("of the gateway too", async () => {
    vi.mocked(setLoadDemand).mockRejectedValue(
      new ApiError({
        status: 403,
        code: "auth.forbidden",
        title: "Forbidden",
        detail: "Requires the operator role.",
        errors: [],
        retryAfterS: null,
      }),
    );
    renderControl("operator");
    await userEvent.click(button(region("Load"), "Set load…"));
    await answer("Set 300.0 MW");
    await dialogGone();
    expect(lastCommand()?.textContent).toContain("Refused: Requires the operator role.");
  });
});

describe("the loops", () => {
  it("show where each should be, where it is and what it moves", () => {
    renderControl(
      "operator",
      plcStatus({
        loops: [
          {
            name: "pressure",
            unit: "Pa",
            setpoint: 14_000_000,
            measurement: 14_050_000,
            output: 16.2,
          },
          { name: "drum_level", unit: "m", setpoint: 4.8, measurement: 4.78, output: 197.2 },
          { name: "fuel_flow", unit: "kg/s", setpoint: 16.2, measurement: 16.2, output: 0.65 },
        ] as PlcStatus["loops"],
      }),
    );
    const rows = within(region("Control loops")).getAllByRole("row").slice(1);
    const cells = rows.map((row) =>
      within(row)
        .getAllByRole("cell")
        .map((cell) => cell.textContent),
    );
    expect(cells).toEqual([
      ["Drum pressure", "140.00 bar", "140.50 bar", "+0.50", "fuel flow 58.3 t/h"],
      ["Drum level", "4.80 m", "4.78 m", "-0.02", "feedwater flow 709.9 t/h"],
      ["Fuel flow", "58.3 t/h", "58.3 t/h", "0.0", "fuel valve 65.0 %"],
    ]);
  });

  it("rest while the PLC is not in AUTO", () => {
    renderControl("operator", plcStatus({ mode: "manual" }));
    expect(region("Control loops").textContent).toContain("The loops rest");
  });
});
