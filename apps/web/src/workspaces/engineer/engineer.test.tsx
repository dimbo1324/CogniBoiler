import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  clearAllFaults,
  clearFault,
  fetchScenarioRuns,
  fetchScenarios,
  injectFault,
  loadScenario,
  pauseSimulation,
  resumeSimulation,
  setSimulationSpeed,
  stepSimulation,
} from "@/api/endpoints";
import type { Fault, PlantState, SimulationAck } from "@/api/types";
import { useLive } from "@/live/LiveProvider";
import { useNotices } from "@/store/notices";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { live, plantState } from "@/test/fixtures";
import { answer, button, region, renderWorkspace, retype } from "@/test/page";
import { Engineer } from "./Engineer";
import { FAULT_SPECS, faultName } from "./faults";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return {
    ...original,
    clearAllFaults: vi.fn(),
    clearFault: vi.fn(),
    fetchScenarioRuns: vi.fn(),
    fetchScenarios: vi.fn(),
    injectFault: vi.fn(),
    loadScenario: vi.fn(),
    pauseSimulation: vi.fn(),
    resumeSimulation: vi.fn(),
    setSimulationSpeed: vi.fn(),
    stepSimulation: vi.fn(),
  };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn() }));

function fault(overrides: Partial<Fault> = {}): Fault {
  return {
    fault_id: "F0001",
    kind: "steam_leak",
    target: "",
    severity: 0.1,
    ramp_s: 0,
    started_at_s: 10,
    intensity: 0.5,
    label: "steam_leak",
    ...overrides,
  };
}

function plant(runState: "paused" | "running", faults: Fault[] = []): PlantState {
  const state = plantState({ faults });
  return { ...state, simulation: { ...state.simulation, run_state: runState, speed_factor: 10 } };
}

function renderEngineer(state: PlantState | null = plant("paused")) {
  vi.mocked(useLive).mockReturnValue(live({ plant: state }));
  return renderWorkspace(<Engineer />);
}

const accepted: SimulationAck = {
  accepted: true,
  reason: "",
  timestamp_ms: 1,
  status: plant("paused").simulation,
};
const notices = () => useNotices.getState().notices;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useNotices.setState({ notices: [] });
  vi.mocked(fetchScenarios).mockResolvedValue({
    scenarios: [
      { name: "steady_state", title: "Nominal load", description: "250 MW" },
      { name: "hot_start", title: "Hot start", description: "Drum hot" },
    ],
    current: "steady_state",
  });
  vi.mocked(fetchScenarioRuns).mockResolvedValue({ items: [], total: 0, limit: 20, offset: 0 });
  for (const action of [
    pauseSimulation,
    resumeSimulation,
    setSimulationSpeed,
    stepSimulation,
    loadScenario,
  ]) {
    vi.mocked(action).mockResolvedValue(accepted);
  }
  const faultAck = { accepted: true, reason: "", timestamp_ms: 1, faults: [] };
  vi.mocked(injectFault).mockResolvedValue(faultAck);
  vi.mocked(clearFault).mockResolvedValue(faultAck);
  vi.mocked(clearAllFaults).mockResolvedValue(faultAck);
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("the simulation", () => {
  it("waits for the plant before offering control", () => {
    renderEngineer(null);
    expect(region("Simulation").textContent).toContain("Waiting for the plant…");
  });

  it("resumes a paused run, sets the speed and steps, all without a question", async () => {
    renderEngineer();
    const simulation = region("Simulation");
    expect(screen.getByTestId("simulation-state").textContent).toBe("paused at 10×");
    await userEvent.click(button(simulation, "Resume"));
    expect(resumeSimulation).toHaveBeenCalledTimes(1);
    await waitFor(() => {
      expect(notices()[0]).toMatchObject({ tone: "ok", title: "Resume the plant" });
    });

    expect(button(simulation, "10×").getAttribute("aria-pressed")).toBe("true");
    await userEvent.click(button(simulation, "50×"));
    expect(setSimulationSpeed).toHaveBeenCalledWith(50);

    await retype(within(simulation).getByLabelText("Steps"), "60");
    await userEvent.click(button(simulation, "Step"));
    expect(stepSimulation).toHaveBeenCalledWith(60);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("steps only while paused, and at most 3600 steps", async () => {
    renderEngineer(plant("running"));
    const simulation = region("Simulation");
    expect(button(simulation, "Step").disabled).toBe(true);
    await userEvent.click(button(simulation, "Pause"));
    expect(pauseSimulation).toHaveBeenCalledTimes(1);
    cleanup();
    renderEngineer();
    const steps = within(region("Simulation")).getByLabelText("Steps");
    await retype(steps, "3601");
    expect(button(region("Simulation"), "Step").disabled).toBe(true);
    await retype(steps, "");
    expect(button(region("Simulation"), "Step").disabled).toBe(true);
  });

  it("shows a refusal of the physics engine", async () => {
    vi.mocked(stepSimulation).mockResolvedValue({
      ...accepted,
      accepted: false,
      reason: "pause the simulation before stepping it",
    });
    renderEngineer();
    await userEvent.click(button(region("Simulation"), "Step"));
    await waitFor(() => {
      expect(notices()[0]).toMatchObject({
        tone: "crit",
        text: "pause the simulation before stepping it",
      });
    });
  });
});

describe("the scenarios", () => {
  it("are loaded after a question, and the one that runs is marked", async () => {
    renderEngineer();
    expect((await screen.findByTestId("scenario-steady_state")).textContent).toContain("runs now");
    const hot = screen.getByTestId("scenario-hot_start");
    expect(hot.textContent).not.toContain("runs now");
    await userEvent.click(button(hot, "Load…"));
    expect(screen.getByRole("dialog", { name: "Load “Hot start”" })).toBeDefined();
    expect(loadScenario).not.toHaveBeenCalled();
    await answer("Load scenario");
    expect(loadScenario).toHaveBeenCalledWith("hot_start");
  });
});

describe("a fault", () => {
  const faults = () => region("Faults");
  const inject = () => button(faults(), "Inject…");
  const choose = (name: string, value: string) =>
    userEvent.selectOptions(within(faults()).getByLabelText(name), value);

  it("without a target is injected with its severity and ramp", async () => {
    renderEngineer();
    await choose("Fault", "steam_leak");
    const severity = within(faults()).getByLabelText<HTMLInputElement>("Severity");
    expect(severity.value).toBe("0.1");
    await retype(severity, "0.25");
    await retype(within(faults()).getByLabelText("Develops over [s]"), "120");
    await userEvent.click(inject());
    const dialog = screen.getByRole("dialog", { name: "Inject: Steam leak" });
    expect(dialog.textContent).toContain("Severity 0.25.");
    expect(dialog.textContent).toContain("develops over 120 s of plant time");
    await answer("Inject fault");
    expect(injectFault).toHaveBeenCalledWith({
      kind: "steam_leak",
      target: "",
      severity: 0.25,
      ramp_s: 120,
    });
  });

  it("needs a target where it has one, and a severity within its limits", async () => {
    renderEngineer();
    await choose("Fault", "valve_stuck");
    expect(inject().disabled).toBe(true);
    await choose("Valve", "spray");
    await userEvent.click(inject());
    await answer("Inject fault");
    expect(injectFault).toHaveBeenCalledWith({
      kind: "valve_stuck",
      target: "spray",
      severity: 1,
      ramp_s: 0,
    });
    await choose("Fault", "burner_fouling");
    await retype(within(faults()).getByLabelText("Severity"), "0.6");
    expect(inject().disabled).toBe(true);
  });

  it("never goes out with a cleared severity or ramp as zero", async () => {
    renderEngineer();
    expect(inject().disabled).toBe(false);
    await retype(within(faults()).getByLabelText("Severity"), "");
    expect(inject().disabled).toBe(true);
    await retype(within(faults()).getByLabelText("Severity"), "1");
    expect(inject().disabled).toBe(false);
    await retype(within(faults()).getByLabelText("Develops over [s]"), "");
    expect(inject().disabled).toBe(true);
  });

  it("of an instrument offers the instruments of the live plant", async () => {
    renderEngineer();
    await choose("Fault", "sensor_failure");
    const options = within(within(faults()).getByLabelText("Instrument")).getAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([
      "choose…",
      "drum pressure",
      "drum level",
      "electrical output",
    ]);
  });

  it("is repaired alone or with all the others", async () => {
    renderEngineer(
      plant("paused", [
        fault(),
        fault({ fault_id: "F0002", kind: "valve_stuck", target: "spray", severity: 1 }),
      ]),
    );
    const leak = screen.getByTestId("fault-steam_leak");
    expect(leak.textContent).toContain("severity 0.10, developed to 50 %");
    expect(screen.getByTestId("fault-valve_stuck").textContent).toContain("Spray valve");
    await userEvent.click(button(leak, "Clear…"));
    await answer("Clear fault");
    expect(clearFault).toHaveBeenCalledWith("F0001");
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
    await userEvent.click(button(region("Active faults"), "Clear all…"));
    await answer("Clear all faults");
    expect(clearAllFaults).toHaveBeenCalledTimes(1);
  });

  it("is said to be absent", () => {
    renderEngineer();
    expect(region("Active faults").textContent).toContain("The plant is sound.");
    expect(screen.queryByRole("button", { name: "Clear all…" })).toBeNull();
  });
});

describe("the log of the plant", () => {
  it("lists scenario loads and fault changes with who made them", async () => {
    vi.mocked(fetchScenarioRuns).mockResolvedValue({
      items: [
        {
          id: 1,
          kind: "fault_injected",
          scenario: "steady_state",
          run_id: 1,
          fault_id: "F0001",
          fault_label: "steam_leak",
          severity: 0.1,
          simulation_time_s: 3725,
          user_id: 3,
          username: "engineer",
          at_ms: 1_789_700_000_000,
        },
      ],
      total: 1,
      limit: 20,
      offset: 0,
    });
    renderEngineer();
    const cell = await within(region("Scenario and fault log")).findByText("engineer");
    const row = cell.closest("tr") as HTMLElement;
    expect(row.textContent).toContain("Fault injected");
    expect(row.textContent).toContain("steam_leak");
    expect(row.textContent).toContain("1:02:05");
  });
});

describe("the kinds of fault", () => {
  it("start with a severity the plant accepts", () => {
    for (const { severity } of FAULT_SPECS) {
      if (severity !== null) {
        expect(severity.first).toBeGreaterThanOrEqual(severity.min);
        expect(severity.first).toBeLessThanOrEqual(severity.max);
      }
    }
  });

  it("keep their own word when this console does not know them", () => {
    expect(faultName("steam_leak")).toBe("Steam leak");
    expect(faultName("condenser_fouling")).toBe("Condenser fouling");
  });
});
