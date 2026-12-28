import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchHistory, fetchKpi } from "@/api/endpoints";
import type { HistoryResponse, Kpi } from "@/api/types";
import { useLive, useLiveStore } from "@/live/LiveProvider";
import { LiveStore } from "@/live/store";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { live, plantState } from "@/test/fixtures";
import { button, region, renderWorkspace } from "@/test/page";
import { DEFAULT_TREND_IDS, TREND_PARAMETERS } from "@/trends/parameters";
import { Trends } from "./Trends";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return { ...original, fetchHistory: vi.fn(), fetchKpi: vi.fn() };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn(), useLiveStore: vi.fn() }));

vi.mock("uplot", () => ({
  default: class {
    setData = () => undefined;
    setSize = () => undefined;
    destroy = () => undefined;
  },
}));

const NOW = 1_789_700_900_000;
const MINUTE = 60_000;

const kpi: Kpi = {
  start_ms: NOW - 15 * MINUTE,
  end_ms: NOW,
  source: "raw",
  samples: 900,
  mean_electrical_power_w: 250e6,
  mean_fuel_heat_input_w: 625e6,
  net_efficiency: 0.4,
  boiler_efficiency: 0.9,
  turbine_heat_rate_j_per_j: 2.25,
  plant_heat_rate_j_per_j: 2.5,
  co2_intensity_kg_per_j: 1.5e-7,
  mean_nox_ppmv: 45,
  peak_nox_ppmv: 60,
  mean_health_pct: 99.5,
  lowest_health_pct: 99,
};

function recorded(measurement: string, points: HistoryResponse["points"] = []): HistoryResponse {
  return { measurement, start_ms: 0, end_ms: 1, window_s: 0, points } as HistoryResponse;
}

/** The newest request for one field, as [measurement, span in minutes, points]. */
function asked(field: string) {
  const call = vi
    .mocked(fetchHistory)
    .mock.calls.filter(([, fields]) => fields.includes(field))
    .at(-1);
  if (call === undefined) {
    return undefined;
  }
  const [measurement, , startMs, endMs, limit] = call;
  return [measurement, (endMs - startMs) / MINUTE, limit];
}

const readout = (id: string) => screen.getByTestId(`trend-${id}`).firstElementChild?.textContent;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  vi.mocked(useLive).mockReturnValue(live());
  vi.mocked(useLiveStore).mockReturnValue(new LiveStore());
  vi.mocked(fetchKpi).mockResolvedValue(kpi);
  vi.mocked(fetchHistory).mockImplementation((measurement) =>
    Promise.resolve(recorded(measurement)),
  );
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("the trends", () => {
  it("start with four charts, the last 15 minutes and the figures of that range", async () => {
    renderWorkspace(<Trends />);
    expect(screen.getAllByTestId(/^trend-/u).map((chart) => chart.dataset.testid)).toEqual(
      DEFAULT_TREND_IDS.map((id) => `trend-${id}`),
    );
    const figures = (await screen.findByTestId("kpis")).textContent;
    expect(figures).toContain("Mean output250.0MW");
    expect(figures).toContain("Net efficiency40.00%");
    expect(figures).toContain("Plant heat rate9000kJ/kWh");
    expect(figures).toContain("CO2540kg/MWh");
    expect(figures).toContain("highest 60.0");
    const [startMs, endMs] = vi.mocked(fetchKpi).mock.calls[0] ?? [];
    expect(((endMs ?? 0) - (startMs ?? 0)) / MINUTE).toBe(15);
    expect(asked("electrical_power_w")).toEqual(["turbine_sensors", 15, 600]);
  });

  it("ask the historian for every chart when another range is chosen", async () => {
    renderWorkspace(<Trends />);
    const ranges = screen.getByRole("group", { name: "Time range" });
    await userEvent.click(button(ranges, "6 h"));
    expect(button(ranges, "6 h").getAttribute("aria-pressed")).toBe("true");
    await waitFor(() => {
      expect(asked("pressure_pa")).toEqual(["boiler_sensors", 360, 600]);
    });
    expect(asked("water_level_m")).toEqual(["boiler_sensors", 360, 600]);
    const [startMs, endMs] = vi.mocked(fetchKpi).mock.lastCall ?? [];
    expect(((endMs ?? 0) - (startMs ?? 0)) / MINUTE).toBe(360);
  });

  it("continue what was recorded with the live stream, in the units of the panel", async () => {
    const store = new LiveStore(() => NOW);
    store.apply({
      type: "data",
      channel: "telemetry",
      kind: "state",
      ts_ms: NOW,
      data: plantState({ timestamp_ms: NOW }),
    });
    vi.mocked(useLiveStore).mockReturnValue(store);
    vi.mocked(useLive).mockReturnValue(store.snapshot());
    vi.mocked(fetchHistory).mockImplementation((measurement, [field]) =>
      Promise.resolve(
        recorded(measurement, [
          { timestamp_ms: NOW - MINUTE, values: { [field ?? ""]: 135e5 } },
        ] as HistoryResponse["points"]),
      ),
    );
    renderWorkspace(<Trends />);
    expect(readout("drum_pressure")).toContain("140.00 bar");
    await userEvent.click(button(region("Drum pressure"), "Drum pressure as a table"));
    const table = await within(region("Drum pressure")).findByRole("table");
    await waitFor(() => {
      const values = within(table)
        .getAllByRole("row")
        .slice(1)
        .map((row) => row.lastElementChild?.textContent);
      expect(values).toEqual(["140.00", "135.00"]);
    });
  });

  it("say when the historian does not answer, and go on with the live values", async () => {
    vi.mocked(fetchHistory).mockRejectedValue(new Error("down"));
    vi.mocked(fetchKpi).mockRejectedValue(new Error("down"));
    renderWorkspace(<Trends />);
    const chart = region("Drum level");
    expect((await within(chart).findByRole("alert")).textContent).toContain(
      "only live values are shown",
    );
    expect(within(chart).getByTestId("trend-drum_level")).toBeDefined();
    expect((await within(region("KPIs")).findByRole("alert")).textContent).toBe(
      "The figures are missing: the historian did not answer.",
    );
  });

  it("have every other parameter on the shelf, a click away", async () => {
    renderWorkspace(<Trends />);
    const others = TREND_PARAMETERS.length - DEFAULT_TREND_IDS.length;
    await userEvent.click(
      screen.getByRole("button", { name: `${String(others)} more on the shelf` }),
    );
    const shelf = screen.getByRole("list", { name: "Shelf" });
    expect(within(shelf).getAllByRole("button")).toHaveLength(others);
    await userEvent.click(button(shelf, "NOx"));
    expect(within(region("NOx")).getByTestId("trend-nox")).toBeDefined();
    await waitFor(() => {
      expect(asked("nox_ppmv")).toEqual(["plant_status", 15, 600]);
    });
  });
});
