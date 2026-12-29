import { cleanup, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchFindings, fetchHistory } from "@/api/endpoints";
import type { Diagnosis as Said } from "@/api/types";
import { useLive } from "@/live/LiveProvider";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { diagnosis, live } from "@/test/fixtures";
import { region, renderWorkspace } from "@/test/page";
import { Diagnosis } from "./Diagnosis";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return { ...original, fetchFindings: vi.fn(), fetchHistory: vi.fn() };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn() }));

vi.mock("@/charts/TimeChart", () => ({
  TimeChart: ({ data }: { data: { values: (number | null)[] } }) => (
    <div data-testid="chart">{data.values.join(" ")}</div>
  ),
}));

function renderSaying(said: Said | null, available = true) {
  vi.mocked(useLive).mockReturnValue(live({ insight: { available, diagnosis: said } }));
  return renderWorkspace(<Diagnosis />);
}

const now = () => region("Diagnosis right now");

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  vi.mocked(fetchFindings).mockResolvedValue([]);
  vi.mocked(fetchHistory).mockResolvedValue({
    measurement: "diagnosis",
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

describe("a suspicion", () => {
  it("is named with how sure it is, what to look at first, and that it is only advice", () => {
    renderSaying(diagnosis());
    expect(within(now()).getByTestId("diagnosis").dataset.state).toBe("suspected");
    expect(now().textContent).toContain("Burner fouling");
    expect(now().textContent).toMatch(/94 % sure, since 2026-/u);
    expect(now().textContent).toContain("Look first: Compare the fuel flow");
    expect(now().textContent).toContain("Advice only.");
    expect(within(now()).getByRole<HTMLMeterElement>("meter").value).toBe(97);
  });

  it("comes with the readings that led to it and with what else it may be", () => {
    renderSaying(diagnosis());
    const why = within(region("Why")).getAllByRole("listitem");
    expect(why[0]?.textContent).toBe("Furnace gas is colder than usual−4.2 σ");
    expect(why[1]?.textContent).toBe("The unit burns more fuel than a healthy one+3.1 σ");
    const others = within(region("What else it may be")).getAllByRole("listitem");
    expect(others.map((item) => item.textContent)).toEqual([
      "Burner fouling94 %",
      "Fuel flow reading drifts5 %",
    ]);
  });

  it("does not pretend to know how far a reading is beyond its scale", () => {
    renderSaying(
      diagnosis({ evidence: [{ signal: "fuel", text: "more fuel than usual", deviation: 12 }] }),
    );
    expect(region("Why").textContent).toContain("beyond +12.0 σ");
  });
});

describe("without a suspicion", () => {
  const quiet = {
    label: null,
    title: null,
    confidence: null,
    advice: null,
    evidence: [],
    candidates: [],
  };

  it("a healthy unit is said to be healthy", () => {
    renderSaying(diagnosis({ ...quiet, state: "healthy", suspicion: 0.01 }));
    expect(now().textContent).toContain("Nothing unusual");
    expect(region("Why").textContent).toContain("With a finding");
    expect(region("What else it may be").textContent).toContain("No fault is under suspicion.");
  });

  it("it says why it does not judge", () => {
    renderSaying(
      diagnosis({ ...quiet, state: "standby", suspicion: null, reason: "the unit is not on load" }),
    );
    expect(now().textContent).toContain("The unit is not on load.");
    expect(within(now()).queryByRole("meter")).toBeNull();
  });
});

describe("a missing service", () => {
  it("is no fault of the console, and everything else works without it", () => {
    renderSaying(null, false);
    expect(now().textContent).toContain("not running");
    expect(now().textContent).toContain("Everything else works without it.");
    expect(region("How far to trust it").textContent).toContain("with its first word");
  });

  it("is told from one that has not spoken yet", () => {
    renderSaying(null);
    expect(now().textContent).toContain("Waiting for the first word");
  });
});

describe("the past", () => {
  it("shows the suspicion of the last hour as a share", async () => {
    vi.mocked(fetchHistory).mockResolvedValue({
      measurement: "diagnosis",
      start_ms: 0,
      end_ms: 1,
      window_s: 0,
      points: [
        { measurement: "diagnosis", timestamp_ms: 1_000, values: { suspicion: 0.02 } },
        { measurement: "diagnosis", timestamp_ms: 2_000, values: {} },
        { measurement: "diagnosis", timestamp_ms: 3_000, values: { suspicion: 0.9 } },
      ],
    });
    renderSaying(diagnosis());
    expect((await screen.findByTestId("chart")).textContent).toBe("2  90");
    const [measurement, fields] = vi.mocked(fetchHistory).mock.calls[0] ?? [];
    expect([measurement, fields]).toEqual(["diagnosis", ["suspicion"]]);
  });

  it("lists what was found, why, when and for how long", async () => {
    vi.mocked(fetchFindings).mockResolvedValue([
      {
        label: "burner_fouling",
        title: "Burner fouling",
        confidence: 0.98,
        evidence: "furnace gas is colder than usual",
        since_ms: 1_789_700_000_000,
        last_seen_ms: 1_789_700_090_000,
        run_id: 3,
        scenario: "steady_state",
      },
    ]);
    renderSaying(diagnosis());
    const found = await within(region("Past findings")).findByRole("listitem");
    expect(found.textContent).toContain("Burner fouling98 % sure");
    expect(found.textContent).toContain("Furnace gas is colder than usual");
    expect(found.textContent).toContain("stood for 0:01:30 · Nominal load");
  });

  it("says when nothing was found, and when nobody knows", async () => {
    renderSaying(diagnosis());
    expect(await screen.findByText("Nothing was found in the last 24 hours.")).toBeDefined();
    cleanup();
    vi.mocked(fetchFindings).mockRejectedValue(new Error("down"));
    renderSaying(diagnosis());
    expect(await within(region("Past findings")).findByRole("alert")).toBeDefined();
  });
});

describe("the model", () => {
  it("is shown with the figures of its test", () => {
    renderSaying(diagnosis());
    const trust = region("How far to trust it").textContent;
    expect(trust).toContain("Faults found159 of 164");
    expect(trust).toContain("Named right157 of 159");
    expect(trust).toContain("False alarms0 in 81 h");
  });
});
