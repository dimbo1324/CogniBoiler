import { cleanup, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Alarm } from "@/api/types";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { alarm } from "@/test/fixtures";
import { renderWorkspace } from "@/test/page";
import { AlarmStrip } from "./AlarmStrip";
import { useActiveAlarms } from "./queries";

const horn = vi.hoisted(() => ({
  start: vi.fn(),
  stop: vi.fn(),
  dispose: vi.fn(),
  volume: 0,
}));

vi.mock("./horn", () => ({
  Horn: class {
    start = horn.start;
    stop = horn.stop;
    dispose = horn.dispose;
    set volume(volume: number) {
      horn.volume = volume;
    }
  },
}));

vi.mock("./queries", async (importOriginal) => {
  const original = await importOriginal<typeof import("./queries")>();
  return { ...original, useActiveAlarms: vi.fn() };
});

function standing(alarms: Alarm[]) {
  vi.mocked(useActiveAlarms).mockReturnValue({ data: alarms } as ReturnType<
    typeof useActiveAlarms
  >);
}

function renderStrip(alarms: Alarm[]) {
  standing(alarms);
  return renderWorkspace(<AlarmStrip />);
}

const silence = () => screen.queryByRole("button", { name: "Silence" });

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("AlarmStrip", () => {
  it("is not there while every alarm is acknowledged", () => {
    renderStrip([alarm({ state: "ACTIVE_ACK", acknowledged: true })]);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(horn.start).not.toHaveBeenCalled();
  });

  it("counts unacknowledged warnings without sounding", () => {
    renderStrip([alarm(), alarm({ id: 2 })]);
    expect(screen.getByRole("alert").textContent).toContain("2 unacknowledged alarms");
    expect(screen.getByRole("alert").className).not.toContain("flashing");
    expect(silence()).toBeNull();
    expect(horn.start).not.toHaveBeenCalled();
  });

  it("flashes and sounds for a critical alarm until silenced, and leads to the alarms", async () => {
    renderStrip([alarm({ id: 5, severity: "critical", value: 0.42, threshold: 0.5 })]);
    const strip = screen.getByRole("alert");
    expect(strip.className).toContain("flashing");
    expect(strip.textContent).toContain(
      "1 unacknowledged critical alarm — Drum level low: 0.42 m, limit 0.50 m",
    );
    expect(horn.start).toHaveBeenCalled();
    await userEvent.click(silence() as HTMLElement);
    expect(horn.stop).toHaveBeenCalled();
    expect(silence()).toBeNull();
    await userEvent.click(screen.getByRole("link", { name: "Open alarms" }));
    expect(screen.getByTestId("address").textContent).toBe("/alarms");
  });

  it("sounds again for a new critical alarm after the last one was silenced", async () => {
    const first = alarm({ id: 5, severity: "critical" });
    const { unmount } = renderStrip([first]);
    await userEvent.click(silence() as HTMLElement);
    horn.start.mockClear();
    standing([first, alarm({ id: 6, severity: "critical", parameter: "pressure_pa" })]);
    // Any change of state draws the strip again; the louder horn is the one at hand.
    usePreferences.getState().choose({ hornVolume: 1 });
    expect(await screen.findByRole("button", { name: "Silence" })).toBeDefined();
    expect(horn.start).toHaveBeenCalled();
    expect(horn.volume).toBe(1);
    unmount();
  });

  it("releases the horn's audio device when it goes away", () => {
    const { unmount } = renderStrip([alarm({ id: 5, severity: "critical" })]);
    expect(horn.dispose).not.toHaveBeenCalled();
    unmount();
    expect(horn.dispose).toHaveBeenCalledTimes(1);
  });
});
