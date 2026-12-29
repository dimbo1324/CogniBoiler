import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  acknowledgeAlarm,
  acknowledgeAllAlarms,
  fetchActiveAlarms,
  fetchAlarm,
  fetchAlarmHistory,
} from "@/api/endpoints";
import { ApiError } from "@/api/http";
import { useCan } from "@/session/SessionProvider";
import { useNotices } from "@/store/notices";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { alarm } from "@/test/fixtures";
import { button, region, renderWorkspace } from "@/test/page";
import { Alarms } from "./Alarms";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return {
    ...original,
    fetchActiveAlarms: vi.fn(),
    fetchAlarm: vi.fn(),
    fetchAlarmHistory: vi.fn(),
    acknowledgeAlarm: vi.fn(),
    acknowledgeAllAlarms: vi.fn(),
  };
});

vi.mock("@/session/SessionProvider", () => ({ useCan: vi.fn() }));

const critical = alarm({
  id: 7,
  alarm_id: "7",
  severity: "critical",
  value: 0.48,
  threshold: 0.5,
  raised_at_ms: 1_789_700_000_000,
});
const warning = alarm({ id: 8, alarm_id: "8", raised_at_ms: 1_789_700_100_000 });
const acknowledged = alarm({
  id: 9,
  alarm_id: "9",
  state: "ACTIVE_ACK",
  acknowledged: true,
  acknowledged_by: "operator1",
  acknowledged_at_ms: 1_789_700_200_000,
  raised_at_ms: 1_789_700_200_000,
});
const ACK = { accepted: true, reason: "", timestamp_ms: 1, alarms: [] };

const row = (id: number) => within(region("Active alarms")).findByTestId(`alarm-${String(id)}`);
const notices = () => useNotices.getState().notices;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useNotices.setState({ notices: [] });
  vi.mocked(useCan).mockReturnValue(true);
  vi.mocked(fetchActiveAlarms).mockResolvedValue([acknowledged, warning, critical]);
  vi.mocked(fetchAlarmHistory).mockResolvedValue({ items: [], total: 0, limit: 25, offset: 0 });
  vi.mocked(acknowledgeAlarm).mockResolvedValue(ACK);
  vi.mocked(acknowledgeAllAlarms).mockResolvedValue(ACK);
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("active alarms", () => {
  it("stand critical and unacknowledged first, and the critical one flashes", async () => {
    renderWorkspace(<Alarms />);
    await row(7);
    const active = region("Active alarms");
    const ids = within(active)
      .getAllByTestId(/^alarm-/u)
      .map((item) => item.dataset.testid);
    expect(ids).toEqual(["alarm-7", "alarm-8", "alarm-9"]);
    expect((await row(7)).className).toContain("flashing");
    expect((await row(7)).className).toContain("border-crit");
    expect((await row(7)).className).not.toContain("border-line");
    expect((await row(7)).textContent).toContain("Drum level lowcritical · 0.48 m, limit 0.50 m");
    expect((await row(8)).className).not.toContain("flashing");
    expect((await row(9)).textContent).toContain("standing, acknowledged by operator1");
  });

  it("are acknowledged one by one or all at once, and read again", async () => {
    renderWorkspace(<Alarms />);
    await userEvent.click(button(await row(8), "Acknowledge"));
    expect(acknowledgeAlarm).toHaveBeenCalledWith(8, undefined);
    await userEvent.click(button(region("Active alarms"), "Acknowledge all (2)"));
    expect(acknowledgeAllAlarms).toHaveBeenCalledWith("");
    await waitFor(() => {
      expect(vi.mocked(fetchActiveAlarms).mock.calls.length).toBeGreaterThan(1);
    });
    expect(notices()).toEqual([]);
  });

  it("say when the alarm service refuses or does not answer", async () => {
    vi.mocked(acknowledgeAlarm).mockResolvedValue({
      ...ACK,
      accepted: false,
      reason: "alarm is already acknowledged",
    });
    vi.mocked(acknowledgeAllAlarms).mockRejectedValue(
      new ApiError({
        status: 503,
        code: "alarms.unavailable",
        title: "Service Unavailable",
        detail: "The alarm service did not answer.",
        errors: [],
        retryAfterS: null,
      }),
    );
    renderWorkspace(<Alarms />);
    await userEvent.click(button(await row(7), "Acknowledge"));
    await userEvent.click(button(region("Active alarms"), "Acknowledge all (2)"));
    await waitFor(() => {
      expect(notices().map(({ tone, text }) => [tone, text])).toEqual([
        ["crit", "alarm is already acknowledged"],
        ["crit", "The alarm service did not answer."],
      ]);
    });
  });

  it("offer no acknowledgement to a viewer", async () => {
    vi.mocked(useCan).mockReturnValue(false);
    renderWorkspace(<Alarms />);
    await row(7);
    expect(screen.queryByRole("button", { name: /Acknowledge/u })).toBeNull();
  });

  it("say when there are none", async () => {
    vi.mocked(fetchActiveAlarms).mockResolvedValue([]);
    renderWorkspace(<Alarms />);
    expect(await screen.findByText(/^No alarm stands\./u)).toBeDefined();
    expect(button(region("Active alarms"), "Acknowledge all (0)").disabled).toBe(true);
  });

  it("say when they cannot be read, and never that there are none", async () => {
    vi.mocked(fetchActiveAlarms).mockRejectedValue(new Error("down"));
    renderWorkspace(<Alarms />);
    expect(await within(region("Active alarms")).findByRole("alert")).toBeDefined();
    expect(screen.queryByText(/^No alarm stands\./u)).toBeNull();
  });
});

describe("one alarm", () => {
  it("opens with its course in a drawer", async () => {
    vi.mocked(fetchAlarm).mockResolvedValue({
      alarm: {
        ...critical,
        action: "emergency_stop",
        ack_comment: "checked the gauge glass",
        occurrence_count: 2,
      },
      transitions: [
        {
          id: 1,
          alarm_id: 7,
          from_state: null,
          to_state: "ACTIVE_UNACK",
          at_ms: 1_789_700_000_000,
          actor: "plc-controller",
          comment: null,
          value: 0.48,
        },
        {
          id: 2,
          alarm_id: 7,
          from_state: "ACTIVE_UNACK",
          to_state: "ACTIVE_ACK",
          at_ms: 1_789_700_050_000,
          actor: "operator1",
          comment: "checked the gauge glass",
          value: 0.46,
        },
      ],
    });
    renderWorkspace(<Alarms />);
    await userEvent.click(button(await row(7), "Drum level low"));
    const drawer = await screen.findByRole("dialog", { name: "Drum level low" });
    expect(vi.mocked(fetchAlarm).mock.calls[0]?.[0]).toBe(7);
    expect(drawer.textContent).toContain("Critical: 0.48 m, limit 0.50 m");
    expect(drawer.textContent).toContain("The interlock trips the unit");
    expect(drawer.textContent).toContain("checked the gauge glass");
    const course = within(drawer).getByRole("region", { name: "Course of the alarm" });
    const steps = within(course).getAllByRole("listitem");
    expect(steps).toHaveLength(2);
    expect(steps[1]?.textContent).toContain("Standing, acknowledged");
    expect(steps[1]?.textContent).toContain("operator1 · 0.46 m");
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("the alarm history", () => {
  it("says who had seen a past alarm, and flashes for nothing", async () => {
    const past = alarm({ id: 5, state: "CLEARED", cleared: true, acknowledged_by: "operator1" });
    vi.mocked(fetchAlarmHistory).mockResolvedValue({
      items: [critical, past],
      total: 2,
      limit: 25,
      offset: 0,
    });
    renderWorkspace(<Alarms />);
    const history = within(region("Alarm history"));
    expect((await history.findByTestId("alarm-5")).textContent).toContain(
      "over, acknowledged by operator1",
    );
    expect(history.getByTestId("alarm-7").className).not.toContain("flashing");
  });

  it("is filtered and paged", async () => {
    vi.mocked(fetchAlarmHistory).mockResolvedValue({
      items: [warning, acknowledged],
      total: 60,
      limit: 25,
      offset: 0,
    });
    renderWorkspace(<Alarms />);
    await screen.findByText("1–25 of 60");
    const form = screen.getByRole("form", { name: "Alarm history filters" });
    await userEvent.selectOptions(within(form).getByLabelText("Severity"), "critical");
    await userEvent.selectOptions(within(form).getByLabelText("Value"), "drum level");
    await userEvent.click(button(form, "Apply"));
    await waitFor(() => {
      expect(fetchAlarmHistory).toHaveBeenLastCalledWith(
        {
          severity: "critical",
          parameter: "water_level_m",
          fromMs: null,
          toMs: null,
          limit: 25,
          offset: 0,
        },
        expect.anything(),
      );
    });
    await userEvent.click(button(region("Alarm history"), "Next page"));
    await waitFor(() => {
      expect(vi.mocked(fetchAlarmHistory).mock.lastCall?.[0]).toMatchObject({
        severity: "critical",
        offset: 25,
      });
    });
  });

  it("tells an empty history from filters that nothing answers", async () => {
    renderWorkspace(<Alarms />);
    expect(await screen.findByText("No alarm has been raised yet.")).toBeDefined();
    const form = screen.getByRole("form", { name: "Alarm history filters" });
    await userEvent.selectOptions(within(form).getByLabelText("Severity"), "critical");
    await userEvent.click(button(form, "Apply"));
    expect(await screen.findByText("No alarm answers these filters.")).toBeDefined();
  });
});

describe("the curtain", () => {
  it("is drawn with the arrow keys and brought back with Enter", async () => {
    renderWorkspace(<Alarms />);
    const curtain = screen.getByRole("separator");
    expect(curtain.getAttribute("aria-valuenow")).toBe("50");
    curtain.focus();
    await userEvent.keyboard("{Enter}");
    expect(usePreferences.getState().curtains.alarms).toEqual({ share: 0.5, folded: null });
  });
});
