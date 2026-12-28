import { cleanup, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchPlatform } from "@/api/endpoints";
import { ApiError } from "@/api/http";
import type { Platform as PlatformState } from "@/api/types";
import { useLive } from "@/live/LiveProvider";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { live } from "@/test/fixtures";
import { region, renderWorkspace } from "@/test/page";
import { Platform } from "./Platform";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return { ...original, fetchPlatform: vi.fn() };
});

vi.mock("@/live/LiveProvider", () => ({ useLive: vi.fn() }));

const DEGRADED: PlatformState = {
  readiness: {
    status: "degraded",
    components: [
      { name: "database", state: "up", required: true, latency_ms: 1.25 },
      { name: "plc-controller", state: "down", required: false, latency_ms: null },
    ],
    checked_at_ms: 1_789_700_000_000,
  },
  telemetry_age_s: 0.42,
  websocket_clients: 3,
};

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  vi.mocked(useLive).mockReturnValue(live({ plantReceivedAtMs: 1_789_700_000_000 }));
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("the platform", () => {
  it("shows readiness, each component and how fresh the data is", async () => {
    vi.mocked(fetchPlatform).mockResolvedValue(DEGRADED);
    renderWorkspace(<Platform />);
    expect((await screen.findByTestId("platform-status")).textContent).toBe(
      "Degraded: the gateway serves, but a service is down.",
    );
    const down = screen.getByTestId("component-plc-controller");
    expect(down.dataset.tone).toBe("warn");
    expect(down.textContent).toContain("down—");
    const database = screen.getByTestId("component-database");
    expect(database.dataset.tone).toBeUndefined();
    expect(database.textContent).toContain("1.3 ms");
    const facts = region("Live data").textContent;
    expect(facts).toContain("0.4 s ago");
    expect(facts).toContain("Consoles connected3");
    expect(facts).toContain("Early diagnosisnot running, and not needed");
  });

  it("tells a service that can be missing from one that cannot", async () => {
    vi.mocked(fetchPlatform).mockResolvedValue({
      ...DEGRADED,
      readiness: {
        ...DEGRADED.readiness,
        status: "not_ready",
        components: [{ name: "database", state: "down", required: true, latency_ms: null }],
      },
    });
    renderWorkspace(<Platform />);
    expect((await screen.findByTestId("component-database")).dataset.tone).toBe("crit");
    expect(screen.getByTestId("platform-status").textContent).toContain("nobody can sign in");
  });

  it("explains an unreachable gateway", async () => {
    vi.mocked(fetchPlatform).mockRejectedValue(
      new ApiError({
        status: 0,
        code: "network.unreachable",
        title: "Network error",
        detail: "The gateway cannot be reached.",
        errors: [],
        retryAfterS: null,
      }),
    );
    renderWorkspace(<Platform />);
    expect(await screen.findByText("The gateway cannot be reached.")).toBeDefined();
  });
});
