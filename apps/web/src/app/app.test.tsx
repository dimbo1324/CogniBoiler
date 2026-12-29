import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createBrowserRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useActiveAlarms } from "@/alarms/queries";
import { refreshSession, signOut } from "@/api/endpoints";
import { ApiError } from "@/api/http";
import type { RealtimeOptions } from "@/api/realtime";
import type { Role } from "@/api/types";
import { commandGiven, useCommandLog } from "@/commands/log";
import { SessionProvider } from "@/session/SessionProvider";
import { SessionManager } from "@/session/session";
import { useDeck } from "@/store/deck";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { plantState, plcStatus, tokens } from "@/test/fixtures";
import { testClient } from "@/test/page";
import { App, ROUTES } from "./App";
import { SignIn, signInError } from "./SignIn";

const realtime = vi.hoisted(() => ({ clients: [] as { options: RealtimeOptions }[] }));

vi.mock("@/api/realtime", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/realtime")>();
  return {
    ...original,
    RealtimeClient: class {
      readonly start = vi.fn();
      readonly stop = vi.fn();
      readonly renew = vi.fn();
      constructor(readonly options: RealtimeOptions) {
        realtime.clients.push(this);
      }
    },
  };
});

// Nothing answers but the session: a workspace asks its questions and waits.
vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  const silent = () => new Promise(() => undefined);
  return {
    ...Object.fromEntries(Object.keys(original).map((name) => [name, vi.fn(silent)])),
    refreshSession: vi.fn(),
    signOut: vi.fn(),
  };
});

vi.mock("@/alarms/queries", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/alarms/queries")>();
  return { ...original, useActiveAlarms: vi.fn() };
});

vi.mock("uplot", () => ({
  default: class {
    setData = () => undefined;
    setSize = () => undefined;
    destroy = () => undefined;
  },
}));

function apiError(status: number, code: string, detail: string, retryAfterS: number | null = null) {
  return new ApiError({ status, code, title: "Error", detail, errors: [], retryAfterS });
}

function signedInAs(role: Role) {
  vi.mocked(refreshSession).mockResolvedValue(
    tokens({ username: role, role, access_expires_at_ms: Date.now() + 900_000 }),
  );
}

function renderApp(path = "/") {
  window.history.replaceState(null, "", path);
  return render(
    <QueryClientProvider client={testClient()}>
      <App router={createBrowserRouter(ROUTES)} />
    </QueryClientProvider>,
  );
}

async function dock(): Promise<HTMLElement> {
  return screen.findByRole("navigation", { name: "Workspaces" });
}

const names = (nav: HTMLElement) =>
  within(nav)
    .getAllByRole("button")
    .map((item) => item.textContent?.slice(2));

beforeEach(() => {
  realtime.clients.length = 0;
  usePreferences.setState(FIRST_CHOICES);
  useDeck.getState().reset();
  vi.mocked(useActiveAlarms).mockReturnValue({ data: [] } as unknown as ReturnType<
    typeof useActiveAlarms
  >);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("before anybody is signed in", () => {
  it("says it is restoring the session, then asks to sign in when there is none", async () => {
    vi.mocked(refreshSession).mockRejectedValue(
      apiError(401, "auth.refresh_missing", "No refresh token was presented."),
    );
    renderApp();
    expect(screen.getByRole("status").textContent).toBe("Restoring your session…");
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeDefined();
    expect(refreshSession).toHaveBeenCalledTimes(1);
  });

  it("tells the operator when the gateway cannot be reached", async () => {
    vi.mocked(refreshSession).mockRejectedValue(
      apiError(0, "network.unreachable", "The gateway cannot be reached."),
    );
    renderApp();
    expect(await screen.findByText(/The gateway cannot be reached/u)).toBeDefined();
  });
});

describe("the sign-in screen", () => {
  function renderSignIn(manager: SessionManager, notice: string | null = null) {
    vi.spyOn(manager, "restore").mockResolvedValue();
    return render(
      <QueryClientProvider client={testClient()}>
        <SessionProvider manager={manager}>
          <SignIn notice={notice} />
        </SessionProvider>
      </QueryClientProvider>,
    );
  }
  const type = async (username: string, password: string) => {
    await userEvent.type(screen.getByLabelText("Username"), username);
    await userEvent.type(screen.getByLabelText("Password"), password);
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
  };

  it("signs in with the trimmed username and the password as typed", async () => {
    const manager = new SessionManager();
    const signIn = vi.spyOn(manager, "signIn").mockResolvedValue();
    renderSignIn(manager);
    await type(" operator ", " pass word ");
    expect(signIn).toHaveBeenCalledWith("operator", " pass word ");
  });

  it("shows why sign-in failed and clears the password", async () => {
    const manager = new SessionManager();
    vi.spyOn(manager, "signIn").mockRejectedValue(
      apiError(401, "auth.invalid_credentials", "The gateway said no."),
    );
    renderSignIn(manager);
    await type("operator", "wrong-password");
    expect((await screen.findByRole("alert")).textContent).toBe("Invalid username or password.");
    expect(screen.getByLabelText<HTMLInputElement>("Password").value).toBe("");
  });

  it("shows why the previous session ended", () => {
    renderSignIn(new SessionManager(), "Your session has ended. Sign in again.");
    expect(screen.getByRole("status").textContent).toBe("Your session has ended. Sign in again.");
  });

  it("never tells an unknown account from a wrong password", () => {
    expect(signInError(apiError(401, "auth.invalid_credentials", "x"))).toBe(
      "Invalid username or password.",
    );
  });

  it("says how long to wait after too many attempts", () => {
    expect(signInError(apiError(429, "auth.too_many_attempts", "x", 610))).toBe(
      "Too many failed sign-in attempts. Try again in 11 min.",
    );
  });

  it("explains an unreachable gateway and a malformed form", () => {
    expect(signInError(apiError(0, "network.unreachable", "x"))).toBe(
      "The gateway cannot be reached.",
    );
    expect(signInError(apiError(422, "request.invalid", "x"))).toMatch(/3–64 characters/u);
    expect(signInError(apiError(500, "internal", "The gateway said no."))).toBe(
      "The gateway said no.",
    );
    expect(signInError(new Error("boom"))).toBe("Sign-in failed.");
  });
});

describe("the console", () => {
  it.each([
    ["viewer", ["Overview", "Trends", "Alarms", "Diagnosis", "Platform"]],
    ["operator", ["Overview", "Trends", "Alarms", "Diagnosis", "Control", "Platform"]],
    ["engineer", ["Overview", "Trends", "Alarms", "Diagnosis", "Control", "Engineer", "Platform"]],
    [
      "admin",
      ["Overview", "Trends", "Alarms", "Diagnosis", "Control", "Engineer", "Access", "Platform"],
    ],
  ] as const)("gives a %s the workspaces of the role", async (role, workspaces) => {
    signedInAs(role);
    renderApp();
    expect(names(await dock())).toEqual(workspaces);
    expect(screen.getByLabelText("Signed in as").textContent).toBe(`${role} (${role})`);
  });

  it("says why a role sees nothing at an address, and that another does not exist", async () => {
    signedInAs("viewer");
    renderApp("/access");
    expect(
      await screen.findByText("This workspace is not available to the viewer role."),
    ).toBeDefined();
    cleanup();
    renderApp("/nowhere");
    expect(await screen.findByText("There is no workspace at this address.")).toBeDefined();
  });

  it("shows the live connection, the mode of the PLC and the figures the unit is run by", async () => {
    signedInAs("operator");
    renderApp("/platform");
    await dock();
    const connection = () => screen.getByRole("status", { name: "Live data connection" });
    expect(connection().textContent).toBe("Connecting…");
    const [{ options } = { options: null }] = realtime.clients;
    const { handlers } = options as RealtimeOptions;
    act(() => {
      handlers.state("live");
      handlers.frame({
        type: "data",
        channel: "telemetry",
        kind: "state",
        ts_ms: 1,
        data: plantState(),
      });
      handlers.frame({ type: "data", channel: "plc", kind: "status", ts_ms: 1, data: plcStatus() });
    });
    expect(connection().textContent).toBe("Live");
    expect(screen.getByRole("status", { name: "PLC mode" }).textContent).toBe("AUTO");
    expect(screen.getByLabelText("The unit now").textContent).toBe(
      "Output300.0MWDrum140.0barLevel4.80mSteam538°C",
    );
    act(() => {
      handlers.state("reconnecting");
    });
    expect(connection().textContent).toBe("Reconnecting…");
  });

  it("starts dark, cycles the theme and remembers the choice", async () => {
    signedInAs("operator");
    renderApp("/platform");
    const theme = () => document.documentElement.getAttribute("data-theme");
    await userEvent.click(await screen.findByRole("button", { name: "Theme: dark" }));
    expect(theme()).toBe("light");
    expect(usePreferences.getState().theme).toBe("light");
    await userEvent.click(screen.getByRole("button", { name: "Theme: light" }));
    // The page of the tests asks for nothing, so following the system means staying dark.
    expect(theme()).toBe("dark");
    await userEvent.click(screen.getByRole("button", { name: "Theme: as the system" }));
    expect(usePreferences.getState().theme).toBe("dark");
  });

  it("puts the size and the movement an operator chose on the page", async () => {
    signedInAs("operator");
    renderApp("/platform");
    await userEvent.click(await screen.findByRole("button", { name: "Settings" }));
    const settings = screen.getByRole("dialog", { name: "Settings" });
    await userEvent.click(within(settings).getByRole("button", { name: "Compact" }));
    await userEvent.click(within(settings).getByRole("button", { name: "None" }));
    expect(document.documentElement.dataset).toMatchObject({ density: "compact", motion: "calm" });
  });

  it("finds a trend by its name and brings it to the board", async () => {
    signedInAs("viewer");
    renderApp("/platform");
    await dock();
    await userEvent.keyboard("{Control>}k{/Control}");
    await userEvent.type(screen.getByRole("combobox"), "nox{Enter}");
    expect(window.location.pathname).toBe("/trends");
    expect(await screen.findByRole("region", { name: "NOx" })).toBeDefined();
  });

  it("offers no command that reaches the plant, and none a role may not use", async () => {
    signedInAs("viewer");
    renderApp("/platform");
    await dock();
    await userEvent.keyboard("{Control>}k{/Control}");
    const offered = screen.getAllByRole("option").map((option) => option.textContent);
    expect(offered).toContain("TrendsWorkspace");
    expect(offered.filter((text) => /control|engineer|access/iu.test(text ?? ""))).toEqual([]);
    expect(new Set(offered.map((text) => /[A-Z][a-z]+$/u.exec(text ?? "")?.[0]))).toEqual(
      new Set(["Workspace", "Trend", "Setting", "Session"]),
    );
  });

  it("signs out through the gateway", async () => {
    signedInAs("operator");
    vi.mocked(signOut).mockResolvedValue(undefined as never);
    renderApp("/platform");
    await userEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    expect(signOut).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeDefined();
  });

  it("shows the next user nothing of what the last one did and left open", async () => {
    signedInAs("operator");
    vi.mocked(signOut).mockResolvedValue(undefined as never);
    renderApp("/platform");
    await dock();
    act(() => {
      commandGiven("Set the load to 250.0 MW");
      useDeck.getState().setMaximised(true);
    });
    await userEvent.keyboard("{Control>}k{/Control}");
    await userEvent.type(screen.getByRole("combobox"), "sign out{Enter}");
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Sign in" })).toBeDefined();
    });
    expect(useCommandLog.getState().entries).toEqual([]);
    expect(useDeck.getState().maximised).toBe(false);
  });
});
