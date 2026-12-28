import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "@/api/http";
import { Notices } from "@/deck/Notices";
import { useNotices } from "@/store/notices";
import { answer, testClient } from "@/test/page";
import { CommandLines } from "./CommandLines";
import { forgetCommands } from "./log";
import { type Answer, useCommand } from "./useCommand";

const ACCEPTED: Answer = { accepted: true, reason: "" };

function Harness({ run, onDone }: { run: () => Promise<Answer>; onDone?: () => void }) {
  const { ask, runNow, dialog } = useCommand(["plc"]);
  return (
    <>
      <button
        type="button"
        onClick={() => {
          ask({
            title: "Trip the unit",
            body: <p>The fuel is shut off.</p>,
            confirmLabel: "Trip now",
            danger: true,
            run,
            onDone,
          });
        }}
      >
        Trip…
      </button>
      <button
        type="button"
        onClick={() => {
          runNow("Pause the plant", run);
        }}
      >
        Pause
      </button>
      {dialog}
      <CommandLines />
      <Notices />
    </>
  );
}

function renderHarness(run: () => Promise<Answer>, onDone?: () => void) {
  const client = testClient();
  const invalidate = vi.spyOn(client, "invalidateQueries");
  render(
    <QueryClientProvider client={client}>
      <Harness run={run} onDone={onDone} />
    </QueryClientProvider>,
  );
  return { invalidate };
}

const press = (name: string) => userEvent.click(screen.getByRole("button", { name }));
/** The newest line of the log of commands. */
const line = () => screen.getAllByRole("list")[0]?.firstElementChild as HTMLElement;

beforeEach(() => {
  forgetCommands();
  useNotices.setState({ notices: [] });
});

afterEach(cleanup);

describe("useCommand", () => {
  it("runs a confirmed command once, refreshes what it changed and says what came of it", async () => {
    const run = vi.fn(() => Promise.resolve(ACCEPTED));
    const onDone = vi.fn();
    const { invalidate } = renderHarness(run, onDone);
    expect(screen.getByText(/stand here with their answers/u)).toBeDefined();

    await press("Trip…");
    expect(run).not.toHaveBeenCalled();
    await answer("Trip now");
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
    expect(run).toHaveBeenCalledTimes(1);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["plc"] });
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(line().dataset.outcome).toBe("accepted");
    expect(line().textContent).toContain("Trip the unitAccepted.");
    const notices = screen.getByRole("list", { name: "Notices" });
    expect(within(notices).getByRole("status").textContent).toBe("Trip the unit");
  });

  it("runs nothing when the operator cancels, and logs nothing", async () => {
    const run = vi.fn(() => Promise.resolve(ACCEPTED));
    renderHarness(run);
    await press("Trip…");
    await answer("Cancel");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(run).not.toHaveBeenCalled();
    expect(screen.getByText(/stand here with their answers/u)).toBeDefined();
  });

  it("runs at once what needs no question", async () => {
    const run = vi.fn(() => Promise.resolve(ACCEPTED));
    renderHarness(run);
    await press("Pause");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(run).toHaveBeenCalledTimes(1);
    await waitFor(() => {
      expect(line().textContent).toContain("Pause the plantAccepted.");
    });
  });

  it("shows a refusal of the PLC with its reason, and it stays", async () => {
    const onDone = vi.fn();
    renderHarness(
      () => Promise.resolve({ accepted: false, reason: "Emergency stop is active." }),
      onDone,
    );
    await press("Trip…");
    await answer("Trip now");
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe("Refused: Trip the unitEmergency stop is active.");
    expect(line().dataset.outcome).toBe("refused");
    expect(line().textContent).toContain("Refused: Emergency stop is active.");
    expect(onDone).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("shows an error of the gateway as a refusal, never as a success", async () => {
    const onDone = vi.fn();
    renderHarness(
      () =>
        Promise.reject(
          new ApiError({
            status: 409,
            code: "plc.unavailable",
            title: "Conflict",
            detail: "The PLC did not answer.",
            errors: [],
            retryAfterS: null,
          }),
        ),
      onDone,
    );
    await press("Pause");
    expect((await screen.findByRole("alert")).textContent).toContain("The PLC did not answer.");
    expect(line().dataset.outcome).toBe("refused");
    expect(onDone).not.toHaveBeenCalled();
  });

  it("shows a command that is still on its way as such", async () => {
    let finish: (value: Answer) => void = () => undefined;
    renderHarness(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    await press("Pause");
    await waitFor(() => {
      expect(line().dataset.outcome).toBe("running");
    });
    expect(line().textContent).toContain("On its way…");
    finish(ACCEPTED);
    await waitFor(() => {
      expect(line().dataset.outcome).toBe("accepted");
    });
  });
});
