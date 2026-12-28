import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createUser,
  fetchAudit,
  fetchUsers,
  resetUserPassword,
  revokeUserSessions,
  updateUser,
} from "@/api/endpoints";
import { ApiError } from "@/api/http";
import type { AuditEntry, User } from "@/api/types";
import { useNotices } from "@/store/notices";
import { FIRST_CHOICES, usePreferences } from "@/store/preferences";
import { answer, button, region, renderWorkspace, retype } from "@/test/page";
import { Access } from "./Access";

vi.mock("@/api/endpoints", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/api/endpoints")>();
  return {
    ...original,
    fetchAudit: vi.fn(),
    fetchUsers: vi.fn(),
    createUser: vi.fn(),
    updateUser: vi.fn(),
    resetUserPassword: vi.fn(),
    revokeUserSessions: vi.fn(),
  };
});

vi.mock("@/session/SessionProvider", () => ({
  useUser: () => ({ username: "admin", role: "admin" }),
}));

function entry(overrides: Partial<AuditEntry> = {}): AuditEntry {
  return {
    id: 1,
    user_id: 2,
    username: "operator1",
    role: "operator",
    ip_address: "10.0.0.9",
    method: "POST",
    endpoint: "/api/v1/commands/load",
    request_body_hash: null,
    response_status: 200,
    duration_ms: 12,
    timestamp_ms: 1_789_700_000_000,
    detail: "load_w=180000000",
    outcome: "accepted",
    ...overrides,
  } as AuditEntry;
}

function user(overrides: Partial<User> = {}): User {
  return {
    id: 2,
    username: "operator1",
    role: "operator",
    is_active: true,
    created_at_ms: 1,
    last_login_at_ms: null,
    open_sessions: 1,
    ...overrides,
  };
}

function refusal(status: number, code: string, detail: string): ApiError {
  return new ApiError({ status, code, title: "Error", detail, errors: [], retryAfterS: null });
}

const PASSWORD = "Harbour-Lantern-42";
const account = (name: string) => screen.findByTestId(`user-${name}`);
const notices = () => useNotices.getState().notices;

beforeEach(() => {
  usePreferences.setState(FIRST_CHOICES);
  useNotices.setState({ notices: [] });
  vi.mocked(fetchAudit).mockResolvedValue({
    items: [entry(), entry({ id: 2, response_status: 403, outcome: "refused", detail: null })],
    total: 120,
    limit: 50,
    offset: 0,
  });
  vi.mocked(fetchUsers).mockResolvedValue({
    items: [
      user({ id: 1, username: "admin", role: "admin" }),
      user(),
      user({ id: 3, username: "viewer1", role: "viewer", open_sessions: 0 }),
    ],
    total: 3,
    limit: 50,
    offset: 0,
  });
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("the audit log", () => {
  it("lists entries with who, what, outcome and where from, and marks refusals", async () => {
    renderWorkspace(<Access />);
    await screen.findByText(/accepted/u);
    const [first, second] = within(region("Audit log")).getAllByRole("row").slice(1);
    const cells = within(first as HTMLElement).getAllByRole("cell");
    expect(cells.map((cell) => cell.textContent)).toEqual([
      expect.stringMatching(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC/u) as string,
      "operator1operator",
      "POST /api/v1/commands/loadload_w=180000000",
      "200 acceptedfrom 10.0.0.9",
      "12 ms",
    ]);
    expect(first?.dataset.tone).toBeUndefined();
    expect(second?.dataset.tone).toBe("warn");
  });

  it("applies the filters as one query from the first page", async () => {
    renderWorkspace(<Access />);
    const form = await screen.findByRole("form", { name: "Audit filters" });
    await userEvent.type(within(form).getByLabelText("User"), " operator1 ");
    await userEvent.selectOptions(within(form).getByLabelText("Method"), "POST");
    await userEvent.type(within(form).getByLabelText("Path starts with"), "/api/v1/commands");
    await userEvent.click(within(form).getByLabelText("Refusals only"));
    expect(fetchAudit).toHaveBeenCalledTimes(1);
    await userEvent.click(button(form, "Apply"));
    await waitFor(() => {
      expect(fetchAudit).toHaveBeenLastCalledWith(
        {
          username: "operator1",
          method: "POST",
          endpoint: "/api/v1/commands",
          minStatus: 400,
          fromMs: null,
          toMs: null,
          limit: 50,
          offset: 0,
        },
        expect.anything(),
      );
    });
  });

  it("is read page by page", async () => {
    renderWorkspace(<Access />);
    await screen.findByText("1–50 of 120");
    await userEvent.click(button(region("Audit log"), "Next page"));
    await waitFor(() => {
      expect(vi.mocked(fetchAudit).mock.lastCall?.[0].offset).toBe(50);
    });
  });

  it("explains a refusal of the gateway", async () => {
    vi.mocked(fetchAudit).mockRejectedValue(
      refusal(403, "auth.forbidden", "This action requires the admin role or higher."),
    );
    renderWorkspace(<Access />);
    expect(await screen.findByText("This action requires the admin role or higher.")).toBeDefined();
  });
});

describe("the accounts", () => {
  it("protect the signed-in administrator from themselves", async () => {
    renderWorkspace(<Access />);
    const own = await account("admin");
    expect(own.textContent).toContain("(you)");
    expect(within(own).getByLabelText<HTMLSelectElement>("Role of admin").disabled).toBe(true);
    expect(button(own, "Block…").disabled).toBe(true);
    expect(button(await account("viewer1"), "Sign out everywhere…").disabled).toBe(true);
  });

  it("offer no role change until another role is chosen", async () => {
    vi.mocked(fetchUsers).mockResolvedValue({
      items: [user({ id: 4, username: "newcomer", role: null })],
      total: 1,
      limit: 50,
      offset: 0,
    });
    renderWorkspace(<Access />);
    const row = await account("newcomer");
    const role = within(row).getByLabelText<HTMLSelectElement>("Role of newcomer");
    expect(role.value).toBe("");
    expect(within(row).queryByRole("button", { name: "Apply…" })).toBeNull();
    await userEvent.selectOptions(role, "operator");
    expect(button(row, "Apply…")).toBeDefined();
  });

  it("change their role after a question", async () => {
    vi.mocked(updateUser).mockResolvedValue(user({ role: "engineer" }));
    renderWorkspace(<Access />);
    const row = await account("operator1");
    await userEvent.selectOptions(within(row).getByLabelText("Role of operator1"), "engineer");
    await userEvent.click(button(row, "Apply…"));
    const dialog = screen.getByRole("dialog", { name: "Make operator1 an engineer" });
    expect(dialog.textContent).toContain("They are operator now.");
    await answer("Make engineer");
    expect(updateUser).toHaveBeenCalledWith(2, { role: "engineer" });
    await waitFor(() => {
      expect(notices()[0]).toMatchObject({ tone: "ok", title: "Make operator1 an engineer" });
    });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("are blocked after a question, and a cancel sends nothing", async () => {
    vi.mocked(updateUser).mockResolvedValue(user({ is_active: false }));
    renderWorkspace(<Access />);
    const row = await account("operator1");
    await userEvent.click(button(row, "Block…"));
    await answer("Cancel");
    expect(updateUser).not.toHaveBeenCalled();
    await userEvent.click(button(row, "Block…"));
    await answer("Block");
    expect(updateUser).toHaveBeenCalledWith(2, { is_active: false });
  });

  it("take a new password only once it is long enough, and forget it when it is set", async () => {
    vi.mocked(resetUserPassword).mockResolvedValue({ message: "Password reset." });
    renderWorkspace(<Access />);
    const row = await account("operator1");
    const field = within(row).getByLabelText<HTMLInputElement>("New password for operator1");
    expect(field.type).toBe("password");
    await retype(field, "too-short");
    expect(button(row, "Reset password…").disabled).toBe(true);
    await retype(field, PASSWORD);
    await userEvent.click(button(row, "Reset password…"));
    expect(screen.getByRole("dialog").textContent).not.toContain(PASSWORD);
    await answer("Reset password");
    expect(resetUserPassword).toHaveBeenCalledWith(2, PASSWORD);
    await waitFor(() => {
      expect(field.value).toBe("");
    });
  });

  it("are signed out everywhere; a refusal is shown", async () => {
    vi.mocked(revokeUserSessions).mockRejectedValue(
      refusal(404, "users.not_found", "User 2 does not exist."),
    );
    renderWorkspace(<Access />);
    await userEvent.click(button(await account("operator1"), "Sign out everywhere…"));
    await answer("Sign out everywhere");
    expect(revokeUserSessions).toHaveBeenCalledWith(2);
    await waitFor(() => {
      expect(notices()[0]).toMatchObject({ tone: "crit", text: "User 2 does not exist." });
    });
  });
});

describe("a new account", () => {
  async function openForm(): Promise<HTMLElement> {
    renderWorkspace(<Access />);
    await userEvent.click(await screen.findByRole("button", { name: "New user…" }));
    return screen.getByRole("form", { name: "Create a user" });
  }

  it("needs a valid name and a long password", async () => {
    vi.mocked(createUser).mockResolvedValue(
      user({ id: 9, username: "shift.lead", role: "engineer" }),
    );
    const form = await openForm();
    const create = button(form, "Create");
    await userEvent.type(within(form).getByLabelText("Username"), "shift.lead");
    await userEvent.type(within(form).getByLabelText("Initial password"), "short");
    expect(create.disabled).toBe(true);
    await retype(within(form).getByLabelText("Initial password"), PASSWORD);
    await userEvent.selectOptions(within(form).getByLabelText("Role"), "engineer");
    expect(create.disabled).toBe(false);
    await userEvent.click(create);
    expect(createUser).toHaveBeenCalledWith({
      username: "shift.lead",
      password: PASSWORD,
      role: "engineer",
    });
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
    expect(notices()[0]).toMatchObject({
      tone: "ok",
      title: "Created shift.lead",
      text: "Role: engineer",
    });
  });

  it("is refused before sending when the name is outside the gateway's pattern", async () => {
    const form = await openForm();
    await userEvent.type(within(form).getByLabelText("Username"), "has space");
    await userEvent.type(within(form).getByLabelText("Initial password"), PASSWORD);
    expect(button(form, "Create").disabled).toBe(true);
  });

  it("keeps the form open when the gateway refuses it", async () => {
    vi.mocked(createUser).mockRejectedValue(
      refusal(409, "users.exists", "A user named shift.lead exists already."),
    );
    const form = await openForm();
    await userEvent.type(within(form).getByLabelText("Username"), "shift.lead");
    await userEvent.type(within(form).getByLabelText("Initial password"), PASSWORD);
    await userEvent.click(button(form, "Create"));
    expect((await within(form).findByRole("alert")).textContent).toBe(
      "A user named shift.lead exists already.",
    );
  });
});
