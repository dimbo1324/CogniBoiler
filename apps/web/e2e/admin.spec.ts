// What an administrator does: accounts, their sessions, the audit log, and the platform's health.

import { randomBytes } from "node:crypto";
import { expect, test } from "@playwright/test";

import { answer, goTo, signIn } from "./support";

// One account the checks own. It is created on the first run and left blocked, with a
// password nobody knows, after every run.
const E2E_USER = "e2e-user";

function freshPassword(): string {
  return randomBytes(18).toString("base64url");
}

test("an admin creates, promotes, blocks and unblocks a user; blocking closes sign-in", async ({
  page,
  browser,
}) => {
  await signIn(page, "admin");
  await goTo(page, "Access");
  const row = page.getByTestId(`user-${E2E_USER}`);
  await expect(page.getByTestId("user-admin")).toBeVisible();

  if ((await row.count()) === 0) {
    await page.getByRole("button", { name: "New user…" }).click();
    const form = page.getByRole("form", { name: "Create a user" });
    await form.getByLabel("Username").fill(E2E_USER);
    await form.getByLabel("Initial password").fill(freshPassword());
    await form.getByLabel("Role").selectOption("viewer");
    await form.getByRole("button", { name: "Create" }).click();
    await expect(row).toContainText("active");
  }

  const password = freshPassword();
  await row.getByLabel(`New password for ${E2E_USER}`).fill(password);
  await row.getByRole("button", { name: "Reset password…" }).click();
  await answer(page, "Reset password");
  await expect(row.getByLabel(`New password for ${E2E_USER}`)).toHaveValue("");

  if ((await row.getByRole("button", { name: "Unblock…" }).count()) > 0) {
    await row.getByRole("button", { name: "Unblock…" }).click();
    await answer(page, "Unblock");
    await expect(row).toContainText("active");
  }

  await row.getByLabel(`Role of ${E2E_USER}`).selectOption("operator");
  await row.getByRole("button", { name: "Apply…" }).click();
  await answer(page, "Make operator");
  await expect(row.getByRole("button", { name: "Apply…" })).toHaveCount(0);
  await expect(row.getByLabel(`Role of ${E2E_USER}`)).toHaveValue("operator");

  const other = await browser.newContext();
  const userPage = await other.newPage();
  await userPage.goto("/");
  await userPage.getByLabel("Username").fill(E2E_USER);
  await userPage.getByLabel("Password").fill(password);
  await userPage.getByRole("button", { name: "Sign in" }).click();
  await expect(userPage.getByLabel("Signed in as")).toContainText(`${E2E_USER} (operator)`);

  await row.getByRole("button", { name: "Block…" }).click();
  await answer(page, "Block");
  await expect(row).toContainText("blocked");

  await userPage
    .getByRole("navigation", { name: "Workspaces" })
    .getByRole("button", { name: "Alarms", exact: true })
    .click();
  await expect(userPage.getByRole("button", { name: "Sign in" })).toBeVisible({ timeout: 45_000 });
  await userPage.getByLabel("Username").fill(E2E_USER);
  await userPage.getByLabel("Password").fill(password);
  await userPage.getByRole("button", { name: "Sign in" }).click();
  await expect(userPage.getByRole("alert")).toHaveText("Invalid username or password.");
  await other.close();

  await row.getByLabel(`Role of ${E2E_USER}`).selectOption("viewer");
  await row.getByRole("button", { name: "Apply…" }).click();
  await answer(page, "Make viewer");
  await expect(row.getByLabel(`Role of ${E2E_USER}`)).toHaveValue("viewer");
  await page.screenshot({ path: "e2e-results/access.png" });
});

test("an admin cannot block their own account", async ({ page }) => {
  await signIn(page, "admin");
  await goTo(page, "Access");
  await expect(
    page.getByTestId("user-admin").getByRole("button", { name: "Block…" }),
  ).toBeDisabled();
});

test("the audit log filters by user and path and shows refusals", async ({ page }) => {
  // A refusal of this check's own, so that there is one to find on a fresh stack.
  const refused = await page.request.post("/auth/login", {
    data: { username: "nobody-e2e", password: "not-the-password" },
  });
  expect(refused.status()).toBe(401);
  await signIn(page, "admin");
  await goTo(page, "Access");
  const filters = page.getByRole("form", { name: "Audit filters" });
  await filters.getByLabel("User").fill("admin");
  await filters.getByLabel("Path starts with").fill("/auth/");
  await filters.getByRole("button", { name: "Apply" }).click();
  const newest = page.getByRole("region", { name: "Audit log" }).getByRole("row").nth(1);
  await expect(newest).toContainText("/auth/");
  await expect(newest).toContainText("admin");

  await filters.getByLabel("User").fill("");
  await filters.getByLabel("Path starts with").fill("/auth/login");
  await filters.getByLabel("Refusals only").check();
  await filters.getByRole("button", { name: "Apply" }).click();
  await expect(newest).toContainText("refused: invalid credentials");
});

test("the platform shows every service and how old the telemetry is", async ({ page }) => {
  await signIn(page, "viewer");
  await goTo(page, "Platform");
  await expect(page.getByTestId("platform-status")).toContainText("Ready");
  for (const name of [
    "database",
    "physics-engine",
    "plc-controller",
    "alert-manager",
    "historian",
  ]) {
    await expect(page.getByTestId(`component-${name}`)).toContainText("up");
  }
  await expect(page.getByRole("region", { name: "Live data" })).toContainText("s ago");
});
