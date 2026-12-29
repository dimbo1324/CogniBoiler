// Which workspaces and which commands each role finds on its deck.

import { expect, test } from "@playwright/test";

import { goTo, signIn, workspaces } from "./support";

const EVERYBODY = ["Overview", "Trends", "Alarms", "Diagnosis"];

test("a viewer watches but has no control, and its address says so", async ({ page }) => {
  await signIn(page, "viewer");
  expect(await workspaces(page)).toEqual([...EVERYBODY, "Platform"]);
  for (const path of ["/control", "/access"]) {
    await page.goto(path);
    await expect(page.getByRole("main").getByRole("status")).toHaveText(
      "This workspace is not available to the viewer role.",
    );
  }
  await page.goto("/nowhere");
  await expect(page.getByRole("main").getByRole("status")).toHaveText(
    "There is no workspace at this address.",
  );
});

test("an operator controls load, mode and valves but not setpoints or the trip reset", async ({
  page,
}) => {
  await signIn(page, "operator");
  expect(await workspaces(page)).toEqual([...EVERYBODY, "Control", "Platform"]);
  await goTo(page, "Control");
  for (const name of ["Load", "Mode", "Emergency stop", "Manual valves"]) {
    await expect(page.getByRole("region", { name, exact: true })).toBeVisible();
  }
  await expect(page.getByRole("region", { name: "Setpoints" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /Reset E-Stop/u })).toHaveCount(0);
  await page.screenshot({ path: "e2e-results/control-operator.png" });
});

test("an engineer also has setpoints and the plant itself", async ({ page }) => {
  await signIn(page, "engineer");
  expect(await workspaces(page)).toEqual([...EVERYBODY, "Control", "Engineer", "Platform"]);
  await goTo(page, "Control");
  await expect(page.getByRole("region", { name: "Setpoints" })).toBeVisible();
  await goTo(page, "Engineer");
  await expect(page.getByRole("region", { name: "Faults", exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Scenarios" })).toContainText(
    "Feedwater pump failure drill",
  );
  await page.screenshot({ path: "e2e-results/engineer.png" });
});

test("an admin also has the accounts and the audit log", async ({ page }) => {
  await signIn(page, "admin");
  expect(await workspaces(page)).toEqual([
    ...EVERYBODY,
    "Control",
    "Engineer",
    "Access",
    "Platform",
  ]);
});
