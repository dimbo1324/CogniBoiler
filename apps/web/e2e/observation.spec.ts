// What everybody may watch: the mimic, trends, alarms, the diagnosis, in either theme.

import { expect, test } from "@playwright/test";

import { goTo, refusedByPolicy, signIn, signOut } from "./support";

test("a wrong password is refused without saying whether the account exists", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Username").fill("nobody-e2e");
  await page.getByLabel("Password").fill("not-the-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toHaveText("Invalid username or password.");
});

test("the operator sees the live mimic, and a reload keeps the session", async ({ page }) => {
  const refused = refusedByPolicy(page);
  await signIn(page, "operator");
  await expect(page.getByLabel("Live data connection")).toHaveText("Live");
  await expect(page.getByTestId("mimic-power")).toContainText("MW");
  await expect(page.getByTestId("mimic-drum-pressure")).toContainText("bar");
  await expect(page.getByRole("banner").getByLabel("PLC mode")).toBeVisible();
  await page.screenshot({ path: "e2e-results/overview.png" });
  expect(refused).toEqual([]);

  await page.reload();
  await expect(page.getByLabel("Signed in as")).toContainText("operator");
  await signOut(page);
  await page.reload();
  await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
});

test("trends draw live values and recorded history with KPIs", async ({ page }) => {
  await signIn(page, "viewer");
  await goTo(page, "Trends");
  const chart = page.getByTestId("trend-electrical_power");
  await expect(chart.locator("canvas")).toBeVisible();
  await expect(chart.getByRole("status")).toContainText(/\d MW/u);
  await page.getByRole("button", { name: "1 h", exact: true }).click();
  await expect(page.getByTestId("kpis")).toContainText("kJ/kWh");
  await page.getByRole("button", { name: "Drum level as a table" }).click();
  await expect(
    page.getByRole("table", { name: "Drum level" }).getByRole("row").nth(1),
  ).toBeVisible();
  await page.screenshot({ path: "e2e-results/trends.png" });
});

test("the alarms of now and of the past stand side by side", async ({ page }) => {
  await signIn(page, "viewer");
  const loaded = page.waitForResponse((response) =>
    response.url().includes("/api/v1/alarms/history"),
  );
  await goTo(page, "Alarms");
  expect((await loaded).status()).toBe(200);
  await expect(page.getByRole("region", { name: "Active alarms" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Alarm history" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Acknowledge/u })).toHaveCount(0);
  await page.screenshot({ path: "e2e-results/alarms.png" });
});

test("the early diagnosis says what it thinks, or that it does not run", async ({ page }) => {
  await signIn(page, "viewer");
  await goTo(page, "Diagnosis");
  const now = page.getByRole("region", { name: "Diagnosis right now" });
  await expect(now).toContainText(
    /Nothing unusual|Standing by|% sure|instrument has failed|is not running/u,
  );
  await expect(page.getByRole("region", { name: "Past findings" })).toBeVisible();
  await page.screenshot({ path: "e2e-results/diagnosis.png" });
});

test("the console is dark to begin with, and the choice survives a reload", async ({ page }) => {
  await signIn(page, "viewer");
  const html = page.locator("html");
  // Nobody chose anything yet: a control room console opens dark.
  await expect(html).toHaveAttribute("data-theme", "dark");
  await expect(page.getByTestId("mimic-power")).toContainText("MW");
  await page.screenshot({ path: "e2e-results/overview-dark.png" });

  await page.getByRole("button", { name: "Theme: dark" }).click();
  await expect(html).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "light");
  await expect(page.getByTestId("mimic-power")).toContainText("MW");
  await page.screenshot({ path: "e2e-results/overview-light.png" });

  // Following the system resolves to one of the two themes, never to no theme at all.
  await page.getByRole("button", { name: "Theme: light" }).click();
  await expect(html).toHaveAttribute("data-theme", /^(dark|light)$/u);
  await page.getByRole("button", { name: "Theme: as the system" }).click();
  await expect(html).toHaveAttribute("data-theme", "dark");
});
