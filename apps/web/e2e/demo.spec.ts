// The five-minute demo of VISION §7, played through the console by three people at once:
// an operator, an engineer and an admin, each in their own browser session. The simulation
// runs ten times faster so the trip and the recovery take a minute, not ten.

import { type Browser, expect, type Page, request, test } from "@playwright/test";

import { answer, type DemoRole, demoPassword, goTo, signIn } from "./support";

const DEMO_SPEED = 10;

async function personPage(browser: Browser, role: DemoRole): Promise<Page> {
  const context = await browser.newContext();
  const page = await context.newPage();
  await signIn(page, role);
  return page;
}

async function outputMw(page: Page): Promise<number> {
  const text = (await page.getByTestId("mimic-power").textContent()) ?? "";
  return Number(/(-?\d+(?:\.\d+)?)/u.exec(text)?.[1] ?? Number.NaN);
}

/** Put the simulation back to real time whatever happened, through the API. */
async function restoreRealTime(baseURL: string | undefined): Promise<void> {
  const api = await request.newContext({ baseURL, ignoreHTTPSErrors: true });
  try {
    const login = await api.post("/auth/login", {
      data: { username: "engineer", password: demoPassword("engineer") },
    });
    const { access_token: token } = (await login.json()) as { access_token: string };
    await api.post("/api/v1/simulation/speed", {
      data: { speed_factor: 1 },
      headers: { Authorization: `Bearer ${token}` },
    });
  } finally {
    await api.dispose();
  }
}

test("the demo scenario: load change, pump failure, trip, acknowledgement, reset, audit", async ({
  browser,
  baseURL,
}) => {
  test.setTimeout(420_000);
  const engineer = await personPage(browser, "engineer");
  const operator = await personPage(browser, "operator");
  try {
    // Setup: the unit at 250 MW, simulated ten times faster.
    await goTo(engineer, "Engineer");
    await engineer
      .getByTestId("scenario-steady_state")
      .getByRole("button", { name: "Load…" })
      .click();
    await answer(engineer, "Load scenario");
    await expect(engineer.getByRole("list", { name: "Notices" })).toContainText(
      "Load “Nominal load”",
    );
    await engineer.getByRole("button", { name: `${String(DEMO_SPEED)}×`, exact: true }).click();
    await expect(engineer.getByTestId("simulation-state")).toContainText(
      `running at ${String(DEMO_SPEED)}×`,
    );

    // 0:30 — the operator sees the unit at 250 MW in AUTO.
    await expect.poll(() => outputMw(operator), { timeout: 30_000 }).toBeGreaterThan(240);
    expect(await outputMw(operator)).toBeLessThan(260);
    await expect(operator.getByRole("banner").getByLabel("PLC mode")).toHaveText("AUTO");
    await goTo(operator, "Alarms");
    const acknowledgeAll = operator.getByRole("button", { name: /Acknowledge all/u });
    if (await acknowledgeAll.isEnabled()) {
      await acknowledgeAll.click();
    }

    // 1:00 — the operator raises the load to 300 MW and the unit follows.
    await goTo(operator, "Control");
    await operator.getByLabel("New demand [MW]").fill("300");
    await operator
      .getByRole("region", { name: "Load" })
      .getByRole("button", { name: "Set load…" })
      .click();
    await answer(operator, "Set 300.0 MW");
    await expect(operator.getByRole("region", { name: "Commands" })).toContainText("Accepted.");
    await goTo(operator, "Overview");
    await expect.poll(() => outputMw(operator), { timeout: 60_000 }).toBeGreaterThan(290);
    await operator.screenshot({ path: "e2e-results/demo-1-300mw.png" });

    // 2:00 — the engineer fails the feedwater pump.
    const faults = engineer.getByRole("region", { name: "Faults", exact: true });
    await faults.getByLabel("Fault", { exact: true }).selectOption("feedwater_pump_failure");
    await faults.getByRole("button", { name: "Inject…" }).click();
    await answer(engineer, "Inject fault");
    await expect(engineer.getByTestId("fault-feedwater_pump_failure")).toBeVisible();

    // 2:20 — the level falls, the interlock trips the unit, a critical alarm flashes.
    await expect(operator.getByRole("banner").getByLabel("PLC mode")).toHaveText("E-STOP", {
      timeout: 120_000,
    });
    const strip = operator.getByRole("alert").filter({ hasText: "critical" });
    await expect(strip).toHaveClass(/flashing/u);
    await operator.screenshot({ path: "e2e-results/demo-2-trip.png" });

    // 3:00 — acknowledge, clear the fault, reset once the cause has cleared.
    await strip.getByRole("link", { name: "Open alarms" }).click();
    await operator.getByRole("button", { name: /Acknowledge all/u }).click();
    await expect(strip).toHaveCount(0);

    await engineer
      .getByTestId("fault-feedwater_pump_failure")
      .getByRole("button", { name: "Clear…" })
      .click();
    await answer(engineer, "Clear fault");
    await expect(engineer.getByTestId("fault-feedwater_pump_failure")).toHaveCount(0);

    await goTo(engineer, "Control");
    const stop = engineer.getByRole("region", { name: "Emergency stop" });
    await expect(stop).toContainText("The cause has cleared", { timeout: 180_000 });
    await stop.getByRole("button", { name: "Reset E-Stop…" }).click();
    await answer(engineer, "Reset E-Stop");
    await expect(
      engineer.getByRole("region", { name: "Commands" }).getByRole("listitem").first(),
    ).toContainText("Accepted.");
    await expect(operator.getByRole("banner").getByLabel("PLC mode")).toHaveText("AUTO");

    // The unit goes back on load in AUTO.
    await goTo(operator, "Overview");
    await expect.poll(() => outputMw(operator), { timeout: 120_000 }).toBeGreaterThan(50);
    await operator.screenshot({ path: "e2e-results/demo-3-recovery.png" });

    // 4:10 — the admin reads who changed the load and who reset the trip, and when.
    const admin = await personPage(browser, "admin");
    await goTo(admin, "Access");
    const filters = admin.getByRole("form", { name: "Audit filters" });
    await filters.getByLabel("Path starts with").fill("/api/v1/commands");
    await filters.getByRole("button", { name: "Apply" }).click();
    const log = admin.getByRole("region", { name: "Audit log" });
    await expect(
      log.getByRole("row").filter({ hasText: "/api/v1/commands/reset" }).first(),
    ).toContainText("engineer");
    await expect(
      log.getByRole("row").filter({ hasText: "/api/v1/commands/load" }).first(),
    ).toContainText("operator");
    await admin.screenshot({ path: "e2e-results/demo-4-audit.png" });
    await admin.context().close();
  } finally {
    await restoreRealTime(baseURL);
    await operator.context().close();
    await engineer.context().close();
  }
});
