// Commands to the unit: every one asks first, and none leaves the gateway's limits.

import { expect, test } from "@playwright/test";

import { answer, goTo, signIn } from "./support";

test("a load change asks first, reaches the PLC, and a cancel sends nothing", async ({ page }) => {
  await signIn(page, "operator");
  await goTo(page, "Control");
  const load = page.getByRole("region", { name: "Load" });
  const commands = page.getByRole("region", { name: "Commands" });
  const demand = page.getByLabel("New demand [MW]");
  const original = await demand.inputValue();
  const target = String(Number(original) === 290 ? 280 : 290);

  await demand.fill(target);
  await load.getByRole("button", { name: "Set load…" }).click();
  await expect(page.getByRole("dialog", { name: `Set the load to ${target}.0 MW` })).toContainText(
    `The demand is ${original}`,
  );
  await answer(page, "Cancel");
  await expect(commands.getByRole("listitem")).toHaveCount(0);

  await load.getByRole("button", { name: "Set load…" }).click();
  await answer(page, `Set ${target}.0 MW`);
  await expect(commands.getByRole("listitem").first()).toContainText("Accepted.");
  await expect(load).toContainText(`Demand${target}.0MW`);

  await demand.fill(original);
  await load.getByRole("button", { name: "Set load…" }).click();
  await answer(page, /^Set /u);
  await expect(load).toContainText(`Demand${original}.0MW`);
});

test("a question keeps the focus while it is open and gives it back", async ({ page }) => {
  await signIn(page, "operator");
  await goTo(page, "Control");
  const ask = page
    .getByRole("region", { name: "Emergency stop" })
    .getByRole("button", { name: "Emergency stop…" });
  await ask.click();
  const dialog = page.getByRole("dialog", { name: "Trip the unit" });
  await expect(dialog.getByRole("button", { name: "Trip now" })).toBeFocused();
  for (let press = 0; press < 5; press += 1) {
    await page.keyboard.press("Tab");
    // The browser's own controls may take their turn; nothing behind the question may.
    const behind = await page.evaluate(() => {
      const focused = document.activeElement;
      return focused !== null && focused !== document.body && focused.closest("dialog") === null;
    });
    expect(behind).toBe(false);
  }
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(ask).toBeFocused();
  await expect(page.getByRole("banner").getByLabel("PLC mode")).not.toHaveText("E-STOP");
});

test("values outside the gateway's limits cannot be sent", async ({ page }) => {
  await signIn(page, "engineer");
  await goTo(page, "Control");
  await page.getByLabel("New demand [MW]").fill("350");
  await expect(
    page.getByRole("region", { name: "Load" }).getByRole("button", { name: "Set load…" }),
  ).toBeDisabled();
  await page.getByLabel("Drum pressure [bar]").fill("200");
  await expect(
    page.getByRole("region", { name: "Setpoints" }).getByRole("button", { name: "Apply…" }),
  ).toBeDisabled();
});
