// The console on the screens it meets: a tablet held either way, a projector, a laptop, a desk.
// The page itself never scrolls; every workspace fits its window with its dock and its tiles.
// Screenshots land in e2e-results for review.

import { expect, type Page, test } from "@playwright/test";

import { goTo, refusedByPolicy, signIn, workspaces } from "./support";

const VIEWPORTS = [
  { name: "tablet-portrait", width: 768, height: 1024 },
  { name: "tablet-landscape", width: 1024, height: 768 },
  { name: "projector", width: 1280, height: 720 },
  { name: "laptop", width: 1440, height: 900 },
  { name: "desk", width: 1920, height: 1080 },
] as const;

/** How far the page reaches beyond its window, sideways and down [px]. */
async function overflow(page: Page): Promise<[number, number]> {
  return page.evaluate(() => {
    const { scrollWidth, clientWidth, scrollHeight, clientHeight } = document.documentElement;
    return [scrollWidth - clientWidth, scrollHeight - clientHeight];
  });
}

/** Titles of tiles that are cut short. */
async function cutTitles(page: Page): Promise<string[]> {
  return page
    .locator(".frame-bar h3 > span.truncate:visible")
    .evaluateAll((titles) =>
      titles
        .filter((title) => title.scrollWidth > title.clientWidth + 1)
        .map((title) => title.textContent ?? ""),
    );
}

for (const viewport of VIEWPORTS) {
  test(`every workspace fits a ${viewport.name} (${String(viewport.width)}×${String(viewport.height)})`, async ({
    page,
  }) => {
    const refused = refusedByPolicy(page);
    await page.setViewportSize({ width: viewport.width, height: viewport.height });
    await page.goto("/");
    await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
    expect(await overflow(page), "sign-in").toEqual([0, 0]);
    await page.screenshot({ path: `e2e-results/layout-${viewport.name}-sign-in.png` });

    await signIn(page, "admin");
    const names = await workspaces(page);
    expect(names).toHaveLength(8);
    for (const name of names) {
      await goTo(page, name);
      await expect(page.getByRole("heading").first()).toBeInViewport();
      await expect(page.getByRole("main").getByRole("region").nth(1)).toBeInViewport();
      await page.waitForLoadState("networkidle");
      expect(await overflow(page), name).toEqual([0, 0]);
      expect(await cutTitles(page), `titles of ${name}`).toEqual([]);
      await page.screenshot({
        path: `e2e-results/layout-${viewport.name}-${name.toLowerCase()}.png`,
      });
    }
    // The fonts are the console's own, and no style or script came from anywhere else.
    expect(await page.evaluate(() => document.fonts.check('12px "Plex Sans"'))).toBe(true);
    expect(refused).toEqual([]);
  });
}

test("what a tile is for stays in reach on a small window", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await signIn(page, "engineer");
  await goTo(page, "Control");
  for (const [tile, button] of [
    ["Load", "Set load…"],
    ["Emergency stop", "Emergency stop…"],
    ["Manual valves", "Send positions…"],
    ["Setpoints", "Apply…"],
  ] as const) {
    await expect(
      page.getByRole("region", { name: tile }).getByRole("button", { name: button }),
      button,
    ).toBeInViewport({ ratio: 1 });
  }
});
