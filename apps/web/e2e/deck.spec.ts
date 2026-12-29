// How the console moves: sideways from one workspace to the next, tiles by hand and by key, and
// the layers over them. What a unit test cannot see: real layout, real animations, real focus.

import { expect, type Locator, type Page, test } from "@playwright/test";

import { goTo, signIn } from "./support";

const tile = (page: Page, name: string) => page.getByRole("region", { name, exact: true });

async function box(locator: Locator) {
  const found = await locator.boundingBox();
  if (found === null) {
    throw new Error("the element is not on the page");
  }
  return found;
}

/** The middle of a tile's title bar, away from its buttons. */
async function barOf(page: Page, name: string): Promise<{ x: number; y: number }> {
  const { x, y, width } = await box(tile(page, name).locator("header"));
  return { x: x + width * 0.45, y: y + 16 };
}

async function drag(page: Page, from: { x: number; y: number }, to: { x: number; y: number }) {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 8 });
  await page.mouse.up();
}

/**
 * Tiles glide to their places; this is where they come to rest. The page itself is asked whether
 * anything still moves: two looks at one place prove nothing on a busy computer, which may not have
 * drawn a frame between them.
 */
async function settled(page: Page, name: string) {
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          document
            .getAnimations()
            .filter((item) => item.timeline instanceof DocumentTimeline)
            .filter((item) => item.playState === "running")
            // Flames and flows never end.
            .filter((item) => Number.isFinite(Number(item.effect?.getComputedTiming().endTime)))
            .length,
      ),
    )
    .toBe(0);
  return box(tile(page, name));
}

test("the workspaces go round sideways and keep their address", async ({ page }) => {
  await signIn(page, "viewer");
  await page.keyboard.press("ArrowRight");
  await expect(page).toHaveURL(/\/trends$/u);
  await expect(page.getByTestId("trend-electrical_power").locator("canvas")).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/\/platform$/u);
  await page.goBack();
  await expect(page).toHaveURL(/\/$/u);
  await page.getByRole("button", { name: "On to Trends" }).click();
  await expect(page).toHaveURL(/\/trends$/u);
  await page.reload();
  await expect(tile(page, "Drum level")).toBeVisible();
});

test("a tile is moved, pulled and shelved by hand, and stays so after a reload", async ({
  page,
}) => {
  await signIn(page, "viewer");
  await goTo(page, "Trends");
  const output = await settled(page, "Electrical output");
  const pressure = await settled(page, "Drum pressure");

  // Two tiles change places.
  await drag(page, await barOf(page, "Electrical output"), {
    x: pressure.x + pressure.width / 2,
    y: pressure.y + 60,
  });
  expect((await settled(page, "Electrical output")).x).toBeCloseTo(pressure.x, 0);
  expect((await settled(page, "Drum pressure")).x).toBeCloseTo(output.x, 0);

  // An edge is pulled, and the neighbour gives way.
  const edge = await settled(page, "Drum pressure");
  const cell = edge.width / 6;
  await drag(
    page,
    { x: edge.x + edge.width - 2, y: edge.y + edge.height / 2 },
    { x: edge.x + edge.width + cell * 2, y: edge.y + edge.height / 2 },
  );
  expect((await settled(page, "Drum pressure")).width).toBeGreaterThan(edge.width + cell);
  expect((await settled(page, "Electrical output")).width).toBeLessThan(edge.width - cell);

  await tile(page, "Drum level")
    .getByRole("button", { name: /on the shelf/u })
    .click();
  await expect(tile(page, "Drum level")).toHaveCount(0);

  const kept = await settled(page, "Drum pressure");
  await page.reload();
  await expect(tile(page, "Drum pressure")).toBeVisible();
  expect((await settled(page, "Drum pressure")).width).toBeCloseTo(kept.width, 0);
  await expect(tile(page, "Drum level")).toHaveCount(0);

  await page.getByRole("button", { name: "Arrange the board as at first" }).click();
  await expect(tile(page, "Drum level")).toBeVisible();
  expect((await settled(page, "Electrical output")).x).toBeCloseTo(output.x, 0);
});

test("the same is done with the keys", async ({ page }) => {
  await signIn(page, "viewer");
  await goTo(page, "Trends");
  const before = await settled(page, "Electrical output");
  await tile(page, "Electrical output")
    .getByRole("button", { name: /^Arrange/u })
    .focus();
  await page.keyboard.press("ArrowRight");
  expect((await settled(page, "Electrical output")).x).toBeGreaterThan(before.x);
  // The arrows moved the tile, not the deck.
  await expect(page).toHaveURL(/\/trends$/u);
  await expect(page.getByRole("status").filter({ hasText: "column 7" })).toHaveCount(1);
});

test("a trend is found by its name and comes to the board", async ({ page }) => {
  await signIn(page, "viewer");
  await page.keyboard.press("Control+k");
  const field = page.getByRole("combobox");
  await expect(field).toBeFocused();
  await field.fill("condenser");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/trends$/u);
  await expect(tile(page, "Condenser pressure")).toBeInViewport();
});

test("the map, the whole window and Escape", async ({ page }) => {
  await signIn(page, "viewer");
  await page.keyboard.press("m");
  const map = page.getByRole("dialog", { name: "Workspaces" });
  await expect(map.getByRole("listitem")).toHaveCount(5);
  await page.keyboard.press("5");
  await expect(map).toHaveCount(0);
  await expect(page).toHaveURL(/\/platform$/u);

  await page.keyboard.press("f");
  await expect(page.getByRole("banner")).not.toBeInViewport();
  const slide = await box(page.getByRole("main"));
  const window = page.viewportSize();
  expect(slide.width).toBeGreaterThan((window?.width ?? 0) - 20);
  // Unacknowledged alarms keep their strip above it whatever the window shows.
  const strip = page.getByRole("alert").filter({ hasText: "unacknowledged" });
  const taken = (await strip.count()) > 0 ? (await box(strip)).height : 0;
  expect(slide.height).toBeGreaterThan((window?.height ?? 0) - taken - 20);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("banner")).toBeInViewport();
});

test("nothing moves for somebody who asked for less motion", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await signIn(page, "viewer");
  await expect(page.getByTestId("mimic-power")).toContainText("MW");
  // What lasts less than a frame nobody sees: a millisecond is how the console says "no movement",
  // because the deck still has to learn that a slide is over.
  const moving = () =>
    page.evaluate(() => {
      const frameMs = 16;
      return document
        .getAnimations()
        .filter((item) => item.timeline instanceof DocumentTimeline)
        .filter((item) => item instanceof CSSAnimation && item.animationName !== "flash")
        .filter((item) => Number(item.effect?.getComputedTiming().duration) > frameMs).length;
    });
  expect(await moving()).toBe(0);
  await page.keyboard.press("ArrowRight");
  expect(await moving()).toBe(0);
  await expect(tile(page, "Drum level")).toBeVisible();
});
