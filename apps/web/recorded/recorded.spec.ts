// The demo without an installation, as a visitor finds it: files from a plain web server and no
// platform anywhere. The page has to work alone, tell its stories, and never pass for a plant
// that could be operated.

import { expect, type Page, test } from "@playwright/test";

import { answer, goTo, refusedByPolicy, workspaces } from "../e2e/support";

const VIEWPORTS = [
  // A link is often opened on a phone. The console is not made for it, but nothing may be lost.
  { name: "phone", width: 390, height: 844 },
  { name: "tablet-portrait", width: 768, height: 1024 },
  { name: "projector", width: 1280, height: 720 },
  { name: "desk", width: 1920, height: 1080 },
] as const;

const player = (page: Page) => page.getByRole("region", { name: "Recording" });
const story = (page: Page) => player(page).getByRole("status");

async function standsAt(page: Page, workspace: string): Promise<void> {
  await expect(
    page
      .getByRole("navigation", { name: "Workspaces" })
      .getByRole("button", { name: workspace, exact: true }),
  ).toHaveAttribute("aria-current", "page");
}

/** Goes to a moment of the story by its mark on the line. */
async function toMoment(page: Page, title: string): Promise<void> {
  await player(page)
    .getByRole("button", { name: new RegExp(`^Go to \\d+:\\d+: ${title}`, "u") })
    .click();
  await expect(story(page)).toContainText(title);
}

/** Opens an incident by its address and goes to one moment of it. */
async function openAt(page: Page, incident: string, title: string): Promise<void> {
  await page.goto(`/?incident=${incident}`);
  await toMoment(page, title);
}

test("the page asks what to show, plays it, and talks to nobody", async ({ page, baseURL }) => {
  const refused = refusedByPolicy(page);
  const asked: string[] = [];
  const errors: string[] = [];
  page.on("request", (request) => asked.push(request.url()));
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("websocket", (socket) => asked.push(socket.url()));

  await page.goto("/");
  const choice = page.getByRole("dialog", { name: "CogniBoiler, recorded" });
  await expect(choice.getByRole("button", { name: /^Play: / })).toHaveCount(3);
  await page.screenshot({ path: "recorded-results/choice.png" });
  await choice.getByRole("button", { name: "Play: The feedwater pump fails" }).click();
  await expect(choice).toHaveCount(0);

  await expect(story(page)).toContainText("The unit stands at 250 MW.");
  await expect(player(page).getByRole("button", { name: "Pause" })).toBeVisible();
  // It moves on by itself, and takes the visitor along.
  await expect(story(page)).toContainText("The operator asks for 300 MW.");
  await standsAt(page, "Control");
  expect(asked.filter((url) => !url.startsWith(baseURL as string))).toEqual([]);
  expect(asked.filter((url) => /\/(api|auth|ws)(\/|$)/u.test(url))).toEqual([]);
  expect(errors).toEqual([]);
  expect(refused).toEqual([]);
});

test("the pump failure is told from the trip to the audit log", async ({ page }) => {
  await openAt(page, "pump-failure", "The PLC trips the unit");
  await expect(page.getByRole("banner").getByLabel("PLC mode")).toHaveText("E-STOP");
  await page.screenshot({ path: "recorded-results/trip.png" });

  await toMoment(page, "Every alarm waits");
  const active = page.getByRole("region", { name: "Active alarms" });
  await expect(active.getByRole("button", { name: /^Acknowledge/ }).first()).toBeVisible();

  await toMoment(page, "Back on load");
  const audit = page.getByRole("region", { name: "Audit log" });
  await expect(audit.getByText("/api/v1/commands/reset").first()).toBeVisible();
});

test("the quiet fault is found while no alarm knows of it", async ({ page }) => {
  await openAt(page, "burner-fouling", "The early diagnosis names it");
  const now = page.getByRole("region", { name: "Diagnosis right now" });
  await expect(now).toContainText("Burner fouling");
  await page.screenshot({ path: "recorded-results/finding.png" });
  await goTo(page, "Alarms");
  await expect(page.getByText(/^No alarm stands/)).toBeVisible();
});

test("the lying instrument is named", async ({ page }) => {
  await openAt(page, "lying-instrument", "The early diagnosis does not believe it");
  await expect(page.getByRole("region", { name: "Diagnosis right now" })).toContainText(
    /drum level/i,
  );
});

test("a command is refused, and the console says that this is a recording", async ({ page }) => {
  await openAt(page, "pump-failure", "The unit stands at 250 MW");
  await player(page).getByRole("button", { name: "Pause" }).click();
  await goTo(page, "Control");
  await page.getByLabel("New demand [MW]").fill("200");
  await page
    .getByRole("region", { name: "Load" })
    .getByRole("button", { name: "Set load…" })
    .click();
  await answer(page, "Set 200.0 MW");
  await expect(
    page.getByRole("region", { name: "Commands" }).getByRole("listitem").first(),
  ).toContainText("This is a recording");
});

test("signing out lets a visitor in again as any role", async ({ page }) => {
  await openAt(page, "burner-fouling", "The unit stands at 250 MW");
  expect(await workspaces(page)).toHaveLength(8);
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(story(page)).toContainText("Signed out.");
  await page.getByLabel("Username").fill("viewer");
  await page.getByLabel("Password").fill("anything");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByLabel("Signed in as")).toContainText("viewer");
  expect(await workspaces(page)).toEqual(["Overview", "Trends", "Alarms", "Diagnosis", "Platform"]);
});

test("the story leads until the visitor goes somewhere alone", async ({ page }) => {
  await openAt(page, "pump-failure", "The unit stands at 250 MW");
  const follow = player(page).getByRole("button", { name: "Follow the story" });
  await expect(follow).toHaveAttribute("aria-pressed", "true");
  await goTo(page, "Trends");
  await expect(follow).toHaveAttribute("aria-pressed", "false");
  await toMoment(page, "Every alarm waits");
  await standsAt(page, "Trends");
  await follow.click();
  await standsAt(page, "Alarms");
});

test("the last moment can be played again", async ({ page }) => {
  await openAt(page, "burner-fouling", "The burner is cleaned");
  const position = player(page).getByRole("slider");
  await position.focus();
  await page.keyboard.press("End");
  await player(page).getByRole("button", { name: "Play it again" }).click();
  await expect(story(page)).toContainText("The unit stands at 250 MW.");
});

for (const viewport of VIEWPORTS) {
  test(`the player and every workspace fit a ${viewport.name}`, async ({ page }) => {
    await page.setViewportSize({ width: viewport.width, height: viewport.height });
    await openAt(page, "pump-failure", "The PLC trips the unit");
    await player(page).getByRole("button", { name: "Pause" }).click();
    for (const name of await workspaces(page)) {
      await goTo(page, name);
      const beyond = await page.evaluate(() => {
        const { scrollWidth, clientWidth, scrollHeight, clientHeight } = document.documentElement;
        return [scrollWidth - clientWidth, scrollHeight - clientHeight];
      });
      expect(beyond, name).toEqual([0, 0]);
      const here = page.getByRole("navigation", { name: "Workspaces" }).locator("[aria-current]");
      // A row that scrolls stops at whole pixels, so a hair of the name may lie outside.
      await expect(here).toBeInViewport({ ratio: 0.95 });
      await expect(player(page)).toBeInViewport({ ratio: 1 });
      await page.screenshot({
        path: `recorded-results/${viewport.name}-${name.toLowerCase()}.png`,
      });
    }
  });
}
