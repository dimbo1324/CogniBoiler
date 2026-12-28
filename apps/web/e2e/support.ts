// Helpers shared by the end-to-end specs. Passwords are the demo users' from the repository's
// .env (written by dev-secrets), or from DEMO_*_PASSWORD in the environment, as in CI. They
// are never printed, and tracing stays off in the Playwright configs because a trace would
// record them.

import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, type Page } from "@playwright/test";

export type DemoRole = "viewer" | "operator" | "engineer" | "admin";

const ENV_FILE = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", ".env");

function envFileValues(): Record<string, string> {
  if (!existsSync(ENV_FILE)) {
    return {};
  }
  const values: Record<string, string> = {};
  for (const line of readFileSync(ENV_FILE, "utf-8").split(/\r?\n/u)) {
    const match = /^(DEMO_[A-Z]+_PASSWORD)=(.*)$/u.exec(line);
    if (match?.[1] !== undefined && match[2] !== undefined) {
      values[match[1]] = match[2].trim().replace(/^"(.*)"$/u, "$1");
    }
  }
  return values;
}

export function demoPassword(role: DemoRole): string {
  const key = `DEMO_${role.toUpperCase()}_PASSWORD`;
  const password = process.env[key] ?? envFileValues()[key];
  if (!password) {
    throw new Error(`${key} is not set: run dev-secrets, or export it`);
  }
  return password;
}

export async function signIn(page: Page, role: DemoRole): Promise<void> {
  await page.goto("/");
  await page.getByLabel("Username").fill(role);
  await page.getByLabel("Password").fill(demoPassword(role));
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByLabel("Signed in as")).toContainText(role);
}

/** The workspaces on this user's deck, in their order. */
export async function workspaces(page: Page): Promise<string[]> {
  const names = await page
    .getByRole("navigation", { name: "Workspaces" })
    .getByRole("button")
    .allTextContents();
  // Each button carries the number of its workspace in front of the name.
  return names.map((name) => name.replace(/^\d+/u, ""));
}

export async function goTo(page: Page, workspace: string): Promise<void> {
  const button = page
    .getByRole("navigation", { name: "Workspaces" })
    .getByRole("button", { name: workspace, exact: true });
  await button.click();
  await expect(button).toHaveAttribute("aria-current", "page");
}

/** Answer the question the console asks before a command. */
export async function answer(page: Page, label: string | RegExp): Promise<void> {
  await page.getByRole("dialog").getByRole("button", { name: label }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
}

/** What the browser refused because of the console's Content Security Policy. */
export function refusedByPolicy(page: Page): string[] {
  const refused: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error" && message.text().includes("Content Security Policy")) {
      refused.push(message.text());
    }
  });
  return refused;
}

export async function signOut(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
}
