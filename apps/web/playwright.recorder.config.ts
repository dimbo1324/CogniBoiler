import { defineConfig } from "@playwright/test";

// Records the incidents of the demo that needs no installation (see recorder/). Like the README
// capture it lies apart from playwright.config.ts: it records, it does not check, and neither
// `console-e2e` nor CI runs it. It opens no browser.
const consoleUrl = process.env.CONSOLE_URL ?? "http://127.0.0.1:8080";

export default defineConfig({
  testDir: "./recorder",
  outputDir: "./recorded-results/recorder",
  // One plant, one story at a time.
  fullyParallel: false,
  workers: 1,
  retries: 0,
  // Two quiet minutes and an incident of a few.
  timeout: 900_000,
  expect: { timeout: 30_000 },
  reporter: "list",
  use: { baseURL: consoleUrl },
});
