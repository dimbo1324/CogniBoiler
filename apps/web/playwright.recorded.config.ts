import { defineConfig, devices } from "@playwright/test";

// The checks of the recorded demo: the built page, handed out by a plain file server. They need
// no stack, because the page needs none.
const url = "http://127.0.0.1:4174";

export default defineConfig({
  testDir: "./recorded",
  outputDir: "./recorded-results/checks",
  fullyParallel: true,
  workers: 2,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: "list",
  use: { baseURL: url, screenshot: "only-on-failure", trace: "off" },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: {
    command: "pnpm run build:recorded && pnpm run preview:recorded",
    url,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
