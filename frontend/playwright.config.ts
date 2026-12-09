// Browser checks for the frontend: end-to-end behaviour, accessibility (axe) and the visual-review
// captures. They run against the fixture preview (synthetic fake API + Vite dev server, started
// here), never against a model; `e2e/production.spec.ts` additionally checks a running
// production-style server when SECONDLOOK_PROD_URL is set.
import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  outputDir: "visual-review/.test-results",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 60_000,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5173",
    ...devices["Desktop Chrome"],
    viewport: { width: 1440, height: 900 },
    trace: "off",
  },
  webServer: {
    command: "node scripts/dev.mjs",
    url: "http://127.0.0.1:5173/",
    reuseExistingServer: true,
    timeout: 60_000,
    stdout: "ignore",
    stderr: "pipe",
  },
});
