// Visual-review captures, run on demand with `npm run visual:review` (VR_PASS=<name> picks the
// folder). Screenshots go to the git-ignored visual-review/ directory for human inspection; they
// are not assertions and are never committed. All results shown are synthetic fixtures.
import { test } from "@playwright/test";
import { analyze, horizontalOverflow, open, selectScenario, type Theme } from "./helpers.ts";

const PASS = process.env.VR_PASS ?? "latest";
const ENABLED = process.env.VR_CAPTURE === "1";
const dir = `visual-review/${PASS}`;

interface Shot {
  name: string;
  scenario: string;
  theme: Theme;
  width: number;
  height: number;
  hash?: string;
  run?: boolean;
  then?: (page: import("@playwright/test").Page) => Promise<void>;
  full?: boolean;
}

const SHOTS: Shot[] = [
  { name: "01-analyze-idle-dark", scenario: "idle", theme: "dark", width: 1440, height: 900 },
  { name: "02-analyze-idle-light", scenario: "idle", theme: "light", width: 1440, height: 900 },
  {
    name: "03-analyzing-dark",
    scenario: "analyzing",
    theme: "dark",
    width: 1440,
    height: 900,
    then: async (page) => {
      await page.getByRole("button", { name: "Analyze", exact: true }).click();
      await page.waitForTimeout(2500);
    },
  },
  { name: "04-result-consistent-dark", scenario: "consistent", theme: "dark", width: 1440, height: 900, run: true, full: true },
  { name: "05-result-consistent-light", scenario: "consistent", theme: "light", width: 1440, height: 900, run: true, full: true },
  { name: "06-result-high-risk-dark", scenario: "high-risk", theme: "dark", width: 1440, height: 900, run: true },
  {
    name: "07-result-evidence-open-dark",
    scenario: "multiple-groups",
    theme: "dark",
    width: 1440,
    height: 900,
    run: true,
    full: true,
    then: async (page) => {
      for (const name of ["View token uncertainty", "View five sampled answers"]) {
        const button = page.getByRole("button", { name, exact: true });
        if (await button.count()) await button.click();
      }
      await page.waitForTimeout(600);
    },
  },
  { name: "08-results-dark", scenario: "idle", theme: "dark", width: 1440, height: 900, hash: "#evidence", full: true },
  { name: "09-results-light", scenario: "idle", theme: "light", width: 1440, height: 900, hash: "#evidence", full: true },
  { name: "10-how-it-works-dark", scenario: "idle", theme: "dark", width: 1440, height: 900, hash: "#how-it-works", full: true },
  { name: "11-failure-lab-dark", scenario: "idle", theme: "dark", width: 1440, height: 900, hash: "#failure-lab", full: true },
  {
    name: "12-history-dark",
    scenario: "idle",
    theme: "dark",
    width: 1440,
    height: 900,
    then: async (page) => {
      await page.getByRole("button", { name: /^History/ }).click();
      await page.getByRole("dialog").waitFor();
      await page.waitForTimeout(500);
    },
  },
  { name: "13-mobile-analyze-dark", scenario: "idle", theme: "dark", width: 390, height: 844, full: true },
  { name: "14-mobile-result-dark", scenario: "consistent", theme: "dark", width: 390, height: 844, run: true, full: true },
  { name: "15-mobile-result-light", scenario: "high-risk", theme: "light", width: 390, height: 844, run: true },
  { name: "16-mobile-results-dark", scenario: "idle", theme: "dark", width: 390, height: 844, hash: "#evidence", full: true },
  { name: "17-small-result-dark", scenario: "consistent", theme: "dark", width: 320, height: 640, run: true },
  {
    name: "18-mobile-history-dark",
    scenario: "idle",
    theme: "dark",
    width: 390,
    height: 844,
    then: async (page) => {
      await page.getByRole("button", { name: /^History/ }).click();
      await page.getByRole("dialog").waitFor();
      await page.waitForTimeout(500);
    },
  },
];

test.describe("visual review captures", () => {
  test.skip(!ENABLED, "set VR_CAPTURE=1 (npm run visual:review) to capture screenshots");

  for (const shot of SHOTS) {
    test(shot.name, async ({ page }) => {
      await page.setViewportSize({ width: shot.width, height: shot.height });
      await selectScenario(page, shot.scenario);
      await open(page, { theme: shot.theme, hash: shot.hash ?? "" });
      if (shot.run) await analyze(page);
      if (shot.then) await shot.then(page);
      await page.waitForTimeout(900);
      const overflow = await horizontalOverflow(page);
      if (overflow > 0) console.log(`${shot.name}: HORIZONTAL OVERFLOW ${String(overflow)}px`);
      await page.screenshot({ path: `${dir}/${shot.name}.png`, fullPage: shot.full ?? false });
    });
  }
});
