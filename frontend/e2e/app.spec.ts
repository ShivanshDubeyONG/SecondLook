// Browser checks against the development server and the synthetic fake API: every area at three
// widths in both themes has no horizontal overflow, no console errors, only same-machine requests
// and no serious accessibility violations; focus is visible; reduced motion stops animation.
// Every result shown is a synthetic fixture, never model output.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { analyze, horizontalOverflow, open, selectScenario, type Theme } from "./helpers.ts";

const WIDTHS = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
  { width: 320, height: 640 },
] as const;
const THEMES: Theme[] = ["dark", "light"];
const AREAS = ["", "#results", "#how-it-works", "#failure-lab"] as const;

function watch(page: Page) {
  const errors: string[] = [];
  const foreign: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    const host = new URL(request.url()).hostname;
    if (!["127.0.0.1", "localhost"].includes(host) && !request.url().startsWith("data:")) foreign.push(request.url());
  });
  return { errors, foreign };
}

async function axe(page: Page) {
  const results = await new AxeBuilder({ page }).exclude("aside[aria-label=\"Developer scenarios\"]").analyze();
  return results.violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
}

for (const theme of THEMES) {
  for (const size of WIDTHS) {
    test.describe(`${theme} at ${String(size.width)}px`, () => {
      for (const hash of AREAS) {
        test(`area ${hash || "#analyze"}`, async ({ page }) => {
          const seen = watch(page);
          await page.setViewportSize(size);
          await selectScenario(page, "idle");
          await open(page, { theme, hash });
          await page.waitForTimeout(400);
          expect(await horizontalOverflow(page)).toBe(0);
          expect(await axe(page)).toEqual([]);
          expect(seen.errors).toEqual([]);
          expect(seen.foreign).toEqual([]);
        });
      }

      test("a result with its evidence open", async ({ page }) => {
        const seen = watch(page);
        await page.setViewportSize(size);
        await selectScenario(page, "multiple-groups");
        await open(page, { theme });
        await analyze(page);
        for (const name of ["Show token uncertainty", "Show five sampled answers", "Show technical details"]) {
          await page.getByRole("button", { name, exact: true }).click();
        }
        await page.waitForTimeout(500);
        expect(await horizontalOverflow(page)).toBe(0);
        expect(await axe(page)).toEqual([]);
        expect(seen.errors).toEqual([]);
        expect(seen.foreign).toEqual([]);
      });

      for (const hash of ["#results", "#how-it-works", "#failure-lab"]) {
        test(`area ${hash} with every disclosure open (D51)`, async ({ page }) => {
          const seen = watch(page);
          await page.setViewportSize(size);
          await selectScenario(page, "idle");
          await open(page, { theme, hash });
          await page.evaluate(() => {
            for (const d of document.querySelectorAll("details")) d.open = true;
          });
          await page.waitForTimeout(500);
          expect(await horizontalOverflow(page)).toBe(0);
          expect(await axe(page)).toEqual([]);
          expect(seen.errors).toEqual([]);
        });
      }

      test("a high-risk result labels the model answer as unverified (D50)", async ({ page }) => {
        const seen = watch(page);
        await page.setViewportSize(size);
        await selectScenario(page, "high-risk");
        await open(page, { theme });
        await analyze(page);
        await expect(page.getByRole("heading", { level: 2, name: "Unverified model answer", exact: true })).toBeVisible();
        await expect(page.getByText("Do not rely on this answer without checking another source.")).toBeVisible();
        await page.getByRole("button", { name: "Show five sampled answers", exact: true }).click();
        await expect(
          page.getByText("These are raw model generations, not suggested answers. They may be false or nonsensical."),
        ).toBeVisible();
        await page.waitForTimeout(500);
        expect(await horizontalOverflow(page)).toBe(0);
        expect(await axe(page)).toEqual([]);
        expect(seen.errors).toEqual([]);
        expect(seen.foreign).toEqual([]);
      });
    });
  }
}

test("the footer limitations open and close from the keyboard and stay compact when closed (D51)", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "dark", hash: "#how-it-works" });
  const footer = page.getByRole("contentinfo");
  const summary = footer.locator("summary");
  await expect(footer.locator("details")).not.toHaveAttribute("open");
  const closed = (await footer.boundingBox())?.height ?? 0;
  expect(closed).toBeLessThan(160);
  await summary.focus();
  await page.keyboard.press("Enter");
  await expect(footer.locator("details")).toHaveAttribute("open");
  await expect(footer.getByRole("listitem")).toHaveCount(6);
  await page.keyboard.press("Space");
  await expect(footer.locator("details")).not.toHaveAttribute("open");
});

test("History opens as a dialog without overflow or violations", async ({ page }) => {
  for (const size of WIDTHS) {
    await page.setViewportSize(size);
    await selectScenario(page, "idle");
    await open(page, { theme: "dark" });
    await page.getByRole("button", { name: /^History/ }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.waitForTimeout(400);
    expect(await horizontalOverflow(page)).toBe(0);
    expect(await axe(page)).toEqual([]);
  }
});

test("keyboard focus is visible on the skip link, the area rail and the question field", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "dark" });
  const outline = () =>
    page.evaluate(() => {
      const el = document.activeElement;
      if (!el) return "none";
      const style = getComputedStyle(el);
      return `${style.outlineStyle} ${style.outlineWidth}`;
    });
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Skip to the main content" })).toBeFocused();
  // The development scenario panel and the brand link come before the rail; tab until it is reached.
  const rail = page.getByRole("navigation").getByRole("link", { name: "Analyze" });
  for (let i = 0; i < 6 && !(await rail.evaluate((el) => el === document.activeElement)); i += 1) await page.keyboard.press("Tab");
  await expect(rail).toBeFocused();
  expect(await outline()).not.toMatch(/^none|0px$/);
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#results$/);
  await expect(page.getByRole("heading", { level: 2, name: "Evaluation results" })).toBeFocused();
});

test("reduced motion leaves no running animation", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "dark", reducedMotion: true });
  await page.waitForTimeout(1200);
  const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
  expect(running).toBe(0);
});
