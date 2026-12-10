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
const AREAS = ["", "#evidence", "#how-it-works", "#failure-lab"] as const;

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
        for (const name of ["View token uncertainty", "View five sampled answers", "View technical details"]) {
          await page.getByRole("button", { name, exact: true }).click();
        }
        await page.waitForTimeout(500);
        expect(await horizontalOverflow(page)).toBe(0);
        expect(await axe(page)).toEqual([]);
        expect(seen.errors).toEqual([]);
        expect(seen.foreign).toEqual([]);
      });

      for (const hash of ["#evidence", "#how-it-works", "#failure-lab"]) {
        test(`area ${hash} with every disclosure open (D51)`, async ({ page }) => {
          const seen = watch(page);
          await page.setViewportSize(size);
          await selectScenario(page, "idle");
          await open(page, { theme, hash });
          await page.evaluate(() => {
            for (const b of document.querySelectorAll<HTMLButtonElement>("[data-disclosure] > button[aria-expanded='false']")) b.click();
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
        await page.getByRole("button", { name: "View five sampled answers", exact: true }).click();
        // Once, beside Five sampled answers (D50); the constellation has its own short reading note (D57).
        await expect(
          page.getByText("These are raw model generations, not suggested answers. They may be false or nonsensical."),
        ).toBeVisible();
        await expect(page.getByText("Paths show meaning-group agreement, not correctness.")).toBeVisible();
        await page.waitForTimeout(500);
        expect(await horizontalOverflow(page)).toBe(0);
        expect(await axe(page)).toEqual([]);
        expect(seen.errors).toEqual([]);
        expect(seen.foreign).toEqual([]);
      });
    });
  }
}

test("the footer stays compact and Limitations opens an accessible dialog (D58)", async ({ page }) => {
  for (const size of WIDTHS) {
    await page.setViewportSize(size);
    await selectScenario(page, "idle");
    await open(page, { theme: "dark", hash: "#how-it-works" });
    const footer = page.getByRole("contentinfo");
    await expect(footer.getByText("Built by Shivansh Dubey")).toHaveCount(0);
    await expect(footer.getByText("© 2026 Shivansh Dubey")).toBeVisible();
    const trigger = footer.getByRole("button", { name: "Limitations · 6" });
    await expect(trigger).toHaveAttribute("aria-expanded", "false");
    const closed = (await footer.boundingBox())?.height ?? 0;
    expect(closed).toBeLessThan(size.width >= 1000 ? 280 : 420);
    expect((await trigger.boundingBox())?.height ?? 0).toBeGreaterThanOrEqual(44);

    await trigger.scrollIntoViewIfNeeded();
    const url = page.url();
    const scroll = await page.evaluate(() => window.scrollY);
    await trigger.focus();
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog", { name: "Limitations" });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Close" })).toBeFocused();
    await expect(dialog.getByRole("listitem")).toHaveCount(6);
    // Focus is trapped and the page behind is inert.
    for (let i = 0; i < 4; i++) await page.keyboard.press("Tab");
    await expect(dialog.getByRole("button", { name: "Close" })).toBeFocused();
    expect(await page.evaluate(() => (document.getElementById("root") as HTMLElement & { inert: boolean }).inert)).toBe(true);
    const box = await dialog.boundingBox();
    if (size.width >= 1000) {
      expect(box?.width ?? 0).toBeLessThanOrEqual(40 * 16 + 1);
      expect(Math.abs((box?.x ?? 0) + (box?.width ?? 0) / 2 - size.width / 2)).toBeLessThan(2);
    } else {
      expect(box?.width ?? 0).toBeGreaterThanOrEqual(size.width - 20);
    }
    expect(await horizontalOverflow(page)).toBe(0);
    await page.waitForTimeout(300); // the 200ms fade, so contrast is measured at full opacity
    expect(await axe(page)).toEqual([]);
    expect(await page.evaluate(() => window.scrollY)).toBe(scroll);
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(trigger).toBeFocused();
    expect(page.url()).toBe(url);
    expect(await page.evaluate(() => window.scrollY)).toBe(scroll);

    // The backdrop closes it too; while open the page does not scroll.
    await trigger.click();
    await expect(dialog).toBeVisible();
    await page.mouse.wheel(0, 600);
    await page.waitForTimeout(150);
    expect(await page.evaluate(() => window.scrollY)).toBe(scroll);
    await page.mouse.click(5, 5);
    await expect(dialog).toHaveCount(0);
    await expect(trigger).toBeFocused();
  }
});

test("every area ends with the footer and its Limitations button", async ({ page }) => {
  await selectScenario(page, "idle");
  for (const hash of AREAS) {
    await open(page, { theme: "light", hash });
    await expect(page.getByRole("contentinfo").getByRole("button", { name: "Limitations · 6" })).toBeVisible();
  }
});

test("under reduced motion the limitations sheet appears without movement", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "light", reducedMotion: true });
  await page.getByRole("contentinfo").getByRole("button", { name: "Limitations · 6" }).click();
  await expect(page.getByRole("dialog", { name: "Limitations" })).toBeVisible();
  const running = await page.getByTestId("limitations-layer").evaluate((el) => el.getAnimations({ subtree: true }).length);
  expect(running).toBe(0);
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
  await expect(page).toHaveURL(/#evidence$/);
  await expect(page.getByRole("heading", { level: 2, name: "Evaluation results" })).toBeFocused();
});

test("reduced motion leaves no running animation", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "dark", reducedMotion: true });
  await page.waitForTimeout(1200);
  const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
  expect(running).toBe(0);
});
