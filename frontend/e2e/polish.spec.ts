// Browser checks for the final polish pass (D58), against the fixture preview. Every result shown
// is a synthetic fixture, never model output.
import { expect, test } from "@playwright/test";
import { horizontalOverflow, open, selectScenario } from "./helpers.ts";

test.describe("masthead (D58)", () => {
  for (const size of [
    { width: 1440, height: 900, mark: 31 },
    { width: 390, height: 844, mark: 28 },
    { width: 320, height: 640, mark: 27 },
  ] as const) {
    test(`shows no readiness pill and a stronger lockup at ${String(size.width)}px`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "light" });
      const banner = page.getByRole("banner");
      await expect(banner.getByText(/ready|models/i)).toHaveCount(0);
      await expect(page.getByText(/^Models: /)).toHaveCount(0);
      const mark = banner.locator("a svg").first();
      const box = await mark.boundingBox();
      expect(Math.round(box?.width ?? 0)).toBe(size.mark);
      // The masthead keeps its height: the 44px brand target governs it, not the mark.
      const height = (await banner.boundingBox())?.height ?? 0;
      expect(height).toBeLessThanOrEqual(size.width > 960 ? 64 : 120);
      expect(await horizontalOverflow(page)).toBe(0);
    });
  }

  test("loading is told in the form and failure as an alert, never in the masthead", async ({ page }) => {
    await selectScenario(page, "loading");
    await open(page, { theme: "dark", hash: "#how-it-works" });
    await page.goto("/#analyze");
    await expect(page.getByText("Models are loading. This can take a minute.")).toBeVisible();
    await expect(page.getByRole("banner").getByText(/loading/i)).toHaveCount(0);
    await page.getByRole("textbox", { name: "Question" }).fill("A question?");
    await expect(page.getByRole("button", { name: "Analyze", exact: true })).toBeDisabled();

    await selectScenario(page, "unavailable");
    await page.reload();
    const alert = page.getByRole("alert");
    await expect(alert).toContainText("restart SecondLook");
    await expect(page.getByRole("banner").getByText(/unavailable/i)).toHaveCount(0);
    await selectScenario(page, "idle");
  });

  test("the Evidence page has no Sources section", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark", hash: "#evidence" });
    await expect(page.getByRole("heading", { name: "Sources", exact: true })).toHaveCount(0);
    await expect(page.getByRole("link", { name: /sources/i })).toHaveCount(0);
    await expect(page.getByRole("button", { name: /sources/i })).toHaveCount(0);
  });
});

test.describe("opening illustration (D58)", () => {
  const overlaps = (a: { x: number; y: number; width: number; height: number }, b: typeof a) =>
    a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

  // 720px at 1440 is the layout a 1440px window shows at 200% zoom.
  for (const size of [
    { width: 1440, height: 900 },
    { width: 1100, height: 800 },
    { width: 720, height: 450 },
    { width: 390, height: 844 },
    { width: 320, height: 640 },
  ] as const) {
    test(`stays in its own column at ${String(size.width)}px and ends as a legible diagram`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "dark" });
      await page.waitForTimeout(1800);
      const drawing = page.getByRole("img", { name: /six steps/ });
      const art = await drawing.boundingBox();
      const plate = await drawing.locator("xpath=..").boundingBox();
      expect(art && plate).toBeTruthy();
      if (!art || !plate) return;
      for (const name of ["Ask the model. See where it hesitates.", "Question"] as const) {
        const target = name === "Question" ? page.getByRole("textbox", { name }) : page.getByRole("heading", { level: 2, name });
        const box = await target.boundingBox();
        if (box) expect(overlaps(art, box), name).toBe(false);
      }
      const button = await page.getByRole("button", { name: "Analyze", exact: true }).boundingBox();
      if (button) expect(overlaps(art, button)).toBe(false);
      // Inside its plate.
      expect(art.x).toBeGreaterThanOrEqual(plate.x - 0.5);
      expect(art.x + art.width).toBeLessThanOrEqual(plate.x + plate.width + 0.5);
      expect(await horizontalOverflow(page)).toBe(0);
      // Every step label is drawn at a readable size.
      const sizes = await drawing.locator("text").evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height));
      expect(sizes).toHaveLength(6);
      for (const h of sizes) expect(h).toBeGreaterThanOrEqual(11);
    });
  }

  test("has settled by 1.6s and shows the finished diagram under reduced motion", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light" });
    const marker = page.getByRole("img", { name: /six steps/ }).locator("circle").last();
    await page.waitForTimeout(1700);
    const settled = await marker.boundingBox();
    await page.waitForTimeout(600);
    expect(await marker.boundingBox()).toEqual(settled);

    await open(page, { theme: "light", reducedMotion: true });
    const still = await marker.boundingBox();
    expect(Math.round(still?.x ?? 0)).toBe(Math.round(settled?.x ?? -1));
    const opacities = await page
      .getByRole("img", { name: /six steps/ })
      .locator("path, circle, g")
      .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));
    expect(Math.min(...opacities)).toBe(1);
  });
});

test.describe("evidence hierarchy (D58)", () => {
  for (const theme of ["dark", "light"] as const) {
    test(`highlights come first and the reading notes are a closed disclosure (${theme})`, async ({ page }) => {
      await selectScenario(page, "idle");
      await open(page, { theme, hash: "#evidence" });
      const highlights = page.getByTestId("highlights");
      await expect(highlights).toBeVisible();
      await expect(highlights.locator('[data-metric="auroc"] dd').first()).toHaveText("0.8596");
      const tops = await Promise.all(
        ["highlights", "separation", "reading", "population"].map(async (id) => (await page.getByTestId(id).boundingBox())?.y ?? 0),
      );
      expect([...tops].sort((a, b) => a - b)).toEqual(tops);
      await expect(page.getByRole("button", { name: /How to read this evidence/ })).toHaveAttribute("aria-expanded", "false");
      // The AUROC is the largest number on the page.
      const size = await highlights.locator('[data-metric="auroc"] dd').first().evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
      const mid = await highlights.locator('[data-metric="auprc"] dd').first().evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
      expect(size).toBeGreaterThan(mid * 1.5);
    });
  }
});
