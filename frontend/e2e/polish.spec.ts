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
