// Browser checks for the final polish pass (D58), against the fixture preview. Every result shown
// is a synthetic fixture, never model output.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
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

test.describe("opening illustration (D59)", () => {
  type Box = { x: number; y: number; width: number; height: number };
  const overlaps = (a: Box, b: Box) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
  const drawingOf = (page: Page) => page.getByRole("img", { name: /two lanes from one question/ });

  // 720px at 1440 is the layout a 1440px window shows at 200% zoom. At 1100 the two-column plate is
  // narrower than STACK_BELOW, so the lanes stack there too.
  for (const size of [
    { width: 1440, height: 900, layout: "wide" },
    { width: 1100, height: 800, layout: "stacked" },
    { width: 720, height: 450, layout: "wide" },
    { width: 390, height: 844, layout: "stacked" },
    { width: 320, height: 640, layout: "stacked" },
  ] as const) {
    test(`two lanes stay in their own column at ${String(size.width)}px with legible, separate labels`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "dark" });
      await page.waitForTimeout(1800);
      const drawing = drawingOf(page);
      await expect(drawing).toHaveAttribute("data-layout", size.layout);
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
      // Inside its plate, and the page never scrolls sideways.
      expect(art.x).toBeGreaterThanOrEqual(plate.x - 0.5);
      expect(art.x + art.width).toBeLessThanOrEqual(plate.x + plate.width + 0.5);
      expect(await horizontalOverflow(page)).toBe(0);
      // Every label is drawn at a readable size, inside the drawing, and no two labels collide.
      const labels = await drawing.locator("text").evaluateAll((els) =>
        els.map((el) => {
          const r = el.getBoundingClientRect();
          return { x: r.x, y: r.y, width: r.width, height: r.height, size: parseFloat(getComputedStyle(el).fontSize) };
        }),
      );
      expect(labels).toHaveLength(10);
      const scale = art.width / Number((await drawing.getAttribute("viewBox"))?.split(" ")[2]);
      for (const l of labels) {
        expect(l.size * scale).toBeGreaterThanOrEqual(11);
        expect(l.x).toBeGreaterThanOrEqual(art.x - 0.5);
        expect(l.x + l.width).toBeLessThanOrEqual(art.x + art.width + 0.5);
      }
      for (let i = 0; i < labels.length; i += 1)
        for (let j = i + 1; j < labels.length; j += 1) {
          const a = labels[i];
          const b = labels[j];
          if (a && b) expect(overlaps(a, b), `labels ${String(i)} and ${String(j)}`).toBe(false);
        }
      // Labels never sit on the drawn marks: groups, the guard, the state glyphs, the samples' origin.
      const marks = await drawing.locator("circle, [data-state], path[class*='guard']").evaluateAll((els) =>
        els.map((el) => {
          const r = el.getBoundingClientRect();
          return { x: r.x, y: r.y, width: r.width, height: r.height };
        }),
      );
      for (const m of marks) for (const l of labels) expect(overlaps(m, l)).toBe(false);
      // The guard's link ends at Consistent, not at the score.
      const link = await drawing.locator('path[data-link="guard"]').boundingBox();
      const consistent = await drawing.locator('[data-state="consistent"]').boundingBox();
      const score = await drawing.locator('[data-lane="token"] path[class*="scale"]').boundingBox();
      expect(link && consistent && score).toBeTruthy();
      if (!link || !consistent || !score) return;
      const tip = size.layout === "wide" ? { x: link.x + link.width, y: link.y + link.height / 2 } : { x: link.x + link.width / 2, y: link.y + link.height };
      expect(Math.hypot(tip.x - (consistent.x + consistent.width / 2), tip.y - (consistent.y + consistent.height / 2))).toBeLessThan(20 * scale);
      expect(overlaps(link, score)).toBe(false);
    });
  }

  test("has settled by 1.6s, and under reduced motion is the finished diagram at once", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light" });
    const states = drawingOf(page).locator('[data-role="states"]');
    await page.waitForTimeout(1700);
    const settled = await states.boundingBox();
    const opacity = () => states.evaluate((el) => Number(getComputedStyle(el).opacity));
    expect(await opacity()).toBe(1);
    await page.waitForTimeout(600);
    expect(await states.boundingBox()).toEqual(settled);

    await open(page, { theme: "light", reducedMotion: true });
    // No waiting: every part is already at full opacity and fully drawn.
    const parts = await drawingOf(page)
      .locator("path, circle, g, text")
      .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));
    expect(Math.min(...parts)).toBe(1);
    expect(await states.boundingBox()).toEqual(settled);
    const dashes = await drawingOf(page)
      .locator("path")
      .evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDashoffset));
    for (const d of dashes) expect(["0px", "0", "none", ""]).toContain(d);
  });

  test("the caption gives the one reading rule", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark" });
    await expect(page.locator("figcaption").filter({ hasText: "not model output" })).toContainText(
      "Agreement guards Consistent; it is not a risk-model input.",
    );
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

test.describe("evidence curves (D59)", () => {
  // 720px at 1440 is the layout a 1440px window shows at 200% zoom.
  for (const size of [
    { width: 1440, height: 900 },
    { width: 720, height: 450 },
    { width: 390, height: 844 },
    { width: 320, height: 640 },
  ] as const) {
    test(`two report figures follow the selection strip, on report paper, at ${String(size.width)}px`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "dark", hash: "#evidence" });
      const figures = page.locator("[data-figure]");
      await expect(figures).toHaveCount(2);
      expect(await figures.evaluateAll((els) => els.map((el) => el.getAttribute("data-figure")))).toEqual([
        "selective_risk",
        "reliability_equal_mass",
      ]);
      await expect(page.locator('[data-figure="reliability_equal_width"]')).toHaveCount(0);
      await expect(page.getByTestId("more-diagnostics")).toContainText("including equal-width bins");
      const strip = await page.getByTestId("selection").boundingBox();
      const first = await figures.first().boundingBox();
      expect((strip?.y ?? 0) < (first?.y ?? -1)).toBe(true);
      for (const figure of await figures.all()) {
        const img = figure.locator("img");
        const box = await img.boundingBox();
        // Held at its natural width at most, never wider than the viewport.
        expect(box?.width ?? 0).toBeLessThanOrEqual(760.5);
        expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(size.width);
        // Unfiltered, on cream report paper, rendering the figure's own light variant.
        expect(await img.evaluate((el) => getComputedStyle(el).filter)).toBe("none");
        expect(await figure.locator("div").first().evaluate((el) => getComputedStyle(el).backgroundColor)).toBe("rgb(236, 226, 204)");
        await img.scrollIntoViewIfNeeded();
        const shot = await img.screenshot();
        const corner = await page.evaluate(async (bytes) => {
          const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: "image/png" }));
          const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
          const context = canvas.getContext("2d");
          context?.drawImage(bitmap, 0, 0);
          return Array.from(context?.getImageData(bitmap.width - 4, bitmap.height - 4, 1, 1).data ?? []);
        }, Array.from(shot));
        // The light variant's white surface (the dark variant is #191919); edge resampling may shave a level.
        for (const channel of corner.slice(0, 3)) expect(channel).toBeGreaterThanOrEqual(240);
      }
      expect(await horizontalOverflow(page)).toBe(0);
    });
  }

  test("full-size actions are keyboard links that open the unchanged figure", async ({ page, context }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light", hash: "#evidence" });
    const link = page.getByRole("link", { name: "Open full-size figure: Selective risk against coverage (opens in a new tab)" });
    await link.scrollIntoViewIfNeeded();
    await link.focus();
    await expect(link).toBeFocused();
    const outline = await link.evaluate((el) => getComputedStyle(el).outlineStyle);
    expect(outline).not.toBe("none");
    const [opened] = await Promise.all([context.waitForEvent("page"), page.keyboard.press("Enter")]);
    await opened.waitForLoadState();
    expect(opened.url()).toMatch(/selective_risk.*\.svg$/);
    const served = await (await opened.request.get(opened.url())).text();
    expect(served).toContain("Selective risk against coverage, final test");
    await opened.close();
    await expect(page.getByRole("link", { name: /^Open full-size figure: Reliability, equal-mass bins/ })).toBeVisible();
  });

  for (const theme of ["dark", "light"] as const) {
    test(`the evidence bands pass axe (${theme})`, async ({ page }) => {
      await selectScenario(page, "idle");
      await open(page, { theme, hash: "#evidence" });
      await page.getByTestId("curves").scrollIntoViewIfNeeded();
      await page.waitForTimeout(800);
      const results = await new AxeBuilder({ page }).include('[data-testid="curves"]').analyze();
      expect(results.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`)).toEqual([]);
    });
  }
});
