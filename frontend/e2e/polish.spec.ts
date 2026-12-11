// Browser checks for the final polish pass (D58), against the fixture preview. Every result shown
// is a synthetic fixture, never model output.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { analyze, horizontalOverflow, open, selectScenario } from "./helpers.ts";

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
      // Every load plays the sequence (D60, D61); measure its finished frame.
      await page.waitForTimeout(4500);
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
      // The guard's link ends at the State junction, and that junction's one branch ends at
      // Consistent (D62): measured on screen, so the endpoints meet their nodes exactly.
      const ends = await drawing.evaluate((svg) => {
        const toScreen = (el: SVGGeometryElement, at: number) => {
          const p = el.getPointAtLength(at);
          const m = el.getScreenCTM();
          return m ? new DOMPoint(p.x, p.y).matrixTransform(m) : p;
        };
        const path = (sel: string) => svg.querySelector<SVGGeometryElement>(sel);
        const last = (el: SVGGeometryElement | null) => (el ? toScreen(el, el.getTotalLength()) : null);
        const first = (el: SVGGeometryElement | null) => (el ? toScreen(el, 0) : null);
        const centre = (sel: string) => {
          const r = svg.querySelector(sel)?.getBoundingClientRect();
          return r ? { x: r.x + r.width / 2, y: r.y + r.height / 2 } : null;
        };
        return {
          guardEnd: last(path('path[data-link="guard"]')),
          scoreEnd: last(path('path[data-link="score"]')),
          branchStart: first(path('path[data-branch="consistent"]')),
          branchEnd: last(path('path[data-branch="consistent"]')),
          junction: centre('[data-role="state-junction"]'),
          consistent: centre('[data-state="consistent"]'),
        };
      });
      const near = (a: { x: number; y: number } | null, b: { x: number; y: number } | null, within: number) =>
        a && b ? Math.hypot(a.x - b.x, a.y - b.y) <= within : false;
      expect(near(ends.guardEnd, ends.junction, 0.75)).toBe(true);
      expect(near(ends.scoreEnd, ends.junction, 0.75)).toBe(true);
      expect(near(ends.branchStart, ends.junction, 0.75)).toBe(true);
      // The branch stops 4 units (GAP) beyond the glyph's radius of 6.
      expect(near(ends.branchEnd, ends.consistent, 10 * scale + 0.75)).toBe(true);
      expect(near(ends.branchEnd, ends.consistent, 10 * scale - 0.75)).toBe(false);
      // No connector passes behind or under a label: points along every path, with a 2px margin.
      const crossings = await drawing.evaluate((svg) => {
        const labels = Array.from(svg.querySelectorAll("text")).map((t) => t.getBoundingClientRect());
        const hits: string[] = [];
        for (const el of Array.from(svg.querySelectorAll<SVGGeometryElement>("path:not([data-role='guard-mark']):not([data-state])"))) {
          const m = el.getScreenCTM();
          const length = el.getTotalLength();
          if (!m || length === 0) continue;
          for (let at = 0; at <= length; at += 2) {
            const p = new DOMPoint(el.getPointAtLength(at).x, el.getPointAtLength(at).y).matrixTransform(m);
            const label = labels.find((r) => p.x > r.left - 2 && p.x < r.right + 2 && p.y > r.top - 2 && p.y < r.bottom + 2);
            if (label) {
              hits.push(el.getAttribute("data-link") ?? el.getAttribute("data-branch") ?? el.getAttribute("data-sample") ?? el.getAttribute("class") ?? "path");
              break;
            }
          }
        }
        return hits;
      });
      expect(crossings).toEqual([]);
    });
  }

  test("has settled by 4.5s and then never moves (D60)", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light" });
    await expect(drawingOf(page)).toHaveAttribute("data-intro", "play");
    const states = drawingOf(page).locator('[data-role="states"]');
    await page.waitForTimeout(4500);
    const settled = await states.boundingBox();
    const frame = () =>
      drawingOf(page)
        .locator("path, circle, rect, g, text")
        .evaluateAll((els) =>
          els.map((el) => {
            const c = getComputedStyle(el);
            return [c.opacity, c.transform, c.strokeDashoffset, c.strokeDasharray, c.fill].join("|");
          }),
        );
    const first = await frame();
    for (const value of first) expect(value.split("|")[0]).toBe("1");
    expect(await drawingOf(page).evaluate((svg) => svg.getAnimations({ subtree: true }).filter((a) => a.playState === "running").length)).toBe(0);
    await page.waitForTimeout(800);
    expect(await frame()).toEqual(first);
    expect(await states.boundingBox()).toEqual(settled);
  });

  test("under reduced motion, the diagram is finished at once (D60, D61)", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light", reducedMotion: true });
    await expect(drawingOf(page)).toHaveAttribute("data-intro", "still");
    // No waiting: every part is already at full opacity and fully drawn.
    const parts = await drawingOf(page)
      .locator("path, circle, rect, g, text")
      .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));
    expect(Math.min(...parts)).toBe(1);
    const dashes = await drawingOf(page)
      .locator("path")
      .evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDashoffset));
    for (const d of dashes) expect(["0px", "0", "none", ""]).toContain(d);
    // Nothing in the figure (drawing and caption) animates. The page's own section entrance is a
    // separate, earlier surface (app.spec covers it), so the check is scoped to the figure.
    const figure = page.locator("figure").filter({ has: drawingOf(page) });
    expect(await figure.evaluate((el) => el.getAnimations({ subtree: true }).filter((a) => a.playState === "running").length)).toBe(0);
  });

  test("the caption is one compact block with the one reading rule (D62)", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark", reducedMotion: true });
    const caption = page.locator("figure figcaption");
    await expect(caption).toHaveCount(1);
    await expect(caption).toHaveText("Illustration only. Token signals drive the risk score; sample agreement only gates Consistent. Neither checks truth.");
    await expect(page.getByText(/Illustration of what is measured|Agreement guards Consistent/)).toHaveCount(0);
    // One block: no child element splits it into floating lines.
    expect(await caption.evaluate((el) => el.children.length)).toBe(0);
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

test.describe("Analyze sequence (D60, D61)", () => {
  const lens = (page: Page) => page.getByRole("img", { name: /two lanes from one question/ });
  const opacities = (page: Page) =>
    lens(page)
      .locator("path, circle, rect, g, text")
      .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));

  for (const size of [
    { width: 1440, height: 900 },
    { width: 720, height: 450 },
    { width: 390, height: 844 },
    { width: 320, height: 640 },
  ] as const) {
    test(`plays without layout shift, scrolling or overflow, and the form stays usable at ${String(size.width)}px`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "dark" });
      await expect(lens(page)).toHaveAttribute("data-intro", "play");
      const boxes = async () => {
        const figure = await page.locator("figure").filter({ has: lens(page) }).boundingBox();
        const svg = await lens(page).boundingBox();
        const heading = await page.getByRole("heading", { level: 2 }).first().boundingBox();
        const field = await page.getByRole("textbox", { name: "Question" }).boundingBox();
        return JSON.stringify([figure, svg, heading, field]);
      };
      // The question can be typed while the drawing is still assembling. Typing may scroll the
      // field into view on a short screen, so the baseline is taken after it.
      const field = page.getByRole("textbox", { name: "Question" });
      await field.fill("Which planet is closest to the Sun?");
      await expect(field).toHaveValue("Which planet is closest to the Sun?");
      await expect(page.getByRole("button", { name: "Analyze", exact: true })).toBeEnabled();
      expect(Math.min(...(await opacities(page))), "still assembling while typing").toBeLessThan(1);
      const start = await boxes();
      const scroll = await page.evaluate(() => window.scrollY);
      // Representative frames every 600ms, through the token lane, samples, guard and state to the settled frame.
      for (let frame = 0; frame < 7; frame += 1) {
        if (frame > 0) await page.waitForTimeout(600);
        expect(await horizontalOverflow(page), `overflow, frame ${String(frame)}`).toBe(0);
        expect(await page.evaluate(() => window.scrollY), `scroll, frame ${String(frame)}`).toBe(scroll);
        expect(await boxes(), `layout, frame ${String(frame)}`).toBe(start);
      }
      // The last frames above can land just before the 4.2s end; it must settle shortly after.
      await expect.poll(async () => Math.min(...(await opacities(page))), { timeout: 1500 }).toBe(1);
      expect(await boxes(), "layout, settled").toBe(start);
    });
  }

  test("never shows an arrowhead, junction or branch before the line it belongs to (D62)", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark" });
    await expect(lens(page)).toHaveAttribute("data-intro", "play");
    // Every animation frame for the whole sequence, in the page: each part may be visible only
    // once everything it hangs from is visible too.
    const violations = await lens(page).evaluate(
      (svg) =>
        new Promise<string[]>((resolve) => {
          const dependsOn: Record<string, string[]> = {
            '[data-head="score"]': ['[data-link="score-arrow"]'],
            '[data-role="guard-input"]': ['[data-link="group-a"]', '[data-link="group-b"]'],
            '[data-link="to-guard"]': ['[data-link="group-a"]', '[data-link="group-b"]'],
            '[data-head="guard"]': ['[data-link="to-guard"]'],
            '[data-role="state-junction"]': ['[data-link="score"]', '[data-link="guard"]'],
            '[data-branch="high"]': ['[data-link="score"]'],
            '[data-branch="uncertain"]': ['[data-link="score"]'],
            '[data-branch="consistent"]': ['[data-role="state-junction"]'],
            '[data-head="high"]': ['[data-branch="high"]'],
            '[data-head="uncertain"]': ['[data-branch="uncertain"]'],
            '[data-head="consistent"]': ['[data-branch="consistent"]'],
          };
          const shown = (sel: string) => {
            const el = svg.querySelector(sel);
            return el ? Number(getComputedStyle(el).opacity) > 0.01 : false;
          };
          const found = new Set<string>();
          const start = performance.now();
          const frame = () => {
            for (const [part, parents] of Object.entries(dependsOn))
              if (shown(part)) for (const parent of parents) if (!shown(parent)) found.add(`${part} before ${parent}`);
            if (performance.now() - start < 4600) requestAnimationFrame(frame);
            else resolve([...found]);
          };
          requestAnimationFrame(frame);
        }),
    );
    expect(violations).toEqual([]);
  });

  test("ends on exactly the still frame, and hides every path until it starts drawing", async ({ page, browser, baseURL }) => {
    const look = (p: Page) =>
      lens(p)
        .locator("path, circle, rect, g, text")
        .evaluateAll((els) =>
          els.map((el) => {
            const c = getComputedStyle(el);
            // Drawn paths carry a pathLength dash when played; dashed samples must keep their own.
            const dash = el.getAttribute("data-sample") === "b" ? c.strokeDasharray : "";
            return [el.tagName, c.opacity, c.fill, c.fillOpacity, c.stroke, dash].join("|");
          }),
        );
    await selectScenario(page, "idle");
    await open(page, { theme: "light" });
    await expect(lens(page)).toHaveAttribute("data-intro", "play");
    // Before the agreement lane starts, none of its paths is visible, dashed or not.
    const early = await lens(page)
      .locator("[data-sample]")
      .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));
    expect(Math.max(...early)).toBeLessThan(0.01); // motion holds a hidden element at 0.001
    await page.waitForTimeout(4600);
    const played = await look(page);
    const context = await browser.newContext({ baseURL, reducedMotion: "reduce" });
    const still = await context.newPage();
    await open(still, { theme: "light", reducedMotion: true });
    expect(played).toEqual(await look(still));
    await context.close();
  });

  test("the Analyze control works mid-sequence", async ({ page }) => {
    await selectScenario(page, "consistent");
    await open(page, { theme: "light" });
    await expect(lens(page)).toHaveAttribute("data-intro", "play");
    await page.waitForTimeout(600);
    await analyze(page);
    await expect(page.locator("#answer-heading")).toBeVisible();
  });

  test("plays again each time it appears: returning, Back/Forward, start-over, after an analysis and on reload (D61)", async ({ page }) => {
    await selectScenario(page, "consistent");
    await open(page, { theme: "dark" });
    await expect(lens(page)).toHaveAttribute("data-intro", "play");
    const storedBefore = await page.evaluate(() => [sessionStorage.length, localStorage.length]);
    // Each appearance starts from the beginning: the agreement lane is still hidden.
    const replays = async (how: string) => {
      await expect(lens(page), how).toHaveAttribute("data-intro", "play");
      const samples = await lens(page)
        .locator("[data-sample]")
        .evaluateAll((els) => els.map((el) => Number(getComputedStyle(el).opacity)));
      expect(Math.max(...samples), how).toBeLessThan(0.01);
    };
    // Away to Evidence mid-sequence and back.
    await page.getByRole("link", { name: "Evidence", exact: true }).first().click();
    await page.getByRole("heading", { level: 2 }).first().waitFor();
    await page.getByRole("link", { name: "Analyze", exact: true }).first().click();
    await replays("returning to Analyze");
    // Back and Forward.
    await page.goBack();
    await page.getByRole("heading", { level: 2 }).first().waitFor();
    await page.goForward();
    await replays("Back/Forward");
    // Start over from the brand.
    await page.getByRole("link", { name: "SecondLook — start over" }).click();
    await replays("start over");
    // Another analysis (start-over cleared the question), then back to the question.
    await page.getByRole("textbox", { name: "Question" }).fill("Which planet is closest to the Sun?");
    await analyze(page);
    await page.getByRole("link", { name: "SecondLook — start over" }).click();
    await replays("after an analysis");
    await page.reload();
    await replays("reload");
    // The sequence itself stores nothing.
    expect(await page.evaluate(() => [sessionStorage.length, localStorage.length])).toEqual(storedBefore);
  });

  test("renders when browser storage refuses every call", async ({ page }) => {
    await page.addInitScript(() => {
      Storage.prototype.getItem = () => {
        throw new DOMException("blocked", "SecurityError");
      };
      Storage.prototype.setItem = () => {
        throw new DOMException("blocked", "SecurityError");
      };
    });
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await selectScenario(page, "idle");
    await page.emulateMedia({ reducedMotion: "no-preference", colorScheme: "dark" });
    await page.goto("/");
    await expect(lens(page)).toBeVisible();
    await expect(page.getByRole("textbox", { name: "Question" })).toBeEditable();
    expect(errors).toEqual([]);
  });

  test("its accessible name is complete on the first frame and nothing announces each phase", async ({ page }) => {
    await selectScenario(page, "idle");
    await page.emulateMedia({ reducedMotion: "no-preference", colorScheme: "dark" });
    await page.goto("/");
    const name = await lens(page).getAttribute("aria-label");
    expect(name).toMatch(/^Illustration in two lanes from one question\..*Neither lane checks whether an answer is true\.$/);
    expect(await page.locator("figure [aria-live]").count()).toBe(0);
  });
});
