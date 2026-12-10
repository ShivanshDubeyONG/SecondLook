// Browser checks for the product-hierarchy pass (D56), against the fixture preview: the two-level
// navigation and its Learn control, direct links and Back/Forward, the current-analysis ribbon,
// disclosures that never move their own trigger, whole-row targets, the brand link that starts
// over, and motion that settles (or never starts under reduced motion). Every result shown is a
// synthetic fixture, never model output.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { analyze, horizontalOverflow, open, selectScenario } from "./helpers.ts";

const nav = (page: Page) => page.getByRole("navigation", { name: "SecondLook sections" });
const learn = (page: Page) => nav(page).getByRole("button", { name: /^Learn/ });

async function axe(page: Page) {
  const results = await new AxeBuilder({ page }).exclude('aside[aria-label="Developer scenarios"]').analyze();
  return results.violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
}

/** The trigger's position in the viewport, and the page's scroll offset. */
async function where(trigger: Locator) {
  return trigger.evaluate((el) => ({
    top: el.getBoundingClientRect().top,
    scrollY: window.scrollY,
    height: document.documentElement.scrollHeight,
    hash: location.hash,
  }));
}

/** Wait until nothing on the page is animating and two frames have passed. */
async function still(page: Page) {
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"), undefined, { timeout: 8000 });
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

/** Open a disclosure by clicking its trigger; the trigger must not move, the page must not scroll. */
async function expectStableToggle(page: Page, located: Locator) {
  // Pin the element itself: its name (View → Hide) and state change once it opens.
  const probe = String(Math.random()).slice(2);
  await located.evaluate((el, value) => {
    el.setAttribute("data-probe", value);
    el.scrollIntoView({ block: "center" });
  }, probe);
  const trigger = page.locator(`[data-probe="${probe}"]`);
  await still(page);
  const before = await where(trigger);
  await trigger.click();
  await expect(trigger).toHaveAttribute("aria-expanded", "true");
  await page.waitForTimeout(350);
  await still(page);
  const after = await where(trigger);
  expect(Math.abs(after.top - before.top), `trigger moved: ${(await trigger.textContent()) ?? ""} ${JSON.stringify({ before, after })}`).toBeLessThanOrEqual(1);
  expect(after.scrollY).toBe(before.scrollY);
  expect(after.hash).toBe(before.hash);
  await expect(trigger).toBeFocused();
  const box = await trigger.boundingBox();
  expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);
}

test.describe("navigation", () => {
  for (const size of [
    { width: 1440, height: 900 },
    { width: 390, height: 844 },
    { width: 320, height: 640 },
  ]) {
    test(`Analyze and Evidence are primary; Learn holds the reference pages at ${String(size.width)}px`, async ({ page }) => {
      await page.setViewportSize(size);
      await selectScenario(page, "idle");
      await open(page, { theme: "light" });
      await expect(nav(page).getByRole("link")).toHaveText(["Analyze", "Evidence"]);
      await expect(learn(page)).toHaveAttribute("aria-expanded", "false");
      await learn(page).click();
      await expect(learn(page)).toHaveAttribute("aria-expanded", "true");
      const pages = nav(page).getByRole("list", { name: "Learn pages" }).getByRole("link");
      await expect(pages).toHaveCount(2);
      // The open list fits the viewport; no horizontal rail or overflow appears.
      for (const link of await pages.all()) {
        const box = await link.boundingBox();
        expect(box?.x ?? -1).toBeGreaterThanOrEqual(0);
        expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(size.width);
        expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);
      }
      expect(await horizontalOverflow(page)).toBe(0);
      expect(await axe(page)).toEqual([]);
      // An outside click closes it.
      await page.mouse.click(5, size.height - 5);
      await expect(learn(page)).toHaveAttribute("aria-expanded", "false");
    });
  }

  test("Learn works from the keyboard alone", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark" });
    await learn(page).focus();
    await page.keyboard.press("Enter");
    await expect(learn(page)).toHaveAttribute("aria-expanded", "true");
    await expect(learn(page)).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(learn(page)).toHaveAttribute("aria-expanded", "false");
    await expect(learn(page)).toBeFocused();
    await page.keyboard.press("Space");
    await expect(learn(page)).toHaveAttribute("aria-expanded", "true");
    await page.keyboard.press("Tab");
    await expect(nav(page).getByRole("link", { name: "How it works" })).toBeFocused();
    await page.keyboard.press("Tab");
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/#failure-lab$/);
    await expect(page.getByRole("heading", { level: 2, name: "Failure lab" })).toBeFocused();
    await expect(learn(page)).toHaveAttribute("aria-expanded", "false");
    await expect(learn(page)).toHaveAccessibleName("Learn · Failure lab");
  });

  test("direct links, the older #results link and Back/Forward all work", async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark", hash: "#how-it-works" });
    await expect(page.getByRole("heading", { level: 2, name: "How it works" })).toBeVisible();
    await nav(page).getByRole("link", { name: "Evidence" }).click();
    await expect(page).toHaveURL(/#evidence$/);
    await page.goBack();
    await expect(page.getByRole("heading", { level: 2, name: "How it works" })).toBeVisible();
    await page.goForward();
    await expect(page.getByRole("heading", { level: 2, name: "Evaluation results" })).toBeVisible();
    await page.goto("/#results");
    await expect(page.getByRole("heading", { level: 2, name: "Evaluation results" })).toBeVisible();
    await expect(nav(page).getByRole("link", { name: "Evidence" })).toHaveAttribute("aria-current", "page");
  });
});

test.describe("current analysis", () => {
  test("the ribbon appears only with an analysis and returns to the same result", async ({ page }) => {
    await selectScenario(page, "high-risk");
    await open(page, { theme: "dark", hash: "#failure-lab" });
    await expect(page.getByRole("complementary", { name: "Current analysis" })).toHaveCount(0);
    await nav(page).getByRole("link", { name: "Analyze" }).click();
    await analyze(page);
    const answer = (await page.locator("#answer-heading").textContent()) ?? "";
    await learn(page).click();
    await nav(page).getByRole("link", { name: "Failure lab" }).click();
    const ribbon = page.getByRole("complementary", { name: "Current analysis" });
    await expect(ribbon).toBeVisible();
    await expect(ribbon.getByText("Your current analysis cannot rule out these known failure modes.")).toBeVisible();
    expect(await horizontalOverflow(page)).toBe(0);
    expect(await axe(page)).toEqual([]);
    await ribbon.getByRole("link", { name: "Return to this analysis" }).click();
    await expect(page).toHaveURL(/#analyze$/);
    await expect(page.locator("#answer-heading")).toHaveText(answer);
    // Back to the Learn page and forward again: the analysis is still there.
    await page.goBack();
    await expect(page.getByRole("complementary", { name: "Current analysis" })).toBeVisible();
    await page.goForward();
    await expect(page.locator("#answer-heading")).toHaveText(answer);
  });
});

test.describe("disclosures", () => {
  test("opening a result section keeps its trigger where it was, with focus on it", async ({ page }) => {
    await selectScenario(page, "multiple-groups");
    await open(page, { theme: "dark" });
    await analyze(page);
    await page.waitForTimeout(1200);
    for (const name of ["View token uncertainty", "View five sampled answers", "View technical details", "View About this estimate"]) {
      await expectStableToggle(page, page.getByRole("button", { name, exact: true }));
    }
  });

  for (const hash of ["#how-it-works", "#failure-lab", "#evidence"]) {
    test(`every disclosure on ${hash} opens in place`, async ({ page }) => {
      await selectScenario(page, "idle");
      await open(page, { theme: "light", hash });
      const triggers = page.locator("main [data-disclosure] > button[aria-expanded='false']");
      const count = await triggers.count();
      expect(count).toBeGreaterThan(0);
      for (let i = 0; i < count; i += 1) {
        // Always the first still-closed trigger: opened ones drop out of the selector.
        const trigger = triggers.first();
        if (!(await trigger.isVisible())) break;
        await expectStableToggle(page, trigger);
      }
    });
  }

  // D57: no waiting for the page to settle. Clicked the moment the area appears, a disclosure must
  // open in place: the containers that hold controls never translate during their entrance.
  for (const reducedMotion of [false, true]) {
    for (const size of [
      { width: 1440, height: 900 },
      { width: 390, height: 844 },
      { width: 320, height: 640 },
    ]) {
      test(`a disclosure clicked immediately after navigation opens in place (${reducedMotion ? "reduced motion" : "motion"}, ${String(size.width)}px)`, async ({ page }) => {
        await page.setViewportSize(size);
        await selectScenario(page, "idle");
        await open(page, { theme: "dark", reducedMotion });
        // In-app navigation, then act at once.
        await page.evaluate(() => {
          location.hash = "#failure-lab";
        });
        const located = page.locator("main [data-disclosure] > button[aria-expanded='false']").nth(1);
        await located.evaluate((el) => {
          el.setAttribute("data-probe", "now");
          el.scrollIntoView({ block: "center" });
        });
        const trigger = page.locator('[data-probe="now"]');
        const before = await where(trigger);
        const box = await trigger.boundingBox();
        // A real pointer at the measured position: no actionability waiting or re-scrolling.
        await page.mouse.click((box?.x ?? 0) + (box?.width ?? 0) / 2, (box?.y ?? 0) + (box?.height ?? 0) / 2);
        const clicked = Date.now();
        for (const ms of [0, 50, 150, 280, 500]) {
          const wait = ms - (Date.now() - clicked);
          if (wait > 0) await page.waitForTimeout(wait);
          const now = await where(trigger);
          expect(Math.abs(now.top - before.top), `at ~${String(ms)}ms`).toBeLessThanOrEqual(1);
          expect(now.scrollY).toBe(before.scrollY);
        }
        await expect(trigger).toHaveAttribute("aria-expanded", "true");
        await expect(trigger).toBeFocused();
        expect(await where(trigger)).toMatchObject({ hash: "#failure-lab" });
      });
    }
  }

  test("the whole row is the target, and the reveal is short and settles", async ({ page }) => {
    await selectScenario(page, "multiple-groups");
    await open(page, { theme: "dark" });
    await analyze(page);
    // Clicking the section's own heading text opens it.
    const heading = page.getByRole("heading", { level: 3, name: "Token uncertainty", exact: true });
    await heading.evaluate((el) => {
      el.scrollIntoView({ block: "center" });
    });
    const box = await heading.boundingBox();
    await page.mouse.click((box?.x ?? 0) + 8, (box?.y ?? 0) + (box?.height ?? 0) / 2);
    const trigger = page.getByRole("button", { name: "Hide token uncertainty", exact: true });
    await expect(trigger).toHaveAttribute("aria-expanded", "true");
    // The page disclosures: clicking at the far end of the row opens them too.
    await page.goto("/#failure-lab");
    const more = page.getByTestId("more-cases").locator(":scope > button");
    await expect(more).toHaveAccessibleName("View Three more ways it can mislead");
    await more.scrollIntoViewIfNeeded();
    // Let the page entrance finish, so only the reveal is measured.
    await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"), undefined, { timeout: 8000 });
    const row = await more.boundingBox();
    await page.mouse.click((row?.x ?? 0) + (row?.width ?? 0) - 4, (row?.y ?? 0) + (row?.height ?? 0) / 2);
    await expect(more).toHaveAttribute("aria-expanded", "true");
    // The reveal: one short clip/opacity animation on the opened body (220–320 ms).
    const reveal = await page.getByTestId("more-cases").evaluate((root) =>
      root
        .getAnimations({ subtree: true })
        // CSS transitions (the chevron turning, hover tints) are state changes, not the reveal.
        .filter((a) => a instanceof CSSAnimation)
        .map((a) => Number(a.effect?.getTiming().duration ?? 0)),
    );
    expect(reveal.length).toBeGreaterThan(0);
    for (const d of reveal) {
      expect(d).toBeGreaterThanOrEqual(220);
      expect(d).toBeLessThanOrEqual(320);
    }
    await page.waitForTimeout(600);
    const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
    expect(running).toBe(0);
  });
});

test.describe("brand link", () => {
  test("starts over without reloading: Analyze, empty question, top of the page, focus on the question", async ({ page }) => {
    await selectScenario(page, "multiple-groups");
    await open(page, { theme: "light" });
    await analyze(page);
    await page.evaluate(() => {
      (window as unknown as { marker: number }).marker = 1;
    });
    await page.getByRole("button", { name: "View five sampled answers", exact: true }).click();
    await learn(page).click();
    await nav(page).getByRole("link", { name: "How it works" }).click();
    await page.mouse.wheel(0, 900);
    const brand = page.getByRole("link", { name: "SecondLook — start over" });
    await brand.click();
    await expect(page).toHaveURL(/#analyze$/);
    await expect(page.locator("#answer-heading")).toHaveCount(0);
    const box = page.getByRole("textbox", { name: "Question" });
    await expect(box).toHaveValue("");
    await expect(box).toBeFocused();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    // Same document: no reload happened.
    expect(await page.evaluate(() => (window as unknown as { marker?: number }).marker)).toBe(1);
    await expect(page.getByText(/^(Models: )?Ready$/).filter({ visible: true }).first()).toBeVisible();
    await expect(page.locator("main [aria-expanded='true']")).toHaveCount(0);
  });
});

test.describe("motion", () => {
  test("a result's charts draw once and then settle", async ({ page }) => {
    await selectScenario(page, "multiple-groups");
    await open(page, { theme: "dark" });
    await analyze(page);
    await page.waitForTimeout(4500);
    const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
    expect(running).toBe(0);
  });

  test("under reduced motion a result appears in its final form at once", async ({ page }) => {
    await selectScenario(page, "multiple-groups");
    await open(page, { theme: "dark", reducedMotion: true });
    await analyze(page);
    await page.waitForTimeout(300);
    const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
    expect(running).toBe(0);
    await page.getByRole("button", { name: "View five sampled answers", exact: true }).click();
    await page.waitForTimeout(100);
    expect(await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length)).toBe(0);
  });
});
