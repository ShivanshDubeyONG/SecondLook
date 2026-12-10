// Browser checks for the visual-design phase (docs/DESIGN.md, D55), against the fixture preview.
// - The outline echo behind the poster titles is drawn by CSS with empty alternative text, so every
//   heading keeps its exact accessible name and is never read twice.
// - Idle pages settle: once the one-time entrance has played, nothing keeps animating.
// - The colour tokens keep their roles (D58): the editorial surface is never a state colour, and on
//   Night print it is a quiet navy, not lavender; high risk is the only warm accent.
// Every result shown is a synthetic fixture, never model output.
import { expect, test } from "@playwright/test";
import { open, selectScenario } from "./helpers.ts";

const TITLES = [
  { hash: "", name: "Ask the model. See where it hesitates." },
  { hash: "#evidence", name: "Evaluation results" },
  { hash: "#how-it-works", name: "How it works" },
  { hash: "#failure-lab", name: "Failure lab" },
] as const;

for (const { hash, name } of TITLES) {
  test(`the poster title of ${hash || "#analyze"} keeps its exact name; its echo is silent`, async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "dark", hash });
    const heading = page.getByRole("heading", { level: 2, name, exact: true });
    await expect(heading).toBeVisible();
    // The echo is generated content whose alternative text is empty.
    const echo = await heading.evaluate((h) => {
      const host = h.matches("[data-echo]") ? h : h.querySelector("[data-echo]");
      if (!host) return null;
      return { attr: host.getAttribute("data-echo"), content: getComputedStyle(host, "::before").content };
    });
    expect(echo?.attr).toBeTruthy();
    expect(echo?.content).toMatch(/\/ ""$/);
  });
}

for (const hash of ["", "#evidence", "#how-it-works", "#failure-lab"]) {
  test(`${hash || "#analyze"} settles: no animation keeps running after the entrance`, async ({ page }) => {
    await selectScenario(page, "idle");
    await open(page, { theme: "light", hash });
    await page.waitForTimeout(4500);
    const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);
    expect(running).toBe(0);
  });
}

test("colour roles: the editorial surface is never a state colour; high risk is the only warm accent (D58)", async ({ page }) => {
  await selectScenario(page, "idle");
  for (const theme of ["dark", "light"] as const) {
    await open(page, { theme });
    const colours = await page.evaluate(() => {
      const style = getComputedStyle(document.documentElement);
      const read = (name: string) => style.getPropertyValue(name).trim().toLowerCase();
      return {
        accent: read("--accent"),
        states: ["--state-consistent", "--state-uncertain", "--state-high", "--state-none"].map(read),
        focus: read("--focus"),
      };
    });
    expect(colours.accent).not.toBe("");
    expect(colours.states).not.toContain(colours.accent);
    expect(colours.states).not.toContain(colours.focus);
    const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const spread = (hex: string) => Math.max(...rgb(hex)) - Math.min(...rgb(hex));
    // Uncertain and Can't tell are neutral; shape, not hue, separates them.
    expect(spread(colours.states[1] ?? "")).toBeLessThan(48);
    expect(spread(colours.states[3] ?? "")).toBeLessThan(48);
    if (theme === "dark") expect(spread(colours.accent)).toBeLessThan(40);
  }
});

test("Evidence on Night print shows no lavender panel and draws Uncertain without a hue", async ({ page }) => {
  await selectScenario(page, "idle");
  await open(page, { theme: "dark", hash: "#evidence" });
  const backgrounds = await page.evaluate(() =>
    Array.from(document.querySelectorAll("main *"))
      .map((el) => getComputedStyle(el).backgroundColor)
      .filter((c) => c.startsWith("rgb(")),
  );
  const lavender = backgrounds.filter((c) => {
    const [r = 0, g = 0, b = 0] = (c.match(/\d+/g) ?? []).map(Number);
    return b > 200 && r > 180 && g < b - 15;
  });
  expect(lavender).toEqual([]);
  const glyph = page.locator('main svg[data-state="uncertain"]').first();
  const colour = await glyph.evaluate((el) => getComputedStyle(el).color);
  const [r = 0, g = 0, b = 0] = (colour.match(/\d+/g) ?? []).map(Number);
  expect(Math.max(r, g, b) - Math.min(r, g, b)).toBeLessThan(48);
});
