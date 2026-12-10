// Browser checks for the visual-design phase (docs/DESIGN.md, D55), against the fixture preview.
// - The outline echo behind the poster titles is drawn by CSS with empty alternative text, so every
//   heading keeps its exact accessible name and is never read twice.
// - Idle pages settle: once the one-time entrance has played, nothing keeps animating.
// - The colour tokens keep the semantic split: lavender is a surface, never a state colour.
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

test("lavender is an editorial surface, distinct from every state colour", async ({ page }) => {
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
  }
});
