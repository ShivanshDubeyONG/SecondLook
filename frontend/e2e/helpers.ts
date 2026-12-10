// Shared helpers for the browser checks. Every result here comes from the synthetic fake API
// (fake-api/scenarios.ts); none of it is model output.
import type { Page } from "@playwright/test";

export type Theme = "dark" | "light";

/** Select a fake-API scenario (served through the Vite dev proxy) before the page loads. */
export async function selectScenario(page: Page, id: string): Promise<void> {
  const response = await page.request.post("/__fixture/scenario", { data: { id } });
  if (!response.ok()) throw new Error(`scenario ${id}: HTTP ${String(response.status())}`);
}

/** Open the page with a theme and, optionally, reduced motion. */
export async function open(
  page: Page,
  { theme = "dark", hash = "", reducedMotion = false }: { theme?: Theme; hash?: string; reducedMotion?: boolean } = {},
): Promise<void> {
  await page.emulateMedia({ reducedMotion: reducedMotion ? "reduce" : "no-preference", colorScheme: theme });
  await page.addInitScript((value) => {
    localStorage.setItem("secondlook.theme", value);
  }, theme);
  await page.goto(`/${hash}`);
  // Readiness is spoken, not displayed (D58): wait for the status region to report ready.
  if (hash === "" || hash === "#analyze") await page.locator('[data-testid="readiness"][data-readiness="ready"]').waitFor({ state: "attached" });
  else await page.getByRole("heading", { level: 2 }).first().waitFor();
  await page.waitForFunction(() => document.fonts.status === "loaded");
}

/** Press Analyze on the pre-filled scenario question and wait for the answer. */
export async function analyze(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Analyze", exact: true }).click();
  await page.locator("#answer-heading").waitFor({ timeout: 20_000 });
}

/** The page's horizontal overflow in CSS pixels (0 when nothing sticks out). */
export async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}
