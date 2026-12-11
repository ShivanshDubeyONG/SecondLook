// The role-based colour system (D58, docs/DESIGN.md §4): ink and cream foundation, one routine
// blue accent, one exceptional coral-orange, neutral Uncertain and Can't tell told apart by shape.
// Read from the tokens in global.css; contrast is computed with the WCAG 2 formula.
import { render } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { RiskState } from "../src/api/types.ts";
import { StateGlyph } from "../src/components/StateGlyph.tsx";

const css = readFileSync("src/styles/global.css", "utf8");

function block(selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  if (start < 0) throw new Error(`no ${selector} block`);
  const body = css.slice(start, css.indexOf("\n}", start));
  const tokens: Record<string, string> = {};
  for (const match of body.matchAll(/(--[\w-]+):\s*(#[0-9a-f]{6})\s*;/gi)) tokens[match[1] ?? ""] = (match[2] ?? "").toLowerCase();
  return tokens;
}

const dark = block(":root");
const light = { ...dark, ...block(':root[data-theme="light"]') };

const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number];
const spread = (hex: string) => Math.max(...rgb(hex)) - Math.min(...rgb(hex));
function luminance(hex: string) {
  const [r, g, b] = rgb(hex).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }) as [number, number, number];
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function contrast(a: string, b: string) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}
const token = (theme: Record<string, string>, name: string) => {
  const value = theme[name];
  if (!value) throw new Error(`missing ${name}`);
  return value;
};

describe("colour roles (D58)", () => {
  for (const [name, theme] of [
    ["Night print", dark],
    ["Paper", light],
  ] as const) {
    it(`${name}: one blue routine accent, one warm exceptional accent, neutral Uncertain`, () => {
      const [mr, , mb] = rgb(token(theme, "--measure"));
      expect(mb).toBeGreaterThan(mr);
      expect(token(theme, "--state-consistent")).toBe(token(theme, "--measure"));
      const [hr, , hb] = rgb(token(theme, "--state-high"));
      expect(hr).toBeGreaterThan(hb + 100);
      // Uncertain and Can't tell carry no hue of their own: shape tells them apart.
      expect(spread(token(theme, "--state-uncertain"))).toBeLessThan(48);
      expect(spread(token(theme, "--state-none"))).toBeLessThan(48);
      expect(spread(token(theme, "--plate-uncertain"))).toBeLessThan(48);
    });

    it(`${name}: every state colour keeps WCAG AA text contrast on the page and on plates`, () => {
      for (const state of ["--state-consistent", "--state-uncertain", "--state-high", "--state-none"]) {
        expect(contrast(token(theme, state), token(theme, "--paper"))).toBeGreaterThanOrEqual(4.5);
      }
      for (const state of ["--plate-measure", "--plate-uncertain", "--plate-high"]) {
        expect(contrast(token(theme, state), token(theme, "--plate"))).toBeGreaterThanOrEqual(3);
      }
    });
  }

  it("Night print has no lavender feature surface and no unused violet token", () => {
    expect(spread(token(dark, "--accent"))).toBeLessThan(40);
    expect(contrast(token(dark, "--accent-ink"), token(dark, "--accent"))).toBeGreaterThanOrEqual(7);
    expect(css).not.toMatch(/--violet/);
    // No yellow or amber remains among the tokens.
    for (const theme of [dark, light]) {
      for (const [name, value] of Object.entries(theme)) {
        const [r, g, b] = rgb(value);
        const amber = r > 180 && g > 120 && b < 90 && r - b > 120;
        if (name !== "--state-high" && name !== "--plate-high") expect(amber, `${name} ${value}`).toBe(false);
      }
    }
  });

  it("the four states differ in shape, not only in colour", () => {
    const states: RiskState[] = ["consistent", "uncertain", "high_risk", "not_assessed"];
    const shapes = states.map((state) => {
      const { container, unmount } = render(<StateGlyph state={state} />);
      const svg = container.querySelector("svg");
      const shape = Array.from(svg?.children ?? [])
        .map((el) => `${el.tagName}:${el.getAttribute("d") ?? el.getAttribute("r") ?? ""}`)
        .join("|");
      unmount();
      return shape;
    });
    expect(new Set(shapes).size).toBe(4);
    expect(shapes[2]).toMatch(/^path:M12 3\.5 L21 19\.5 H3 Z$/); // the high-risk triangle
  });
});

describe("report paper (D59)", () => {
  it("mounts the tracked figures on warm paper that stands clear of the page in both themes", () => {
    // Night print: cream paper on the navy-black page, with a visible edge.
    expect(contrast(token(dark, "--report-paper"), token(dark, "--paper"))).toBeGreaterThanOrEqual(3);
    expect(contrast(token(dark, "--report-paper-rule"), token(dark, "--report-paper"))).toBeGreaterThanOrEqual(3);
    // Paper: the mat is lighter than the page and its rule is visible against it.
    expect(contrast(token(light, "--report-paper-rule"), token(light, "--report-paper"))).toBeGreaterThanOrEqual(3);
    // Warm, not violet or blue: the paper is a neutral cream in both themes.
    for (const theme of [dark, light]) {
      const [r, , b] = rgb(token(theme, "--report-paper"));
      expect(r).toBeGreaterThanOrEqual(b);
    }
  });

  it("never filters, inverts or recolours a figure; it asks for the figure's own light variant", () => {
    const sections = readFileSync("src/views/Sections.module.css", "utf8");
    const rules = sections.slice(sections.indexOf(".curve {"), sections.indexOf("/* How it works")).replace(/\/\*[\s\S]*?\*\//g, "");
    expect(rules).not.toMatch(/filter|invert|mix-blend|hue-rotate|opacity:/);
    expect(rules).toMatch(/\.paper \{[^}]*color-scheme: light;[^}]*background: var\(--report-paper\)/);
    // Each tracked figure carries its own light and dark variants; the paper selects the light one.
    for (const name of ["selective_risk", "reliability_equal_mass"]) {
      const svg = readFileSync(`src/results/figures/${name}.svg`, "utf8");
      expect(svg).toMatch(/\.surface\{fill:#ffffff\}/);
      expect(svg).toMatch(/@media \(prefers-color-scheme: dark\)/);
    }
  });
});
