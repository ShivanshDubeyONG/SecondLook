// Visual geometry (D62): every visible line connects, divides, contains, encodes data or shows
// interaction. These checks keep the shared line widths in use and the removed orphans removed.
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const read = (path: string) => readFileSync(path, "utf8").replace(/\r\n/g, "\n");
const cssFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = join(dir, e.name);
    if (e.isDirectory()) return e.name === "dev" ? [] : cssFiles(p);
    return p.endsWith(".css") ? [p] : [];
  });
/** The declaration block of one selector, exactly as written. */
const block = (css: string, selector: string) => {
  const at = css.indexOf(`${selector} {`);
  return at < 0 ? null : css.slice(at, css.indexOf("}", at) + 1);
};

describe("visual geometry (D62)", () => {
  it("defines one set of shared line widths", () => {
    const global = read("src/styles/global.css");
    for (const [name, value] of [
      ["--line-hair", "1px"],
      ["--line-strong", "2px"],
      ["--line-heavy", "3px"],
      ["--diagram-stroke", "1.75px"],
      ["--diagram-stroke-2", "1.5px"],
      ["--diagram-node", "2px"],
      ["--diagram-axis", "2.5px"],
    ] as const)
      expect(global).toContain(`${name}: ${value};`);
  });

  it("draws every structural divider and frame with the shared widths", () => {
    // Ink, rule and rule-strong lines are the structural ones: dividers, frames and hairlines.
    const literal = /border(?:-[a-z-]+)?:\s*\d+(?:\.\d+)?px (?:solid|dashed) var\(--(?:ink|rule|rule-strong)\)/;
    const offenders = cssFiles("src").filter((f) => literal.test(read(f)));
    expect(offenders).toEqual([]);
  });

  it("draws the diagram with the shared stroke widths only", () => {
    const css = read("src/graphics/UncertaintyLens.module.css");
    const widths = [...css.matchAll(/stroke-width:\s*([^;]+);/g)].map((m) => m[1]);
    expect(new Set(widths)).toEqual(new Set(["var(--diagram-stroke)", "var(--diagram-stroke-2)", "var(--diagram-node)", "var(--diagram-axis)"]));
    // No separate arrowhead style: a head takes its connector's class.
    expect(css).not.toMatch(/^\.head\b/m);
  });

  it("keeps the removed orphan lines removed", () => {
    // The scope note under the question form has no short rule of its own.
    expect(block(read("src/components/QuestionForm.module.css"), ".scope")).not.toMatch(/border/);
    // The footer columns carry no caps on wide screens.
    const footer = read("src/components/Footer.module.css");
    expect(block(footer, ".local,\n.credit")).not.toMatch(/border/);
    // How it works: no dashed stub under each numeral, and the station track stops at the last station.
    const editorial = read("src/views/Editorial.module.css");
    expect(editorial).not.toMatch(/\.concept:not\(:last-child\)::after/);
    expect(block(editorial, ".steps::before")).toMatch(/right: calc\(/);
    // Failure lab: the first case adds no second rule under the page intro's rule.
    expect(block(editorial, ".entry:first-child")).toMatch(/border-top: 0/);
    // The result's question rule spans the content width; only its text keeps a measure.
    expect(block(read("src/components/Summary.module.css"), ".question")).not.toMatch(/max-width/);
  });

  it("gathers each workspace meaning group with a bar that spans exactly its members", () => {
    const source = read("src/components/AnalysisWorkspace.tsx");
    expect(source).toMatch(/y1=\{Math\.min\(\.\.\.ys\) - 3\.5\}/);
    expect(source).toMatch(/y2=\{Math\.max\(\.\.\.ys\) \+ 3\.5\}/);
  });
});
