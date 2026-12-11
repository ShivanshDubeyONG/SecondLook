// The opening illustration (D59): two lanes from one question, token risk above and the agreement
// guard below, meeting only at the state. Every drawing here is illustrative; nothing is model output.
import { render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { COPY } from "../src/copy.ts";
import { STACK_BELOW, STORY_LABEL, STORY_SECONDS, UncertaintyLens } from "../src/graphics/UncertaintyLens.tsx";

const text = (el: Element) => el.textContent.replace(/\s+/g, " ").trim();

describe("opening illustration (D59)", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("draws two lanes from one question, in reading order", () => {
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    const token = drawing.querySelector('[data-lane="token"]');
    const agreement = drawing.querySelector('[data-lane="agreement"]');
    expect(token && agreement).toBeTruthy();
    if (!token || !agreement) return;
    expect(Array.from(token.querySelectorAll("text")).map(text)).toEqual([
      "Token risk",
      "02 one answer",
      "03 token signal",
      "fitted token-only risk score",
    ]);
    expect(Array.from(agreement.querySelectorAll("text")).map(text)).toEqual([
      "Agreement guard",
      "04 five samples",
      "05 meaning groups",
      "consistent guard",
    ]);
    // One shared question at the start, one state at the end, both outside the lanes.
    const outside = Array.from(drawing.querySelectorAll(":scope > text")).map(text);
    expect(outside).toEqual(["01 question", "06 state"]);
    // One surprising token in the token lane.
    expect(token.querySelectorAll("rect[data-hot]")).toHaveLength(1);
  });

  it("shows exactly five samples settling into two separate meaning groups", () => {
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    const samples = drawing.querySelectorAll("[data-sample]");
    expect(samples).toHaveLength(5);
    const groups = Array.from(drawing.querySelectorAll("circle[data-group]"));
    expect(groups.length).toBeGreaterThanOrEqual(2);
    // Every group receives at least one sample, and the groups are clearly apart.
    for (const g of groups) expect(drawing.querySelectorAll(`[data-sample="${g.getAttribute("data-group") ?? ""}"]`).length).toBeGreaterThan(0);
    const ys = groups.map((g) => Number(g.getAttribute("cy")));
    expect(Math.abs((ys[0] ?? 0) - (ys[1] ?? 0))).toBeGreaterThanOrEqual(40);
  });

  it("keeps the agreement lane out of the risk score: the guard links only to the state", () => {
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    // Nothing from the agreement lane is drawn inside the token lane.
    const token = drawing.querySelector('[data-lane="token"]');
    expect(token?.querySelector("[data-sample], [data-group]")).toBeNull();
    // The guard's one outgoing link ends at the state, beside the Consistent glyph.
    const link = drawing.querySelector('path[data-link="guard"]');
    const consistent = drawing.querySelector('[data-state="consistent"]');
    expect(link && consistent).toBeTruthy();
    const cx = Number(consistent?.getAttribute("cx"));
    const cy = Number(consistent?.getAttribute("cy"));
    const d = link?.getAttribute("d") ?? "";
    // Wide layout: a horizontal link at the glyph's height, ending just before it.
    expect(d).toMatch(new RegExp(`H ${String(cx - 14)}$`));
    expect(d).toContain(` ${String(cy)} `);
  });

  it("describes the same scientific distinction to assistive technology", () => {
    expect(STORY_LABEL).toMatch(/two lanes from one question/);
    expect(STORY_LABEL).toMatch(/Token risk lane: .*fitted token-only risk score/);
    expect(STORY_LABEL).toMatch(/Agreement guard lane: .*required for Consistent/);
    expect(STORY_LABEL).toMatch(/agreement is not an input to the risk model/);
    expect(STORY_LABEL).toMatch(/meet only at the state/);
    expect(STORY_LABEL).toMatch(/Neither lane checks whether an answer is true/);
    // Never as if agreement fed the fitted model.
    expect(STORY_LABEL).not.toMatch(/agreement (?:feeds|enters|is an input)/i);
    expect(COPY.lens.note).toBe("Agreement guards Consistent; it is not a risk-model input. Neither lane checks truth.");
  });

  it("claims no selected state: three possible states, drawn alike", () => {
    render(<UncertaintyLens />);
    const states = screen.getByRole("img", { name: STORY_LABEL }).querySelector('[data-role="states"]');
    const kinds = Array.from(states?.querySelectorAll("[data-state]") ?? []).map((el) => el.getAttribute("data-state"));
    expect(kinds).toEqual(["consistent", "uncertain", "high"]);
    expect(states?.querySelector("[data-selected], [aria-current]")).toBeNull();
    // No marker on the score scale: the drawing shows how a state is reached, not a result.
    expect(STORY_LABEL).not.toMatch(/\d/);
  });

  it("stacks the same lanes when the drawing is narrower than STACK_BELOW", () => {
    // A narrow drawing: the observer reports its width, as the browser would.
    vi.stubGlobal(
      "ResizeObserver",
      class {
        readonly report: (entries: { contentRect: { width: number } }[]) => void;
        constructor(report: (entries: { contentRect: { width: number } }[]) => void) {
          this.report = report;
        }
        observe() {
          this.report([{ contentRect: { width: STACK_BELOW - 100 } }]);
        }
        disconnect() {}
      },
    );
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    expect(drawing).toHaveAttribute("data-layout", "stacked");
    const [w, h] = (drawing.getAttribute("viewBox") ?? "").split(" ").slice(2).map(Number);
    expect(h).toBeGreaterThan(w ?? 0);
    expect(drawing.querySelectorAll("[data-lane]")).toHaveLength(2);
    expect(drawing.querySelectorAll("[data-sample]")).toHaveLength(5);
  });

  it("plays once within 1.4–1.7 seconds and never loops, also while analyzing", () => {
    expect(STORY_SECONDS).toBeGreaterThanOrEqual(1.4);
    expect(STORY_SECONDS).toBeLessThanOrEqual(1.7);
    const source = readFileSync("src/graphics/UncertaintyLens.tsx", "utf8");
    expect(source).not.toMatch(/repeat:|Infinity/);
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).not.toMatch(/infinite/);
    // Every scheduled delay plus duration ends by STORY_SECONDS (motion props).
    const ends = [...source.matchAll(/(?:draw|appear)\((\d*\.?\d+)(?:, (\d*\.?\d+))?\)/g)].map(
      (m) => Number(m[1]) + Number(m[2] ?? (m[0].startsWith("draw") ? 0.3 : 0.2)),
    );
    const settles = [...source.matchAll(/settle\((\d*\.?\d+)\)/g)].map((m) => Number(m[1]) + 0.25);
    expect(Math.max(...ends, ...settles)).toBeLessThanOrEqual(STORY_SECONDS);
    // Motion is opacity, path drawing and scale only: nothing travels.
    expect(source).not.toMatch(/initial=\{[^}]*\b[xy]:/);
    const { container } = render(<UncertaintyLens mode="analyzing" />);
    expect(container.querySelector("svg")).toHaveAttribute("data-mode", "analyzing");
  });

  it("has none of the old decoration: no lens ring, crop marks or enclosing rule", () => {
    const source = readFileSync("src/graphics/UncertaintyLens.tsx", "utf8");
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).not.toMatch(/\.lensRing|\.lensEcho|\.crop|\.bus\b|\.repeat\b|\.needle|\.markerRing/);
    expect(source).not.toMatch(/stroke-dasharray|className=\{styles\.(?:crop|bus|lensRing)\}/);
  });

  it("stays inside its plate", () => {
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).toMatch(/\.lens \{[^}]*overflow: hidden;/);
  });
});
