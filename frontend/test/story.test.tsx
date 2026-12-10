// The opening illustration (D58): six labelled steps, one accessible description, a single short
// entrance that never loops. Every drawing here is illustrative; nothing is model output.
import { render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { STORY_LABEL, STORY_SECONDS, UncertaintyLens } from "../src/graphics/UncertaintyLens.tsx";

describe("opening illustration (D58)", () => {
  it("names the six steps in order and describes itself once", () => {
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    const labels = Array.from(drawing.querySelectorAll("text")).map((t) => t.textContent.replace(/\s+/g, " ").trim());
    expect(labels).toEqual([
      "01 question",
      "02 one answer",
      "03 token uncertainty",
      "04 five samples",
      "05 meaning groups",
      "06 risk state",
    ]);
    // Five sample paths, four into one meaning group and one alone; one hot token.
    expect(drawing.querySelectorAll("path[data-alone]")).toHaveLength(1);
    expect(drawing.querySelectorAll("rect[data-hot]")).toHaveLength(1);
  });

  it("plays once within 1.2–1.6 seconds and never loops, also while analyzing", () => {
    expect(STORY_SECONDS).toBeGreaterThanOrEqual(1.2);
    expect(STORY_SECONDS).toBeLessThanOrEqual(1.6);
    const source = readFileSync("src/graphics/UncertaintyLens.tsx", "utf8");
    expect(source).not.toMatch(/repeat:|Infinity/);
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).not.toMatch(/infinite/);
    // Every scheduled delay plus duration ends by STORY_SECONDS (motion props and CSS bars).
    const ends = [...source.matchAll(/(?:draw|appear)\((\d*\.?\d+)(?:, (\d*\.?\d+))?\)/g)].map(
      (m) => Number(m[1]) + Number(m[2] ?? (m[0].startsWith("draw") ? 0.3 : 0.2)),
    );
    expect(Math.max(...ends)).toBeLessThanOrEqual(STORY_SECONDS);
    const { container } = render(<UncertaintyLens mode="analyzing" />);
    expect(container.querySelector("svg")).toHaveAttribute("data-mode", "analyzing");
  });

  it("stays inside its plate", () => {
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).toMatch(/\.lens \{[^}]*overflow: hidden;/);
  });
});
