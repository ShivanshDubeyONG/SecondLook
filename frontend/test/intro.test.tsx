// The Analyze sequence is decided once per mount of the figure and plays on every mount (D61,
// amending D60). These tests drive the real component and the real decision.
import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { AnalysisFigure } from "../src/components/AnalysisFigure.tsx";
import { COPY } from "../src/copy.ts";
import { STORY_LABEL } from "../src/graphics/UncertaintyLens.tsx";

const state = () => document.querySelector("figure")?.getAttribute("data-intro");

describe("Analyze sequence (D61)", () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });

  it("plays every time the figure appears", () => {
    // Load, returning to Analyze, Back/Forward, start-over and another question all remount it.
    for (let mount = 0; mount < 4; mount += 1) {
      const view = render(<AnalysisFigure mode="idle" />);
      expect(state(), `mount ${String(mount)}`).toBe("play");
      view.unmount();
    }
  });

  it("does not restart within a mount when an analysis starts", () => {
    const view = render(<AnalysisFigure mode="idle" />);
    const figure = document.querySelector("figure");
    view.rerender(<AnalysisFigure mode="analyzing" />);
    expect(document.querySelector("figure")).toBe(figure);
    expect(state()).toBe("play");
  });

  it("stores nothing", () => {
    render(<AnalysisFigure mode="idle" />).unmount();
    expect(sessionStorage.length).toBe(0);
    expect(localStorage.length).toBe(0);
  });

  it("has its accessible name and full caption from the first frame", () => {
    render(<AnalysisFigure mode="idle" />);
    expect(screen.getByRole("img", { name: STORY_LABEL })).toBeInTheDocument();
    // One caption block, exactly once, with none of the older two-line wording (D62).
    expect(document.querySelectorAll("figcaption")).toHaveLength(1);
    expect(document.querySelector("figcaption")?.textContent).toBe(COPY.lens.caption);
    expect(document.body.textContent).not.toMatch(/Illustration of what is measured|Agreement guards Consistent|Neither lane checks truth/);
    expect(document.querySelector("[aria-live]")).toBeNull();
  });
});
