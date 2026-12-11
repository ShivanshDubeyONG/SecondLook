// The first-visit sequence is decided once per mount of the Analyze figure and remembered for the
// browser-tab session only (D60). These tests drive the real component and the real decision.
import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AnalysisFigure } from "../src/components/AnalysisFigure.tsx";
import { COPY } from "../src/copy.ts";
import { STORY_LABEL } from "../src/graphics/UncertaintyLens.tsx";
import { INTRO_KEY, forgetIntroForTests, hasSeenIntro } from "../src/lib/intro.ts";

const state = () => document.querySelector("figure")?.getAttribute("data-intro");

describe("first-visit sequence (D60)", () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
    forgetIntroForTests();
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("plays on the first mount of the tab, and every later mount shows the finished drawing", () => {
    const first = render(<AnalysisFigure mode="idle" />);
    expect(state()).toBe("play");
    expect(sessionStorage.getItem(INTRO_KEY)).toBe("1");
    first.unmount();
    // Returning to Analyze, Back/Forward, start-over and a new analysis all remount the figure.
    for (const mode of ["idle", "analyzing", "idle"] as const) {
      const again = render(<AnalysisFigure mode={mode} />);
      expect(state()).toBe("still");
      again.unmount();
    }
  });

  it("uses session storage only, so a new tab plays it again", () => {
    render(<AnalysisFigure mode="idle" />).unmount();
    expect(localStorage.length).toBe(0);
    expect(hasSeenIntro()).toBe(true);
    // A new browser-tab session: empty sessionStorage and a fresh page.
    sessionStorage.clear();
    forgetIntroForTests();
    render(<AnalysisFigure mode="idle" />);
    expect(state()).toBe("play");
  });

  it("has its accessible name and full caption from the first frame", () => {
    render(<AnalysisFigure mode="idle" />);
    expect(screen.getByRole("img", { name: STORY_LABEL })).toBeInTheDocument();
    expect(document.querySelector("figcaption")).toHaveTextContent(`${COPY.lens.caption}${COPY.lens.note}`);
    expect(document.querySelector("[aria-live]")).toBeNull();
  });

  it("never breaks when session storage is unavailable, and still plays at most once", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "QuotaExceededError");
    });
    const first = render(<AnalysisFigure mode="idle" />);
    expect(screen.getByRole("img", { name: STORY_LABEL })).toBeInTheDocument();
    expect(state()).toBe("play");
    first.unmount();
    render(<AnalysisFigure mode="idle" />);
    expect(state()).toBe("still");
  });

  it("never breaks when session storage cannot even be reached", () => {
    vi.stubGlobal("sessionStorage", undefined);
    render(<AnalysisFigure mode="idle" />);
    expect(screen.getByRole("img", { name: STORY_LABEL })).toBeInTheDocument();
  });
});
