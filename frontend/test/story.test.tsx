// The opening illustration (D59): two lanes from one question, token risk above and the agreement
// guard below, meeting only at the state. Every drawing here is illustrative; nothing is model output.
import { render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { COPY } from "../src/copy.ts";
import { GAP, INTRO, INTRO_SECONDS, STACK_BELOW, STORY_LABEL, UncertaintyLens } from "../src/graphics/UncertaintyLens.tsx";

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

  it("keeps the agreement lane out of the risk score: nothing from it is drawn in the token lane", () => {
    render(<UncertaintyLens />);
    const drawing = screen.getByRole("img", { name: STORY_LABEL });
    const token = drawing.querySelector('[data-lane="token"]');
    expect(token?.querySelector("[data-sample], [data-group], [data-role='guard-input']")).toBeNull();
  });

  for (const layout of ["wide", "stacked"] as const) {
    describe(`connections, ${layout} (D62)`, () => {
      const drawn = () => {
        if (layout === "stacked")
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
        expect(drawing).toHaveAttribute("data-layout", layout);
        return drawing;
      };
      const d = (el: Element | null) => el?.getAttribute("d") ?? "";
      const centre = (el: Element | null) => ({ x: Number(el?.getAttribute("cx")), y: Number(el?.getAttribute("cy")) });
      const lane = (drawing: Element) => {
        const t = drawing.querySelector('[data-lane="agreement"]')?.getAttribute("transform") ?? "";
        const [x, y] = (/translate\(([-\d.]+) ([-\d.]+)\)/.exec(t) ?? []).slice(1).map(Number);
        return { x: x ?? 0, y: y ?? 0 };
      };

      it("has no standalone bracket: both meaning groups run into one guard-input junction", () => {
        const drawing = drawn();
        const agreement = drawing.querySelector('[data-lane="agreement"]');
        if (!agreement) throw new Error("no agreement lane");
        // Every path in the lane has a named role: five samples, two group links, the arrow to the
        // guard, its head and the guard itself. No unlabelled stroke remains.
        const roles = Array.from(agreement.querySelectorAll("path")).map(
          (p) => p.getAttribute("data-sample") ?? p.getAttribute("data-link") ?? p.getAttribute("data-head") ?? p.getAttribute("data-role"),
        );
        expect(roles.filter((r) => r === "a" || r === "b")).toHaveLength(5);
        expect(roles.filter((r) => !(r === "a" || r === "b")).sort()).toEqual(["group-a", "group-b", "guard", "guard-mark", "to-guard"]);
        const junction = centre(agreement.querySelector('[data-role="guard-input"]'));
        for (const id of ["a", "b"] as const) {
          const group = agreement.querySelector(`circle[data-group="${id}"]`);
          const g = centre(group);
          const r = Number(group?.getAttribute("r"));
          const path = d(agreement.querySelector(`[data-link="group-${id}"]`));
          // Starts on the group's edge, at its height, and ends at the junction.
          expect(path.startsWith(`M ${String(g.x + r)} ${String(g.y)} `)).toBe(true);
          expect(path.endsWith(`V ${String(junction.y)}`)).toBe(true);
          expect(path).toMatch(new RegExp(`Q ${String(junction.x)} `));
        }
        // Balanced: the junction sits midway between the two groups.
        const ga = centre(agreement.querySelector('circle[data-group="a"]'));
        const gb = centre(agreement.querySelector('circle[data-group="b"]'));
        expect(junction.y).toBe((ga.y + gb.y) / 2);
        // The junction's one output is the arrow to the guard, which stops GAP short of it.
        expect(d(agreement.querySelector('[data-link="to-guard"]')).startsWith(`M ${String(junction.x)} ${String(junction.y)} `)).toBe(true);
      });

      it("joins the guard and the score at one State junction whose only output is Consistent", () => {
        const drawing = drawn();
        const j = centre(drawing.querySelector('[data-role="state-junction"]'));
        const at = `${String(j.x)} ${String(j.y)}`;
        const guard = d(drawing.querySelector('path[data-link="guard"]'));
        const score = d(drawing.querySelector('path[data-link="score"]'));
        // Both inputs end exactly at the junction: neither continues past it.
        expect(guard.endsWith(layout === "wide" ? `H ${String(j.x)}` : `V ${String(j.y)}`)).toBe(true);
        expect(score.endsWith(layout === "wide" ? `V ${String(j.y)}` : `H ${String(j.x)}`)).toBe(true);
        // The guard starts on the guard's own vertex, so it is the guard's only outgoing line.
        const lanePos = lane(drawing);
        const mark = d(drawing.querySelector('[data-role="guard-mark"]'));
        const vertices = [...mark.matchAll(/([-\d.]+) ([-\d.]+)/g)].map((m) => `${String(Number(m[1]) + lanePos.x)} ${String(Number(m[2]) + lanePos.y)}`);
        expect(vertices).toContain(guard.slice(2).split(" ").slice(0, 2).join(" "));
        // Exactly one branch leaves the junction, and it is Consistent's.
        const branches = Array.from(drawing.querySelectorAll("path[data-branch]"));
        expect(branches.map((b) => b.getAttribute("data-branch")).sort()).toEqual(["consistent", "high", "uncertain"]);
        const fromJunction = branches.filter((b) => d(b).startsWith(`M ${at} `));
        expect(fromJunction.map((b) => b.getAttribute("data-branch"))).toEqual(["consistent"]);
        // The other branches leave the score's rail, upstream of the junction.
        for (const b of branches.filter((x) => x.getAttribute("data-branch") !== "consistent")) {
          const [x, y] = d(b).slice(2).split(" ").map(Number);
          if (layout === "wide") {
            expect(x).toBe(j.x);
            expect(y).toBeLessThan(j.y);
          } else {
            expect(y).toBe(j.y);
            expect(x).toBeGreaterThan(j.x);
          }
        }
      });

      it("stops every state arrow the same distance from its glyph, with no two heads overlapping", () => {
        const drawing = drawn();
        const tips = new Set<string>();
        for (const [state, glyph] of [
          ["consistent", '[data-state="consistent"]'],
          ["uncertain", '[data-state="uncertain"] circle'],
          ["high", '[data-state="high"]'],
        ] as const) {
          const head = d(drawing.querySelector(`path[data-head="${state}"]`));
          const tip = head.split(" L ")[1] ?? "";
          tips.add(tip);
          const [tx, ty] = tip.split(" ").map(Number);
          const el = drawing.querySelector(glyph);
          const g =
            state === "high"
              ? { x: Number(/^M ([-\d.]+) ([-\d.]+)/.exec(d(el))?.[1]), y: Number(/^M ([-\d.]+) ([-\d.]+)/.exec(d(el))?.[2]) + 7 }
              : centre(el);
          // The branch ends where its head's tip is, and the tip is GAP beyond the glyph's radius.
          const branch = d(drawing.querySelector(`path[data-branch="${state}"]`));
          expect(branch.endsWith(layout === "wide" ? `H ${String(tx)}` : `V ${String(ty)}`)).toBe(true);
          expect(Math.hypot((tx ?? 0) - g.x, (ty ?? 0) - g.y)).toBe(6 + GAP);
        }
        expect(tips.size).toBe(3);
        // No arrowhead sits on a junction, and the score's rail and the guard carry no head.
        const j = centre(drawing.querySelector('[data-role="state-junction"]'));
        expect(tips.has(`${String(j.x)} ${String(j.y)}`)).toBe(false);
        expect(drawing.querySelectorAll('path[data-head="state"], path[data-head="score-link"]')).toHaveLength(0);
      });

      it("ends the lane arrows GAP short of the scale and the guard", () => {
        const drawing = drawn();
        const scoreTip = (d(drawing.querySelector('[data-head="score"]')).split(" L ")[1] ?? "").split(" ").map(Number);
        const scale = d(drawing.querySelector('[data-lane="token"] path[class*="scale"]'));
        const [sx, sy] = scale.slice(2).split(" ").map(Number);
        if (layout === "wide") expect(scoreTip[0]).toBe((sx ?? 0) - GAP);
        else expect(scoreTip[1]).toBe((sy ?? 0) - GAP);
        const guardTip = (d(drawing.querySelector('[data-head="guard"]')).split(" L ")[1] ?? "").split(" ").map(Number);
        const mark = d(drawing.querySelector('[data-role="guard-mark"]'));
        const v = [...mark.matchAll(/([-\d.]+) ([-\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])] as const);
        // Wide: the left vertex; stacked: the top vertex.
        const target = layout === "wide" ? v[3] : v[0];
        if (layout === "wide") expect(guardTip[0]).toBe((target?.[0] ?? 0) - GAP);
        else expect(guardTip[1]).toBe((target?.[1] ?? 0) - GAP);
      });
    });
  }

  it("describes the same scientific distinction to assistive technology", () => {
    expect(STORY_LABEL).toMatch(/two lanes from one question/);
    expect(STORY_LABEL).toMatch(/Token risk lane: .*fitted token-only risk score/);
    expect(STORY_LABEL).toMatch(/Agreement guard lane: .*required for Consistent/);
    expect(STORY_LABEL).toMatch(/agreement is not an input to the risk model/);
    expect(STORY_LABEL).toMatch(/meet only at the state/);
    expect(STORY_LABEL).toMatch(/Neither lane checks whether an answer is true/);
    // Never as if agreement fed the fitted model.
    expect(STORY_LABEL).not.toMatch(/agreement (?:feeds|enters|is an input)/i);
    // One compact caption (D62): token signals drive the score; agreement only gates Consistent.
    expect(COPY.lens.caption).toBe("Illustration only. Token signals drive the risk score; sample agreement only gates Consistent. Neither checks truth.");
    expect(Object.keys(COPY.lens)).toEqual(["caption"]);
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

  it("plays its first-visit sequence in about 4.2 seconds, then never moves again (D60)", () => {
    expect(INTRO_SECONDS).toBeGreaterThanOrEqual(4.0);
    expect(INTRO_SECONDS).toBeLessThanOrEqual(4.4);
    // The phases start in reading order, after a short hold, with the agreement lane overlapping
    // the token lane's end.
    expect(INTRO.hold).toBeGreaterThanOrEqual(0.18);
    expect(INTRO.hold).toBeLessThanOrEqual(0.25);
    const starts = [INTRO.question, INTRO.tokenLane, INTRO.tokenSignal, INTRO.agreementLane, INTRO.groupsAndGuard, INTRO.state, INTRO.settle];
    expect([...starts].sort((x, y) => x - y)).toEqual(starts);
    expect(INTRO.agreementLane).toBeLessThan(INTRO.tokenSignal + 0.85);
    const source = readFileSync("src/graphics/UncertaintyLens.tsx", "utf8");
    expect(source).not.toMatch(/repeat:|Infinity|type: "spring"|bounce/);
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).not.toMatch(/infinite|blur|drop-shadow|glow/);
    // Every scheduled motion ends by INTRO_SECONDS: delay plus duration, defaults included.
    const defaults: Record<string, number> = { draw: 0.3, appear: 0.2, rise: 0.25, settle: 0.3, pulse: 0.6, reveal: 0.15 };
    const calls = [...source.matchAll(/\b(draw|appear|rise|settle|pulse|reveal)\((\d*\.?\d+)(?: \+ i \* (\d*\.?\d+))?(?:, (\d*\.?\d+))?\)/g)];
    expect(calls.length).toBeGreaterThan(30);
    const ends = calls.map((m) => {
      const stagger = m[3] ? Number(m[3]) * 6 : 0; // at most seven tokens or five samples
      return Number(m[2]) + stagger + Number(m[4] ?? defaults[m[1] ?? ""] ?? 0);
    });
    expect(Math.max(...ends)).toBeLessThanOrEqual(INTRO_SECONDS);
    // The token bars (CSS): last bar 1300 + 6 × 50 ms, 280ms; the surprising token's emphasis 1800ms, 260ms.
    expect(1300 + 6 * 50 + 280).toBeLessThanOrEqual(INTRO_SECONDS * 1000);
    expect(1800 + 260).toBeLessThanOrEqual(INTRO_SECONDS * 1000);
    expect(source).toMatch(/\$\{n\(1300 \+ i \* 50\)\}ms, 1800ms/);
    // The caption's reading rule settles last, ending exactly at INTRO_SECONDS.
    expect(INTRO.settle + 0.2).toBeCloseTo(INTRO_SECONDS, 5);
    // Restrained: labels rise at most 6px, marks scale from 0.96, pulses peak at 1.12.
    const lifts = [...source.matchAll(/initial: \{[^}]*\b[xy]: (\d+)/g)].map((m) => Number(m[1]));
    expect(lifts.length).toBeGreaterThan(0);
    for (const lift of lifts) expect(lift).toBeLessThanOrEqual(6);
    for (const m of source.matchAll(/scale: \[?(\d*\.\d+)/g)) expect(Number(m[1])).toBeGreaterThanOrEqual(0.96);
    expect(source).toMatch(/scale: \[0\.96, 1, 1\.12, 1\]/);
    const { container } = render(<UncertaintyLens mode="analyzing" />);
    expect(container.querySelector("svg")).toHaveAttribute("data-mode", "analyzing");
  });

  it("draws the finished frame at once unless told to play, and bars animate only while playing", () => {
    const { container, unmount } = render(<UncertaintyLens />);
    expect(container.querySelector("svg")).toHaveAttribute("data-intro", "still");
    for (const bar of container.querySelectorAll("rect[class*='token']")) expect((bar as SVGElement).style.animationDelay).toBe("");
    unmount();
    const playing = render(<UncertaintyLens intro />);
    const svg = playing.container.querySelector("svg");
    expect(svg).toHaveAttribute("data-intro", "play");
    // The accessible name is complete on the first frame.
    expect(screen.getByRole("img", { name: STORY_LABEL })).toBe(svg);
    const css = readFileSync("src/graphics/UncertaintyLens.module.css", "utf8");
    expect(css).toMatch(/\.lens\[data-intro="play"\] \.token \{[^}]*animation: grow/);
    expect(css).not.toMatch(/^\.token \{[^}]*animation/m);
  });

  it("cleans up its observer and listeners on unmount", () => {
    const disconnect = vi.fn();
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        disconnect() {
          disconnect();
        }
      },
    );
    const added = new Map<string, number>();
    const removed = new Map<string, number>();
    const add = vi.spyOn(window, "addEventListener").mockImplementation(function (this: Window, type: string) {
      added.set(type, (added.get(type) ?? 0) + 1);
    });
    const remove = vi.spyOn(window, "removeEventListener").mockImplementation(function (this: Window, type: string) {
      removed.set(type, (removed.get(type) ?? 0) + 1);
    });
    const { unmount } = render(<UncertaintyLens intro />);
    unmount();
    expect(disconnect).toHaveBeenCalledTimes(1);
    for (const [type, count] of added) expect(removed.get(type) ?? 0, type).toBeGreaterThanOrEqual(count);
    add.mockRestore();
    remove.mockRestore();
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
