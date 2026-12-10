// D56: the product hierarchy (with D57 fixes). The current-analysis ribbon on the Learn pages, returning to the
// result, the brand link that starts over, the analysis workspace drawn from the result's own
// values, and the Evidence page labelled as system-level. Every result is a synthetic fixture
// (fake-api/scenarios.ts); none of it is model output.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { findScenario } from "../fake-api/scenarios.ts";
import { App } from "../src/App.tsx";
import { COPY, answerHeadingFor } from "../src/copy.ts";
import { HOW_COPY, LAB_COPY, NAV, RESULTS_COPY } from "../src/content.ts";
import { notableTokens } from "../src/lib/evidence.ts";
import { formatNats, formatProbability, formatRisk } from "../src/lib/format.ts";
import { installFakeFetch, scenarioResult } from "./fakeFetch.ts";

let scrollTo: ReturnType<typeof vi.fn<(x?: unknown, y?: number) => void>>;
beforeEach(() => {
  window.history.replaceState(null, "", "/");
  scrollTo = vi.fn<(x?: unknown, y?: number) => void>();
  vi.spyOn(window, "scrollTo").mockImplementation(scrollTo);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.history.replaceState(null, "", "/");
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.removeAttribute("data-theme-setting");
});

const nav = () => screen.getByRole("navigation", { name: NAV.label });
const learnButton = () => within(nav()).getByRole("button", { name: new RegExp(`^${NAV.learn}`) });
async function learnTo(name: string) {
  await userEvent.click(learnButton());
  await userEvent.click(within(nav()).getByRole("link", { name }));
}
const ribbon = () => screen.queryByRole("complementary", { name: COPY.ribbon.label });
const brand = () => screen.getByRole("link", { name: COPY.brand.startOver });

async function showResult(id: string) {
  installFakeFetch(id);
  const question = findScenario(id)?.initialQuestion ?? "";
  render(<App dev={{ initialQuestion: question, autoSubmit: true }} />);
  const result = scenarioResult(id);
  const heading = await screen.findByRole("heading", { level: 2, name: answerHeadingFor(result.state.risk_state) });
  // The result arrives outside act(): the heading can be in the DOM before the effect that moves focus
  // to it has run. Wait for that documented focus move, so a test never acts before it and then loses
  // focus to it (the isolated-run failure, D57).
  await waitFor(() => {
    expect(heading).toHaveFocus();
  });
  return result;
}

describe("current-analysis ribbon", () => {
  it("is absent from the Learn pages while there is no analysis", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    await learnTo(NAV.items["how-it-works"]);
    expect(screen.getByRole("heading", { level: 2, name: HOW_COPY.heading })).toBeInTheDocument();
    expect(ribbon()).toBeNull();
    await learnTo(NAV.items["failure-lab"]);
    expect(screen.getByRole("heading", { level: 2, name: LAB_COPY.heading })).toBeInTheDocument();
    expect(ribbon()).toBeNull();
    expect(screen.queryByText(COPY.ribbon.labNote)).toBeNull();
  });

  it("shows the result's own question, answer, state and values on How it works", async () => {
    const result = await showResult("multiple-groups");
    const calls = vi.mocked(fetch).mock.calls.length;
    await learnTo(NAV.items["how-it-works"]);
    const aside = ribbon();
    expect(aside).not.toBeNull();
    const r = within(aside as HTMLElement);
    expect(r.getByText(result.question ?? "")).toBeInTheDocument();
    expect(r.getByText(result.answer?.text ?? "")).toBeInTheDocument();
    expect(r.getByText(result.state.ui_label)).toBeInTheDocument();
    // "Applied to this answer": read straight from the result, nothing estimated.
    const facts: Record<string, string> = {};
    for (const d of (aside as HTMLElement).querySelectorAll("dl > div")) {
      facts[d.querySelector("dt")?.textContent ?? ""] = d.querySelector("dd")?.textContent ?? "";
    }
    const tokens = result.answer?.tokens ?? [];
    const top = notableTokens(tokens).surprisal;
    const clusters = result.semantic?.clusters ?? [];
    expect(facts).toEqual({
      [COPY.ribbon.tokens]: String(tokens.filter((t) => !t.is_special_token).length),
      [COPY.ribbon.surprising]: `“${top?.token_text.trim() ?? ""}” · ${formatNats(top?.surprisal ?? 0)}`,
      [COPY.ribbon.groups]: String(clusters.length),
      [COPY.ribbon.agreement]: COPY.ribbon.of(Math.max(...clusters.map((c) => c.size)), result.semantic?.features.sample_count ?? 0),
      [COPY.ribbon.risk]: formatRisk(result.risk?.estimated_risk_of_incorrect_answer ?? 0),
    });
    expect(r.queryByText(COPY.ribbon.labNote)).toBeNull();
    // Visiting a Learn page makes no further request (no extra model call).
    expect(vi.mocked(fetch).mock.calls.length).toBe(calls);
  });

  it("adds only the neutral note on the Failure lab, and returns to the same result", async () => {
    const result = await showResult("high-risk");
    await learnTo(NAV.items["failure-lab"]);
    const aside = ribbon() as HTMLElement;
    expect(within(aside).getByText(COPY.ribbon.labNote)).toBeInTheDocument();
    expect(aside.querySelector("dl")).toBeNull();
    await userEvent.click(within(aside).getByRole("link", { name: COPY.ribbon.returnAction }));
    expect(window.location.hash).toBe("#analyze");
    const heading = await screen.findByRole("heading", { level: 2, name: answerHeadingFor(result.state.risk_state) });
    expect(heading).toBeInTheDocument();
    expect(screen.getAllByText(result.answer?.text ?? "", { selector: "p" }).length).toBeGreaterThan(0);
    expect(ribbon()).toBeNull();
  });

  it("keeps the analysis across Evidence and Back", async () => {
    const result = await showResult("uncertain");
    await userEvent.click(within(nav()).getByRole("link", { name: NAV.items.results }));
    expect(window.location.hash).toBe("#evidence");
    // Back, as jsdom can model it (the browser's own Back is covered in e2e/hierarchy.spec.ts).
    window.history.replaceState(null, "", "/#analyze");
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: answerHeadingFor(result.state.risk_state) })).toBeInTheDocument();
    });
  });
});

describe("brand link starts over (D56)", () => {
  it("is named for what it does", () => {
    installFakeFetch("idle");
    render(<App />);
    expect(brand()).toHaveAttribute("href", "#analyze");
    expect(brand()).toHaveAccessibleName("SecondLook — start over");
  });

  it("clears the result and the question, keeps History and the theme, and focuses the question", async () => {
    await showResult("consistent");
    const historyName = screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) }).getAttribute("aria-label");
    const theme = document.documentElement.getAttribute("data-theme");
    const fetches = vi.mocked(fetch).mock.calls.length;
    // From another page, with a disclosure open.
    await learnTo(NAV.items["failure-lab"]);
    await userEvent.click(screen.getByRole("button", { name: "View Three more ways it can mislead" }));
    await userEvent.click(brand());

    expect(window.location.hash).toBe("#analyze");
    const box = await screen.findByRole("textbox", { name: COPY.ask.label });
    expect(box).toHaveValue("");
    expect(screen.queryByRole("heading", { level: 2, name: /answer/i })).toBeNull();
    await waitFor(() => {
      expect(box).toHaveFocus();
    });
    expect(scrollTo).toHaveBeenCalledWith(0, 0);
    expect(screen.getByText(COPY.brand.announce)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) }).getAttribute("aria-label")).toBe(historyName);
    expect(document.documentElement.getAttribute("data-theme")).toBe(theme);
    expect(screen.getByText(COPY.readiness.ready)).toBeInTheDocument();
    // No reload and no request: readiness and the models stay as they were.
    expect(vi.mocked(fetch).mock.calls.length).toBe(fetches);
    // Every disclosure is closed again.
    for (const trigger of document.querySelectorAll("[aria-expanded]")) expect(trigger).toHaveAttribute("aria-expanded", "false");
  });

  it("clears an error and closes History", async () => {
    installFakeFetch("busy");
    render(<App dev={{ initialQuestion: "Which river is longest?", autoSubmit: true }} />);
    await screen.findByRole("alert");
    await userEvent.click(screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) }));
    await userEvent.click(brand());
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) })).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toHaveValue("");
  });

  it("keeps the browser's own behaviour for a modified click", async () => {
    await showResult("consistent");
    const link = brand();
    const event = new MouseEvent("click", { bubbles: true, cancelable: true, ctrlKey: true });
    link.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
  });
});

describe("analysis workspace uses the result's own values", () => {
  it("draws one token per generated token, named with its exact values", async () => {
    const result = await showResult("multiple-groups");
    const tokens = result.answer?.tokens ?? [];
    const list = screen.getByRole("list", { name: COPY.marks.tokensLabel });
    const bars = within(list).getAllByRole("button");
    expect(bars).toHaveLength(tokens.length);
    const first = tokens[0];
    expect(bars[0]).toHaveAccessibleName(
      COPY.workspace.tokenName({
        index: 1,
        count: tokens.length,
        text: first?.is_special_token ? COPY.marks.endOfAnswer : (first?.token_text ?? ""),
        surprisal: formatNats(first?.surprisal ?? 0),
        probability: formatProbability(first?.selected_probability ?? 0),
        entropy: formatNats(first?.entropy ?? 0),
      }),
    );
    // One tab stop; arrows move between tokens.
    expect(bars.filter((b) => b.tabIndex === 0)).toHaveLength(1);
    bars[0]?.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(bars[1]).toHaveFocus();
    expect(bars[1]).toHaveAttribute("aria-pressed", "true");
    // No correctness wording on the token chart.
    const tile = list.closest("section") as HTMLElement;
    expect(tile.textContent).not.toMatch(/\b(wrong|incorrect|error|hallucinat)/i);
  });

  it("names the constellation from the real meaning groups and the risk scale from the real z", async () => {
    const result = await showResult("multiple-groups");
    const clusters = result.semantic?.clusters ?? [];
    const total = result.semantic?.features.sample_count ?? 0;
    expect(screen.getByRole("img", { name: COPY.workspace.constellationName(clusters.length, total) })).toBeInTheDocument();
    const z = result.risk?.z ?? 0;
    const zText = z < 0 ? `−${Math.abs(z).toFixed(2)}` : z.toFixed(2);
    expect(screen.getByRole("img", { name: COPY.workspace.riskScaleName(zText, result.state.ui_label) })).toBeInTheDocument();
    expect(screen.getByText(COPY.workspace.groupLevel)).toBeInTheDocument();
    expect(screen.getByText(COPY.workspace.scoreSource)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: COPY.workspace.toTechnical })).toBeInTheDocument();
  });
});

describe("samples caution (D57)", () => {
  it("shows the full raw-generation warning once, beside Five sampled answers, and a short reading note on the paths", async () => {
    await showResult("multiple-groups");
    const warning = screen.getAllByText(COPY.result.details.samplesDisclaimer);
    expect(warning).toHaveLength(1);
    expect(screen.getByText(COPY.workspace.pathsNote)).toBeInTheDocument();
    // The warning is the standing note of the Five sampled answers section, visible while it is closed.
    const trigger = screen.getByRole("button", { name: `${COPY.disclosure.view} ${COPY.result.details.samples.toLowerCase()}` });
    expect(trigger.closest("section, div")?.parentElement?.textContent).toContain(COPY.result.details.samplesDisclaimer);
  });
});

describe("Evidence page", () => {
  it("says at the top that it is system evidence, not an analysis of the current question", () => {
    installFakeFetch("idle");
    window.history.replaceState(null, "", "/#evidence");
    render(<App />);
    const heading = screen.getByRole("heading", { level: 2, name: RESULTS_COPY.heading });
    const header = heading.closest("header") as HTMLElement;
    expect(header.textContent).toContain("System evidence");
    expect(header.textContent).toContain("Not an analysis of your current question.");
    // The label precedes the heading.
    const scope = within(header).getByText("Not an analysis of your current question.");
    expect(scope.compareDocumentPosition(heading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});
