// The four product areas: navigation, accessible structure and the exact aggregate values shown.
// The expected numbers below are written out independently, as the Phase 7C brief lists them from
// docs/FINAL_TEST_RESULTS.md (D43) and docs/COMBINER_SELECTION_RESULTS.md (D39); results.test.ts
// separately checks the generated module against the tracked reports themselves.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/App.tsx";
import { COPY } from "../src/copy.ts";
import { HOW_COPY, LAB_COPY, NAV, RESULTS_COPY } from "../src/content.ts";
import { EvaluationResults } from "../src/views/EvaluationResults.tsx";
import { FailureLab } from "../src/views/FailureLab.tsx";
import { HowItWorks } from "../src/views/HowItWorks.tsx";
import { installFakeFetch } from "./fakeFetch.ts";

beforeEach(() => {
  window.history.replaceState(null, "", "/");
  vi.spyOn(window, "scrollTo").mockImplementation(() => undefined);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.history.replaceState(null, "", "/");
});

const nav = () => screen.getByRole("navigation", { name: NAV.label });
const navLink = (name: string) => within(nav()).getByRole("link", { name });

describe("section navigation", () => {
  it("offers the four areas, with Analyze current on first load", async () => {
    installFakeFetch("idle");
    render(<App />);
    const links = within(nav()).getAllByRole("link");
    expect(links.map((l) => l.textContent)).toEqual(["Analyze", "Results", "How it works", "Failure lab"]);
    expect(links.map((l) => l.getAttribute("href"))).toEqual(["#analyze", "#results", "#how-it-works", "#failure-lab"]);
    expect(navLink("Analyze")).toHaveAttribute("aria-current", "page");
    expect(navLink("Results")).not.toHaveAttribute("aria-current");
    expect(await screen.findByRole("textbox", { name: COPY.ask.label })).toBeInTheDocument();
  });

  it("switches areas, moves focus to the heading and keeps the question", async () => {
    installFakeFetch("idle");
    render(<App />);
    const box = await screen.findByRole("textbox", { name: COPY.ask.label });
    await userEvent.type(box, "Which river is longest?");

    await userEvent.click(navLink("Results"));
    const heading = screen.getByRole("heading", { level: 2, name: RESULTS_COPY.heading });
    expect(heading).toHaveFocus();
    expect(window.location.hash).toBe("#results");
    expect(navLink("Results")).toHaveAttribute("aria-current", "page");
    expect(navLink("Analyze")).not.toHaveAttribute("aria-current");
    expect(screen.queryByRole("textbox", { name: COPY.ask.label })).toBeNull();

    await userEvent.click(navLink("How it works"));
    expect(screen.getByRole("heading", { level: 2, name: HOW_COPY.heading })).toHaveFocus();
    await userEvent.click(navLink("Failure lab"));
    expect(screen.getByRole("heading", { level: 2, name: LAB_COPY.heading })).toHaveFocus();

    await userEvent.click(navLink("Analyze"));
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toHaveValue("Which river is longest?");
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toHaveFocus();
  });

  it("opens the area named in the URL and follows Back/Forward", async () => {
    installFakeFetch("idle");
    window.history.replaceState(null, "", "/#failure-lab");
    render(<App />);
    expect(screen.getByRole("heading", { level: 2, name: LAB_COPY.heading })).toBeInTheDocument();
    window.history.replaceState(null, "", "/#how-it-works");
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    expect(await screen.findByRole("heading", { level: 2, name: HOW_COPY.heading })).toBeInTheDocument();
    // An unknown fragment (the skip link's #main) keeps the current area.
    window.history.replaceState(null, "", "/#main");
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    expect(screen.getByRole("heading", { level: 2, name: HOW_COPY.heading })).toBeInTheDocument();
  });

  it("is reachable and operable by keyboard alone", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    navLink("Results").focus();
    await userEvent.keyboard("{Enter}");
    expect(screen.getByRole("heading", { level: 2, name: RESULTS_COPY.heading })).toHaveFocus();
  });

  it("keeps History available from every area, and a replay returns to Analyze", async () => {
    installFakeFetch("idle");
    window.history.replaceState(null, "", "/#results");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    await userEvent.click(screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) }));
    const dialog = await screen.findByRole("dialog");
    const open = (await within(dialog).findAllByRole("button", { name: /^Open saved result/ }))[0];
    if (!open) throw new Error("no saved result to open");
    await userEvent.click(open);
    expect(await screen.findByText(COPY.replay.label)).toBeInTheDocument();
    expect(navLink("Analyze")).toHaveAttribute("aria-current", "page");
    expect(window.location.hash).toBe("#analyze");
  });
});

/** The text of the table row whose header cell starts with `label`. */
function row(table: HTMLElement, label: string): string {
  const header = within(table)
    .getAllByRole("rowheader")
    .find((h) => h.textContent.startsWith(label));
  if (!header) throw new Error(`no row ${label}`);
  return (header.closest("tr")?.textContent ?? "").replace(/\s+/g, " ");
}

function cells(table: HTMLElement, label: string): string[] {
  const header = within(table)
    .getAllByRole("rowheader")
    .find((h) => h.textContent.startsWith(label));
  const tr = header?.closest("tr");
  if (!tr) throw new Error(`no row ${label}`);
  return Array.from(tr.querySelectorAll("th, td")).map((c) => c.textContent.replace(/\s+/g, " ").trim());
}

describe("Results", () => {
  it("shows the final-test population exactly", () => {
    render(<EvaluationResults />);
    const population = screen.getByTestId("population");
    const pairs = Array.from(population.querySelectorAll("div")).map((d) => [
      d.querySelector("dt")?.textContent,
      d.querySelector("dd")?.textContent.replace(/\s+/g, " ").trim(),
    ]);
    expect(pairs).toEqual([
      ["Records", "11,313"],
      ["Complete analyses", "11,313"],
      ["Can't tell", "0"],
      ["Determinate", "11,008"],
      ["Labelled correct", "3,084"],
      ["Ambiguous", "305"],
      ["Labelled incorrect", "7,924"],
      ["Incorrect prevalence", "0.7198 [0.7116, 0.7279]"],
    ]);
  });

  it("shows the deployed token-only metrics with their recorded intervals", () => {
    render(<EvaluationResults />);
    const metrics = screen.getByTestId("deployed-metrics");
    const values = Array.from(metrics.querySelectorAll(":scope > div")).map((d) => [
      d.querySelector("dt")?.textContent,
      d.querySelectorAll("dd")[0]?.textContent.replace(/\s+/g, " ").trim(),
    ]);
    expect(values).toEqual([
      ["AUROC", "0.8596 [0.8525, 0.8668]"],
      ["AUPRC", "0.9386 [0.9342, 0.9428]"],
      ["Brier score", "0.1320 [0.1282, 0.1355]"],
      ["Log loss", "0.4087 [0.3985, 0.4187]"],
      ["ECE, equal-mass bins", "0.0158 [0.0121, 0.0235]"],
    ]);
  });

  it("shows state performance with exact denominators and promise outcomes", () => {
    render(<EvaluationResults />);
    const table = screen.getByTestId("state-table");
    expect(cells(table, "Consistent — lower risk").slice(1)).toEqual([
      "1,249",
      "1,013",
      "227",
      "9",
      "1,240",
      "0.1831",
      "[0.1619, 0.2057]",
      "One-sided upper bound 0.2057 ≤ 0.25: metCalibration-partition bound: 0.2407",
    ]);
    expect(cells(table, "Uncertain").slice(1)).toEqual(["3,414", "1,479", "1,849", "86", "3,328", "0.5556", "[0.5385, 0.5726]", "No promise"]);
    expect(cells(table, "High risk — verify").slice(1)).toEqual([
      "6,650",
      "592",
      "5,848",
      "210",
      "6,440",
      "0.9081",
      "[0.9008, 0.9150]",
      "One-sided lower bound 0.9008 ≥ 0.90: met narrowlyCalibration-partition bound: 0.9031",
    ]);
    expect(cells(table, "Can't tell").slice(1)).toEqual(["0", "0", "0", "0", "0", "n/a", "n/a", "None in this final-test run"]);
    expect(screen.getByText(/227 of 1,240 determinate Consistent answers were labelled incorrect/)).toBeInTheDocument();
  });

  it("compares the five methods, marking token-only as deployed", () => {
    render(<EvaluationResults />);
    const table = screen.getByTestId("method-table");
    const auroc = (label: string) => cells(table, label)[3];
    expect(auroc("Single-feature baseline")).toBe("0.8403 [0.8325, 0.8482]");
    expect(auroc("Semantic-only")).toBe("0.7856 [0.7770, 0.7940]");
    expect(auroc("Token-only (deployed)")).toBe("0.8596 [0.8525, 0.8668]");
    expect(auroc("Combined")).toBe("0.8626 [0.8554, 0.8698]");
    expect(auroc("Minimum-probability diagnostic")).toBe("0.8396 [0.8317, 0.8474]");
    expect(cells(table, "Minimum-probability diagnostic").slice(5)).toEqual(["n/a", "n/a", "n/a"]);
    expect(cells(table, "Token-only (deployed)")[2]).toBe("0.8513");
    expect(cells(table, "Combined")[2]).toBe("0.8537");
    const deployed = within(table).getAllByRole("row").filter((r) => r.hasAttribute("data-deployed"));
    expect(deployed.map((r) => r.getAttribute("data-method"))).toEqual(["token_only"]);
    expect(row(table, "Token-only")).toContain("Selected on training");
  });

  it("explains the token-only selection accurately", () => {
    render(<EvaluationResults />);
    const text = screen.getByTestId("selection").textContent.replace(/\s+/g, " ");
    expect(text).toContain("on the training partition only, before calibration and before the final test");
    expect(text).toContain("most_complex_method_improving_on_every_simpler_method_v1");
    expect(text).toContain("combined improved AUROC over token-only by only +0.00241 (95% interval [+0.00110, +0.00383]), below the required 0.005");
    expect(text).toContain("Token-only was selected");
    expect(text).toContain("combined was 0.0030 above token-only in AUROC ([0.0018, 0.0042])");
    expect(text).toContain("the deployed method was not changed after the final-test results were seen");
    expect(text).toContain("remain inspectable evidence");
    expect(text).toContain("agreement gates the Consistent state");
    expect(text).toContain("Semantic features are not inputs to the deployed token-only risk model");
  });

  it("states how to read the results", () => {
    render(<EvaluationResults />);
    for (const phrase of [
      /aggregate results on held-out questions/,
      /say nothing certain about any individual answer/,
      /Incorrect is the positive class/,
      /Ambiguous answers are counted but excluded from the binary metrics/,
      /Intervals and sample counts matter/,
      /2,000 resamples/,
    ]) {
      expect(screen.getByText(phrase)).toBeInTheDocument();
    }
  });

  it("shows the three tracked figures with text alternatives", () => {
    render(<EvaluationResults />);
    const images = screen.getAllByRole("img").filter((i) => i.tagName === "IMG");
    expect(images).toHaveLength(3);
    for (const image of images) {
      expect(image.getAttribute("alt")?.length).toBeGreaterThan(40);
      expect(image.getAttribute("src")).toMatch(/\.svg/);
    }
    expect(images.map((i) => i.closest("figure")?.getAttribute("data-figure"))).toEqual([
      "selective_risk",
      "reliability_equal_mass",
      "reliability_equal_width",
    ]);
  });

  it("has one area heading and labelled sections, tables and scroll regions", () => {
    render(<EvaluationResults />);
    expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(1);
    expect(screen.getAllByRole("heading", { level: 3 }).length).toBeGreaterThanOrEqual(8);
    for (const table of screen.getAllByRole("table")) expect(table.querySelector("caption")?.textContent).toBeTruthy();
    const regions = screen.getAllByRole("region");
    expect(regions.filter((r) => r.firstElementChild?.tagName === "TABLE")).toHaveLength(2);
    for (const region of regions) {
      expect(region).toHaveAccessibleName();
      if (region.firstElementChild?.tagName === "TABLE") expect(region).toHaveAttribute("tabindex", "0");
    }
  });
});

describe("How it works", () => {
  it("explains the pipeline in order, with technical definitions closed", () => {
    render(<HowItWorks />);
    const steps = within(screen.getByRole("list")).getAllByRole("listitem");
    // Each step name carries a decorative, aria-hidden step number before it.
    expect(steps.map((s) => s.querySelector("p")?.textContent.replace(/^\d+/, ""))).toEqual([
      "Question",
      "Concise answer",
      "Token uncertainty and five samples",
      "Meaning groups",
      "Frozen risk model",
      "Agreement guard and thresholds",
      "State",
    ]);
    for (const term of [
      "Selected-token probability",
      "Surprisal",
      "Entropy",
      "Sampled-answer disagreement",
      "Calibrated risk",
      "Why token-only",
      "Agreement is not truth",
      "Why answers are short",
    ]) {
      expect(screen.getAllByText(term).length).toBeGreaterThan(0);
    }
    expect(screen.getByText(/Paragraph answers are not supported by the current calibration/)).toBeVisible();
    const details = screen.getByText(HOW_COPY.technical.heading).closest("details");
    expect(details).not.toHaveAttribute("open");
  });
});

describe("Failure lab", () => {
  it("lists the six failure modes, each example labelled", () => {
    render(<FailureLab />);
    const titles = screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent.replace(/^\d+/, ""));
    expect(titles).toEqual([
      "Confidently wrong but consistent",
      "Correct but uncertain",
      "Tokenization artifacts",
      "Meaning-group mistakes",
      "Domain shift",
      "One wrong detail in an otherwise consistent answer",
    ]);
    const examples = document.querySelectorAll("aside[data-kind]");
    expect(examples.length).toBeGreaterThan(0);
    for (const example of examples) {
      const label = example.querySelector("p")?.textContent;
      expect([LAB_COPY.illustrative, LAB_COPY.development]).toContain(label);
    }
  });

  it("labels the Denmark example as a development smoke example, not evaluation evidence", () => {
    render(<FailureLab />);
    const dev = document.querySelector('aside[data-kind="development"]');
    expect(dev?.textContent).toContain("Development smoke example — not part of the final-test measurement");
    expect(dev?.textContent).toContain("Denmark");
    expect(document.querySelectorAll('aside[data-kind="development"]')).toHaveLength(1);
    expect(screen.getByText(/None is a final-test record and none is evaluation evidence/)).toBeInTheDocument();
    expect(screen.getByText(/227 of 1,240 determinate Consistent answers were labelled incorrect/)).toBeInTheDocument();
    expect(screen.getByText(/592 of 6,440 determinate High risk answers were labelled correct/)).toBeInTheDocument();
  });
});

describe("responsive structure", () => {
  it("wraps wide tables in horizontal scroll regions and lets grids collapse", async () => {
    const { readFile } = await import("node:fs/promises");
    const css = await readFile("src/views/Sections.module.css", "utf8");
    expect(css).toMatch(/\.tableWrap \{[^}]*overflow-x: auto/);
    expect(css).toMatch(/\.figureGrid \{[^}]*minmax\(min\(100%, 30rem\), 1fr\)/);
    expect(css).toMatch(/\.cases \{[^}]*minmax\(min\(100%, 26rem\), 1fr\)/);
    expect(css).toMatch(/\.chart img \{[^}]*width: 100%;[^}]*height: auto/);
    const navCss = await readFile("src/components/Nav.module.css", "utf8");
    expect(navCss).toMatch(/\.nav \{[^}]*overflow-x: auto/);
    expect(navCss).toMatch(/min-height: var\(--target\)/);
  });

  it("each area renders one level-2 heading inside the page's single h1", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    for (const [link, heading] of [
      ["Results", RESULTS_COPY.heading],
      ["How it works", HOW_COPY.heading],
      ["Failure lab", LAB_COPY.heading],
    ] as const) {
      await userEvent.click(navLink(link));
      await waitFor(() => {
        expect(screen.getByRole("heading", { level: 2, name: heading })).toBeInTheDocument();
      });
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    }
  });
});
