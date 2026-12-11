// The four product areas: navigation, accessible structure and the exact aggregate values shown.
// The expected numbers below are written out independently, as the Phase 7C brief lists them from
// docs/FINAL_TEST_RESULTS.md (D43) and docs/COMBINER_SELECTION_RESULTS.md (D39); results.test.ts
// separately checks the generated module against the tracked reports themselves.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/App.tsx";
import { Header } from "../src/components/Header.tsx";
import { COPY } from "../src/copy.ts";
import { HOW_COPY, LAB_COPY, NAV, RESULTS_COPY } from "../src/content.ts";
import { RESULTS } from "../src/results/results.gen.ts";
import { EvaluationResults } from "../src/views/EvaluationResults.tsx";
import { FailureLab } from "../src/views/FailureLab.tsx";
import { HowItWorks } from "../src/views/HowItWorks.tsx";
import { installFakeFetch } from "./fakeFetch.ts";
import { ABOUT } from "../fake-api/about.gen.ts";

const ABOUT_LIMITATIONS = ABOUT.honesty.limitations;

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
const learnButton = () => within(nav()).getByRole("button", { name: new RegExp(`^${NAV.learn}`) });
/** Open Learn and follow one of its links. */
async function learnTo(name: string) {
  await userEvent.click(learnButton());
  await userEvent.click(within(nav()).getByRole("link", { name }));
}

describe("section navigation", () => {
  // D56: two levels. The product (Analyze, Evidence) as links; the reference pages behind Learn.
  it("offers Analyze and Evidence as the product, and How it works and the Failure lab under Learn", async () => {
    installFakeFetch("idle");
    render(<App />);
    const links = within(nav()).getAllByRole("link");
    expect(links.map((l) => l.textContent)).toEqual(["Analyze", "Evidence"]);
    expect(links.map((l) => l.getAttribute("href"))).toEqual(["#analyze", "#evidence"]);
    expect(navLink("Analyze")).toHaveAttribute("aria-current", "page");
    expect(navLink("Evidence")).not.toHaveAttribute("aria-current");
    const learn = learnButton();
    expect(learn).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(learn);
    expect(learn).toHaveAttribute("aria-expanded", "true");
    const list = within(nav()).getByRole("list", { name: NAV.learnListLabel });
    const learnLinks = within(list).getAllByRole("link");
    expect(learnLinks.map((l) => l.textContent)).toEqual(["01How it works", "02Failure lab"]);
    expect(learnLinks.map((l) => l.getAttribute("href"))).toEqual(["#how-it-works", "#failure-lab"]);
    expect(await screen.findByRole("textbox", { name: COPY.ask.label })).toBeInTheDocument();
  });

  it("closes Learn with Escape (focus back on Learn), an outside click, or leaving it", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    await userEvent.click(learnButton());
    expect(learnButton()).toHaveAttribute("aria-expanded", "true");
    await userEvent.keyboard("{Escape}");
    expect(learnButton()).toHaveAttribute("aria-expanded", "false");
    expect(learnButton()).toHaveFocus();
    await userEvent.click(learnButton());
    await userEvent.click(screen.getByRole("main"));
    expect(learnButton()).toHaveAttribute("aria-expanded", "false");
    // ArrowDown opens it and moves to the first page; Tab past the last page closes it.
    learnButton().focus();
    await userEvent.keyboard("{ArrowDown}");
    await waitFor(() => {
      expect(within(nav()).getByRole("link", { name: "How it works" })).toHaveFocus();
    });
    await userEvent.tab();
    await userEvent.tab();
    expect(learnButton()).toHaveAttribute("aria-expanded", "false");
  });

  it("marks a Learn page as current on the Learn control and in its list", async () => {
    installFakeFetch("idle");
    window.history.replaceState(null, "", "/#failure-lab");
    render(<App />);
    expect(learnButton()).toHaveAccessibleName(`${NAV.learn} · ${NAV.items["failure-lab"]}`);
    expect(learnButton()).toHaveAttribute("data-active", "true");
    await userEvent.click(learnButton());
    expect(within(nav()).getByRole("link", { name: "Failure lab" })).toHaveAttribute("aria-current", "page");
    expect(navLink("Analyze")).not.toHaveAttribute("aria-current");
  });

  it("still opens Evidence from the older #results link", () => {
    installFakeFetch("idle");
    window.history.replaceState(null, "", "/#results");
    render(<App />);
    expect(screen.getByRole("heading", { level: 2, name: RESULTS_COPY.heading })).toBeInTheDocument();
    expect(navLink("Evidence")).toHaveAttribute("aria-current", "page");
  });

  it("switches areas, moves focus to the heading and keeps the question", async () => {
    installFakeFetch("idle");
    render(<App />);
    const box = await screen.findByRole("textbox", { name: COPY.ask.label });
    await userEvent.type(box, "Which river is longest?");

    await userEvent.click(navLink("Evidence"));
    const heading = screen.getByRole("heading", { level: 2, name: RESULTS_COPY.heading });
    expect(heading).toHaveFocus();
    expect(window.location.hash).toBe("#evidence");
    expect(navLink("Evidence")).toHaveAttribute("aria-current", "page");
    expect(navLink("Analyze")).not.toHaveAttribute("aria-current");
    expect(screen.queryByRole("textbox", { name: COPY.ask.label })).toBeNull();

    await learnTo("How it works");
    expect(screen.getByRole("heading", { level: 2, name: HOW_COPY.heading })).toHaveFocus();
    expect(window.location.hash).toBe("#how-it-works");
    await learnTo("Failure lab");
    expect(screen.getByRole("heading", { level: 2, name: LAB_COPY.heading })).toHaveFocus();
    expect(learnButton()).toHaveAttribute("aria-expanded", "false");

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
    navLink("Evidence").focus();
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

  it("shows exactly two tracked report figures, selective risk then equal-mass calibration (D59)", () => {
    render(<EvaluationResults />);
    const images = screen.getAllByRole("img").filter((i) => i.tagName === "IMG");
    expect(images).toHaveLength(2);
    for (const image of images) {
      expect(image.getAttribute("alt")?.length).toBeGreaterThan(80);
      expect(image.getAttribute("src")).toMatch(/\.svg/);
      // Purpose and interpretation, not every plotted value.
      expect(image.getAttribute("alt")).not.toMatch(/\d\.\d{3}/);
    }
    expect(images.map((i) => i.closest("figure")?.getAttribute("data-figure"))).toEqual(["selective_risk", "reliability_equal_mass"]);
    // Equal-width reliability is not on the page, and the page says where it is.
    expect(document.querySelector('[data-figure="reliability_equal_width"]')).toBeNull();
    expect(document.body.innerHTML).not.toMatch(/reliability_equal_width/);
    expect(screen.getByTestId("more-diagnostics")).toHaveTextContent(
      "Additional calibration diagnostics, including equal-width bins, are documented in the final-test report.",
    );
  });

  it("gives each figure a question, a takeaway, a precise caption and a full-size link (D59)", () => {
    render(<EvaluationResults />);
    for (const [id, question] of [
      ["selective_risk", "Does abstaining help?"],
      ["reliability_equal_mass", "Is the deployed risk calibrated?"],
    ] as const) {
      const band = document.querySelector(`[data-curve="${id}"]`);
      expect(band).toBeTruthy();
      if (!(band instanceof HTMLElement)) return;
      const text = RESULTS_COPY.figures.items[id];
      expect(within(band).getByRole("heading", { level: 4 })).toHaveTextContent(question);
      expect(within(band).getByText(text?.takeaway ?? "?")).toBeInTheDocument();
      expect(band.querySelector("figcaption")).toHaveTextContent(text?.caption ?? "?");
      const link = within(band).getByRole("link", { name: `Open full-size figure: ${text?.title ?? "?"} (opens in a new tab)` });
      expect(link).toHaveAttribute("href", band.querySelector("img")?.getAttribute("src") ?? "?");
      expect(link).toHaveAttribute("target", "_blank");
      expect(link.getAttribute("rel")).toMatch(/noopener/);
    }
    // No claim of perfect calibration.
    expect(RESULTS_COPY.figures.items.reliability_equal_mass?.takeaway).not.toMatch(/perfect|perfectly|well calibrated/i);
  });

  it("reads in the D59 order: achieved, separation, token-only, abstention, calibration, details, limits", () => {
    render(<EvaluationResults />);
    const order = [
      screen.getByTestId("highlights"),
      screen.getByTestId("separation"),
      screen.getByTestId("selection"),
      document.querySelector('[data-curve="selective_risk"]'),
      document.querySelector('[data-curve="reliability_equal_mass"]'),
      screen.getByTestId("population"),
      screen.getByRole("heading", { level: 3, name: RESULTS_COPY.limits.heading }),
    ];
    for (let i = 1; i < order.length; i++) {
      expect(order[i - 1]?.compareDocumentPosition(order[i] as Node) ?? 0).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    }
    expect(screen.getByRole("heading", { level: 3, name: "Why is the deployed model token-only?" })).toBeInTheDocument();
  });

  it("keeps the equal-width evidence in the final-test report and its checked copy (D59)", async () => {
    const { readFile } = await import("node:fs/promises");
    const report = await readFile("../docs/FINAL_TEST_RESULTS.md", "utf8");
    expect(report).toMatch(/!\[Reliability diagram, equal_width bins, four methods\]\(figures\/final_test\/reliability_equal_width\.svg\)/);
    expect(report).toMatch(/ECE equal-width/);
    expect(RESULTS.sources.figures.map((f) => f.id)).toContain("reliability_equal_width");
    await expect(readFile("src/results/figures/reliability_equal_width.svg")).resolves.toBeTruthy();
  });

  it("opens with the strongest verified results, then state separation, then theory behind a closed disclosure (D58)", () => {
    render(<EvaluationResults />);
    const deployed = RESULTS.finalTest.methods.find((m) => m.deployed);
    const highlights = screen.getByTestId("highlights");
    const metric = (id: string) => highlights.querySelector(`[data-metric="${id}"] dd`)?.textContent;
    expect(metric("auroc")).toBe(deployed?.auroc?.value);
    expect(metric("auprc")).toBe(deployed?.auprc?.value);
    expect(metric("ece")).toBe(deployed?.eceEqualMass?.value);
    expect(metric("auroc")).toBe("0.8596");
    // AUPRC is shown beside the prevalence a random ranking would score.
    expect(highlights.textContent).toContain(`incorrect prevalence, ${RESULTS.finalTest.population.incorrectPrevalence?.value ?? "?"}`);
    expect(highlights.textContent).toContain("11,008 determinate answers of 11,313 analysed");
    expect(highlights.textContent).toMatch(/nothing certain about any single answer/);
    const order = ["highlights", "separation", "reading", "population"].map((id) => screen.getByTestId(id));
    for (let i = 1; i < order.length; i++) {
      expect(order[i - 1]?.compareDocumentPosition(order[i] as Node) ?? 0).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    }
    const reading = screen.getByRole("button", { name: /How to read this evidence/ });
    expect(reading).toHaveAttribute("aria-expanded", "false");
    expect(document.querySelector(".tone-accent")).toBeNull();
  });

  it("has no Sources section; the figures keep their checked provenance in the generated module (D58)", () => {
    render(<EvaluationResults />);
    expect(screen.queryByRole("heading", { name: /^Sources$/ })).toBeNull();
    expect(screen.queryByText(/SHA-256 [0-9a-f]{16}/)).toBeNull();
    expect(document.body.textContent).not.toMatch(/docs\/FINAL_TEST_RESULTS\.md/);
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

/** The text a reader sees without opening any disclosure: everything outside closed <details>. */
/** The disclosure (D56) a piece of its label or content belongs to: its trigger and its body. */
function disclosureOf(node: Element | null) {
  const root = node?.closest("[data-disclosure]");
  const trigger = root?.querySelector(":scope > button");
  const body = root?.querySelector(":scope > [id$='-body']");
  if (!root || !trigger || !body) throw new Error("not inside a disclosure");
  return { root, trigger, body };
}

function expectClosed(node: Element | null) {
  const { trigger, body } = disclosureOf(node);
  expect(trigger).toHaveAttribute("aria-expanded", "false");
  expect(body).toHaveAttribute("hidden");
}

function visibleText(root: HTMLElement): string {
  const clone = root.cloneNode(true) as HTMLElement;
  for (const details of clone.querySelectorAll("details:not([open])")) {
    for (const child of Array.from(details.children)) if (child.tagName !== "SUMMARY") child.remove();
  }
  for (const hidden of clone.querySelectorAll("[hidden]")) hidden.remove();
  return clone.textContent.replace(/\s+/g, " ");
}

describe("How it works", () => {
  it("leads with three readings, each one short sentence", () => {
    render(<HowItWorks />);
    const concepts = within(screen.getByTestId("concepts")).getAllByRole("listitem").filter((li) => li.hasAttribute("data-concept"));
    expect(concepts.map((c) => within(c).getByRole("heading", { level: 4 }).textContent)).toEqual([
      "Token confidence",
      "Repeated answers",
      "Calibrated risk",
    ]);
    expect(screen.getByText(HOW_COPY.lead)).toBeVisible();
    expect(HOW_COPY.lead).toBe("SecondLook measures how a local model produced an answer. It does not look up facts.");
    expect(screen.getByText("How expected each generated token was.")).toBeVisible();
    expect(screen.getByText("Whether five fresh attempts agree in meaning.")).toBeVisible();
    expect(screen.getByText("How often answers with similar token patterns were wrong in calibration data.")).toBeVisible();
    // Repeated answers: one note states its exact role: evidence and the Consistent guard, not
    // proof and not a fitted risk-model input. The old four-item fact list is gone.
    const samples = concepts[1];
    if (!samples) throw new Error("no repeated-answers concept");
    expect(
      within(samples).getByText(
        "Displayed as evidence and required for Consistent. Agreement neither proves truth nor enters the fitted risk model.",
      ),
    ).toBeVisible();
    expect(within(samples).queryByRole("list")).toBeNull();
  });

  it("draws the risk strip from the final-test observed errors, with every value as text", () => {
    render(<HowItWorks />);
    const risk = document.querySelector('[data-concept="risk"]');
    if (!(risk instanceof HTMLElement)) throw new Error("no risk concept");
    const legend = within(risk).getByRole("list");
    expect(within(legend).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      "Consistent — lower risk18.3%",
      "Uncertain55.6%",
      "High risk — verify90.8%",
    ]);
    expect(within(risk).getByText("Observed error on the untouched final test")).toBeInTheDocument();
  });

  it("says once that the drawings are illustrative, and names each concept drawing", () => {
    render(<HowItWorks />);
    expect(screen.getAllByText("Diagrams are illustrative, not model output.")).toHaveLength(1);
    expect(screen.queryByText(/Illustration — not model output/)).toBeNull();
    const concepts = screen.getByTestId("concepts");
    for (const id of ["tokens", "samples"]) {
      const svg = concepts.querySelector(`[data-concept="${id}"] svg`);
      expect(svg).toHaveAttribute("role", "img");
      expect(svg).toHaveAccessibleName(/^Illustration: /);
    }
  });

  it("shows the pipeline as step names, with each step's description folded", () => {
    render(<HowItWorks />);
    const steps = within(screen.getByTestId("pipeline")).getAllByRole("listitem");
    expect(steps.map((s) => s.textContent.replace(/^\d+/, ""))).toEqual([
      "Question",
      "Model answer",
      "Token signals + five samples",
      "Meaning groups",
      "Risk model",
      "Thresholds + guard",
      "State",
    ]);
    const detail = screen.getByText(HOW_COPY.pipeline.detail);
    expectClosed(detail);
    expect(disclosureOf(detail).body.textContent).toContain("Qwen2.5-1.5B-Instruct");
  });

  it("keeps three design choices, each at most two visible sentences", () => {
    render(<HowItWorks />);
    const terms = screen.getAllByRole("heading", { level: 4 }).map((h) => h.textContent);
    expect(terms).toEqual(expect.arrayContaining(["Agreement is not truth.", "Answers stay short.", "The risk model is token-only."]));
    for (const item of HOW_COPY.choices.items) expect(item.text.split(/(?<=\.)\s+/).length).toBeLessThanOrEqual(2);
    expect(screen.getByText("The current calibration covers concise factual answers—not paragraphs.")).toBeVisible();
    expect(screen.getByText("Sample-disagreement features did not improve enough under the rule fixed before testing.")).toBeVisible();
    for (const label of ["Why answers stay short", "Why token-only"]) {
      expectClosed(screen.getByText(label));
    }
  });

  it("keeps every exact definition inside the closed Technical definitions", () => {
    render(<HowItWorks />);
    const technical = screen.getByText(HOW_COPY.technical.heading);
    expectClosed(technical);
    const text = disclosureOf(technical).body.textContent;
    for (const term of ["Selected-token probability p", "Surprisal", "Entropy", "Sampled-answer disagreement", "Meaning groups", "Token-only risk model", "Calibrated risk", "States"]) {
      expect(text).toContain(term);
    }
    for (const exact of ["−ln p, in nats", "−Σ q ln q", "cross-encoder/nli-deberta-v3-small", "Platt calibrator", "L2-regularised logistic regression"]) {
      expect(text).toContain(exact);
    }
    // None of those exact formulas is in the default reading flow.
    const visible = visibleText(screen.getByRole("article"));
    for (const exact of ["−ln p", "−Σ q ln q", "nli-deberta", "Platt"]) expect(visible).not.toContain(exact);
  });

  it("shows far less prose by default than it holds", () => {
    render(<HowItWorks />);
    const article = screen.getByRole("article");
    const words = (t: string) => t.trim().split(/\s+/).length;
    // Measured on the production build (default-visible words, closed disclosures excluded): 380 for
    // D49, 199 for D51 and 186 for D52. This guard keeps the page from growing back past the D51
    // count. The jsdom count here does not strip drawing text, so it is not the reported number.
    expect(words(visibleText(article))).toBeLessThanOrEqual(199);
    expect(words(article.textContent)).toBeGreaterThan(600);
  });
});

describe("Token-only decision", () => {
  it("shows the required, training and final-test gains on one strip", () => {
    render(<EvaluationResults />);
    const strip = screen.getByTestId("selection-strip");
    const rows = Array.from(strip.querySelectorAll("[data-row]")).map((r) => [
      r.getAttribute("data-row"),
      r.querySelector("dt")?.textContent,
      r.querySelectorAll("dd")[1]?.textContent.replace(/\s+/g, " ").trim(),
    ]);
    expect(rows).toEqual([
      ["required", "Required gain", "+0.005"],
      ["training", "Training gain", "+0.00241 [+0.00110, +0.00383]"],
      ["test", "Final test — reported onlynot used to change the selected model", "+0.0030 [+0.0018, +0.0042]"],
    ]);
    const section = screen.getByTestId("selection");
    expect(
      within(section).getByText("Before testing, the combined model had to improve AUROC by at least +0.005 over token-only."),
    ).toBeVisible();
    expect(screen.getByText("Token-only", { selector: "strong" })).toBeVisible();
    expect(screen.getByText("Training gain (+0.00241) did not reach the required +0.005.")).toBeVisible();
    // The only note shown by default is the interval one; the scale note sits in Protocol detail.
    const visible = visibleText(section);
    expect(visible).toContain("Lines show 95% intervals.");
    expect(visible).not.toContain(RESULTS_COPY.selection.axisNote);
    const protocol = disclosureOf(within(section).getByText(RESULTS_COPY.selection.protocol));
    expect(protocol.body.textContent).toContain(RESULTS_COPY.selection.axisNote);
  });

  it("positions each mark on one linear scale that starts at zero", () => {
    render(<EvaluationResults />);
    const strip = screen.getByTestId("selection-strip");
    const left = (row: string, cls: RegExp) =>
      Array.from(strip.querySelectorAll(`[data-row="${row}"] span`)).find((s) => cls.test(s.className))?.getAttribute("style") ?? "";
    // 0.005 / 0.006, 0.00241 / 0.006, 0.0030 / 0.006 of the track width.
    expect(left("required", /requiredMark/)).toMatch(/left: 83\.33/);
    expect(left("training", /dDot/)).toMatch(/left: 40\.16/);
    expect(left("test", /dDot/)).toMatch(/left: 50%/);
  });

  it("keeps the full protocol, closed, and out of the default reading flow", () => {
    render(<EvaluationResults />);
    const section = screen.getByTestId("selection");
    const label = within(section).getByText(RESULTS_COPY.selection.protocol);
    expectClosed(label);
    const body = disclosureOf(label).body;
    const visible = visibleText(section);
    expect(visible).not.toContain("most_complex_method_improving_on_every_simpler_method_v1");
    expect(body.textContent).toContain("most_complex_method_improving_on_every_simpler_method_v1");
    expect(body.textContent).toContain("Log loss, combined minus token-only on training: -0.00237, so log loss was not worse.");
  });
});

describe("Failure lab", () => {
  it("is a ledger of four case studies, each with what, why, a drawing and a closed example", () => {
    render(<FailureLab />);
    const cases = within(screen.getByTestId("cases")).getAllByRole("listitem").filter((li) => li.hasAttribute("data-case"));
    expect(cases.map((c) => within(c).getByRole("heading", { level: 3 }).textContent)).toEqual([
      "Same answer. Still wrong.",
      "Right answer. High risk.",
      "One word. Several tokens.",
      "No single factual answer.",
    ]);
    for (const item of cases) {
      expect(within(item).getByText(LAB_COPY.whatLabel)).toBeVisible();
      expect(within(item).getByText(LAB_COPY.whyLabel)).toBeVisible();
      // No per-drawing caption; each drawing has its own accessible name instead.
      expect(within(item).queryByText(LAB_COPY.conceptual)).toBeNull();
      const svg = item.querySelector("svg");
      expect(svg).toHaveAttribute("role", "img");
      expect(svg).toHaveAccessibleName();
      const example = within(item).getByText(LAB_COPY.disclosure);
      expectClosed(example);
      expect(disclosureOf(example).body.querySelector("aside[data-kind]")).not.toBeNull();
    }
  });

  it("leads with the reading rule and says once that the drawings are conceptual", () => {
    render(<FailureLab />);
    expect(screen.getByText("Where SecondLook can mislead—and how to read it safely.")).toBeVisible();
    expect(
      screen.getByText(
        "Examples are labelled illustrations or development smoke checks—not final-test evidence. See Results for aggregate measurements.",
      ),
    ).toBeVisible();
    expect(screen.getAllByText("Diagrams are conceptual.")).toHaveLength(1);
    for (const [id, what, why] of [
      [
        "consistent-wrong",
        "Five samples can repeat the same wrong answer with confident tokens, making it look low-risk.",
        "Agreement measures stability, not truth.",
      ],
      [
        "right-but-uncertain",
        "A correct answer can receive high risk when its tokens are rare or unusual.",
        "Risk reflects how the model generated the answer, not whether it is true.",
      ],
      [
        "tokenization",
        "One visible word or number can split into several model tokens.",
        "Each token has its own uncertainty; answer length in tokens also affects risk.",
      ],
    ] as const) {
      const entry = document.querySelector(`[data-case="${id}"]`);
      expect(entry?.textContent).toContain(what);
      expect(entry?.textContent).toContain(why);
    }
  });

  it("orders each case as text, evidence, drawing, then the closed example (D53)", () => {
    render(<FailureLab />);
    for (const entry of document.querySelectorAll('[data-testid="cases"] > li')) {
      const children = Array.from(entry.children);
      const body = children.findIndex((c) => c.querySelector("h3"));
      const isExample = (c: Element) => c.hasAttribute("data-disclosure");
      const art = children.findIndex((c) => c.querySelector("svg") && !isExample(c));
      const example = children.findIndex(isExample);
      expect(body).toBeGreaterThan(-1);
      expect(art).toBeGreaterThan(body);
      expect(example).toBe(art + 1);
      // The drawing is never inside the closed example (the trigger's chevron is not a drawing).
      expect(children[example]?.querySelector("[id$='-body'] svg")).toBeNull();
      // What happens, Why and any evidence come before the drawing.
      expect(children[body]?.textContent).toContain(LAB_COPY.whyLabel);
    }
  });

  it("states the subjective-question scope without claiming to detect it", () => {
    render(<FailureLab />);
    const scope = document.querySelector('[data-case="no-single-answer"]');
    expect(scope?.textContent).toContain(
      "Opinions such as ‘Who is the best?’ have no single correct label, so the risk estimate is outside its measured scope.",
    );
    expect(scope?.textContent).toContain(
      "SecondLook was evaluated on concise factual questions with reference answers—not opinions or recommendations.",
    );
    expect(scope?.textContent).toContain("because SecondLook does not classify questions");
    expect(screen.getByRole("article").textContent).not.toMatch(/detects? (subjective|opinion)|out-of-scope state/i);
  });

  it("keeps the three further failure modes behind one closed disclosure, with no nested ones", () => {
    render(<FailureLab />);
    const more = screen.getByTestId("more-cases");
    expect(more).toHaveAttribute("data-disclosure");
    expectClosed(more.querySelector("button"));
    expect(within(more).getAllByRole("button", { hidden: true })[0]).toHaveAccessibleName("View Three more ways it can mislead");
    expect(more.querySelectorAll("details, [data-disclosure] [data-disclosure]")).toHaveLength(0);
    expect(Array.from(more.querySelectorAll("h3")).map((h) => h.textContent)).toEqual([
      "Meaning-group mistakes",
      "Domain shift",
      "One wrong detail",
    ]);
    expect(more.querySelectorAll("aside[data-kind]")).toHaveLength(2);
    // D53: the calibration provenance sits beside the domain-shift limitation.
    expect(more.querySelector('[data-case="domain-shift"] p')?.textContent).toBe(
      "Calibrated on TriviaQA, performance can degrade on medical, legal, niche, recent, multi-step or non-English questions; no out-of-distribution evaluation exists yet.",
    );
    expect(visibleText(screen.getByRole("article"))).not.toContain("Meaning-group mistakes");
  });

  it("labels every example, and the Denmark example as a development smoke example", () => {
    render(<FailureLab />);
    const examples = document.querySelectorAll("aside[data-kind]");
    expect(examples).toHaveLength(6);
    for (const example of examples) {
      expect([LAB_COPY.illustrative, LAB_COPY.development]).toContain(example.querySelector("p")?.textContent);
    }
    const dev = document.querySelectorAll('aside[data-kind="development"]');
    expect(dev).toHaveLength(1);
    expect(dev[0]?.textContent).toContain("Development smoke example — not part of the final-test measurement");
    expect(dev[0]?.textContent).toContain("Denmark");
    expect(screen.getByText("Final test: 227 of 1,240 determinate Consistent answers were labelled incorrect (18.3%).")).toBeVisible();
    expect(screen.getByText("Final test: 592 of 6,440 determinate High-risk answers were labelled correct (9.2%).")).toBeVisible();
  });
});

describe("Footer", () => {
  it("is a colophon with the honesty line, copyright, a subordinate version and a Limitations button (D58)", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const footer = screen.getByRole("contentinfo");
    // The footer's own honesty line, word for word, and the privacy line.
    expect(footer.querySelector("p")?.textContent).toBe("SecondLook — uncertainty signal, not truth detector.");
    expect(within(footer).getByText("Runs locally; questions never leave this computer.")).toBeInTheDocument();
    expect(within(footer).getByText("© 2026 Shivansh Dubey")).toBeInTheDocument();
    expect(within(footer).queryByText(/Built by/)).toBeNull();
    expect(await within(footer).findByText(/^Version \S+$/)).toHaveClass("mono");
    // No outbound links: no social or repository links exist to point at.
    expect(within(footer).queryAllByRole("link")).toHaveLength(0);
    // The footer never expands: no disclosure, no limitation sentence in it.
    expect(footer.querySelector("[data-disclosure]")).toBeNull();
    for (const item of ABOUT_LIMITATIONS) expect(within(footer).queryByText(item)).toBeNull();
    const trigger = within(footer).getByRole("button", { name: "Limitations · 6" });
    expect(trigger).toHaveAttribute("aria-haspopup", "dialog");
    expect(trigger).toHaveAttribute("aria-expanded", "false");
  });
});

describe("Limitations dialog (D58)", () => {
  async function openDialog() {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const trigger = await within(screen.getByRole("contentinfo")).findByRole("button", { name: "Limitations · 6" });
    await userEvent.click(trigger);
    return { trigger, dialog: screen.getByRole("dialog", { name: "Limitations" }) };
  }

  it("lists the six served sentences word for word in one numbered list, and focuses Close", async () => {
    const { trigger, dialog } = await openDialog();
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    const lists = within(dialog).getAllByRole("list");
    expect(lists).toHaveLength(1);
    const items = within(lists[0] as HTMLElement).getAllByRole("listitem");
    expect(items.map((li) => li.lastElementChild?.textContent)).toEqual([...ABOUT_LIMITATIONS]);
    expect(items.map((li) => li.firstElementChild?.textContent)).toEqual(["01", "02", "03", "04", "05", "06"]);
    expect(within(dialog).getByRole("button", { name: "Close" })).toHaveFocus();
    expect(document.body.hasAttribute("data-sheet-open")).toBe(true);
    expect(document.getElementById("root") ?? document.body.firstElementChild).toHaveProperty("inert", true);
  });

  it.each([
    ["Close", async () => userEvent.click(screen.getByRole("button", { name: "Close" }))],
    ["Escape", async () => userEvent.keyboard("{Escape}")],
    ["the backdrop", async () => userEvent.click(screen.getByTestId("limitations-backdrop"))],
  ])("closes with %s and returns focus to the trigger", async (_how, act) => {
    const { trigger } = await openDialog();
    await act();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(trigger).toHaveFocus();
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(document.body.hasAttribute("data-sheet-open")).toBe(false);
    for (const el of document.body.children) expect((el as HTMLElement).inert).toBe(false);
  });

  it("keeps Tab inside the dialog and leaves the URL alone", async () => {
    const before = window.location.href;
    const { dialog } = await openDialog();
    const close = within(dialog).getByRole("button", { name: "Close" });
    const body = screen.getByTestId("limitations-body");
    await userEvent.tab();
    expect(body).toHaveFocus();
    await userEvent.tab();
    expect(close).toHaveFocus();
    await userEvent.tab({ shift: true });
    expect(body).toHaveFocus();
    expect(window.location.href).toBe(before);
  });
});

describe("History control (D54)", () => {
  const renderHeader = (historyCount: number | null) =>
    render(
      <Header
        theme="dark"
        onTheme={() => undefined}
        historyCount={historyCount}
        historyOpen={false}
        onHistory={() => undefined}
        historyButtonRef={null}
        onStartOver={() => undefined}
        nav={null}
      />,
    );

  it.each([
    [0, "History"],
    [1, "History, 1 saved result"],
    [4, "History, 4 saved results"],
  ])("names the History button with %i saved entries, never a bare number", (count, name) => {
    renderHeader(count);
    const button = screen.getByRole("button", { name });
    // The icon is always present; a count only appears with at least one entry.
    expect(button.querySelector("svg")).not.toBeNull();
    expect(button.textContent.replace(/\s+/g, " ").trim()).toBe(count === 0 ? "History" : `History${String(count)}, ${name.slice(9)}`);
  });

  it("keeps the count as a badge on the icon on phones, including the narrowest", async () => {
    const { readFile } = await import("node:fs/promises");
    const css = await readFile("src/components/Header.module.css", "utf8");
    const phone = css.slice(css.indexOf("@media (max-width: 34rem)"));
    expect(phone).toMatch(/\.historyButton \{[^}]*position: relative;/);
    expect(phone).toMatch(/\.count \{[^}]*position: absolute;/);
    // The narrowest rule no longer hides the count.
    const narrowest = css.slice(css.indexOf("@media (max-width: 22rem)"));
    expect(narrowest).not.toMatch(/\.count \{[^}]*display: none/);
  });
});

describe("responsive structure", () => {
  it("wraps wide tables in horizontal scroll regions and lets grids collapse", async () => {
    const { readFile } = await import("node:fs/promises");
    const css = await readFile("src/views/Sections.module.css", "utf8");
    expect(css).toMatch(/\.tableWrap \{[^}]*overflow-x: auto/);
    // D59: each figure has its own band; it stacks below 64rem and is held at its natural width.
    expect(css).not.toMatch(/\.figureGrid/);
    expect(css).toMatch(/\.curve \{[^}]*grid-template-columns: minmax\(0, 1fr\)/);
    expect(css).toMatch(/\.paper \{[^}]*max-width: 47\.5rem/);
    const editorial = await readFile("src/views/Editorial.module.css", "utf8");
    expect(editorial).toMatch(/\.moreList \{[^}]*minmax\(min\(100%, 18rem\), 1fr\)/);
    expect(editorial).toMatch(/@media \(max-width: 44rem\) \{[\s\S]*\.entry \{[^}]*grid-template-columns: minmax\(0, 1fr\)/);
    expect(css).toMatch(/\.chart img \{[^}]*width: 100%;[^}]*height: auto/);
    // D53: once the pipeline wraps, no step keeps a tick that no rail connects.
    expect(editorial).toMatch(/@media \(max-width: 60rem\) \{[\s\S]*?\.stepItem::before \{\s*content: none;/);
    // D56: the colophon stacks to one column at 320; D58: the limitations sheet is one column.
    const footerCss = await readFile("src/components/Footer.module.css", "utf8");
    const sheetCss = await readFile("src/components/LimitationsDialog.module.css", "utf8");
    expect(sheetCss).toMatch(/\.list li \{[^}]*grid-template-columns: 2\.5rem minmax\(0, 1fr\);/);
    expect(footerCss).toMatch(/@media \(max-width: 22rem\) \{\s*\.grid \{\s*grid-template-columns: minmax\(0, 1fr\);/);
    // D56: no scrolling tab rail; Learn opens a full-width card on narrow screens.
    const navCss = await readFile("src/components/Nav.module.css", "utf8");
    expect(navCss).not.toMatch(/overflow-x: auto/);
    expect(navCss).toMatch(/@media \(max-width: 60rem\) \{[\s\S]*?\.panel \{[^}]*left: 0;[^}]*right: 0;/);
    expect(navCss).toMatch(/min-height: var\(--target\)/);
  });

  it("each area renders one level-2 heading inside the page's single h1", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    for (const [link, heading] of [
      ["Evidence", RESULTS_COPY.heading],
      ["How it works", HOW_COPY.heading],
      ["Failure lab", LAB_COPY.heading],
    ] as const) {
      if (link === "Evidence") await userEvent.click(navLink(link));
      else await learnTo(link);
      await waitFor(() => {
        expect(screen.getByRole("heading", { level: 2, name: heading })).toBeInTheDocument();
      });
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    }
  });
});
