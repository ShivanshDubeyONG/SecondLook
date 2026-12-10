// The whole page against the fake API through the real fetch path. Every result is a synthetic
// fixture (fake-api/scenarios.ts); none of it is model output.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ABOUT } from "../fake-api/about.gen.ts";
import { findScenario } from "../fake-api/scenarios.ts";
import { App } from "../src/App.tsx";
import { COPY, answerHeadingFor } from "../src/copy.ts";
import { formatProbability, formatRisk } from "../src/lib/format.ts";
import { THEME_KEY } from "../src/lib/theme.ts";
import { installFakeFetch, scenarioResult } from "./fakeFetch.ts";

afterEach(() => {
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.removeAttribute("data-theme-setting");
});

/** Render the page and submit the scenario's question automatically once ready. */
async function showResult(id: string) {
  installFakeFetch(id);
  const question = findScenario(id)?.initialQuestion ?? "";
  render(<App dev={{ initialQuestion: question, autoSubmit: true }} />);
  const result = scenarioResult(id);
  const heading = await screen.findByRole("heading", { level: 2, name: answerHeadingFor(result.state.risk_state) });
  return { heading, result };
}

/** Open a folded evidence section under the summary. */
async function openFold(heading: string) {
  await userEvent.click(screen.getByRole("button", { name: `${COPY.disclosure.view} ${heading.toLowerCase()}` }));
}
const openTokens = () => openFold(COPY.result.details.tokens);
const openSamples = () => openFold(COPY.result.details.samples);
const riskLine = new RegExp(`^${ABOUT.honesty.risk_label}:`);

const servedState = (riskState: string) => {
  const state = ABOUT.states.find((s) => s.risk_state === riskState);
  if (!state) throw new Error(`about serves no ${riskState}`);
  return state;
};

describe("initial screen", () => {
  it("shows landmarks, the served tagline, readiness and the question field", async () => {
    installFakeFetch("idle");
    render(<App />);
    expect(screen.getByRole("link", { name: COPY.skipLink })).toHaveAttribute("href", "#main");
    expect(screen.getByRole("main")).toBeInTheDocument();
    expect(screen.getByRole("contentinfo")).toBeInTheDocument();
    expect(screen.getAllByRole("status").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("heading", { level: 1, name: COPY.product })).toBeInTheDocument();
    expect(await screen.findByText(ABOUT.honesty.tagline)).toBeInTheDocument();
    expect(await screen.findByText(COPY.readiness.ready)).toBeInTheDocument();
    expect(screen.getByText(COPY.how.toggle)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: new RegExp(`^${COPY.history.button}`) })).toBeEnabled();
    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: COPY.ask.save })).toBeEnabled();
    });
    expect(screen.getByRole("checkbox", { name: COPY.ask.save })).not.toBeChecked();
    expect(screen.getByText(COPY.ask.scope)).toBeInTheDocument();
    expect(within(screen.getByRole("contentinfo")).getByText(COPY.footer.local)).toBeInTheDocument();
    expect(screen.getByText(COPY.ask.saveNotice)).toBeInTheDocument();
  });

  it("disables Analyze for an empty question without an error", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
    });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("blocks analysis with the served message while models load", async () => {
    installFakeFetch("loading");
    render(<App />);
    const ready = findScenario("loading")?.ready;
    expect(await screen.findByText(ready?.message ?? "")).toBeInTheDocument();
    await userEvent.type(screen.getByRole("textbox", { name: COPY.ask.label }), "A question?");
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
  });

  it("shows the served reason when models are unavailable", async () => {
    installFakeFetch("unavailable");
    render(<App />);
    expect(await screen.findByText(findScenario("unavailable")?.ready.message ?? "")).toBeInTheDocument();
  });
});

describe("readiness without a persistent indicator (D58)", () => {
  it("shows no readiness text once the models are ready, and says so to screen readers", async () => {
    installFakeFetch("idle");
    render(<App />);
    const region = screen.getByTestId("readiness");
    await waitFor(() => {
      expect(region).toHaveAttribute("data-readiness", "ready");
    });
    expect(region).toHaveAttribute("role", "status");
    expect(region).toHaveAttribute("aria-live", "polite");
    expect(region).toHaveClass("sr-only");
    expect(region).toHaveTextContent(COPY.readiness.ready);
    // Nothing visible names readiness: no pill in the masthead, no line under the form.
    const banner = screen.getByRole("banner");
    expect(within(banner).queryByText(/ready|models/i)).toBeNull();
    expect(screen.queryByText(/^Models:/)).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps Analyze unavailable and explains it inline while models load", async () => {
    installFakeFetch("loading");
    render(<App />);
    const served = findScenario("loading")?.ready.message ?? "";
    expect(await screen.findByText(served)).toBeInTheDocument();
    expect(screen.getByTestId("readiness")).toHaveTextContent(COPY.readiness.loading);
    await userEvent.type(screen.getByRole("textbox", { name: COPY.ask.label }), "A question?");
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toHaveAccessibleDescription(new RegExp(served.slice(0, 20)));
    expect(within(screen.getByRole("banner")).queryByText(/loading/i)).toBeNull();
  });

  it("shows a model-load failure as an alert with what to do", async () => {
    installFakeFetch("unavailable");
    render(<App />);
    const served = findScenario("unavailable")?.ready.message ?? "";
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(served);
    expect(alert).toHaveTextContent(COPY.readiness.unavailableHint);
    // The failure is announced once, by the alert; the status region stays empty.
    expect(screen.getByTestId("readiness")).toHaveTextContent("");
    await userEvent.type(screen.getByRole("textbox", { name: COPY.ask.label }), "A question?");
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
  });

  it("explains an unreachable server", async () => {
    installFakeFetch("unreachable");
    render(<App />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(COPY.errors.unreachable);
  });

  it("shows a code-point counter only near the limit", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const field = screen.getByRole("textbox", { name: COPY.ask.label });
    const max = ABOUT.max_question_length;
    const near = Math.ceil(max * 0.8);
    await userEvent.click(field);
    await userEvent.paste("🐋".repeat(near - 1));
    expect(screen.queryByText(COPY.ask.counter(near - 1, max))).toBeNull();
    await userEvent.paste("🐋");
    expect(screen.getByText(COPY.ask.counter(near, max))).toBeInTheDocument();
  });

  it("replaces pasted line breaks and tabs with spaces and says so", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const field = screen.getByRole("textbox", { name: COPY.ask.label });
    await userEvent.click(field);
    await userEvent.paste("Which\nbell\trings?");
    expect(field).toHaveValue("Which bell rings?");
    expect(screen.getByText(COPY.ask.pasteNote)).toBeInTheDocument();
  });

  it("shows an inline error for control characters", async () => {
    installFakeFetch("invalid-question");
    const question = findScenario("invalid-question")?.initialQuestion ?? "";
    render(<App dev={{ initialQuestion: question }} />);
    await screen.findByText(COPY.readiness.ready);
    expect(screen.getByRole("alert")).toHaveTextContent(COPY.ask.invalidCharacters);
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
  });

  it("submits with Enter and shows the analyzing state without fake progress", async () => {
    installFakeFetch("consistent", { holdAnalyze: true });
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    await waitFor(() => {
      expect(screen.getByRole("textbox", { name: COPY.ask.label })).toBeEnabled();
    });
    await userEvent.type(screen.getByRole("textbox", { name: COPY.ask.label }), "A question?{Enter}");
    expect(await screen.findByRole("heading", { level: 2, name: COPY.analyzing.heading })).toBeInTheDocument();
    expect(screen.getByText(COPY.analyzing.line)).toBeInTheDocument();
    expect(screen.getByText(/^\d+ s$/)).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toBeDisabled();
    expect(screen.getByRole("textbox", { name: COPY.ask.label })).toHaveValue("A question?");
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeDisabled();
    expect(screen.queryByRole("progressbar")).toBeNull();
    expect(screen.queryByText(/\d+\s?%/)).toBeNull();
    // D49: the steps are listed statically, in order; none is marked as the current one.
    const steps = within(screen.getByRole("region", { name: COPY.analyzing.heading })).getAllByRole("listitem");
    expect(steps.map((s) => s.textContent.replace(/^\d+/, ""))).toEqual([...COPY.analyzing.stages]);
    for (const step of steps) expect(step).not.toHaveAttribute("aria-current");
    expect(screen.getByText(COPY.analyzing.stagesNote)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /cancel/i })).toBeNull();
  });

  it("offers exactly one question field with the placeholder, and keeps help folded", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const fields = screen.getAllByRole("textbox");
    expect(fields).toHaveLength(1);
    expect(fields[0]).toHaveAttribute("placeholder", COPY.ask.placeholder);
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeInTheDocument();
    const help = screen.getByRole("button", { name: `${COPY.disclosure.view} ${COPY.how.toggle}` });
    expect(help).toHaveAttribute("aria-expanded", "false");
  });

  it("announces a busy server once with the served message", async () => {
    installFakeFetch("busy");
    const question = findScenario("busy")?.initialQuestion ?? "";
    render(<App dev={{ initialQuestion: question, autoSubmit: true }} />);
    const scenario = findScenario("busy");
    const message = scenario?.analyze.kind === "error" ? scenario.analyze.message : "";
    const alerts = await screen.findAllByRole("alert");
    expect(alerts.filter((a) => a.textContent === message)).toHaveLength(1);
  });
});

describe("result", () => {
  it("puts the answer first in the heading order and moves focus to it", async () => {
    const { heading } = await showResult("consistent");
    await waitFor(() => {
      expect(heading).toHaveFocus();
    });
    const article = heading.closest("article");
    if (!article) throw new Error("no result article");
    const headings = within(article).getAllByRole("heading");
    expect(headings[0]).toBe(heading);
    for (const other of headings.slice(1)) expect(["H3", "H4", "H5"]).toContain(other.tagName);
  });

  it("renders the served state wording and the formatted risk", async () => {
    const { result } = await showResult("consistent");
    const served = servedState("consistent");
    expect(screen.getByRole("heading", { level: 3, name: result.state.ui_label })).toBeInTheDocument();
    expect(result.state.ui_label).toBe(served.ui_label);
    expect(screen.getByText(served.description)).toBeInTheDocument();
    const risk = result.risk?.estimated_risk_of_incorrect_answer ?? Number.NaN;
    expect(screen.getByText(riskLine)).toHaveTextContent(formatRisk(risk));
    expect(screen.getByText(ABOUT.evaluation_context.states.consistent?.observation ?? "missing")).toBeInTheDocument();
    // The first status region carries announcements; the second, readiness (D58).
    expect(screen.getAllByRole("status")[0]).toHaveTextContent(COPY.result.announceDone(result.state.ui_label));
  });

  it("opens the served risk help on request", async () => {
    await showResult("high-risk");
    const toggle = screen.getByRole("button", { name: `${COPY.disclosure.view} ${COPY.result.riskHelpToggle}` });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(ABOUT.honesty.risk_help)).toBeVisible();
  });

  it.each(["uncertain", "high-risk"])("shows the %s state from the served wording", async (id) => {
    const { result } = await showResult(id);
    expect(screen.getByRole("heading", { level: 3, name: servedState(result.state.risk_state).ui_label })).toBeInTheDocument();
  });

  it("shows no risk for Can't tell after a risk failure, but still shows the answer", async () => {
    const { result } = await showResult("risk-failure");
    expect(result.state.risk_state).toBe("not_assessed");
    expect(screen.getByRole("heading", { level: 3, name: servedState("not_assessed").ui_label })).toBeInTheDocument();
    expect(screen.queryByText(riskLine)).toBeNull();
    expect(screen.queryByRole("button", { name: new RegExp(COPY.result.riskHelpToggle) })).toBeNull();
    expect(screen.getByText(COPY.cantTell.riskFailure)).toBeInTheDocument();
    expect(screen.getByText(result.answer?.text ?? "missing", { selector: "p" })).toBeInTheDocument();
  });

  it("shows the served failure message and partial outputs for a pipeline failure", async () => {
    const { result } = await showResult("pipeline-failure");
    expect(screen.queryByText(riskLine)).toBeNull();
    expect(screen.getByText(result.assessment.message ?? "")).toBeInTheDocument();
    expect(screen.getByText(`${COPY.cantTell.failedStage}: Compare meanings`)).toBeInTheDocument();
    await openSamples();
    expect(screen.getByText(COPY.collation.notGrouped)).toBeInTheDocument();
    expect(screen.queryByText(COPY.collation.misgroup)).toBeNull();
  });

  it("does not show the fixture marker or scenario selector without the dev hooks", async () => {
    await showResult("consistent");
    expect(screen.queryByText(/Synthetic fixture/)).toBeNull();
    expect(screen.queryByText(/Developer only/)).toBeNull();
  });
});

describe("question scope and limitations (D51)", () => {
  it("states the measured scope beside the field without blocking any question", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    const field = screen.getByRole("textbox", { name: COPY.ask.label });
    expect(field).toHaveAccessibleDescription(
      /Ask one precise factual question with a verifiable answer\. Opinions, recommendations, and ‘best’ questions are outside SecondLook’s measured scope\./,
    );
    expect(field).toHaveAttribute("placeholder", "e.g. In which year did the Berlin Wall fall?");
    // No classifier: an opinion question can still be submitted.
    await userEvent.type(field, "Who is the best cricketer ever?");
    expect(screen.getByRole("button", { name: COPY.ask.analyze })).toBeEnabled();
  });

  // D52: the limitations stay closed with every result, because every result state already shows
  // the honesty line beside the answer.
  it.each(["consistent", "uncertain", "high-risk", "risk-failure", "pipeline-failure"])(
    "keeps the limitations closed and shows the honesty line with a %s result",
    async (id) => {
      await showResult(id);
      expect(within(screen.getByRole("article")).getByText(ABOUT.honesty.tagline)).toBeVisible();
      const footer = screen.getByRole("contentinfo");
      const trigger = within(footer).getByRole("button", { name: `${COPY.footer.limitations} · 6` });
      expect(trigger).toHaveAttribute("aria-expanded", "false");
      expect(screen.queryByRole("dialog")).toBeNull();
      // All six remain one click away (D58: in a dialog).
      await userEvent.click(trigger);
      const dialog = screen.getByRole("dialog", { name: COPY.limitationsDialog.heading });
      for (const item of ABOUT.honesty.limitations) expect(within(dialog).getByText(item)).toBeInTheDocument();
    },
  );

  it("shows the plain-text history notice and no repeated local-run line in Analyze", async () => {
    installFakeFetch("idle");
    render(<App />);
    await screen.findByText(COPY.readiness.ready);
    expect(COPY.ask.saveNotice).toBe("Stored on this computer as plain text; may include sensitive information.");
    expect(
      screen.getByText("A local model answers once. SecondLook measures token uncertainty and compares five fresh answers for agreement."),
    ).toBeInTheDocument();
    expect(screen.getByRole("main").textContent).not.toMatch(/Runs on this computer/);
    expect(screen.getByRole("main").textContent).toMatch(/How SecondLook works/);
  });
});

describe("final-test observation in the result summary (D53)", () => {
  // The label carries the provenance once; the served sentence does not repeat it.
  const DUPLICATE = /final test.*(final test|TriviaQA test)|On the final test|On the untouched/i;

  it.each([
    ["consistent", "About 18% of labelled answers in this group (227 of 1,240) were labelled incorrect."],
    [
      "uncertain",
      "About 56% of labelled answers in this group (1,849 of 3,328) were labelled incorrect. This is an observation, not a promise.",
    ],
    ["high-risk", "About 9% of labelled answers in this group (592 of 6,440) were labelled correct."],
  ])("labels the %s observation once, with its counts unchanged", async (id, sentence) => {
    await showResult(id);
    const label = screen.getByText("Untouched final test");
    const observation = label.closest("p");
    expect(observation?.textContent).toBe(`Untouched final test ${sentence}`);
    expect(observation?.textContent).not.toMatch(DUPLICATE);
  });

  it.each(["risk-failure", "pipeline-failure"])("shows no final-test observation for Can't tell (%s)", async (id) => {
    await showResult(id);
    expect(screen.queryByText("Untouched final test")).toBeNull();
    expect(screen.getByRole("article").textContent).not.toMatch(DUPLICATE);
  });
});

describe("model-answer safety wording (D50)", () => {
  // "whether the answer is right or wrong" (served Can't tell wording) is a disclaimer, not a claim.
  const VERIFICATION_CLAIM = /\bverified\b|fact[- ]?check|\bconfirmed\b|\b(is|are) (correct|right|true|accurate)\b(?! or wrong)/i;

  it.each(["consistent", "uncertain", "risk-failure"])("labels the %s result's text as the Model answer", async (id) => {
    await showResult(id);
    expect(screen.getByRole("heading", { level: 2, name: "Model answer" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { level: 2, name: "Unverified model answer" })).toBeNull();
    expect(screen.queryByText(COPY.result.highRiskInstruction)).toBeNull();
  });

  it("labels a high-risk result's text as an Unverified model answer, in its accessible name too", async () => {
    const { heading, result } = await showResult("high-risk");
    expect(heading).toHaveTextContent("Unverified model answer");
    expect(screen.getByRole("article", { name: "Unverified model answer" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { level: 2, name: "Model answer" })).toBeNull();
    // The generated text is shown exactly as produced.
    expect(screen.getByText(result.answer?.text ?? "missing", { selector: "p" })).toBeInTheDocument();
  });

  it("puts the high-risk instruction beside the state and keeps the not-proof-of-wrong nuance", async () => {
    const { result } = await showResult("high-risk");
    const instruction = screen.getByText("Do not rely on this answer without checking another source.");
    const stateHeading = screen.getByRole("heading", { level: 3, name: result.state.ui_label });
    expect(stateHeading.nextElementSibling).toBe(instruction);
    expect(screen.getByText(servedState("high_risk").description)).toBeInTheDocument();
    expect(servedState("high_risk").description).toMatch(/not proof that the answer is wrong/);
  });

  it("shows the raw-generation disclaimer with the sampled answers, folded and open", async () => {
    await showResult("multiple-groups");
    const disclaimer = "These are raw model generations, not suggested answers. They may be false or nonsensical.";
    const fold = screen.getByRole("region", { name: COPY.result.details.samples });
    expect(within(fold).getByText(disclaimer)).toBeVisible();
    await openSamples();
    expect(within(fold).getByText(disclaimer)).toBeVisible();
    expect(within(fold).getByText(COPY.result.details.samplesSummary)).toBeInTheDocument();
    expect(within(fold).getByText(ABOUT.honesty.agreement_note)).toBeInTheDocument();
  });

  it.each(["consistent", "uncertain", "high-risk", "risk-failure", "pipeline-failure"])(
    "makes no factual-verification claim in the %s result",
    async (id) => {
      await showResult(id);
      const text = screen.getByRole("article").textContent;
      expect(text).not.toMatch(VERIFICATION_CLAIM);
    },
  );
});

describe("result layout", () => {
  it("shows question, answer and state in that order, with the evidence folded", async () => {
    const { result } = await showResult("consistent");
    const article = screen.getByRole("article");
    const text = article.textContent;
    const q = text.indexOf(result.question ?? "missing");
    const a = text.indexOf(result.answer?.text ?? "missing", q + 1);
    const s = text.indexOf(result.state.ui_label);
    expect(q).toBeGreaterThanOrEqual(0);
    expect(a).toBeGreaterThan(q);
    expect(s).toBeGreaterThan(a);
    expect(screen.queryByRole("textbox")).toBeNull();
    for (const heading of [COPY.result.details.tokens, COPY.result.details.samples]) {
      expect(screen.getByRole("button", { name: `${COPY.disclosure.view} ${heading.toLowerCase()}` })).toHaveAttribute(
        "aria-expanded",
        "false",
      );
    }
    expect(screen.getByRole("button", { name: `${COPY.disclosure.view} ${COPY.technical.heading.toLowerCase()}` })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(screen.queryByRole("region", { name: COPY.collation.heading })).toBeNull();
  });

  it("Ask another question returns to an empty, focused question field", async () => {
    await showResult("consistent");
    await userEvent.click(screen.getByRole("button", { name: COPY.result.askAnother }));
    const field = screen.getByRole("textbox", { name: COPY.ask.label });
    expect(field).toHaveValue("");
    await waitFor(() => {
      expect(field).toHaveFocus();
    });
    expect(screen.queryByRole("article")).toBeNull();
  });

  it("shows all six permanent limitations with a result", async () => {
    await showResult("high-risk");
    await userEvent.click(within(screen.getByRole("contentinfo")).getByRole("button", { name: /^Limitations/ }));
    const dialog = screen.getByRole("dialog", { name: COPY.limitationsDialog.heading });
    const items = within(dialog).getAllByRole("listitem").map((li) => li.textContent.replace(/^\d{2}/, ""));
    expect(items).toEqual([...ABOUT.honesty.limitations]);
  });
});

describe("token marks and reader", () => {
  it("is one tab stop with arrow, Home, End and Escape navigation", async () => {
    const { result } = await showResult("high-risk");
    await openTokens();
    const listbox = screen.getByRole("listbox", { name: COPY.marks.tokensLabel });
    const options = within(listbox).getAllByRole("option");
    expect(options.filter((o) => o.tabIndex === 0)).toHaveLength(1);

    options[0]?.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(options[0]).toHaveAttribute("aria-selected", "true");
    await userEvent.keyboard("{ArrowRight}");
    expect(options[1]).toHaveAttribute("aria-selected", "true");
    expect(options[1]).toHaveFocus();
    expect(options.filter((o) => o.tabIndex === 0)).toEqual([options[1]]);

    await userEvent.keyboard("{End}");
    expect(options.at(-1)).toHaveAttribute("aria-selected", "true");
    await userEvent.keyboard("{Home}");
    expect(options[0]).toHaveAttribute("aria-selected", "true");

    const tokens = result.answer?.tokens ?? [];
    expect(screen.getByText(COPY.reader.position(1, options.length))).toBeInTheDocument();
    expect(screen.getAllByText(formatProbability(tokens[0]?.selected_probability ?? 0)).length).toBeGreaterThan(0);

    await userEvent.keyboard("{Escape}");
    expect(options.every((o) => o.getAttribute("aria-selected") === "false")).toBe(true);
    expect(screen.getByText(COPY.reader.empty)).toBeInTheDocument();
  });

  it("lists next-token alternatives once, with the chosen token first and the derived remainder", async () => {
    await showResult("consistent");
    await openTokens();
    const listbox = screen.getByRole("listbox", { name: COPY.marks.tokensLabel });
    await userEvent.click(within(listbox).getAllByRole("option")[0] as HTMLElement);
    const reader = screen.getByRole("complementary", { name: COPY.reader.heading });
    const rows = within(reader).getAllByRole("listitem").filter((li) => li.closest("ol"));
    expect(rows[0]).toHaveAttribute("data-chosen", "true");
    expect(rows[0]).toHaveTextContent("Pale");
    expect(rows.filter((r) => r.textContent.startsWith("Pale"))).toHaveLength(1);
    expect(rows.at(-1)).toHaveAttribute("data-derived", "true");
    expect(within(reader).getByText(COPY.reader.remaining)).toBeInTheDocument();
  });

  it("switches mark modes and can turn marks off", async () => {
    await showResult("high-risk");
    await openTokens();
    const listbox = screen.getByRole("listbox", { name: COPY.marks.tokensLabel });
    const option = () => within(listbox).getAllByRole("option")[1] as HTMLElement;
    const surprisalLevel = option().getAttribute("data-level");
    expect(surprisalLevel).not.toBeNull();
    await userEvent.click(screen.getByRole("radio", { name: COPY.marks.modes.entropy }));
    expect(listbox).toHaveAttribute("data-mode", "entropy");
    await userEvent.click(screen.getByRole("radio", { name: COPY.marks.modes.off }));
    expect(option()).not.toHaveAttribute("data-level");
    expect(screen.getByText(COPY.marks.offNote)).toBeInTheDocument();
  });

  it("shows the end-of-answer special token as not answer text", async () => {
    await showResult("consistent");
    await openTokens();
    const special = screen.getByRole("option", { name: /^End of answer \(special token/ });
    await userEvent.click(special);
    expect(screen.getByText(COPY.reader.special)).toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: COPY.result.details.tokens })).getByText(ABOUT.honesty.token_caption)).toBeInTheDocument();
  });

  it("merges a byte-split character and lists its fragments", async () => {
    await showResult("unicode-spans");
    await openTokens();
    const whale = screen.getByRole("option", { name: /🐋/ });
    expect(whale).toHaveAttribute("data-fragments", "true");
    await userEvent.click(whale);
    expect(screen.getByText(COPY.reader.fragments(2))).toBeInTheDocument();
    expect(screen.getAllByRole("region", { name: /^Fragment/ })).toHaveLength(2);
  });

  it("falls back to a token strip when offsets are missing", async () => {
    await showResult("missing-offsets");
    await openTokens();
    expect(screen.getByText(COPY.marks.offsetsUnavailable)).toBeInTheDocument();
    expect(screen.getByRole("listbox", { name: COPY.marks.stripLabel })).toBeInTheDocument();
  });

  it("says when the answer was cut off", async () => {
    const { result } = await showResult("truncated");
    expect(result.answer?.is_truncated).toBe(true);
    expect(screen.getByText(new RegExp(`cut off at the ${String(ABOUT.experiment.primary_generation.max_new_tokens)}-token limit`))).toBeInTheDocument();
  });
});

describe("meaning groups", () => {
  it("collates samples by group in the algorithm's order with the served relationship", async () => {
    await showResult("high-risk");
    await openSamples();
    const section = screen.getByRole("region", { name: COPY.collation.heading });
    expect(within(section).getByText(COPY.collation.differ(3))).toBeInTheDocument();
    const groupHeadings = within(section).getAllByRole("heading", { level: 5 });
    expect(groupHeadings.map((h) => h.textContent)).toEqual(["Group A", "Group B", "Group C", COPY.collation.samplesHeading].slice(0, groupHeadings.length));
    expect(within(section).getByText(/smaller group of samples/)).toBeInTheDocument();
    expect(within(section).getAllByText(COPY.collation.misgroup)).toHaveLength(1);
  });

  it("marks word differences lexically and can turn them off", async () => {
    await showResult("high-risk");
    await openSamples();
    const section = screen.getByRole("region", { name: COPY.collation.heading });
    const marked = () => section.querySelectorAll("[data-differs]");
    expect(marked().length).toBeGreaterThan(0);
    await userEvent.click(within(section).getByRole("checkbox", { name: COPY.collation.diffToggle }));
    expect(marked()).toHaveLength(0);
  });

  it("says Samples agree when there is one group, and keeps the state served", async () => {
    const { result } = await showResult("samples-agree");
    await openSamples();
    expect(screen.getByText(COPY.collation.agree)).toBeInTheDocument();
    expect(result.state.risk_state).toBe("uncertain");
  });

  it("marks a truncated sample as cut off", async () => {
    await showResult("truncated");
    await openSamples();
    const section = screen.getByRole("region", { name: COPY.collation.heading });
    expect(within(section).getAllByText(COPY.collation.cutOff).length).toBeGreaterThan(0);
  });

  it("shows partial-equivalence groups", async () => {
    await showResult("multiple-groups");
    await openSamples();
    const section = screen.getByRole("region", { name: COPY.collation.heading });
    expect(within(section).getAllByRole("heading", { level: 5 }).length).toBeGreaterThan(1);
  });
});

describe("theme", () => {
  it("persists the choice under one key and applies it", async () => {
    installFakeFetch("idle");
    render(<App />);
    await userEvent.click(screen.getByRole("radio", { name: COPY.theme.light }));
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(document.documentElement.dataset.theme).toBe("light");
    await userEvent.click(screen.getByRole("radio", { name: COPY.theme.system }));
    expect(localStorage.getItem(THEME_KEY)).toBeNull();
    expect(Object.keys(localStorage)).toEqual([]);
  });
});
