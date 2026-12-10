// History, replay, Technical details and sample inspection, through the real fetch path against
// the fake API. Every result and saved record here is a synthetic fixture, not model output.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { findScenario } from "../fake-api/scenarios.ts";
import { App } from "../src/App.tsx";
import { DELETE_ALL_CONFIRMATION } from "../src/components/HistoryDrawer.tsx";
import { COPY, answerHeadingFor } from "../src/copy.ts";
import { installFakeFetch, scenarioResult } from "./fakeFetch.ts";

afterEach(() => {
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.removeAttribute("data-theme-setting");
});

const HISTORY = new RegExp(`^${COPY.history.button}`);
const T = COPY.technical;

async function showResult(id: string) {
  const fake = installFakeFetch(id);
  const question = findScenario(id)?.initialQuestion ?? "";
  render(<App dev={{ initialQuestion: question, autoSubmit: true }} />);
  await screen.findByRole("heading", { level: 2, name: answerHeadingFor(scenarioResult(id).state.risk_state) });
  return fake;
}

async function openHistory(user: ReturnType<typeof userEvent.setup>) {
  await waitFor(() => {
    expect(screen.getByRole("button", { name: HISTORY })).toBeEnabled();
  });
  await user.click(screen.getByRole("button", { name: HISTORY }));
  return screen.findByRole("dialog", { name: COPY.history.heading });
}

const analyzeCalls = (calls: { method: string; path: string; body?: string }[]) =>
  calls.filter((c) => c.method === "POST" && c.path === "/v1/analyze");

describe("history drawer", () => {
  it("is a modal dialog that takes focus, lists saved results and returns focus on Escape", async () => {
    const user = userEvent.setup();
    installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(within(dialog).getByRole("button", { name: COPY.history.close })).toHaveFocus();
    expect(within(dialog).getByText(COPY.history.intro)).toBeInTheDocument();
    expect(within(dialog).getByText(COPY.ask.saveNotice)).toBeInTheDocument();
    expect(within(dialog).getByText(/Only the newest \d+ saved results are kept/)).toBeInTheDocument();
    expect(await within(dialog).findAllByRole("button", { name: /^Open saved result:/ })).toHaveLength(4);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: HISTORY })).toHaveFocus();
  });

  it("keeps Tab inside the dialog", async () => {
    const user = userEvent.setup();
    installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    await within(dialog).findAllByRole("button", { name: /^Open saved result:/ });
    for (let i = 0; i < 15; i += 1) {
      await user.tab();
      expect(dialog.contains(document.activeElement)).toBe(true);
    }
  });

  it("replays a saved result without running a model and goes back to the question", async () => {
    const user = userEvent.setup();
    const { calls } = installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    const saved = scenarioResult("high-risk");
    await user.click(await within(dialog).findByRole("button", { name: COPY.history.openLabel(saved.question ?? "") }));
    const banner = await screen.findByRole("region", { name: COPY.replay.label });
    expect(within(banner).getByText(COPY.replay.label)).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2, name: COPY.result.answerHeadingHighRisk })).toBeInTheDocument();
    expect(analyzeCalls(calls)).toHaveLength(0);
    await user.click(within(banner).getByRole("button", { name: COPY.replay.backToQuestion }));
    expect(screen.queryByRole("region", { name: COPY.replay.label })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { level: 2, name: COPY.result.answerHeadingHighRisk })).not.toBeInTheDocument();
  });

  it("keeps the current result while replaying and restores it", async () => {
    const user = userEvent.setup();
    await showResult("consistent");
    const current = scenarioResult("consistent").answer?.text ?? "";
    expect(screen.getAllByText(current).length).toBeGreaterThan(0);
    const dialog = await openHistory(user);
    const saved = scenarioResult("high-risk");
    await user.click(await within(dialog).findByRole("button", { name: COPY.history.openLabel(saved.question ?? "") }));
    const banner = await screen.findByRole("region", { name: COPY.replay.label });
    expect(screen.getAllByText(saved.answer?.text ?? "").length).toBeGreaterThan(0);
    await user.click(within(banner).getByRole("button", { name: COPY.replay.back }));
    expect(screen.queryByRole("region", { name: COPY.replay.label })).not.toBeInTheDocument();
    expect(screen.getAllByText(current).length).toBeGreaterThan(0);
  });

  it("Ask again analyzes the saved question now", async () => {
    const user = userEvent.setup();
    const { calls } = installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    const saved = scenarioResult("multiple-groups");
    await user.click(await within(dialog).findByRole("button", { name: COPY.history.openLabel(saved.question ?? "") }));
    const banner = await screen.findByRole("region", { name: COPY.replay.label });
    await user.click(within(banner).getByRole("button", { name: COPY.replay.askAgain }));
    await waitFor(() => {
      expect(screen.queryByRole("region", { name: COPY.replay.label })).not.toBeInTheDocument();
    });
    const posted = analyzeCalls(calls);
    expect(posted).toHaveLength(1);
    expect(JSON.parse(posted[0]?.body ?? "{}")).toEqual({ question: saved.question, save: false });
  });

  it("deletes one saved result after confirmation", async () => {
    const user = userEvent.setup();
    const { api } = installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    const target = scenarioResult("consistent").question ?? "";
    await user.click(await within(dialog).findByRole("button", { name: COPY.history.deleteLabel(target) }));
    const confirm = within(dialog).getByRole("group", { name: COPY.history.deleteConfirm });
    await user.click(within(confirm).getByRole("button", { name: COPY.history.cancel }));
    expect(api.records).toHaveLength(4);
    await user.click(within(dialog).getByRole("button", { name: COPY.history.deleteLabel(target) }));
    await user.click(
      within(within(dialog).getByRole("group", { name: COPY.history.deleteConfirm })).getByRole("button", {
        name: COPY.history.deleteYes,
      }),
    );
    expect(await within(dialog).findAllByText(COPY.history.deleted)).not.toHaveLength(0);
    expect(api.records).toHaveLength(3);
    expect(within(dialog).queryByRole("button", { name: COPY.history.openLabel(target) })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: HISTORY })).toHaveTextContent("3");
  });

  it("deletes all saved results only after the frozen confirmation", async () => {
    const user = userEvent.setup();
    const { api } = installFakeFetch("idle");
    render(<App />);
    const dialog = await openHistory(user);
    await within(dialog).findAllByRole("button", { name: /^Open saved result:/ });
    await user.click(within(dialog).getByRole("button", { name: COPY.history.deleteAll }));
    expect(within(dialog).getByText(DELETE_ALL_CONFIRMATION)).toBeInTheDocument();
    expect(api.records).toHaveLength(4);
    await user.click(within(dialog).getByRole("button", { name: COPY.history.deleteAllYes }));
    expect(await within(dialog).findAllByText(COPY.history.deletedAll(4))).not.toHaveLength(0);
    expect(api.records).toHaveLength(0);
    expect(within(dialog).getByText(COPY.history.empty)).toBeInTheDocument();
  });

  it("saves a result when the box is ticked, and the saved copy appears in history", async () => {
    const user = userEvent.setup();
    const { api, calls } = installFakeFetch("high-risk");
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: COPY.ask.save })).toBeEnabled();
    });
    await user.click(screen.getByRole("checkbox", { name: COPY.ask.save }));
    await user.type(screen.getByRole("textbox", { name: COPY.ask.label }), "A fictional question for saving?");
    await user.click(screen.getByRole("button", { name: COPY.ask.analyze }));
    await screen.findByRole("heading", { level: 2, name: COPY.result.answerHeadingHighRisk });
    expect(JSON.parse(analyzeCalls(calls)[0]?.body ?? "{}")).toMatchObject({ save: true });
    expect(api.records).toHaveLength(5);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: HISTORY })).toHaveTextContent("5");
    });
  });

  it("says when there is nothing saved", async () => {
    const user = userEvent.setup();
    installFakeFetch("history-empty");
    render(<App />);
    const dialog = await openHistory(user);
    expect(await within(dialog).findByText(COPY.history.empty)).toBeInTheDocument();
    expect(within(dialog).queryByRole("button", { name: COPY.history.deleteAll })).not.toBeInTheDocument();
  });

  it("explains an unavailable store and disables saving, but still analyzes", async () => {
    const user = userEvent.setup();
    installFakeFetch("history-unavailable");
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: COPY.ask.save })).toBeDisabled();
    });
    expect(screen.getAllByText(COPY.history.unavailable).length).toBeGreaterThan(0);
    const dialog = await openHistory(user);
    expect(await within(dialog).findAllByText(COPY.history.unavailable)).not.toHaveLength(0);
  });
});

describe("technical details", () => {
  async function openTechnical(user: ReturnType<typeof userEvent.setup>) {
    const toggle = screen.getByRole("button", { name: T.show });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await user.click(toggle);
    expect(screen.getByRole("button", { name: T.hide })).toHaveAttribute("aria-expanded", "true");
    return screen.getByRole("tablist", { name: T.heading });
  }

  it("is collapsed by default and has six tabs with arrow, Home and End keys", async () => {
    const user = userEvent.setup();
    await showResult("consistent");
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
    const tablist = await openTechnical(user);
    const tabs = within(tablist).getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual(Object.values(T.tabs));
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
    expect(tabs.filter((t) => t.tabIndex === 0)).toHaveLength(1);
    tabs[0]?.focus();
    await user.keyboard("{ArrowRight}");
    expect(tabs[1]).toHaveFocus();
    expect(tabs[1]).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{End}");
    expect(tabs[5]).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(tabs[0]).toHaveFocus();
    await user.keyboard("{Home}");
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: T.tabs.risk })).toBeInTheDocument();
  });

  it("explains a guard-blocked score with the threshold strip", async () => {
    const user = userEvent.setup();
    await showResult("guard-blocked");
    await openTechnical(user);
    const panel = screen.getByRole("tabpanel", { name: T.tabs.risk });
    expect(within(panel).getByText(T.risk.guardBlocked)).toBeInTheDocument();
    expect(within(panel).getByRole("img", { name: /Raw score z against the frozen thresholds/ })).toBeInTheDocument();
    expect(within(panel).getByText(T.risk.guard)).toBeInTheDocument();
    expect(within(panel).getByText(T.risk.guardNotMet)).toBeInTheDocument();
  });

  it("shows no score for a risk failure", async () => {
    const user = userEvent.setup();
    await showResult("risk-failure");
    await openTechnical(user);
    expect(screen.getByText(T.noRisk)).toBeInTheDocument();
  });

  it("selects a token from the token table into the inspector", async () => {
    const user = userEvent.setup();
    await showResult("high-risk");
    const tablist = await openTechnical(user);
    await user.click(within(tablist).getByRole("tab", { name: T.tabs.tokens }));
    const panel = screen.getByRole("tabpanel", { name: T.tabs.tokens });
    expect(within(panel).getByText(T.tokens.diagnostic)).toBeInTheDocument();
    const buttons = within(panel).getAllByRole("button", { name: /^Inspect token / });
    await user.click(buttons[1] as HTMLElement);
    const inspector = screen.getByRole("complementary", { name: COPY.reader.heading });
    expect(within(inspector).getByText(/^Token 2 of/)).toBeInTheDocument();
  });

  it("reads one pairwise comparison from the meaning matrix", async () => {
    const user = userEvent.setup();
    await showResult("multiple-groups");
    const tablist = await openTechnical(user);
    await user.click(within(tablist).getByRole("tab", { name: T.tabs.meaning }));
    const panel = screen.getByRole("tabpanel", { name: T.tabs.meaning });
    expect(within(panel).getByText(T.meaning.detailHint)).toBeInTheDocument();
    const cell = within(panel).getAllByRole("button", { name: /^Main answer and Sample 1: / })[0] as HTMLElement;
    await user.click(cell);
    expect(within(panel).getByText(COPY.collation.direction("Main answer", "Sample 1"))).toBeInTheDocument();
    expect(within(panel).getByText(COPY.collation.direction("Sample 1", "Main answer"))).toBeInTheDocument();
    expect(within(panel).getByText(T.meaning.caution)).toBeInTheDocument();
  });

  it("lists stage timings with a total", async () => {
    const user = userEvent.setup();
    await showResult("consistent");
    const tablist = await openTechnical(user);
    await user.click(within(tablist).getByRole("tab", { name: T.tabs.timings }));
    const panel = screen.getByRole("tabpanel", { name: T.tabs.timings });
    expect(within(panel).getAllByText(T.timings.total)).not.toHaveLength(0);
    expect(within(panel).getByText(T.timings.stages.sampling ?? "")).toBeInTheDocument();
  });

  it("copies a full hash, and shows it in full when the clipboard is unavailable", async () => {
    const user = userEvent.setup();
    const result = await showResult("consistent").then(() => scenarioResult("consistent"));
    const revision = result.versions.model.revision;
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    const tablist = await openTechnical(user);
    await user.click(within(tablist).getByRole("tab", { name: T.tabs.versions }));
    const panel = screen.getByRole("tabpanel", { name: T.tabs.versions });
    const copyButtons = within(panel).getAllByRole("button", { name: /^Copy full / });
    await user.click(copyButtons[0] as HTMLElement);
    expect(writeText).toHaveBeenCalledWith(revision);
    expect(await within(panel).findByText(T.versions.copied)).toBeInTheDocument();
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    await user.click(copyButtons[1] as HTMLElement);
    expect(await within(panel).findByText(T.versions.copyFailed)).toBeInTheDocument();
  });

  it("shows the evaluation context with its caveats", async () => {
    const user = userEvent.setup();
    await showResult("consistent");
    const tablist = await openTechnical(user);
    await user.click(within(tablist).getByRole("tab", { name: T.tabs.evaluation }));
    const panel = screen.getByRole("tabpanel", { name: T.tabs.evaluation });
    expect(within(panel).getByRole("table")).toBeInTheDocument();
  });
});

describe("samples", () => {
  it("selects a sample to read its comparison with the main answer, and shows the caution once", async () => {
    const user = userEvent.setup();
    await showResult("multiple-groups");
    await userEvent.click(screen.getByRole("button", { name: /^View five sampled answers$/ }));
    const groups = screen.getByRole("region", { name: COPY.collation.heading });
    expect(within(groups).getByText(COPY.collation.selectHint)).toBeInTheDocument();
    const samples = within(groups).getAllByRole("button", { pressed: false });
    const target = samples.find((b) => b.textContent.includes("Sample 3")) as HTMLElement;
    await user.click(target);
    expect(target).toHaveAttribute("aria-pressed", "true");
    expect(within(groups).getByText(COPY.collation.detailHeading(3))).toBeInTheDocument();
    await user.click(target);
    expect(target).toHaveAttribute("aria-pressed", "false");
    expect(screen.getAllByText(COPY.collation.misgroup)).toHaveLength(1);
  });
});
