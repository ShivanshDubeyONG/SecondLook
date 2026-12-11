// The public demo build: synthetic fixtures answered in the browser, labelled as such. Every
// result here is a synthetic fixture (fake-api/scenarios.ts); none of it is model output.
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createFakeApi } from "../fake-api/handler.ts";
import { SCENARIOS } from "../fake-api/scenarios.ts";
import { App } from "../src/App.tsx";
import { COPY, answerHeadingFor } from "../src/copy.ts";
import { installDemoFetch, loadDemoHooks } from "../src/demo/demo.tsx";
import { DEFAULT_DEMO_SCENARIO, DEMO_COPY, demoScenarios, scenarioFromSearch } from "../src/demo/scenarios.ts";
import { scenarioResult } from "./fakeFetch.ts";

const originalFetch = globalThis.fetch;
afterEach(() => {
  vi.stubGlobal("fetch", originalFetch);
});

describe("demo scenario selection", () => {
  it("opens on the consistent example and reads ?state= from the address", () => {
    expect(DEFAULT_DEMO_SCENARIO.id).toBe("consistent");
    expect(scenarioFromSearch("?state=high-risk")?.id).toBe("high-risk");
    expect(scenarioFromSearch("?state=nope")).toBeUndefined();
    expect(scenarioFromSearch("")).toBeUndefined();
  });

  it("offers every synthetic scenario", () => {
    expect(demoScenarios().map((s) => s.id)).toEqual(SCENARIOS.map((s) => s.id));
  });

  it("labels the demo as synthetic and not model output", () => {
    expect(DEMO_COPY.notice).toMatch(/synthetic/i);
    expect(DEMO_COPY.notice).toMatch(/not model output/);
    expect(DEMO_COPY.hint).toMatch(/No model runs here/);
  });
});

describe("demo fetch", () => {
  it("answers same-origin /v1 requests as JSON from the fake API", async () => {
    const base = vi.fn<typeof fetch>();
    const demoFetch = installDemoFetch(createFakeApi("idle"), base);
    expect(globalThis.fetch).toBe(demoFetch);
    const response = await demoFetch("/v1/ready");
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("application/json");
    expect(await response.json()).toMatchObject({ status: "ready" });
    expect(base).not.toHaveBeenCalled();
  });

  it("passes every other request to the browser", async () => {
    const base = vi.fn<typeof fetch>(() => Promise.resolve(new Response("ok")));
    const demoFetch = installDemoFetch(createFakeApi("idle"), base);
    await demoFetch("/assets/figure.svg");
    await demoFetch("https://example.invalid/v1/ready");
    expect(base).toHaveBeenCalledTimes(2);
  });

  it("fails like a dropped connection when the scenario is unreachable", async () => {
    const demoFetch = installDemoFetch(createFakeApi("unreachable"), vi.fn<typeof fetch>());
    await expect(demoFetch("/v1/ready")).rejects.toThrow(TypeError);
  });

  it("returns an empty 204 for a deleted record", async () => {
    const api = createFakeApi("idle");
    const demoFetch = installDemoFetch(api, vi.fn<typeof fetch>());
    const list = (await (await demoFetch("/v1/history?limit=1")).json()) as { records: { record_id: string }[] };
    const id = list.records[0]?.record_id ?? "";
    const response = await demoFetch(`/v1/history/${id}`, { method: "DELETE" });
    expect(response.status).toBe(204);
    expect(await response.text()).toBe("");
  });
});

describe("demo page", () => {
  it("labels the page as a synthetic demo and analyzes the prepared example", async () => {
    const hooks = loadDemoHooks("?state=high-risk");
    render(<App dev={hooks} />);
    expect(screen.getByRole("complementary", { name: DEMO_COPY.panelLabel })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: DEMO_COPY.select })).toHaveValue("high-risk");
    await screen.findByText(COPY.readiness.ready);
    const result = scenarioResult("high-risk");
    expect(screen.getByRole("textbox")).toHaveValue(result.question ?? "");
    await userEvent.click(screen.getByRole("button", { name: COPY.ask.analyze }));
    expect(
      await screen.findByRole("heading", { level: 2, name: answerHeadingFor(result.state.risk_state) }, { timeout: 5000 }),
    ).toBeInTheDocument();
    expect(screen.getByText(DEMO_COPY.notice)).toBeInTheDocument();
    expect(screen.queryByText(/Developer only/)).toBeNull();
  });
});
