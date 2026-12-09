// The API layer and the fake API: generated types are current, unknown schema versions fail
// visibly, and every synthetic fixture keeps the contract's arithmetic invariants.
import { execFileSync } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ABOUT } from "../fake-api/about.gen.ts";
import { createFakeApi } from "../fake-api/handler.ts";
import { SCENARIOS } from "../fake-api/scenarios.ts";
import { ApiError, analyze, checkResult, getAbout } from "../src/api/client.ts";
import { remainingProbability } from "../src/lib/reader.ts";
import { installFakeFetch, scenarioResult } from "./fakeFetch.ts";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("generated types", () => {
  it("match the committed OpenAPI snapshot", () => {
    // Exits non-zero (and throws here) when src/api/schema.gen.ts is stale.
    const output = execFileSync(process.execPath, ["scripts/api-types.mjs", "--check"], { encoding: "utf8" });
    expect(output).toMatch(/is current/);
  });
});

describe("schema versions", () => {
  it("rejects a result with an unknown schema version", () => {
    const body = { ...scenarioResult("consistent"), schema_version: "secondlook.app_result.v2" };
    expect(() => checkResult(body)).toThrow(ApiError);
    try {
      checkResult(body);
    } catch (error) {
      expect((error as ApiError).failure.kind).toBe("schema");
    }
  });

  it("rejects an about document with an unknown schema version", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(
          new Response(JSON.stringify({ ...ABOUT, schema_version: "secondlook.app_about.v9" }), {
            headers: { "content-type": "application/json" },
          }),
        ),
      ),
    );
    await expect(getAbout()).rejects.toMatchObject({ failure: { kind: "schema" } });
  });

  it("treats a non-JSON answer (another server) as unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(new Response("<html></html>", { headers: { "content-type": "text/html" } }))),
    );
    await expect(getAbout()).rejects.toMatchObject({ failure: { kind: "unreachable" } });
  });
});

describe("client against the fake API", () => {
  it("posts the question without saving and returns the result", async () => {
    const { calls } = installFakeFetch("consistent");
    const result = await analyze("Any question?");
    expect(result.state.risk_state).toBe("consistent");
    const post = calls.find((c) => c.path === "/v1/analyze");
    expect(JSON.parse(post?.body ?? "{}")).toEqual({ question: "Any question?", save: false });
  });

  it("surfaces the busy error with the served message", async () => {
    installFakeFetch("busy");
    await expect(analyze("Any question?")).rejects.toMatchObject({
      failure: { kind: "http", status: 409, code: "analyzer_busy" },
    });
  });

  it("reports an unreachable server", async () => {
    installFakeFetch("unreachable");
    await expect(analyze("Any question?")).rejects.toMatchObject({ failure: { kind: "unreachable" } });
  });

  it("validates questions as the backend does", () => {
    const api = createFakeApi("consistent");
    const post = (body: unknown) =>
      api.handle({ method: "POST", path: "/v1/analyze", contentType: "application/json", body: JSON.stringify(body) });
    expect(post({ question: "bell\u0007" })).toMatchObject({ status: 422 });
    expect(post({ question: "  " })).toMatchObject({ status: 422 });
    expect(post({ question: "x".repeat(ABOUT.max_question_length + 1) })).toMatchObject({ status: 422 });
    expect(post({ question: "ok?", save: "yes" })).toMatchObject({ status: 422 });
    expect(post({ question: "ok?", extra: 1 })).toMatchObject({ status: 422 });
    expect(api.handle({ method: "POST", path: "/v1/analyze", contentType: "text/plain", body: "{}" })).toMatchObject({
      status: 415,
    });
  });
});

describe("synthetic fixtures", () => {
  const results = SCENARIOS.flatMap((s) => (s.analyze.kind === "result" ? [[s.id, s.analyze.result] as const] : []));

  it("cover all four states", () => {
    const states = new Set(results.map(([, r]) => r.state.risk_state));
    expect([...states].sort()).toEqual(["consistent", "high_risk", "not_assessed", "uncertain"]);
  });

  it.each(results)("%s keeps token arithmetic consistent", (_id, result) => {
    for (const token of result.answer?.tokens ?? []) {
      const ids = token.top_alternatives.map((a) => a.token_id);
      expect(ids).not.toContain(token.token_id);
      expect(new Set(ids).size).toBe(ids.length);
      expect(remainingProbability(token)).not.toBeNull();
      expect(token.surprisal).toBeCloseTo(-Math.log(token.selected_probability), 9);
    }
  });

  it.each(results)("%s has no risk for Can't tell and a risk otherwise", (_id, result) => {
    if (result.state.risk_state === "not_assessed") expect(result.risk).toBeNull();
    else expect(result.risk?.estimated_risk_of_incorrect_answer).toBeTypeOf("number");
  });

  it("scenario ids are unique and include the twenty review states", () => {
    const ids = SCENARIOS.map((s) => s.id);
    expect(new Set(ids).size).toBe(20);
  });

  it("fixture mode opens idle, and no scenario submits a question by itself", () => {
    const response = createFakeApi().handle({ method: "GET", path: "/__fixture/state", query: "" });
    expect(response.kind === "json" && (response.body as { scenario: string }).scenario).toBe("idle");
    expect(response.kind === "json" && "autoSubmit" in (response.body as object)).toBe(false);
    for (const scenario of SCENARIOS) expect(scenario).not.toHaveProperty("autoSubmit");
  });
});
