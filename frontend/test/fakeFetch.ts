// Test helper: routes the browser `fetch` used by src/api/client.ts to the fake API handler, so
// component tests exercise the real fetch path against the synthetic scenarios.
import { vi } from "vitest";
import { createFakeApi } from "../fake-api/handler.ts";
import { findScenario } from "../fake-api/scenarios.ts";
import type { AppResult } from "../src/api/types.ts";

export interface FakeFetchOptions {
  /** Hold /v1/analyze open until the test settles it (analyzing state). */
  holdAnalyze?: boolean;
}

export function installFakeFetch(scenarioId: string, options: FakeFetchOptions = {}) {
  const api = createFakeApi(scenarioId);
  const calls: { method: string; path: string; body?: string }[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const href = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const url = new URL(href, "http://127.0.0.1/");
    const method = init?.method ?? "GET";
    const body = typeof init?.body === "string" ? init.body : undefined;
    calls.push({ method, path: url.pathname, ...(body === undefined ? {} : { body }) });
    const headers = new Headers(init?.headers);
    if (options.holdAnalyze && url.pathname === "/v1/analyze") {
      return new Promise<Response>(() => undefined);
    }
    const response = api.handle({
      method,
      path: url.pathname,
      query: url.search,
      contentType: headers.get("content-type") ?? undefined,
      body,
    });
    if (response.kind === "drop") throw new TypeError("Failed to fetch");
    if (response.kind === "empty") return new Response(null, { status: response.status });
    return new Response(JSON.stringify(response.body), {
      status: response.status,
      headers: { "content-type": "application/json" },
    });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { api, calls, fetchMock };
}

/** The synthetic result a scenario serves. */
export function scenarioResult(id: string): AppResult {
  const scenario = findScenario(id);
  if (scenario?.analyze.kind !== "result") throw new Error(`scenario ${id} serves no result`);
  return scenario.analyze.result;
}
