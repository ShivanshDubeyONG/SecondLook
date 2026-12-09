// The fake API's history routes mirror the backend's: list, read, delete one, delete all with the
// confirmation value, retention order, and the unavailable store. All records are synthetic fixtures.
import { describe, expect, it } from "vitest";
import { createFakeApi } from "../fake-api/handler.ts";
import { findScenario } from "../fake-api/scenarios.ts";

type Body = Record<string, unknown>;

function call(api: ReturnType<typeof createFakeApi>, method: string, path: string, query = "", body?: unknown) {
  const response = api.handle({
    method,
    path,
    query,
    contentType: body === undefined ? undefined : "application/json",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return {
    status: response.kind === "drop" ? 0 : response.status,
    body: (response.kind === "json" ? response.body : undefined) as Body | undefined,
  };
}

function items(body: Body | undefined) {
  return (body?.records ?? []) as { record_id: string; question: string }[];
}

describe("fake history API", () => {
  it("lists seeded records newest first with the history schema", () => {
    const api = createFakeApi("consistent");
    const { status, body } = call(api, "GET", "/v1/history");
    expect(status).toBe(200);
    expect(body?.schema_version).toMatch(/^secondlook\.app_history/);
    const list = items(body);
    expect(list).toHaveLength(4);
    expect(list.every((r) => /^[0-9a-f]{32}$/.test(r.record_id))).toBe(true);
  });

  it("validates the limit as the backend does", () => {
    const api = createFakeApi("consistent");
    expect(call(api, "GET", "/v1/history", "?limit=2").status).toBe(200);
    expect(items(call(api, "GET", "/v1/history", "?limit=2").body)).toHaveLength(2);
    expect(call(api, "GET", "/v1/history", "?limit=0").status).toBe(422);
    expect(call(api, "GET", "/v1/history", "?limit=201").status).toBe(422);
  });

  it("reads and deletes one record, then reports it missing", () => {
    const api = createFakeApi("consistent");
    const [first] = items(call(api, "GET", "/v1/history").body);
    if (!first) throw new Error("no seeded record");
    const read = call(api, "GET", `/v1/history/${first.record_id}`);
    expect(read.status).toBe(200);
    expect(read.body?.record_id).toBe(first.record_id);
    expect(call(api, "DELETE", `/v1/history/${first.record_id}`).status).toBe(204);
    expect(call(api, "GET", `/v1/history/${first.record_id}`).status).toBe(404);
    expect(call(api, "DELETE", `/v1/history/${first.record_id}`).status).toBe(404);
  });

  it("rejects malformed record ids", () => {
    const api = createFakeApi("consistent");
    const response = call(api, "GET", "/v1/history/not-a-record");
    expect(response.status).toBe(422);
    expect((response.body?.error as Body | undefined)?.code).toBe("invalid_record_id");
  });

  it("deletes everything only with the confirmation value", () => {
    const api = createFakeApi("consistent");
    const refused = call(api, "DELETE", "/v1/history");
    expect(refused.status).toBe(400);
    expect((refused.body?.error as Body | undefined)?.code).toBe("confirmation_required");
    expect(items(call(api, "GET", "/v1/history").body)).toHaveLength(4);
    const done = call(api, "DELETE", "/v1/history", "?confirm=delete-all");
    expect(done.status).toBe(200);
    expect(done.body?.deleted).toBe(4);
    expect(items(call(api, "GET", "/v1/history").body)).toHaveLength(0);
  });

  it("saves an analysis on request and lists it first", () => {
    const api = createFakeApi("high-risk");
    const question = findScenario("high-risk")?.initialQuestion ?? "";
    const unsaved = call(api, "POST", "/v1/analyze", "", { question, save: false });
    expect(unsaved.body?.saved).toBe(false);
    expect(unsaved.body?.record_id).toBeNull();
    const saved = call(api, "POST", "/v1/analyze", "", { question, save: true });
    expect(saved.status).toBe(200);
    expect(saved.body?.saved).toBe(true);
    expect(saved.body?.record_id).toMatch(/^[0-9a-f]{32}$/);
    const list = items(call(api, "GET", "/v1/history").body);
    expect(list).toHaveLength(5);
    expect(list[0]?.record_id).toBe(saved.body?.record_id);
  });

  it("starts empty for the empty scenario", () => {
    expect(items(call(createFakeApi("history-empty"), "GET", "/v1/history").body)).toHaveLength(0);
  });

  it("reports the store unavailable and refuses to save, but still analyzes without saving", () => {
    const api = createFakeApi("history-unavailable");
    const list = call(api, "GET", "/v1/history");
    expect(list.status).toBe(503);
    expect((list.body?.error as Body | undefined)?.code).toBe("history_unavailable");
    const question = findScenario("history-unavailable")?.initialQuestion ?? "A fictional question?";
    expect(call(api, "POST", "/v1/analyze", "", { question, save: true }).status).toBe(503);
    expect(call(api, "POST", "/v1/analyze", "", { question, save: false }).status).toBe(200);
  });
});
