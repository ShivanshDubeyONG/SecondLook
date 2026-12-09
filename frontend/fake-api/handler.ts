// The fake local API as a pure request handler, shared by the development server
// (fake-api/server.ts) and the tests. It follows docs/API_CONTRACT.md for every route the
// frontend uses, including local history, and serves only the synthetic scenarios in
// scenarios.ts. History lives in this process's memory only: it is fictional, never the
// application database, and disappears when the fake server stops.
import type { AppResult } from "../src/api/types.ts";
import { recordId } from "./build.ts";
import { ABOUT, DEFAULT_SCENARIO, SCENARIOS, SEEDED_HISTORY, findScenario, type Scenario } from "./scenarios.ts";

export interface FakeRequest {
  method: string;
  path: string;
  /** The raw query string, with or without the leading "?". */
  query?: string | undefined;
  contentType?: string | undefined;
  body?: string | undefined;
}

export type FakeResponse =
  | { kind: "json"; status: number; body: unknown; delayMs: number }
  | { kind: "empty"; status: number }
  | { kind: "drop" };

// The backend's own messages (secondlook.app.server) for the codes the fake API returns.
const MESSAGES: Record<string, string> = {
  invalid_json: "The request body is not valid JSON.",
  not_found: "Nothing was found here.",
  method_not_allowed: "This method is not allowed here.",
  unsupported_media_type: "The request body must be application/json.",
  invalid_request: "The request does not match the API schema.",
  question_empty: "The question is empty.",
  question_too_long: `The question is longer than ${String(ABOUT.max_question_length)} characters.`,
  question_invalid_characters: "The question contains control or invalid characters.",
  not_ready: "The models are not ready. Check /v1/ready.",
  history_unavailable: "Local history is unavailable. You can still analyze without saving.",
  invalid_record_id: "The record ID must be 32 lowercase hexadecimal characters.",
  confirmation_required: "Deleting all saved results needs confirm=delete-all.",
};

const json = (status: number, body: unknown, delayMs = 0): FakeResponse => ({
  kind: "json",
  status,
  body,
  delayMs,
});
const error = (status: number, code: string, message = MESSAGES[code] ?? code): FakeResponse =>
  json(status, { error: { code, message } });

const INVALID_CHARACTER = /[\p{Cc}\p{Cs}]/u;
const JSON_TYPE = /^application\/json\s*(;\s*charset\s*=\s*"?utf-8"?\s*)?$/i;
const RECORD_PATH = /^\/v1\/history\/([^/]+)$/;
const RECORD_ID = /^[0-9a-f]{32}$/;

function fixtureState(scenario: Scenario) {
  return {
    scenario: scenario.id,
    label: scenario.label,
    initialQuestion: scenario.initialQuestion ?? null,
    scenarios: SCENARIOS.map((s) => ({ id: s.id, label: s.label })),
  };
}

function summary(record: AppResult) {
  return {
    record_id: record.record_id,
    created_at: record.created_at,
    question: record.question,
    answer_text: record.answer?.text ?? null,
    analysis_status: record.analysis_status,
    risk_state: record.state.risk_state,
    ui_label: record.state.ui_label,
    estimated_risk_of_incorrect_answer: record.risk?.estimated_risk_of_incorrect_answer ?? null,
  };
}

export function createFakeApi(initial: string = DEFAULT_SCENARIO) {
  const fallback = findScenario(DEFAULT_SCENARIO);
  if (!fallback) throw new Error("the default scenario is missing");
  let current: Scenario = findScenario(initial) ?? fallback;
  /** Synthetic saved results, newest first. */
  let records: AppResult[] = current.history === "empty" ? [] : SEEDED_HISTORY.map((r) => ({ ...r }));
  let saves = 0;
  const historyDown = () => current.history === "unavailable";

  function save(result: AppResult): AppResult {
    saves += 1;
    const saved: AppResult = { ...result, record_id: recordId(`fake-save-${String(saves)}`), saved: true };
    records = [saved, ...records].slice(0, ABOUT.history_retention_limit);
    return saved;
  }

  function analyze(request: FakeRequest): FakeResponse {
    if (!JSON_TYPE.test((request.contentType ?? "").trim())) return error(415, "unsupported_media_type");
    let body: unknown;
    try {
      body = JSON.parse(request.body ?? "");
    } catch {
      return error(400, "invalid_json");
    }
    if (typeof body !== "object" || body === null || Array.isArray(body)) {
      return error(422, "invalid_request");
    }
    const { question, save: wantsSave, ...rest } = body as Record<string, unknown>;
    if (typeof question !== "string" || Object.keys(rest).length > 0) {
      return error(422, "invalid_request");
    }
    if (wantsSave !== undefined && typeof wantsSave !== "boolean") return error(422, "invalid_request");
    if (INVALID_CHARACTER.test(question)) return error(422, "question_invalid_characters");
    if (question.trim() === "") return error(422, "question_empty");
    if (Array.from(question).length > ABOUT.max_question_length) {
      return error(422, "question_too_long");
    }
    // Contract order: history availability (only when saving), then readiness, then busy.
    if (wantsSave === true && historyDown()) return error(503, "history_unavailable");
    if (current.ready.status !== "ready") return error(503, "not_ready");
    const outcome = current.analyze;
    if (outcome.kind === "error") {
      return json(outcome.status, { error: { code: outcome.code, message: outcome.message } }, current.delayMs);
    }
    const built: AppResult = { ...outcome.result, created_at: new Date().toISOString() };
    return json(200, wantsSave === true ? save(built) : built, current.delayMs);
  }

  function listHistory(request: FakeRequest): FakeResponse {
    const params = new URLSearchParams(request.query ?? "");
    const raw = params.get("limit");
    let limit = 50;
    if (raw !== null) {
      if (!/^\d+$/.test(raw)) return error(422, "invalid_request");
      limit = Number(raw);
      if (limit < 1 || limit > ABOUT.history_retention_limit) return error(422, "invalid_request");
    }
    return json(200, {
      schema_version: "secondlook.app_history.v1",
      retention_limit: ABOUT.history_retention_limit,
      records: records.slice(0, limit).map(summary),
    });
  }

  function deleteAll(request: FakeRequest): FakeResponse {
    if (new URLSearchParams(request.query ?? "").get("confirm") !== "delete-all") {
      return error(400, "confirmation_required");
    }
    const deleted = records.length;
    records = [];
    return json(200, { deleted });
  }

  function record(request: FakeRequest, id: string): FakeResponse {
    if (request.method !== "GET" && request.method !== "DELETE") return error(405, "method_not_allowed");
    if (historyDown()) return error(503, "history_unavailable");
    if (!RECORD_ID.test(id)) return error(422, "invalid_record_id");
    const found = records.find((r) => r.record_id === id);
    if (!found) return error(404, "not_found");
    if (request.method === "GET") return json(200, found);
    records = records.filter((r) => r.record_id !== id);
    return { kind: "empty", status: 204 };
  }

  function handle(request: FakeRequest): FakeResponse {
    const { method, path } = request;
    if (path === "/__fixture/state" && method === "GET") return json(200, fixtureState(current));
    if (path === "/__fixture/scenario" && method === "POST") {
      let id: unknown;
      try {
        id = (JSON.parse(request.body ?? "") as { id?: unknown }).id;
      } catch {
        return error(400, "invalid_json");
      }
      const next = typeof id === "string" ? findScenario(id) : undefined;
      if (!next) return error(404, "not_found");
      current = next;
      if (current.history === "empty") records = [];
      return json(200, fixtureState(current));
    }
    if (!path.startsWith("/v1/")) return error(404, "not_found");
    if (current.unreachable) return { kind: "drop" };
    const recordMatch = RECORD_PATH.exec(path);
    if (recordMatch) return record(request, recordMatch[1] ?? "");
    const routes: Record<string, Record<string, () => FakeResponse>> = {
      "/v1/health": { GET: () => json(200, { status: "alive", app_version: ABOUT.app_version }) },
      "/v1/ready": { GET: () => json(current.ready.status === "ready" ? 200 : 503, current.ready) },
      "/v1/about": { GET: () => json(200, ABOUT) },
      "/v1/analyze": { POST: () => analyze(request) },
      "/v1/history": {
        GET: () => (historyDown() ? error(503, "history_unavailable") : listHistory(request)),
        DELETE: () => (historyDown() ? error(503, "history_unavailable") : deleteAll(request)),
      },
    };
    const route = routes[path];
    if (!route) return error(404, "not_found");
    const handler = route[method];
    return handler ? handler() : error(405, "method_not_allowed");
  }

  return {
    handle,
    get scenario(): Scenario {
      return current;
    },
    /** Test helper: the current synthetic history, newest first. */
    get records(): readonly AppResult[] {
      return records;
    },
  };
}
