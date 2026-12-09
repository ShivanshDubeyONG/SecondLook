// Fetch layer for the local API (docs/API_CONTRACT.md). Same-origin, JSON only, no retries.
import {
  ABOUT_SCHEMA_VERSION,
  HISTORY_SCHEMA_VERSION,
  RESULT_SCHEMA_VERSION,
  RISK_STATES,
  type About,
  type AppResult,
  type DeleteAll,
  type HistoryList,
  type Ready,
} from "./types.ts";

export type ApiFailure =
  | { kind: "unreachable" }
  | { kind: "schema"; detail: string }
  | { kind: "http"; status: number; code: string; message: string };

export class ApiError extends Error {
  readonly failure: ApiFailure;
  constructor(failure: ApiFailure) {
    super(failure.kind === "http" ? failure.code : failure.kind);
    this.name = "ApiError";
    this.failure = failure;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function schemaError(detail: string): ApiError {
  return new ApiError({ kind: "schema", detail });
}

async function request(path: string, init?: RequestInit): Promise<{ status: number; body: unknown }> {
  const headers = new Headers(init?.headers);
  headers.set("Accept", "application/json");
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers,
      credentials: "same-origin",
      cache: "no-store",
    });
  } catch {
    throw new ApiError({ kind: "unreachable" });
  }
  // 204 No Content (a deleted history record) has no body by contract.
  if (response.status === 204) return { status: 204, body: null };
  // A proxy or another server answering with HTML is not the SecondLook API.
  if (!(response.headers.get("content-type") ?? "").includes("application/json")) {
    throw new ApiError({ kind: "unreachable" });
  }
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new ApiError({ kind: "unreachable" });
  }
  return { status: response.status, body };
}

function httpError(status: number, body: unknown): ApiError {
  const error = isRecord(body) ? body.error : undefined;
  if (isRecord(error) && typeof error.code === "string" && typeof error.message === "string") {
    return new ApiError({ kind: "http", status, code: error.code, message: error.message });
  }
  return schemaError(`unexpected ${String(status)} response`);
}

const READY_STATUSES = new Set(["loading", "ready", "unavailable"]);

export async function getReady(): Promise<Ready> {
  const { status, body } = await request("/v1/ready");
  if (status !== 200 && status !== 503) throw httpError(status, body);
  if (
    !isRecord(body) ||
    typeof body.status !== "string" ||
    !READY_STATUSES.has(body.status) ||
    typeof body.busy !== "boolean" ||
    typeof body.message !== "string"
  ) {
    throw schemaError("readiness response");
  }
  return body as unknown as Ready;
}

export async function getAbout(): Promise<About> {
  const { status, body } = await request("/v1/about");
  if (status !== 200) throw httpError(status, body);
  if (!isRecord(body) || body.schema_version !== ABOUT_SCHEMA_VERSION) {
    throw schemaError(`about schema ${String(isRecord(body) ? body.schema_version : "missing")}`);
  }
  if (body.app_result_schema_version !== RESULT_SCHEMA_VERSION) {
    throw schemaError(`result schema ${String(body.app_result_schema_version)}`);
  }
  const states = Array.isArray(body.states) ? (body.states as unknown[]) : [];
  const known = states.filter((s) => isRecord(s) && RISK_STATES.includes(s.risk_state as never));
  if (known.length !== RISK_STATES.length || states.length !== RISK_STATES.length) {
    throw schemaError("about states");
  }
  return body as unknown as About;
}

export function checkResult(body: unknown): AppResult {
  if (!isRecord(body) || body.schema_version !== RESULT_SCHEMA_VERSION) {
    throw schemaError(`result schema ${String(isRecord(body) ? body.schema_version : "missing")}`);
  }
  const state = body.state;
  if (!isRecord(state) || !RISK_STATES.includes(state.risk_state as never)) {
    throw schemaError("result state");
  }
  return body as unknown as AppResult;
}

/** Runs the full pipeline. `save` is the user's explicit opt-in; saving is never implicit. */
export async function analyze(question: string, save = false): Promise<AppResult> {
  const { status, body } = await request("/v1/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, save }),
  });
  if (status !== 200) throw httpError(status, body);
  return checkResult(body);
}

const RECORD_ID = /^[0-9a-f]{32}$/;

function recordPath(recordId: string): string {
  // Refuse anything that is not a record id before it reaches a URL.
  if (!RECORD_ID.test(recordId)) throw schemaError("record id");
  return `/v1/history/${recordId}`;
}

/** Saved-result summaries, newest first. No model runs. */
export async function listHistory(limit = 200): Promise<HistoryList> {
  const { status, body } = await request(`/v1/history?limit=${String(limit)}`);
  if (status !== 200) throw httpError(status, body);
  if (!isRecord(body) || body.schema_version !== HISTORY_SCHEMA_VERSION || !Array.isArray(body.records)) {
    throw schemaError(`history schema ${String(isRecord(body) ? body.schema_version : "missing")}`);
  }
  return body as unknown as HistoryList;
}

/** One saved result exactly as saved (replay). No model runs. */
export async function getHistoryRecord(recordId: string): Promise<AppResult> {
  const { status, body } = await request(recordPath(recordId));
  if (status !== 200) throw httpError(status, body);
  return checkResult(body);
}

export async function deleteHistoryRecord(recordId: string): Promise<void> {
  const { status, body } = await request(recordPath(recordId), { method: "DELETE" });
  if (status !== 204) throw httpError(status, body);
}

export async function deleteAllHistory(): Promise<DeleteAll> {
  const { status, body } = await request("/v1/history?confirm=delete-all", { method: "DELETE" });
  if (status !== 200) throw httpError(status, body);
  if (!isRecord(body) || typeof body.deleted !== "number") throw schemaError("delete-all response");
  return body as unknown as DeleteAll;
}
