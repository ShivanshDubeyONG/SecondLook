// Validates every synthetic fixture body the fake API can serve against the backend's own Pydantic
// models (secondlook.app.schemas): each scenario's result, readiness and error body, the seeded
// history records, the history list and a saved result. It runs the project interpreter; no model
// is loaded and nothing is downloaded. Exits non-zero when any body is rejected.
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createFakeApi } from "../fake-api/handler.ts";
import { SCENARIOS, SEEDED_HISTORY } from "../fake-api/scenarios.ts";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON =
  process.platform === "win32"
    ? fileURLToPath(new URL("../../.venv/Scripts/python.exe", import.meta.url))
    : fileURLToPath(new URL("../../.venv/bin/python", import.meta.url));

/** [label, schema name, body] */
const bodies = [];

for (const scenario of SCENARIOS) {
  bodies.push([`${scenario.id} ready`, "Ready", scenario.ready]);
  if (scenario.analyze.kind === "result") {
    bodies.push([`${scenario.id} result`, "AppResult", scenario.analyze.result]);
  } else {
    const { code, message } = scenario.analyze;
    bodies.push([`${scenario.id} error`, "ErrorResponse", { error: { code, message } }]);
  }
}
SEEDED_HISTORY.forEach((record, i) => {
  bodies.push([`seeded history ${String(i)}`, "AppResult", record]);
});

const api = createFakeApi("high-risk");
const list = api.handle({ method: "GET", path: "/v1/history", query: "" });
bodies.push(["history list", "HistoryList", list.kind === "json" ? list.body : null]);
const question = SCENARIOS.find((s) => s.id === "high-risk")?.initialQuestion ?? "";
const saved = api.handle({
  method: "POST",
  path: "/v1/analyze",
  query: "",
  contentType: "application/json",
  body: JSON.stringify({ question, save: true }),
});
bodies.push(["saved analysis", "AppResult", saved.kind === "json" ? saved.body : null]);
for (const [path, query, label] of [
  ["/v1/history/0123", "", "invalid record id"],
  ["/v1/history", "?limit=0", "invalid limit"],
]) {
  const response = api.handle({ method: "GET", path, query });
  bodies.push([label, "ErrorResponse", response.kind === "json" ? response.body : null]);
}
const unavailable = createFakeApi("history-unavailable").handle({ method: "GET", path: "/v1/history", query: "" });
bodies.push(["history unavailable", "ErrorResponse", unavailable.kind === "json" ? unavailable.body : null]);

const CODE = `
import json, sys
sys.path.insert(0, "src")
from pydantic import ValidationError
from secondlook.app import schemas
failures = 0
items = json.load(sys.stdin)
for label, name, body in items:
    try:
        getattr(schemas, name).model_validate(body)
    except ValidationError as error:
        failures += 1
        print(f"FAIL {label} ({name}): {error}")
print(f"{len(items) - failures} of {len(items)} fixture bodies valid against secondlook.app.schemas")
sys.exit(1 if failures else 0)
`;

const run = spawnSync(PYTHON, ["-c", CODE], {
  cwd: ROOT,
  input: JSON.stringify(bodies),
  encoding: "utf8",
  env: { ...process.env, PYTHONIOENCODING: "utf-8", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" },
});
process.stdout.write(run.stdout);
process.stderr.write(run.stderr);
process.exit(run.status ?? 1);
