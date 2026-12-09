// The stage ledger for Can't tell results, in the order the analysis runs.
import type { AppResult } from "../api/types.ts";

export type StageStatus = "finished" | "failed" | "not reached";

export interface StageEntry {
  key: string;
  label: string;
  status: StageStatus;
}

const PIPELINE = [
  { key: "primary_generation", label: "Answer" },
  { key: "sampling", label: "Five samples" },
  { key: "nli", label: "Compare meanings" },
  { key: "clustering", label: "Group" },
] as const;

export function stageLedger(result: AppResult): StageEntry[] {
  const { assessment } = result;
  if (assessment.not_assessed_reason === "risk_failure") {
    return [
      ...PIPELINE.map((s) => ({ ...s, status: "finished" as const })),
      { key: "risk", label: "Score", status: "failed" },
    ];
  }
  if (assessment.not_assessed_reason !== "pipeline_failure") return [];
  const failed = assessment.failed_stage;
  const entries: StageEntry[] = [];
  if (failed === "input") entries.push({ key: "input", label: "Question check", status: "failed" });
  const failedAt = PIPELINE.findIndex((s) => s.key === failed);
  PIPELINE.forEach((stage, i) => {
    let status: StageStatus = "not reached";
    if (failedAt >= 0 && i < failedAt) status = "finished";
    if (i === failedAt) status = "failed";
    entries.push({ ...stage, status });
  });
  entries.push({ key: "risk", label: "Score", status: "not reached" });
  return entries;
}
