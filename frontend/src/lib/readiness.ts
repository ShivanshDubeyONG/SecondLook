// Model readiness, as the page tracks it from GET /v1/ready. Readiness has no persistent visible
// indicator (D58): while models load, the question form says so inline and Analyze stays
// unavailable; a failure is shown as an alert with what to do; once the models are ready nothing is
// shown. Screen readers hear each change through a polite status region (readinessAnnouncement).
import type { ReadyComponents } from "../api/types.ts";
import { COPY } from "../copy.ts";

export type Readiness =
  | { kind: "checking" }
  | { kind: "ready"; busy: boolean; components: ReadyComponents }
  | { kind: "loading"; message: string; components: ReadyComponents }
  | { kind: "unavailable"; message: string; components: ReadyComponents }
  | { kind: "unreachable" }
  | { kind: "schema"; detail: string };

/**
 * The text of the readiness status region. Failures are announced by their own visible alerts
 * (the unavailable notice in the form, the page problem for an unreachable server), so the
 * status region stays empty for them rather than announcing the same failure twice.
 */
export function readinessAnnouncement(readiness: Readiness): string {
  switch (readiness.kind) {
    case "checking":
      return COPY.readiness.checking;
    case "ready":
      return readiness.busy ? COPY.readiness.busy : COPY.readiness.ready;
    case "loading":
      return COPY.readiness.loading;
    case "unavailable":
    case "unreachable":
    case "schema":
      return "";
  }
}
