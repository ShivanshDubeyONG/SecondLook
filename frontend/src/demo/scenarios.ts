// PUBLIC DEMO ONLY: which synthetic scenario a demo page shows, and the words that label the demo.
// The scenarios themselves are the development fixtures in fake-api/scenarios.ts.
import { SCENARIOS, findScenario, type Scenario } from "../../fake-api/scenarios.ts";

export const DEMO_COPY = {
  tag: "Demo",
  panelLabel: "Demo states",
  select: "Example state",
  hint: "No model runs here. Every value on this page is synthetic and is not model output; any question returns the prepared example. Run SecondLook locally for real analysis.",
  notice: "Synthetic demo data — not model output",
} as const;

/** The demo opens on a finished-looking example: the question is filled in, ready to analyze. */
export const DEFAULT_DEMO_SCENARIO: Scenario = (() => {
  const found = findScenario("consistent");
  if (!found) throw new Error("the consistent scenario is missing");
  return found;
})();

export function demoScenarios(): { id: string; label: string }[] {
  return SCENARIOS.map((s) => ({ id: s.id, label: s.label }));
}

/** The scenario named by `?state=<id>`, if it exists. */
export function scenarioFromSearch(search: string): Scenario | undefined {
  const id = new URLSearchParams(search).get("state");
  return id === null ? undefined : findScenario(id);
}
