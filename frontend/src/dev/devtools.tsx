// DEVELOPMENT ONLY. Loaded by main.tsx under `import.meta.env.DEV`; never part of a production
// bundle (test/build.test.ts checks). Talks to the fake API's /__fixture endpoints.
import type { DevHooks } from "../App.tsx";
import styles from "./devtools.module.css";

const FIXTURE_NOTICE = "Synthetic fixture — not model output";

interface FixtureState {
  scenario: string;
  label: string;
  initialQuestion: string | null;
  scenarios: { id: string; label: string }[];
}

function FixtureNotice() {
  return (
    <p className={styles.notice} data-fixture-notice="">
      {FIXTURE_NOTICE}
    </p>
  );
}

function DevPanel({ state }: { state: FixtureState }) {
  async function choose(id: string) {
    await fetch("/__fixture/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    window.location.reload();
  }
  return (
    <aside className={styles.panel} aria-label="Developer scenarios">
      <span className={styles.tag}>Developer only</span>
      <label className={styles.field}>
        <span>Synthetic scenario</span>
        <select
          value={state.scenario}
          onChange={(event) => {
            void choose(event.target.value);
          }}
        >
          {state.scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.label}
            </option>
          ))}
        </select>
      </label>
      <span className={styles.hint}>{FIXTURE_NOTICE}. Every value on this page is invented.</span>
    </aside>
  );
}

export async function loadDevHooks(): Promise<DevHooks> {
  try {
    const response = await fetch("/__fixture/state", { cache: "no-store" });
    if (!response.ok) return {};
    const state = (await response.json()) as FixtureState;
    return {
      panel: <DevPanel state={state} />,
      notice: <FixtureNotice />,
      ...(state.initialQuestion !== null ? { initialQuestion: state.initialQuestion } : {}),
    };
  } catch {
    return {};
  }
}
