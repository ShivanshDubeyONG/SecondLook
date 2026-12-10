// Calibrated risk, as measured: on one 0–1 strip, the share of each state's determinate final-test
// answers that were labelled incorrect, read from the generated results module. The legend carries
// every value as text with the state's glyph, so neither position nor colour is needed to read it.
// Shown as percentages to one decimal for ordinary reading; the exact four-decimal values are in the
// Results page's state table, which reads the same module.
import type { RiskState } from "../api/types.ts";
import { StateGlyph } from "../components/StateGlyph.tsx";
import { HOW_COPY as C } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import { formatRate } from "../lib/format.ts";
import styles from "./Editorial.module.css";

export function RiskStrip() {
  const states = RESULTS.finalTest.states.filter((s) => s.observedError !== null);
  return (
    <figure className={styles.strip}>
      <figcaption className={styles.stripCaption}>{C.concepts.stripCaption}</figcaption>
      <div className={styles.stripTrack} aria-hidden="true">
        {states.map((s, i) => (
          <span
            key={s.id}
            className={styles.stripMark}
            data-state={s.id}
            style={{ left: `${String(Number(s.observedError?.value ?? 0) * 100)}%`, animationDelay: `${String(i * 120)}ms` }}
          >
            <StateGlyph state={s.id as RiskState} size={16} />
          </span>
        ))}
      </div>
      <div className={`${styles.stripAxis ?? ""} mono`} aria-hidden="true">
        {C.concepts.stripAxis.map((tick) => (
          <span key={tick}>{tick}</span>
        ))}
      </div>
      <ul className={styles.stripLegend}>
        {states.map((s) => (
          <li key={s.id}>
            <StateGlyph state={s.id as RiskState} size={14} />
            <span>{s.label}</span>
            <span className="mono">{s.observedError ? formatRate(Number(s.observedError.value)) : ""}</span>
          </li>
        ))}
      </ul>
    </figure>
  );
}
