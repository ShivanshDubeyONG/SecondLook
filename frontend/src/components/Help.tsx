// A small, closed-by-default explanation under the question form: how an answer is produced and
// scored, and the four states with their served descriptions. Native <details>, so it needs no
// script to open and works with every input method.
import type { About } from "../api/types.ts";
import { COPY } from "../copy.ts";
import styles from "./Help.module.css";
import { StateGlyph } from "./StateGlyph.tsx";

export function Help({ about }: { about: About | null }) {
  return (
    <details className={styles.help}>
      <summary className={styles.summary}>{COPY.how.toggle}</summary>
      <div className={styles.body}>
        <p>{COPY.how.intro}</p>
        <ol className={styles.steps}>
          {COPY.how.steps.map((step) => (
            <li key={step.name}>
              <strong>{step.name}.</strong> {step.text}
            </li>
          ))}
        </ol>
        {about && (
          <>
            <h2 className={styles.heading}>{COPY.stateKey.heading}</h2>
            <ul className={styles.states}>
              {about.states.map((state) => (
                <li key={state.risk_state} data-state={state.risk_state}>
                  <p className={styles.stateLabel}>
                    <StateGlyph state={state.risk_state} size={16} />
                    <span>{state.ui_label}</span>
                  </p>
                  <p className={styles.stateText}>{state.description}</p>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </details>
  );
}
