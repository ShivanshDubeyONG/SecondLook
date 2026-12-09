// The Failure lab: known ways the signal can mislead. Each example is labelled as a hand-written
// illustration or as the documented development smoke example (docs/DECISIONS.md D26); none is a
// final-test record. The only numbers are aggregate final-test counts from results.gen.ts.
import type { Ref } from "react";
import { LAB_COPY as C, type LabCase } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import styles from "./Sections.module.css";

export function FailureLab({ headingRef }: { headingRef?: Ref<HTMLHeadingElement> }) {
  const state = (id: string) => RESULTS.finalTest.states.find((s) => s.id === id);
  const consistent = state("consistent");
  const highRisk = state("high_risk");
  const evidence: Record<string, string | undefined> = {
    "consistent-wrong": consistent && C.consistentEvidence(consistent.incorrect, consistent.correct + consistent.incorrect),
    "right-but-uncertain": highRisk && C.highRiskEvidence(highRisk.correct, highRisk.correct + highRisk.incorrect),
  };

  return (
    <article className={styles.section} aria-labelledby="lab-heading">
      <header className={styles.intro}>
        <h2 id="lab-heading" ref={headingRef} tabIndex={-1} className={styles.title}>
          {C.heading}
        </h2>
        <p className={styles.lead}>{C.lead}</p>
        <p className={styles.note}>{C.rules}</p>
      </header>

      <ol className={styles.cases}>
        {(C.cases as readonly LabCase[]).map((item, index) => (
          <li key={item.id} className={styles.case} aria-labelledby={`case-${item.id}`} data-case={item.id}>
            <h3 id={`case-${item.id}`} className={styles.caseTitle}>
              <span className={`${styles.caseNumber ?? ""} tabular`} aria-hidden="true">
                {String(index + 1)}
              </span>
              {item.title}
            </h3>
            <dl className={styles.caseBody}>
              <dt>{C.whatLabel}</dt>
              <dd>{item.what}</dd>
              <dt>{C.whyLabel}</dt>
              <dd>{item.why}</dd>
            </dl>
            {item.example && (
              <aside className={styles.example} data-kind={item.example.kind}>
                <p className={styles.exampleLabel}>
                  {item.example.kind === "development" ? C.development : C.illustrative}
                </p>
                <p>{item.example.text}</p>
              </aside>
            )}
            {evidence[item.id] && <p className={styles.evidence}>{evidence[item.id]}</p>}
          </li>
        ))}
      </ol>
    </article>
  );
}
