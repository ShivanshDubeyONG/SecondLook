// The Failure lab: known ways the signal can mislead, as a ledger of four case studies and, behind one
// closed disclosure, three more. Each case shows its number, title, one "what happens" and one "why"
// sentence and a conceptual drawing (named for assistive technology; one section note says the
// drawings are conceptual); the longer explanation and its example sit behind a disclosure. Every
// example is labelled as a hand-written illustration or as the documented development smoke example
// (docs/DECISIONS.md D26); none is a final-test record. The only numbers are aggregate final-test
// counts from results.gen.ts.
import type { Ref } from "react";
import { LAB_COPY as C, type LabExample } from "../content.ts";
import { LabSketch } from "../graphics/Sketches.tsx";
import { Disclosure } from "../components/Disclosure.tsx";
import { RESULTS } from "../results/results.gen.ts";
import styles from "./Editorial.module.css";
import sections from "./Sections.module.css";

function Example({ example }: { example: LabExample }) {
  return (
    <aside className={sections.example} data-kind={example.kind}>
      <p className={sections.exampleLabel}>{example.kind === "development" ? C.development : C.illustrative}</p>
      <p>{example.text}</p>
    </aside>
  );
}

export function FailureLab({ headingRef }: { headingRef?: Ref<HTMLHeadingElement> }) {
  const state = (id: string) => RESULTS.finalTest.states.find((s) => s.id === id);
  const consistent = state("consistent");
  const highRisk = state("high_risk");
  const evidence: Record<string, string | undefined> = {
    "consistent-wrong": consistent && C.consistentEvidence(consistent.incorrect, consistent.correct + consistent.incorrect),
    "right-but-uncertain": highRisk && C.highRiskEvidence(highRisk.correct, highRisk.correct + highRisk.incorrect),
  };

  return (
    <article className={sections.section} aria-labelledby="lab-heading">
      <header className={sections.intro}>
        <h2 id="lab-heading" data-echo={C.heading} ref={headingRef} tabIndex={-1} className={sections.title}>
          {C.heading}
        </h2>
        <p className={sections.lead}>{C.lead}</p>
        <p className={sections.note}>{C.rules}</p>
        <p className={styles.sectionNote}>{C.conceptual}</p>
      </header>

      <ol className={styles.ledger} data-testid="cases">
        {C.cases.map((item, index) => (
          <li key={item.id} className={styles.entry} aria-labelledby={`case-${item.id}`} data-case={item.id}>
            <span className={`${styles.entryNumber ?? ""} mono`} aria-hidden="true">
              {String(index + 1).padStart(2, "0")}
            </span>
            <div className={styles.entryBody}>
              <h3 id={`case-${item.id}`} className={styles.entryTitle}>
                {item.title}
              </h3>
              <dl className={styles.entryFacts}>
                <div>
                  <dt>{C.whatLabel}</dt>
                  <dd>{item.what}</dd>
                </div>
                <div>
                  <dt>{C.whyLabel}</dt>
                  <dd>{item.why}</dd>
                </div>
              </dl>
              {evidence[item.id] && <p className={sections.evidence}>{evidence[item.id]}</p>}
            </div>
            {/* Source order is the narrow-screen reading order: text, drawing, then the closed
                example. Wide screens place the drawing in its own column instead. */}
            <div className={`plate ${styles.entryArt ?? ""}`}>
              <LabSketch visual={item.visual} label={item.art} />
            </div>
            <Disclosure
              label={C.disclosure}
              variant="inline"
              className={`${styles.more ?? ""} ${styles.entryMore ?? ""}`}
              bodyClassName={styles.moreBody}
            >
              <p>{item.detail}</p>
              <Example example={item.example} />
            </Disclosure>
          </li>
        ))}
      </ol>

      {/* One closed disclosure for the three further modes; their examples sit inline inside it,
          so there are no nested disclosures. */}
      <Disclosure label={C.more.heading} className={`${styles.more ?? ""} ${styles.moreCases ?? ""}`} testId="more-cases">
        <ul className={styles.moreList}>
          {C.more.items.map((item) => (
            <li key={item.id} data-case={item.id}>
              <h3 className={styles.moreTitle}>{item.title}</h3>
              <p>{item.text}</p>
              {item.example !== undefined && <Example example={item.example} />}
            </li>
          ))}
        </ul>
      </Disclosure>
    </article>
  );
}
