// The Failure lab: known ways the signal can mislead, as a ledger of four case studies and a short
// list of three more. Each case shows its number, title, one "what happens" and one "why" sentence
// and a conceptual drawing; the longer explanation and its example sit behind a disclosure. Every
// example is labelled as a hand-written illustration or as the documented development smoke example
// (docs/DECISIONS.md D26); none is a final-test record. The only numbers are aggregate final-test
// counts from results.gen.ts.
import type { Ref } from "react";
import { LAB_COPY as C, type LabExample } from "../content.ts";
import { LabSketch } from "../graphics/Sketches.tsx";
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
        <h2 id="lab-heading" ref={headingRef} tabIndex={-1} className={sections.title}>
          {C.heading}
        </h2>
        <p className={sections.lead}>{C.lead}</p>
        <p className={sections.note}>{C.rules}</p>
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
              <details className={styles.more}>
                <summary className={styles.moreSummary}>{C.disclosure}</summary>
                <div className={styles.moreBody}>
                  <p>{item.detail}</p>
                  <Example example={item.example} />
                </div>
              </details>
            </div>
            <figure className={styles.entryArt}>
              <LabSketch visual={item.visual} />
              <figcaption className={styles.artCaption}>{C.conceptual}</figcaption>
            </figure>
          </li>
        ))}
      </ol>

      <section className={styles.moreCases} aria-labelledby="lab-more-heading">
        <h3 id="lab-more-heading" className={styles.kicker}>
          {C.more.heading}
        </h3>
        <ul className={styles.moreList}>
          {C.more.items.map((item) => (
            <li key={item.id} data-case={item.id}>
              <h4 className={styles.moreTitle}>{item.title}</h4>
              <p>{item.text}</p>
              {item.example !== undefined && (
                <details className={styles.inlineMore}>
                  <summary className={styles.moreSummary}>{C.disclosure}</summary>
                  <Example example={item.example} />
                </details>
              )}
            </li>
          ))}
        </ul>
      </section>
    </article>
  );
}
