// The How it works area. Visible first: three readings of every answer (token confidence, repeated
// answers, calibrated risk), each a single sentence beside a small drawing; the pipeline as a rail
// of step names; and three design choices on a numbered rail. Everything longer, including the exact
// definitions and each step's description, sits behind closed disclosures. The only numbers here
// are the final-test observed errors in the risk strip, read from the generated results module.
import type { Ref } from "react";
import { HOW_COPY as C } from "../content.ts";
import { SamplesSketch, TokenSketch } from "../graphics/Sketches.tsx";
import { StageIcon } from "../graphics/StageIcon.tsx";
import { Disclosure } from "../components/Disclosure.tsx";
import styles from "./Editorial.module.css";
import { RiskStrip } from "./RiskStrip.tsx";
import sections from "./Sections.module.css";

function Terms({ items }: { items: readonly { term: string; text: string }[] }) {
  return (
    <dl className={sections.terms}>
      {items.map((item) => (
        <div key={item.term} className={sections.term}>
          <dt>{item.term}</dt>
          <dd>{item.text}</dd>
        </div>
      ))}
    </dl>
  );
}

// Each reading's drawing is printed on its own plate; the repeated-answers plate takes the one
// editorial (lavender) surface of the page.
function ConceptArt({ id, label }: { id: string; label?: string }) {
  const tone = id === "samples" ? "tone-accent" : "plate";
  return (
    <div className={`${tone} ${styles.art ?? ""}`} data-art={id}>
      {id === "risk" ? <RiskStrip /> : id === "tokens" ? <TokenSketch label={label} /> : <SamplesSketch label={label} />}
    </div>
  );
}

export function HowItWorks({ headingRef }: { headingRef?: Ref<HTMLHeadingElement> }) {
  return (
    <article className={sections.section} aria-labelledby="how-heading">
      <header className={sections.intro}>
        <h2 id="how-heading" data-echo={C.heading} ref={headingRef} tabIndex={-1} className={sections.title}>
          {C.heading}
        </h2>
        <p className={sections.lead}>{C.lead}</p>
      </header>

      <section className={styles.concepts} aria-labelledby="concepts-heading">
        <h3 id="concepts-heading" className={styles.kicker}>
          {C.concepts.heading}
        </h3>
        <p className={styles.sectionNote}>{C.concepts.illustration}</p>
        <ol className={styles.conceptList} data-testid="concepts">
          {C.concepts.items.map((item, i) => (
            <li key={item.id} className={styles.concept} data-concept={item.id}>
              <span className={`${styles.railNumber ?? ""} mono`} aria-hidden="true">
                {String(i + 1).padStart(2, "0")}
              </span>
              <div className={styles.conceptText}>
                <h4 className={styles.conceptName}>{item.name}</h4>
                <p className={styles.conceptLine}>{item.text}</p>
                {"note" in item && <p className={styles.conceptNote}>{item.note}</p>}
              </div>
              <ConceptArt id={item.id} label={"art" in item ? item.art : undefined} />
            </li>
          ))}
        </ol>
      </section>

      <section className={styles.rail} aria-labelledby="pipeline-heading">
        <h3 id="pipeline-heading" className={styles.kicker}>
          {C.pipeline.heading}
        </h3>
        <ol className={styles.steps} data-testid="pipeline">
          {C.pipeline.names.map((name, i) => (
            <li key={name} className={styles.stepItem}>
              <span className={styles.stepIcon}>
                <StageIcon index={i} />
              </span>
              <span className={`${styles.stepIndex ?? ""} mono`} aria-hidden="true">
                {String(i + 1).padStart(2, "0")}
              </span>
              <span className={styles.stepName}>{name}</span>
            </li>
          ))}
        </ol>
        <Disclosure label={C.pipeline.detail} variant="inline" className={styles.more}>
          <Terms items={C.pipeline.steps.map((s) => ({ term: s.name, text: s.text }))} />
        </Disclosure>
      </section>

      <section className={styles.choices} aria-labelledby="choices-heading">
        <h3 id="choices-heading" className={styles.kicker}>
          {C.choices.heading}
        </h3>
        <ol className={styles.choiceList}>
          {C.choices.items.map((item, i) => (
            <li key={item.term} className={styles.choice}>
              <span className={`${styles.railNumber ?? ""} mono`} aria-hidden="true">
                {String(i + 1).padStart(2, "0")}
              </span>
              <h4 className={styles.choiceTerm}>{item.term}</h4>
              <div className={styles.choiceBody}>
                <p>{item.text}</p>
                {"more" in item && (
                  <Disclosure label={item.moreLabel} variant="inline" className={styles.inlineMore}>
                    <p>{item.more}</p>
                  </Disclosure>
                )}
              </div>
            </li>
          ))}
        </ol>
      </section>

      <Disclosure label={C.technical.heading} className={sections.disclosure}>
        <Terms items={C.technical.items} />
      </Disclosure>
    </article>
  );
}
