// The How it works area: the pipeline in plain language, with the exact definitions behind a
// closed disclosure. No evaluation numbers; those live on the Results page.
import type { Ref } from "react";
import { HOW_COPY as C } from "../content.ts";
import styles from "./Sections.module.css";

function Terms({ items }: { items: readonly { term: string; text: string }[] }) {
  return (
    <dl className={styles.terms}>
      {items.map((item) => (
        <div key={item.term} className={styles.term}>
          <dt>{item.term}</dt>
          <dd>{item.text}</dd>
        </div>
      ))}
    </dl>
  );
}

export function HowItWorks({ headingRef }: { headingRef?: Ref<HTMLHeadingElement> }) {
  return (
    <article className={styles.section} aria-labelledby="how-heading">
      <header className={styles.intro}>
        <h2 id="how-heading" ref={headingRef} tabIndex={-1} className={styles.title}>
          {C.heading}
        </h2>
        <p className={styles.lead}>{C.lead}</p>
      </header>

      <section className={styles.block} aria-labelledby="pipeline-heading">
        <h3 id="pipeline-heading" className={styles.subheading}>
          {C.pipeline.heading}
        </h3>
        <ol className={styles.pipeline}>
          {C.pipeline.steps.map((step) => (
            <li key={step.name} className={styles.step}>
              <p className={styles.stepName}>{step.name}</p>
              <p>{step.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className={styles.block} aria-labelledby="signals-heading">
        <h3 id="signals-heading" className={styles.subheading}>
          {C.signals.heading}
        </h3>
        <Terms items={C.signals.items} />
      </section>

      <section className={styles.block} aria-labelledby="choices-heading">
        <h3 id="choices-heading" className={styles.subheading}>
          {C.choices.heading}
        </h3>
        <Terms items={C.choices.items} />
      </section>

      <details className={styles.disclosure}>
        <summary className={styles.disclosureSummary}>{C.technical.heading}</summary>
        <Terms items={C.technical.items} />
      </details>
    </article>
  );
}
