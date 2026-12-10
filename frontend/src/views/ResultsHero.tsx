// The opening of the Evidence area (D58): what the system achieved, before any theory.
// - Highlights: the deployed token-only risk's final-test AUROC at poster size, with AUPRC (beside
//   the prevalence a random ranking would score) and equal-mass ECE as the two supporting results,
//   on one plate. Not a grid of equal cards: one dominant number, two subordinate ones.
// - Separation: the observed error of each answer state, as bars on one 0–1 scale.
// Every value is read from the generated results module (results.gen.ts, checked against the
// tracked reports); nothing is typed or derived here beyond the determinate count. Bars grow once
// on entry and are drawn at their final width under reduced motion.
import { motion, useReducedMotion } from "motion/react";
import type { RiskState } from "../api/types.ts";
import { StateGlyph } from "../components/StateGlyph.tsx";
import { RESULTS_COPY as C } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import type { Estimate } from "../results/types.ts";
import styles from "./ResultsHero.module.css";

const ORDER = ["consistent", "uncertain", "high_risk"] as const;

function Supporting({ label, estimate, explain, id }: { label: string; estimate: Estimate; explain: string; id: string }) {
  return (
    <div className={styles.support} data-metric={id}>
      <dt className={styles.kicker}>{label}</dt>
      <dd className={`${styles.mid ?? ""} tabular`}>{estimate.value}</dd>
      {estimate.low !== null && estimate.high !== null && (
        <dd className={`${styles.interval ?? ""} mono`}>{C.hero.interval(estimate.low, estimate.high)}</dd>
      )}
      <dd className={styles.explain}>{explain}</dd>
    </div>
  );
}

export function ResultsHero() {
  const reduce = useReducedMotion() ?? false;
  const { finalTest } = RESULTS;
  const pop = finalTest.population;
  const deployed = finalTest.methods.find((m) => m.deployed);
  const states = ORDER.map((id) => finalTest.states.find((s) => s.id === id)).filter((s) => s !== undefined);
  if (!deployed?.auroc) return null;
  return (
    <>
      <section className={`plate ${styles.highlights ?? ""}`} aria-labelledby="results-hero-heading" data-testid="highlights">
        <h3 id="results-hero-heading" className={styles.bandTitle}>
          {C.hero.heading}
        </h3>
        <dl className={styles.metrics}>
          <div className={styles.lead} data-metric="auroc">
            <dt className={styles.kicker}>{C.hero.metricLabel}</dt>
            <dd className={`${styles.big ?? ""} tabular`}>{deployed.auroc.value}</dd>
            {deployed.auroc.low !== null && deployed.auroc.high !== null && (
              <dd className={`${styles.interval ?? ""} mono`}>{C.hero.interval(deployed.auroc.low, deployed.auroc.high)}</dd>
            )}
            <dd className={styles.explain}>{C.hero.metricExplain}</dd>
          </div>
          {deployed.auprc && pop.incorrectPrevalence && (
              <Supporting id="auprc" label={C.hero.auprcLabel} estimate={deployed.auprc} explain={C.hero.auprcExplain(pop.incorrectPrevalence.value)} />
            )}
            {deployed.eceEqualMass && (
              <Supporting id="ece" label={C.hero.eceLabel} estimate={deployed.eceEqualMass} explain={C.hero.eceExplain} />
            )}
        </dl>
        <p className={styles.scope}>{C.hero.scope(pop.determinate.toLocaleString("en"), pop.records.toLocaleString("en"))}</p>
      </section>

      <section className={styles.separation} aria-labelledby="separation-heading" data-testid="separation">
        <h3 id="separation-heading" className={styles.bandTitle}>
          {C.hero.separationLabel}
        </h3>
        <ol className={styles.bars}>
          {states.map((state, i) => {
            const error = state.observedError ? Number(state.observedError.value) : null;
            return (
              <li key={state.id} className={styles.row} data-state={state.id}>
                <p className={styles.state}>
                  <StateGlyph state={state.id as RiskState} size={18} />
                  <span>{state.label}</span>
                </p>
                <span className={styles.track} aria-hidden="true">
                  {error !== null && (
                    <motion.span
                      className={styles.fill}
                      initial={reduce ? false : { scaleX: 0 }}
                      whileInView={{ scaleX: 1 }}
                      viewport={{ once: true, margin: "-40px" }}
                      transition={{ duration: 0.9, delay: 0.15 + i * 0.12, ease: [0.16, 1, 0.3, 1] }}
                      style={{ width: `${String(error * 100)}%` }}
                    />
                  )}
                </span>
                <p className={styles.value}>
                  <span className={`${styles.error ?? ""} mono`}>{state.observedError?.value ?? "n/a"}</span>
                  <span className={styles.count}>
                    {C.hero.count(state.incorrect.toLocaleString("en"), (state.correct + state.incorrect).toLocaleString("en"))}
                  </span>
                </p>
              </li>
            );
          })}
        </ol>
        <p className={styles.note}>{C.hero.separationNote}</p>
      </section>
    </>
  );
}
