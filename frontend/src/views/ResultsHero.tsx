// The opening of the Results area: the deployed model's final-test AUROC at display size, with
// what it means, and the separation between the three answer states drawn as observed error
// bars. Every value comes from the generated results module; bars grow once on entry and are
// drawn at their final width under reduced motion.
import { motion, useReducedMotion } from "motion/react";
import type { RiskState } from "../api/types.ts";
import { StateGlyph } from "../components/StateGlyph.tsx";
import { RESULTS_COPY as C } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import styles from "./ResultsHero.module.css";

const ORDER = ["consistent", "uncertain", "high_risk"] as const;

export function ResultsHero() {
  const reduce = useReducedMotion() ?? false;
  const { finalTest } = RESULTS;
  const deployed = finalTest.methods.find((m) => m.deployed);
  const states = ORDER.map((id) => finalTest.states.find((s) => s.id === id)).filter((s) => s !== undefined);
  if (!deployed?.auroc) return null;
  return (
    <section className={styles.hero} aria-labelledby="results-hero-heading">
      <div className={`plate ${styles.metric ?? ""}`}>
        <h3 id="results-hero-heading" className={styles.kicker}>
          {C.hero.metricLabel}
        </h3>
        <p className={`${styles.big ?? ""} tabular`}>{deployed.auroc.value}</p>
        {deployed.auroc.low !== null && deployed.auroc.high !== null && (
          <p className={`${styles.interval ?? ""} mono`}>{C.hero.interval(deployed.auroc.low, deployed.auroc.high)}</p>
        )}
        <p className={styles.explain}>{C.hero.metricExplain}</p>
        <p className={styles.scope}>{C.hero.scope(finalTest.population.determinate.toLocaleString("en"))}</p>
      </div>
      <div className={styles.separation}>
        <p className={styles.kicker}>{C.hero.separationLabel}</p>
        <ol className={styles.bars}>
          {states.map((state, i) => {
            const error = state.observedError ? Number(state.observedError.value) : null;
            return (
              <li key={state.id} className={styles.row} data-state={state.id}>
                <p className={styles.state}>
                  <StateGlyph state={state.id as RiskState} size={16} />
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
      </div>
    </section>
  );
}
