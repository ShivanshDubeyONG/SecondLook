// Why the deployed model is token-only, as a measurement strip: the gain the frozen rule required,
// the gain observed on training and the final-test gain, on one linear AUROC-difference scale that
// starts at zero. Every value is read from the generated results module. The scale note, the exact
// rule and its identifier, the log-loss condition and the longer explanation are behind "Protocol
// detail"; only the interval note stays under the chart.
import type { CSSProperties } from "react";
import { RESULTS_COPY } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import { Disclosure } from "../components/Disclosure.tsx";
import styles from "./Editorial.module.css";

const C = RESULTS_COPY.selection;
/** The drawn range of AUROC gain. Chosen to hold the required gain and every interval end. */
const SCALE_MAX = 0.006;
const TICKS = ["0", "+0.002", "+0.004", "+0.006"];

const signed = (value: string) => (/^[+-]/.test(value) ? value : `+${value}`);
const at = (value: string): CSSProperties => ({ left: `${String((Number(value) / SCALE_MAX) * 100)}%` });
const span = (low: string, high: string): CSSProperties => ({
  left: `${String((Number(low) / SCALE_MAX) * 100)}%`,
  width: `${String(((Number(high) - Number(low)) / SCALE_MAX) * 100)}%`,
});

export function SelectionDecision() {
  const { selection, finalTest } = RESULTS;
  const gap = selection.combinedMinusTokenOnly;
  const test = finalTest.combinedMinusTokenOnlyAuroc;
  const required = selection.minDeltaAuroc;
  const threshold = <span className={styles.threshold} style={at(required)} />;

  return (
    <section className={styles.decisionBlock} aria-labelledby="selection-heading" data-testid="selection">
      <h3 id="selection-heading" className={styles.decisionHeading}>
        {C.heading}
      </h3>
      <p className={styles.decisionLead}>{C.lead(required)}</p>

      <figure className={styles.decision} data-testid="selection-strip">
        <figcaption className={styles.decisionAxis}>{C.axis}</figcaption>
        <dl className={styles.dRows}>
          <div className={styles.dRow} data-row="required">
            <dt>{C.required}</dt>
            <dd className={styles.dTrack} aria-hidden="true">
              {threshold}
              <span className={styles.requiredMark} style={at(required)} />
            </dd>
            <dd className={`${styles.dValue ?? ""} mono`}>{signed(required)}</dd>
          </div>
          <div className={styles.dRow} data-row="training">
            <dt>{C.training}</dt>
            <dd className={styles.dTrack} aria-hidden="true">
              {threshold}
              <span className={styles.dInterval} style={span(gap.low, gap.high)} />
              <span className={styles.dDot} style={at(gap.deltaAuroc)} />
            </dd>
            <dd className={`${styles.dValue ?? ""} mono`}>
              {gap.deltaAuroc} <span className={styles.dInt}>[{gap.low}, {gap.high}]</span>
            </dd>
          </div>
          {test?.low != null && test.high != null && (
            <div className={styles.dRow} data-row="test">
              <dt>
                {C.test}
                <span className={styles.dNote}>{C.testNote}</span>
              </dt>
              <dd className={styles.dTrack} aria-hidden="true">
                {threshold}
                <span className={styles.dInterval} data-reported="" style={span(test.low, test.high)} />
                <span className={styles.dDot} data-reported="" style={at(test.value)} />
              </dd>
              <dd className={`${styles.dValue ?? ""} mono`}>
                {signed(test.value)}{" "}
                <span className={styles.dInt}>
                  [{signed(test.low)}, {signed(test.high)}]
                </span>
              </dd>
            </div>
          )}
        </dl>
        <div className={`${styles.dTicks ?? ""} mono`} aria-hidden="true">
          <span />
          <span className={styles.dTickRow}>
            {TICKS.map((t, i) => (
              <span key={t} style={{ left: `${String((i / (TICKS.length - 1)) * 100)}%` }}>
                {t}
              </span>
            ))}
          </span>
          <span />
        </div>
        <p className={styles.dCaption}>{C.intervalNote}</p>
      </figure>

      <p className={styles.verdict}>
        <span className={styles.verdictLabel}>{C.decisionLabel}</span>
        <strong className={styles.verdictValue}>{C.decision}</strong>
        <span className={styles.verdictWhy}>{C.decisionWhy(gap.deltaAuroc, required)}</span>
      </p>

      <Disclosure label={C.protocol} variant="inline" className={styles.more}>
        <ul className={styles.protocol}>
          <li>{C.axisNote}</li>
          <li>{C.selectedOnTraining(selection.rule, required)}</li>
          <li>{C.trainingGap(gap.deltaAuroc, gap.low, gap.high, required)}</li>
          <li>{C.logLoss(gap.deltaLogLoss)}</li>
          {test?.low != null && test.high != null && <li>{C.testGap(test.value, test.low, test.high)}</li>}
          <li>{C.semantic}</li>
        </ul>
      </Disclosure>
    </section>
  );
}
