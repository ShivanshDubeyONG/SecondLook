// The current-analysis ribbon (D56), at the top of How it works and the Failure lab while a completed
// analysis exists: the question, the model answer and the state, with a link back to the result. It
// uses only the result's own values and makes no claim about it. How it works adds "Applied to this
// answer": values read straight from the result (token count, most surprising token, meaning groups,
// largest group, estimated risk). The Failure lab adds one neutral line: the analysis cannot rule out
// the known failure modes; no failure mode is diagnosed.
import { motion } from "motion/react";
import type { MouseEvent } from "react";
import type { AppResult } from "../api/types.ts";
import { COPY, answerHeadingFor } from "../copy.ts";
import { notableTokens } from "../lib/evidence.ts";
import { formatNats, formatRisk } from "../lib/format.ts";
import styles from "./AnalysisRibbon.module.css";
import { StateGlyph } from "./StateGlyph.tsx";

const R = COPY.ribbon;

function applied(result: AppResult): { label: string; value: string }[] {
  const facts: { label: string; value: string }[] = [];
  const answer = result.answer;
  if (answer) {
    const ordinary = answer.tokens.filter((t) => !t.is_special_token);
    facts.push({ label: R.tokens, value: String(ordinary.length) });
    const surprising = notableTokens(answer.tokens).surprisal;
    if (surprising) {
      facts.push({
        label: R.surprising,
        value: `“${surprising.token_text.trim() || surprising.token_text}” · ${formatNats(surprising.surprisal)}`,
      });
    }
  }
  const semantic = result.semantic;
  if (semantic && semantic.clusters.length > 0) {
    const total = semantic.features.sample_count;
    const largest = Math.max(...semantic.clusters.map((c) => c.size));
    facts.push({ label: R.groups, value: String(semantic.clusters.length) });
    facts.push({ label: R.agreement, value: R.of(largest, total) });
  }
  if (result.risk) facts.push({ label: R.risk, value: formatRisk(result.risk.estimated_risk_of_incorrect_answer) });
  return facts;
}

export function AnalysisRibbon({
  result,
  variant,
  onReturn,
}: {
  result: AppResult;
  variant: "how" | "lab";
  onReturn: () => void;
}) {
  const state = result.state.risk_state;
  const facts = variant === "how" ? applied(result) : [];
  return (
    <motion.aside
      className={styles.ribbon}
      data-state={state}
      aria-labelledby="ribbon-label"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.32, delay: 0.12 }}
    >
      <div className={styles.main}>
        <p id="ribbon-label" className={`${styles.kicker ?? ""} mono`}>
          {R.label}
        </p>
        <div className={styles.what}>
          {result.question !== null && (
            <p className={styles.question} dir="auto">
              <span className={`${styles.fieldLabel ?? ""} mono`}>{COPY.result.questionLabel}</span>
              <span className={styles.clamp}>{result.question}</span>
            </p>
          )}
          <p className={styles.answer} dir="auto">
            <span className={`${styles.fieldLabel ?? ""} mono`}>{answerHeadingFor(state)}</span>
            <span className={styles.clamp}>{result.answer ? result.answer.text : COPY.cantTell.noAnswer}</span>
          </p>
        </div>
        <p className={styles.state}>
          <span className={`${styles.fieldLabel ?? ""} mono`}>{R.state}</span>
          <span className={styles.stateValue}>
            <StateGlyph state={state} size={18} />
            <span>{result.state.ui_label}</span>
          </span>
        </p>
        <a
          className={styles.back}
          href="#analyze"
          onClick={(event: MouseEvent<HTMLAnchorElement>) => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
            event.preventDefault();
            onReturn();
          }}
        >
          <svg viewBox="0 0 16 16" aria-hidden="true" focusable="false">
            <path d="M13 8H4M7.5 4.5L4 8l3.5 3.5" />
          </svg>
          <span>{R.returnAction}</span>
        </a>
      </div>
      {variant === "lab" && <p className={styles.note}>{R.labNote}</p>}
      {facts.length > 0 && (
        <div className={styles.applied}>
          <p className={`${styles.kicker ?? ""} mono`}>{R.applied}</p>
          <dl className={styles.facts}>
            {facts.map((f) => (
              <div key={f.label}>
                <dt>{f.label}</dt>
                <dd className="mono" dir="auto">
                  {f.value}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </motion.aside>
  );
}
