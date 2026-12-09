// The first thing a result shows: the question, the generated answer (the largest text on the
// page), the state with the estimated risk when there is one, the served explanation and the
// served final-test observation, and a way to ask another question. Evidence sits below, folded.
import { useState, type ReactNode } from "react";
import type { About, AppResult } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { formatRisk } from "../lib/format.ts";
import { codePointLength } from "../lib/question.ts";
import { stageLedger } from "../lib/stages.ts";
import { StateGlyph } from "./StateGlyph.tsx";
import styles from "./Summary.module.css";

function lengthClass(text: string): "short" | "medium" | "long" {
  const n = codePointLength(text);
  if (n <= 28) return "short";
  if (n <= 90) return "medium";
  return "long";
}

export function Summary(props: {
  result: AppResult;
  about: About;
  notice?: ReactNode;
  showSaved: boolean;
  onAskAnother: () => void;
}) {
  const { result, about } = props;
  const [helpOpen, setHelpOpen] = useState(false);
  const state = result.state.risk_state;
  const description = about.states.find((s) => s.risk_state === state)?.description;
  const observation = about.evaluation_context.states[state]?.observation;
  const { assessment, risk, answer } = result;
  const failed = stageLedger(result).find((s) => s.status === "failed");

  return (
    <section className={styles.summary} aria-labelledby="answer-heading">
      {props.notice}
      {result.question !== null && (
        <div className={styles.block}>
          <p className={styles.label}>{COPY.result.questionLabel}</p>
          <p className={styles.question} dir="auto">
            {result.question}
          </p>
        </div>
      )}

      <div className={styles.block}>
        <h2 id="answer-heading" className={styles.label} tabIndex={-1}>
          {COPY.result.answerHeading}
        </h2>
        {answer ? (
          <p className={styles.answer} dir="auto" data-length={lengthClass(answer.text)}>
            {answer.text}
          </p>
        ) : (
          <p className={styles.noAnswer}>{COPY.cantTell.noAnswer}</p>
        )}
        {answer?.is_truncated && (
          <p className={styles.note}>{COPY.result.truncated(about.experiment.primary_generation.max_new_tokens)}</p>
        )}
      </div>

      <div className={styles.state} data-state={state}>
        <h3 id="state-heading" className={styles.stateLabel}>
          <StateGlyph state={state} size={22} />
          <span>{result.state.ui_label}</span>
        </h3>
        {risk && (
          <p className={styles.risk}>
            {about.honesty.risk_label}: <strong className="tabular">{formatRisk(risk.estimated_risk_of_incorrect_answer)}</strong>{" "}
            <button
              type="button"
              className="link-button"
              aria-expanded={helpOpen}
              aria-controls="risk-help"
              onClick={() => {
                setHelpOpen((open) => !open);
              }}
            >
              {COPY.result.riskHelpToggle}
            </button>
          </p>
        )}
        {risk && (
          <p id="risk-help" className={styles.note} hidden={!helpOpen}>
            {about.honesty.risk_help}
          </p>
        )}
        {description && <p className={styles.description}>{description}</p>}
        {assessment.not_assessed_reason === "risk_failure" && <p className={styles.reason}>{COPY.cantTell.riskFailure}</p>}
        {assessment.not_assessed_reason === "pipeline_failure" && (
          <>
            {assessment.message && <p className={styles.reason}>{assessment.message}</p>}
            {failed && (
              <p className={styles.note}>
                {COPY.cantTell.failedStage}: {failed.label}
              </p>
            )}
          </>
        )}
        {observation && <p className={styles.observation}>{observation}</p>}
      </div>

      <div className={styles.actions}>
        <button type="button" className="btn" data-variant="primary" onClick={props.onAskAnother}>
          {COPY.result.askAnother}
        </button>
        {props.showSaved && <p className={styles.note}>{COPY.result.savedNote}</p>}
      </div>
    </section>
  );
}
