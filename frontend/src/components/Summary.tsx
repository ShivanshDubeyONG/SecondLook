// The first layer of a result: the question shown quietly, the generated answer (labelled as the
// model's, and as unverified when the risk is high) on a full-width stage (the largest text on the page) with its token measurements drawn beneath it, then the
// state as a large marker with the estimated risk beside it, the served explanation, the served
// final-test observation and a way to ask another question. Evidence follows below.
import { useState, type ReactNode } from "react";
import type { About, AppResult } from "../api/types.ts";
import { COPY, answerHeadingFor } from "../copy.ts";
import { DisclosureButton } from "./Disclosure.tsx";
import { StateMarker } from "../graphics/StateMarker.tsx";
import { TokenField } from "../graphics/TokenField.tsx";
import { formatRisk } from "../lib/format.ts";
import { codePointLength } from "../lib/question.ts";
import { stageLedger } from "../lib/stages.ts";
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
  tagline: string;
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
  const riskValue = risk?.estimated_risk_of_incorrect_answer ?? null;

  return (
    <section className={styles.summary} data-state={state} aria-labelledby="answer-heading">
      {props.notice}
      <div className={styles.stage}>
        {result.question !== null && (
          <p className={styles.question} dir="auto">
            <span className={styles.questionLabel}>{COPY.result.questionLabel}</span>
            <span>{result.question}</span>
          </p>
        )}
        <h2 id="answer-heading" className={styles.label} tabIndex={-1}>
          {answerHeadingFor(state)}
        </h2>
        {answer ? (
          <p className={styles.answer} dir="auto" data-length={lengthClass(answer.text)}>
            {answer.text}
          </p>
        ) : (
          <p className={styles.noAnswer}>{COPY.cantTell.noAnswer}</p>
        )}
        {answer && answer.tokens.length > 0 && (
          <div className={styles.field}>
            <TokenField tokens={answer.tokens} />
            <p className={styles.fieldNote}>{COPY.result.fieldNote}</p>
          </div>
        )}
        {answer?.is_truncated && (
          <p className={styles.note}>{COPY.result.truncated(about.experiment.primary_generation.max_new_tokens)}</p>
        )}
        <span className={styles.horizon} aria-hidden="true" />
      </div>

      <div className={styles.verdict}>
        {/* The help note opens under the whole state row, outside its vertical centring, so opening
            it never moves the row or its trigger (D56). */}
        <div className={styles.stateColumn}>
          <div className={styles.state}>
            <StateMarker state={state} risk={riskValue} />
            <div className={styles.stateText}>
              <h3 id="state-heading" className={styles.stateLabel}>
                <span>{result.state.ui_label}</span>
              </h3>
              {state === "high_risk" && <p className={styles.instruction}>{COPY.result.highRiskInstruction}</p>}
              {risk && (
                <p className={styles.risk}>
                  {about.honesty.risk_label}: <strong className="mono">{formatRisk(risk.estimated_risk_of_incorrect_answer)}</strong>
                </p>
              )}
              {risk && (
                <DisclosureButton
                  label={COPY.result.riskHelpToggle}
                  open={helpOpen}
                  controls="risk-help"
                  onToggle={() => {
                    setHelpOpen((open) => !open);
                  }}
                />
              )}
            </div>
          </div>
          {risk && (
            <p id="risk-help" className={`${styles.note ?? ""} ${styles.riskHelp ?? ""}`} hidden={!helpOpen}>
              {about.honesty.risk_help}
            </p>
          )}
        </div>

        <div className={styles.explain}>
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
          {observation && (
            <p className={styles.observation}>
              <span className={styles.observationLabel}>{COPY.result.evaluationLabel}</span> <span>{observation}</span>
            </p>
          )}
          <p className={styles.honesty}>{props.tagline}</p>
          <div className={styles.actions}>
            <button type="button" className="btn" data-variant="primary" onClick={props.onAskAnother}>
              {COPY.result.askAnother}
            </button>
            {props.showSaved && <p className={styles.note}>{COPY.result.savedNote}</p>}
          </div>
        </div>
      </div>
    </section>
  );
}
