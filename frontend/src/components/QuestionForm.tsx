// The question field: one logical line (Enter submits, pasted breaks become spaces), counted in
// code points, validated as the backend validates it, never altered beyond that. The question
// itself is owned by the page so a saved result's "Ask again" can refill it.
import { useId, useState, type ClipboardEvent, type KeyboardEvent } from "react";
import { COPY } from "../copy.ts";
import { checkQuestion, codePointLength, counterVisible, sanitizePaste } from "../lib/question.ts";
import styles from "./QuestionForm.module.css";

// Line breaks can still arrive by drag and drop (not only by paste).
const LINE_BREAKS = new RegExp("\\r\\n|[\\r\\n\\u2028\\u2029]", "g");

export function QuestionForm(props: {
  question: string;
  onQuestion: (question: string) => void;
  /** From GET /v1/about; null until it has answered. */
  maxLength: number | null;
  canAnalyze: boolean;
  analyzing: boolean;
  blockedMessage: string | null;
  /** The block is a model-load failure: shown as an alert with what to do about it (D58). */
  blockedFailure?: boolean;
  save: boolean;
  onSave: (save: boolean) => void;
  /** Why saving is unavailable, or null when it is available. */
  saveUnavailable: string | null;
  saveNotice: string;
  onAnalyze: (question: string) => void;
}) {
  const { question } = props;
  const [pasteNote, setPasteNote] = useState(false);
  const ids = useId();
  const max = props.maxLength ?? Number.POSITIVE_INFINITY;
  const check = checkQuestion(question, max);
  const length = codePointLength(question);
  const showCounter = props.maxLength !== null && counterVisible(length, props.maxLength);
  const ready = check.kind === "ok" && props.canAnalyze && !props.analyzing;

  let error: string | null = null;
  if (check.kind === "invalid_characters") error = COPY.ask.invalidCharacters;
  if (check.kind === "too_long") error = COPY.ask.tooLong(check.length, max);

  function submit() {
    if (ready) props.onAnalyze(question);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  function onPaste(event: ClipboardEvent<HTMLTextAreaElement>) {
    const pasted = event.clipboardData.getData("text/plain");
    const cleaned = sanitizePaste(pasted);
    if (!cleaned.changed) return;
    event.preventDefault();
    const field = event.currentTarget;
    const start = field.selectionStart;
    const end = field.selectionEnd;
    const next = question.slice(0, start) + cleaned.text + question.slice(end);
    props.onQuestion(next);
    setPasteNote(true);
    requestAnimationFrame(() => {
      field.setSelectionRange(start + cleaned.text.length, start + cleaned.text.length);
    });
  }

  const describedBy = [
    `${ids}-scope`,
    showCounter ? `${ids}-counter` : null,
    error ? `${ids}-error` : null,
    pasteNote ? `${ids}-paste` : null,
    props.blockedMessage ? `${ids}-blocked` : null,
  ]
    .filter(Boolean)
    .join(" ");

  const saveDisabled = props.saveUnavailable !== null || props.analyzing;

  return (
    <form
      className={styles.form}
      aria-busy={props.analyzing || undefined}
      aria-labelledby={`${ids}-label`}
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label id={`${ids}-label`} htmlFor="question" className={styles.label}>
        {COPY.ask.label}
      </label>
      <div className={styles.row}>
        <textarea
          id="question"
          name="question"
          className={styles.field}
          rows={1}
          value={question}
          placeholder={COPY.ask.placeholder}
          disabled={props.analyzing}
          spellCheck
          autoComplete="off"
          dir="auto"
          aria-describedby={describedBy || undefined}
          aria-invalid={error ? true : undefined}
          onChange={(event) => {
            // Line breaks can still arrive by drag and drop; keep the question one line.
            props.onQuestion(event.target.value.replace(LINE_BREAKS, " "));
          }}
          onKeyDown={onKeyDown}
          onPaste={onPaste}
        />
        <button type="submit" className={`btn ${styles.analyze ?? ""}`} data-variant="primary" disabled={!ready}>
          {COPY.ask.analyze}
          <svg className={styles.arrow} viewBox="0 0 20 20" aria-hidden="true" focusable="false">
            <path d="M4 10h11M11 5.5 15.5 10 11 14.5" />
          </svg>
        </button>
      </div>
      {showCounter && (
        <div className={styles.meta}>
          <p id={`${ids}-counter`} className={styles.counter} data-over={check.kind === "too_long" || undefined}>
            <span aria-hidden="true" className="tabular">
              {COPY.ask.counter(length, max)}
            </span>
            <span className="sr-only">{COPY.ask.counterSpoken(length, max)}</span>
          </p>
        </div>
      )}
      {error && (
        <p id={`${ids}-error`} className={styles.error} role="alert">
          {error}
        </p>
      )}
      {pasteNote && (
        <p id={`${ids}-paste`} className={styles.note}>
          {COPY.ask.pasteNote}
        </p>
      )}
      {props.blockedMessage &&
        (props.blockedFailure ? (
          <div id={`${ids}-blocked`} className={styles.blocked} data-failure="" role="alert">
            <p className={styles.blockedText}>{props.blockedMessage}</p>
            <p>{COPY.readiness.unavailableHint}</p>
          </div>
        ) : (
          <p id={`${ids}-blocked`} className={styles.blocked}>
            {props.blockedMessage}
          </p>
        ))}
      <p id={`${ids}-scope`} className={styles.scope}>
        {COPY.ask.scope}
      </p>
      <div className={styles.options}>
        <label className={styles.save} data-disabled={saveDisabled || undefined}>
          <input
            type="checkbox"
            checked={props.save && props.saveUnavailable === null}
            disabled={saveDisabled}
            aria-describedby={`${ids}-save`}
            onChange={(event) => {
              props.onSave(event.target.checked);
            }}
          />
          <span>{COPY.ask.save}</span>
        </label>
        <p id={`${ids}-save`} className={styles.saveNote}>
          {props.saveUnavailable ?? props.saveNotice}
        </p>
      </div>
    </form>
  );
}
