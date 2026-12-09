// Local history: saved-result summaries, newest first. Opening one replays it exactly as saved
// (no model runs). Deleting asks first; delete-all uses the frozen confirmation wording. A modal
// dialog: focus moves in on open, Tab stays inside, Escape or Close returns focus to History.
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { HistorySummary } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { formatRisk } from "../lib/format.ts";
import styles from "./HistoryDrawer.module.css";
import { StateGlyph } from "./StateGlyph.tsx";

export type HistoryState =
  | { kind: "loading" }
  | { kind: "ready"; records: HistorySummary[]; retention: number }
  | { kind: "unavailable" }
  | { kind: "error"; message: string };

/** Frozen wording (docs/UI_BEHAVIOUR.md §2). */
export const DELETE_ALL_CONFIRMATION =
  "Delete all saved results? This removes them from the local database but does not securely erase the disk.";

export function formatSavedAt(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function HistoryDrawer(props: {
  state: HistoryState;
  retentionLimit: number | null;
  replayingId: string | null;
  onClose: () => void;
  onOpenRecord: (recordId: string) => void;
  onDelete: (recordId: string) => Promise<boolean>;
  onDeleteAll: () => Promise<number | null>;
}) {
  const dialog = useRef<HTMLDivElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [confirmAll, setConfirmAll] = useState(false);
  const [message, setMessage] = useState("");

  useEffect(() => {
    closeButton.current?.focus();
    document.body.dataset.sheetOpen = "";
    return () => {
      delete document.body.dataset.sheetOpen;
    };
  }, []);

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      props.onClose();
      return;
    }
    if (event.key !== "Tab" || !dialog.current) return;
    const items = [...dialog.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
    const first = items[0];
    const last = items.at(-1);
    if (!first || !last) return;
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  const { state } = props;
  const records = state.kind === "ready" ? state.records : [];
  const retention = state.kind === "ready" ? state.retention : props.retentionLimit;

  return (
    <div className={styles.layer}>
      <div className={styles.scrim} aria-hidden="true" onClick={props.onClose} />
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- dialog-level Escape and Tab containment */}
      <div
        ref={dialog}
        className={styles.drawer}
        role="dialog"
        aria-modal="true"
        aria-labelledby="history-heading"
        aria-describedby="history-intro"
        onKeyDown={onKeyDown}
      >
        <div className={styles.head}>
          <h2 id="history-heading" className={styles.heading}>
            {COPY.history.heading}
          </h2>
          <button ref={closeButton} type="button" className="btn" data-size="small" onClick={props.onClose}>
            {COPY.history.close}
          </button>
        </div>
        <div className={styles.scroll}>
          <p id="history-intro" className={styles.intro}>
            {COPY.history.intro}
          </p>
          <p className={styles.privacy}>{COPY.ask.saveNotice}</p>
          {retention !== null && <p className={styles.retention}>{COPY.history.retention(retention)}</p>}

          {state.kind === "loading" && <p className={styles.status}>{COPY.history.loading}</p>}
          {state.kind === "unavailable" && (
            <p className={styles.problem} role="alert">
              {COPY.history.unavailable}
            </p>
          )}
          {state.kind === "error" && (
            <p className={styles.problem} role="alert">
              {state.message}
            </p>
          )}
          {state.kind === "ready" && records.length === 0 && (
            <div className={styles.empty}>
              <p>{COPY.history.empty}</p>
              <p className={styles.status}>{COPY.history.emptyHint}</p>
            </div>
          )}

          {records.length > 0 && (
            <ol className={styles.list}>
              {records.map((r) => {
                const question = r.question ?? "";
                const current = props.replayingId === r.record_id;
                return (
                  <li key={r.record_id} className={styles.item} data-state={r.risk_state} data-current={current || undefined}>
                    <p className={styles.state}>
                      <StateGlyph state={r.risk_state} size={16} />
                      <span>{r.ui_label}</span>
                      {r.estimated_risk_of_incorrect_answer !== null && (
                        <span className={`${styles.risk ?? ""} tabular`}>
                          {COPY.history.risk} {formatRisk(r.estimated_risk_of_incorrect_answer)}
                        </span>
                      )}
                    </p>
                    <p className={styles.question} dir="auto">
                      {question}
                    </p>
                    <p className={styles.answer} dir="auto">
                      {r.answer_text ?? COPY.history.noAnswer}
                    </p>
                    <p className={styles.meta}>
                      {COPY.history.savedAt} <time dateTime={r.created_at}>{formatSavedAt(r.created_at)}</time>
                      {current && <span className={styles.showing}> · {COPY.history.opened}</span>}
                    </p>
                    {confirming === r.record_id ? (
                      <div className={styles.confirm} role="group" aria-label={COPY.history.deleteConfirm}>
                        <p>{COPY.history.deleteConfirm}</p>
                        <div className={styles.actions}>
                          <button
                            type="button"
                            className="btn"
                            data-variant="danger"
                            data-size="small"
                            onClick={() => {
                              void props.onDelete(r.record_id).then((ok) => {
                                setConfirming(null);
                                if (ok) setMessage(COPY.history.deleted);
                                closeButton.current?.focus();
                              });
                            }}
                          >
                            {COPY.history.deleteYes}
                          </button>
                          <button
                            type="button"
                            className="btn"
                            data-size="small"
                            onClick={() => {
                              setConfirming(null);
                            }}
                          >
                            {COPY.history.cancel}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className={styles.actions}>
                        <button
                          type="button"
                          className="btn"
                          data-size="small"
                          aria-label={COPY.history.openLabel(question)}
                          onClick={() => {
                            props.onOpenRecord(r.record_id);
                          }}
                        >
                          {COPY.history.open}
                        </button>
                        <button
                          type="button"
                          className="btn"
                          data-size="small"
                          aria-label={COPY.history.deleteLabel(question)}
                          onClick={() => {
                            setConfirmAll(false);
                            setConfirming(r.record_id);
                          }}
                        >
                          {COPY.history.delete}
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ol>
          )}
        </div>

        <div className={styles.foot}>
          <p className="sr-only" aria-live="polite">
            {message}
          </p>
          {message && (
            <p className={styles.status} aria-hidden="true">
              {message}
            </p>
          )}
          {records.length > 0 &&
            (confirmAll ? (
              <div className={styles.confirm} role="group" aria-label={COPY.history.deleteAll}>
                <p>{DELETE_ALL_CONFIRMATION}</p>
                <div className={styles.actions}>
                  <button
                    type="button"
                    className="btn"
                    data-variant="danger"
                    data-size="small"
                    onClick={() => {
                      void props.onDeleteAll().then((n) => {
                        setConfirmAll(false);
                        if (n !== null) setMessage(COPY.history.deletedAll(n));
                        closeButton.current?.focus();
                      });
                    }}
                  >
                    {COPY.history.deleteAllYes}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    data-size="small"
                    onClick={() => {
                      setConfirmAll(false);
                    }}
                  >
                    {COPY.history.cancel}
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                className="btn"
                data-size="small"
                onClick={() => {
                  setConfirming(null);
                  setConfirmAll(true);
                }}
              >
                {COPY.history.deleteAll}
              </button>
            ))}
        </div>
      </div>
    </div>
  );
}
