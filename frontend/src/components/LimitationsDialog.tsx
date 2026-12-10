// The six permanent limitations as a modal reading sheet (D58), opened from the footer of every
// page. It follows the History dialog's conventions: focus moves to Close on open, Tab stays
// inside, Escape, Close or a click on the backdrop closes it, and the caller returns focus to the
// trigger. While it is open the rest of the page is inert (not focusable or clickable) and does not
// scroll; opening and closing change neither the URL nor the scroll position. The sentences are
// the served `honesty.limitations`, word for word, in one numbered list.
import { useEffect, useRef, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { COPY } from "../copy.ts";
import styles from "./LimitationsDialog.module.css";

const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function LimitationsDialog({ limitations, onClose }: { limitations: readonly string[]; onClose: () => void }) {
  const layer = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDivElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeButton.current?.focus({ preventScroll: true });
    document.body.dataset.sheetOpen = "";
    // Everything outside the dialog becomes inert while it is open.
    const others = [...document.body.children].filter(
      (el): el is HTMLElement => el instanceof HTMLElement && el !== layer.current && !el.inert,
    );
    for (const el of others) el.inert = true;
    return () => {
      delete document.body.dataset.sheetOpen;
      for (const el of others) el.inert = false;
    };
  }, []);

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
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

  const L = COPY.limitationsDialog;
  return createPortal(
    <div ref={layer} className={styles.layer} data-testid="limitations-layer">
      <div className={styles.backdrop} aria-hidden="true" data-testid="limitations-backdrop" onClick={onClose} />
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- dialog-level Escape and Tab containment */}
      <div
        ref={dialog}
        className={styles.sheet}
        role="dialog"
        aria-modal="true"
        aria-labelledby="limitations-heading"
        onKeyDown={onKeyDown}
      >
        <div className={styles.head}>
          <h2 id="limitations-heading" className={styles.heading}>
            {L.heading}
          </h2>
          <button ref={closeButton} type="button" className="btn" data-size="small" onClick={onClose}>
            {L.close}
          </button>
        </div>
        {/* On short screens the list scrolls, so the region must be reachable by keyboard (WCAG 2.1.1). */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex */}
        <div className={styles.body} role="region" aria-labelledby="limitations-heading" tabIndex={0} data-testid="limitations-body">
          <ol className={styles.list} aria-label={L.heading}>
            {limitations.map((item, i) => (
              <li key={item}>
                <span className={`${styles.n ?? ""} mono`} aria-hidden="true">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </div>,
    document.body,
  );
}
