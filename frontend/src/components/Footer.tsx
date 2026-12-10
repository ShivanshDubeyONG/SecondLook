// The colophon: the end of every page, as a full-width printed block (D56). Navy ink on Paper, a
// deeper separate surface on Night print. Three columns: the identity (mark, wordmark and the
// footer's honesty line), where it runs, and the copyright with the version in subordinate mono.
// Beneath them, "Limitations · 6" opens the six permanent limitations in a modal reading sheet
// (D58); the footer itself never expands. Every result keeps its own visible honesty line
// (Summary), so no result depends on the limitations being open.
import { useEffect, useRef, useState } from "react";
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import styles from "./Footer.module.css";
import { LimitationsDialog } from "./LimitationsDialog.tsx";

export function Footer({ limitations, version }: { limitations: readonly string[]; version: string | null }) {
  const F = COPY.footer;
  const [word = COPY.product, claim = ""] = F.tagline.split(" — ");
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const returnFocus = useRef(false);

  // Focus goes back to the trigger after the dialog has unmounted and the page is no longer inert.
  useEffect(() => {
    if (open || !returnFocus.current) return;
    returnFocus.current = false;
    trigger.current?.focus({ preventScroll: true });
  }, [open]);

  function close() {
    returnFocus.current = true;
    setOpen(false);
  }

  return (
    <footer className={styles.footer}>
      <div className={styles.inner}>
        <div className={styles.grid}>
          <p className={styles.sign}>
            <BrandMark size={40} className={styles.mark} />
            <span className={styles.signText}>
              <span className={styles.word}>{word}</span>
              <span className={styles.claim}>
                {" — "}
                {claim}
              </span>
            </span>
          </p>
          <p className={styles.local}>{F.local}</p>
          <div className={styles.credit}>
            <p>{F.copyright}</p>
            {version && <p className={`${styles.version ?? ""} mono`}>{F.version(version)}</p>}
          </div>
        </div>
        {limitations.length > 0 && (
          <div className={styles.limitations}>
            <button
              ref={trigger}
              type="button"
              className={styles.limitationsButton}
              aria-haspopup="dialog"
              aria-expanded={open}
              onClick={() => {
                setOpen(true);
              }}
            >
              <span className={styles.limitationsLabel}>{F.limitations}</span>{" "}
              <span className={`${styles.limitationsCount ?? ""} mono`}>{F.limitationsCount(limitations.length)}</span>
              <svg className={styles.open} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
                <path d="M5 3.5h7.5V11M12.5 3.5 4 12" />
              </svg>
            </button>
          </div>
        )}
      </div>
      {open && <LimitationsDialog limitations={limitations} onClose={close} />}
    </footer>
  );
}
