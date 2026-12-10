// The footer of every area: one compact line of identity (the honesty line, where it runs, the
// version) and the six permanent limitations behind a native disclosure. The disclosure opens by
// default while an analysis result is on screen, so every result still shows the limitations
// (docs/UI_BEHAVIOUR.md §1, D51); elsewhere it starts closed and is one click away.
import { useState } from "react";
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import styles from "./Footer.module.css";

export function Footer({
  tagline,
  limitations,
  version,
  limitationsOpen,
}: {
  tagline: string;
  limitations: readonly string[];
  version: string | null;
  /** Open the limitations by default (while a result is shown). The reader can still close them. */
  limitationsOpen: boolean;
}) {
  const [open, setOpen] = useState(limitationsOpen);
  // Re-apply the default whenever it changes (a result appears or goes away); the reader's own
  // toggling holds until then.
  const [appliedDefault, setAppliedDefault] = useState(limitationsOpen);
  if (appliedDefault !== limitationsOpen) {
    setAppliedDefault(limitationsOpen);
    setOpen(limitationsOpen);
  }

  return (
    <footer className={styles.footer}>
      <div className={styles.bar}>
        <p className={styles.sign}>
          <BrandMark size={18} />
          <span className={styles.tagline}>{`${COPY.product} — ${tagline}`}</span>
        </p>
        <p className={styles.local}>{COPY.footer.local}</p>
        {version && <p className={`${styles.version ?? ""} mono`}>{COPY.footer.version(version)}</p>}
      </div>
      {limitations.length > 0 && (
        <details
          className={styles.limitations}
          open={open}
          onToggle={(event) => {
            setOpen(event.currentTarget.open);
          }}
        >
          <summary className={styles.summary}>
            <span id="limitations-heading">{COPY.footer.limitations}</span>
            <span className={`${styles.count ?? ""} mono`}>{COPY.footer.limitationsCount(limitations.length)}</span>
          </summary>
          <ol className={styles.list} aria-labelledby="limitations-heading">
            {limitations.map((item, i) => (
              <li key={item}>
                <span className={`${styles.n ?? ""} mono`} aria-hidden="true">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </footer>
  );
}
