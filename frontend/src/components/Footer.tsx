// The footer of every area: one compact line of identity (a short honesty line, where it runs, the
// version) and the six permanent limitations behind a native disclosure, closed by default on every
// page (D52). Every result keeps its own visible honesty line (Summary), so no result depends on the
// footer being open.
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import styles from "./Footer.module.css";

export function Footer({ limitations, version }: { limitations: readonly string[]; version: string | null }) {
  return (
    <footer className={styles.footer}>
      <div className={styles.bar}>
        <p className={styles.sign}>
          <BrandMark size={18} />
          <span className={styles.tagline}>{COPY.footer.tagline}</span>
        </p>
        <p className={styles.local}>{COPY.footer.local}</p>
        {version && <p className={`${styles.version ?? ""} mono`}>{COPY.footer.version(version)}</p>}
      </div>
      {limitations.length > 0 && (
        <details className={styles.limitations}>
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
