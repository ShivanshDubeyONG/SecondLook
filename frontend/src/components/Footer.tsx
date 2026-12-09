// The footer of every area: the honesty line, the six permanent limitations and the version.
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import styles from "./Footer.module.css";

export function Footer({
  tagline,
  limitations,
  version,
}: {
  tagline: string;
  limitations: readonly string[];
  version: string | null;
}) {
  return (
    <footer className={styles.footer}>
      <div className={styles.sign}>
        <BrandMark size={20} />
        <p className={styles.tagline}>{`${COPY.product} — ${tagline}`}</p>
      </div>
      {limitations.length > 0 && (
        <section aria-labelledby="limitations-heading" className={styles.limitations}>
          <h2 id="limitations-heading" className={styles.heading}>
            {COPY.footer.limitations}
          </h2>
          <ol className={styles.list}>
            {limitations.map((item, i) => (
              <li key={item}>
                <span className={`${styles.n ?? ""} mono`} aria-hidden="true">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ol>
        </section>
      )}
      {version && <p className={`${styles.version ?? ""} mono`}>{COPY.footer.version(version)}</p>}
    </footer>
  );
}
