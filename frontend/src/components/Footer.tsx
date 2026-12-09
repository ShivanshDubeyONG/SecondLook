import { COPY } from "../copy.ts";
import styles from "./Footer.module.css";

export function Footer({ limitations, version }: { limitations: readonly string[]; version: string | null }) {
  return (
    <footer className={styles.footer}>
      {limitations.length > 0 && (
        <section aria-labelledby="limitations-heading" className={styles.limitations}>
          <h2 id="limitations-heading" className={styles.heading}>
            {COPY.footer.limitations}
          </h2>
          <ol className={styles.list}>
            {limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ol>
        </section>
      )}
      {version && <p className={styles.version}>{COPY.footer.version(version)}</p>}
    </footer>
  );
}
