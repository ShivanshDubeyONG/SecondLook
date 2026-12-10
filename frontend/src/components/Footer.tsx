// The colophon: the end of every page, as a full-width printed block (D56). Navy ink on Paper, a
// deeper separate surface on Night print. Three columns: the identity (mark, wordmark and the
// footer's honesty line), where it runs, and the authorship with the version in subordinate mono.
// Beneath them, the six permanent limitations behind the shared disclosure, closed by default on
// every page (D52), open as an indexed note. Every result keeps its own visible honesty line
// (Summary), so no result depends on the footer being open.
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
import { Disclosure } from "./Disclosure.tsx";
import styles from "./Footer.module.css";

export function Footer({ limitations, version }: { limitations: readonly string[]; version: string | null }) {
  const F = COPY.footer;
  const [word = COPY.product, claim = ""] = F.tagline.split(" — ");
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
            <p>{F.builtBy}</p>
            <p>{F.copyright}</p>
            {version && <p className={`${styles.version ?? ""} mono`}>{F.version(version)}</p>}
          </div>
        </div>
        {limitations.length > 0 && (
          <Disclosure
            label={F.limitations}
            count={F.limitationsCount(limitations.length)}
            className={styles.limitations}
            bodyClassName={styles.limitationsBody}
          >
            <ol className={styles.list} aria-label={F.limitations}>
              {limitations.map((item, i) => (
                <li key={item}>
                  <span className={`${styles.n ?? ""} mono`} aria-hidden="true">
                    {String(i + 1).padStart(2, "0")}
                  </span>
                  <span>{item}</span>
                </li>
              ))}
            </ol>
          </Disclosure>
        )}
      </div>
    </footer>
  );
}
