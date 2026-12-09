// The analyzing state: one heading, one line, the real elapsed time and an indeterminate activity
// rule. The server reports no progress, so nothing here suggests a percentage or an active stage,
// and there is no cancel control (inference cannot be cancelled).
import { useEffect, useState } from "react";
import { COPY } from "../copy.ts";
import { formatElapsed } from "../lib/format.ts";
import styles from "./Analyzing.module.css";

export function Analyzing({ startedAt }: { startedAt: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => {
      setNow(Date.now());
    }, 1000);
    return () => {
      clearInterval(timer);
    };
  }, []);
  const seconds = (now - startedAt) / 1000;
  return (
    <section className={styles.analyzing} aria-labelledby="analyzing-heading" aria-busy="true">
      <div className={styles.head}>
        <h2 id="analyzing-heading" className={styles.heading}>
          {COPY.analyzing.heading}
        </h2>
        <p className={`${styles.elapsed ?? ""} tabular`}>
          <span className="sr-only">{COPY.analyzing.elapsedLabel}: </span>
          {formatElapsed(seconds)}
        </p>
      </div>
      <div className={styles.activity} aria-hidden="true">
        <span className={styles.runner} />
      </div>
      <p className={styles.line}>{COPY.analyzing.line}</p>
      {seconds >= COPY.analyzing.longWaitAfterSeconds && <p className={styles.note}>{COPY.analyzing.longWait}</p>}
    </section>
  );
}
