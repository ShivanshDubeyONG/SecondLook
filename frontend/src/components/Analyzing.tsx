// The analyzing state: the drifting mark, one heading, one line, the real elapsed time and the
// static list of steps that run (D49). The server reports no progress, so no step is marked as
// current, nothing suggests a percentage, and there is no cancel control (inference cannot be
// cancelled).
import { useEffect, useState } from "react";
import { COPY } from "../copy.ts";
import { BrandMark } from "../graphics/BrandMark.tsx";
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
        <BrandMark size={40} live className={styles.mark} />
        <div className={styles.titles}>
          <h2 id="analyzing-heading" className={styles.heading}>
            {COPY.analyzing.heading}
          </h2>
          <p className={styles.line}>{COPY.analyzing.line}</p>
        </div>
        <p className={`${styles.elapsed ?? ""} mono`}>
          <span className="sr-only">{COPY.analyzing.elapsedLabel}: </span>
          {formatElapsed(seconds)}
        </p>
      </div>
      <div className={styles.activity} aria-hidden="true">
        <span className={styles.runner} />
      </div>
      <div className={styles.stages}>
        <p className={styles.stagesLabel}>{COPY.analyzing.stagesLabel}</p>
        <ol className={styles.stageList}>
          {COPY.analyzing.stages.map((stage, i) => (
            <li key={stage} className={styles.stage}>
              <span className={`${styles.stageNumber ?? ""} mono`} aria-hidden="true">
                {String(i + 1).padStart(2, "0")}
              </span>
              {stage}
            </li>
          ))}
        </ol>
        <p className={styles.note}>{COPY.analyzing.stagesNote}</p>
      </div>
      {seconds >= COPY.analyzing.longWaitAfterSeconds && <p className={styles.long}>{COPY.analyzing.longWait}</p>}
    </section>
  );
}
