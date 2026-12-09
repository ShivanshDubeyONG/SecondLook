// The state as a large marker built from the product's two apertures. The first ring carries the
// state colour and glyph; the second ring is displaced in proportion to the estimated risk, so a
// low risk reads as two nearly coincident readings and a high one as two readings drifting apart.
// Decorative: the state name and the risk are written beside it. Can't tell has no second ring.
import { motion } from "motion/react";
import type { RiskState } from "../api/types.ts";
import styles from "./StateMarker.module.css";

export function StateMarker({ state, risk }: { state: RiskState; risk: number | null }) {
  const offset = risk === null ? 0 : 6 + Math.max(0, Math.min(1, risk)) * 34;
  return (
    <svg className={styles.marker} data-state={state} viewBox="0 0 132 112" aria-hidden="true" focusable="false">
      {risk !== null && (
        <motion.circle
          className={styles.second}
          cy="52"
          r="38"
          initial={{ cx: 50 }}
          animate={{ cx: 50 + offset }}
          transition={{ duration: 0.9, delay: 0.2, ease: [0.16, 1, 0.3, 1] }}
        />
      )}
      <circle className={styles.first} cx="50" cy="52" r="38" />
      <g transform="translate(32 34) scale(1.5)">
        {state === "consistent" && <circle cx="12" cy="12" r="7.5" className={styles.fill} />}
        {state === "uncertain" && (
          <>
            <circle cx="12" cy="12" r="7" className={styles.stroke} />
            <path d="M12 5 A7 7 0 0 0 12 19 Z" className={styles.fill} />
          </>
        )}
        {state === "high_risk" && <path d="M12 3.5 L21 19.5 H3 Z" className={styles.fill} />}
        {state === "not_assessed" && (
          <>
            <circle cx="12" cy="12" r="7" className={styles.stroke} />
            <path d="M7 17 L17 7" className={styles.stroke} />
          </>
        )}
      </g>
    </svg>
  );
}
