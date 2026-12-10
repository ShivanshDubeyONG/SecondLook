// The state as a large marker built from the product's two apertures. The first ring carries the
// state colour and glyph; the second ring, a thinner contour, is displaced in proportion to the
// estimated risk, so a low risk reads as two readings nearly in register and a high one as two
// readings pulled apart. Can't tell has no second ring and its first ring is broken: an incomplete
// circuit. Decorative: the state name and the risk are written beside it.
import { motion, useReducedMotion } from "motion/react";
import type { RiskState } from "../api/types.ts";
import styles from "./StateMarker.module.css";

export function StateMarker({ state, risk }: { state: RiskState; risk: number | null }) {
  const still = useReducedMotion() ?? false;
  const offset = risk === null ? 0 : 4 + Math.max(0, Math.min(1, risk)) * 40;
  return (
    <svg className={styles.marker} data-state={state} viewBox="0 0 140 112" aria-hidden="true" focusable="false">
      <circle className={styles.wash} cx="50" cy="56" r="40" />
      {risk !== null && (
        <motion.circle
          className={styles.second}
          cy="56"
          r="40"
          initial={still ? false : { cx: 50 }}
          animate={{ cx: 50 + offset }}
          transition={{ duration: 0.9, delay: 0.25, ease: [0.16, 1, 0.3, 1] }}
        />
      )}
      <circle className={styles.first} cx="50" cy="56" r="40" pathLength={100} />
      <g transform="translate(32 38) scale(1.5)">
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
