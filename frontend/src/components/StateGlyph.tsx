// Decorative state glyphs: ● consistent, ◐ uncertain, ▲ high risk, ⊘ can't tell. The state
// text next to the glyph is the accessible name; the glyph is hidden from assistive technology.
import type { RiskState } from "../api/types.ts";
import styles from "./StateGlyph.module.css";

export function StateGlyph({ state, size = 22 }: { state: RiskState; size?: number }) {
  return (
    <svg
      className={`${styles.glyph ?? ""} ${styles[state] ?? ""}`}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
      data-state={state}
    >
      {state === "consistent" && <circle cx="12" cy="12" r="8" className={styles.fill} />}
      {state === "uncertain" && (
        <>
          <circle cx="12" cy="12" r="7.25" className={styles.stroke} />
          <path d="M12 4.75 A7.25 7.25 0 0 0 12 19.25 Z" className={styles.fill} />
        </>
      )}
      {state === "high_risk" && <path d="M12 3.5 L21 19.5 H3 Z" className={styles.fill} />}
      {state === "not_assessed" && (
        <>
          <circle cx="12" cy="12" r="7.25" className={styles.stroke} />
          <path d="M6.9 17.1 L17.1 6.9" className={styles.stroke} />
        </>
      )}
    </svg>
  );
}
