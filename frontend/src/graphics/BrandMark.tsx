// The SecondLook mark (D57): a face doing a double take. Two eyes, one brow level and one raised,
// and a short, level mouth: a person looking again, sceptical rather than certain. It keeps the
// product's double-vision idea in a human form (two eyes, two unequal brows) and makes no promise:
// the mouth is wry, never a smile, because a cheerful face beside a risk estimate would read as
// reassurance.
//
// One colour (currentColor), round strokes, drawn on a 24-unit grid and legible at 16, 24 and 32px
// with no internal cuts. Decorative wherever the product name is written beside it. On first paint
// the raised brow lifts into place once (the double take); `live` makes the eyes glance aside and
// back while an analysis is in flight. Reduced motion shows the final face.
import styles from "./BrandMark.module.css";

/** The level brow, over the left eye. */
export const MARK_BROW_LEVEL = "M4.2 8.6c1.6-.9 3.6-1 5.2-.2";
/** The raised brow, over the right eye: the double take. */
export const MARK_BROW_RAISED = "M14.4 6.4c1.7-1.4 3.9-1.6 5.6-.6";
/** A short, slightly wry mouth: level, not smiling. */
export const MARK_MOUTH = "M9.4 19.1c1.9.4 3.7.2 5.4-.8";
export const MARK_EYES = [
  { cx: 7, cy: 14, r: 2.3 },
  { cx: 17.2, cy: 13.4, r: 2.3 },
] as const;

export function BrandMark({ size = 24, live = false, className }: { size?: number; live?: boolean; className?: string }) {
  return (
    <svg
      className={`${styles.mark ?? ""} ${className ?? ""}`}
      data-live={live || undefined}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <path d={MARK_BROW_LEVEL} className={styles.stroke} />
      <path d={MARK_BROW_RAISED} className={`${styles.stroke ?? ""} ${styles.raised ?? ""}`} />
      <g className={styles.eyes}>
        {MARK_EYES.map((eye) => (
          <circle key={eye.cx} cx={eye.cx} cy={eye.cy} r={eye.r} className={styles.eye} />
        ))}
      </g>
      <path d={MARK_MOUTH} className={`${styles.stroke ?? ""} ${styles.mouth ?? ""}`} />
    </svg>
  );
}
