// The SecondLook mark: two offset apertures. The first ring is the answer as given; the second,
// slightly displaced, is the second reading; the filled lens where they overlap is the part that
// holds steady between them. One colour (currentColor), legible at 16–24px. Decorative wherever
// the product name is written beside it. `live` lets the second reading drift while analyzing.
import { useId } from "react";
import styles from "./BrandMark.module.css";

export function BrandMark({ size = 24, live = false, className }: { size?: number; live?: boolean; className?: string }) {
  const clip = `${useId().replace(/:/g, "")}-mark`;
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
      <defs>
        <clipPath id={clip}>
          <circle cx="9.25" cy="12.75" r="6.5" />
        </clipPath>
      </defs>
      <circle cx="9.25" cy="12.75" r="6.5" className={styles.ring} />
      <g clipPath={`url(#${clip})`}>
        <g className={styles.second}>
          <circle cx="15" cy="10.25" r="6.25" className={styles.lens} />
        </g>
      </g>
      <g className={styles.second}>
        <circle cx="15" cy="10.25" r="6.25" className={styles.ring} />
      </g>
    </svg>
  );
}
