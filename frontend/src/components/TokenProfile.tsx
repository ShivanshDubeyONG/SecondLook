// The token profile under the answer: one column per token, its height the token's surprisal or
// entropy against the fixed display bins. A pointer shortcut for selection; keyboard users use
// the answer's token group, which offers the same selection, so the profile is hidden from
// assistive technology. Every bar is a measured value; nothing is normalized to the answer.
import { COPY } from "../copy.ts";
import { BINS, segmentLevel, tokenValue, type MarkMode } from "../lib/levels.ts";
import type { Segment } from "../lib/segments.ts";
import styles from "./TokenProfile.module.css";

const LABEL_LIMIT = 14;

function segmentValue(segment: Segment, mode: Exclude<MarkMode, "off">): number {
  return segment.tokens.reduce((max, t) => Math.max(max, tokenValue(t, mode)), 0);
}

export function TokenProfile(props: {
  segments: readonly Segment[];
  mode: MarkMode;
  selected: number | null;
  onSelect: (index: number) => void;
}) {
  const mode: Exclude<MarkMode, "off"> = props.mode === "off" ? "surprisal" : props.mode;
  const bounds = BINS[mode];
  const cap = bounds[3] * 1.5;
  const height = (value: number) => Math.min(1, value / cap) * 100;
  const labelled = props.segments.length <= LABEL_LIMIT;
  return (
    <div className={styles.profile} aria-hidden="true" data-mode={props.mode} data-labelled={labelled || undefined}>
      <p className={styles.axis}>
        <span>{COPY.marks.profile}</span>
        <span>{COPY.marks.profileAxis(COPY.marks.modes[mode])}</span>
      </p>
      <div className={styles.columns}>
        {props.segments.map((segment) => {
          const value = segmentValue(segment, mode);
          const clipped = value > cap;
          return (
            // eslint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/no-static-element-interactions -- pointer shortcut; the token group offers the same selection by keyboard
            <div
              key={segment.index}
              className={styles.column}
              data-selected={props.selected === segment.index || undefined}
              data-special={segment.kind === "special" || undefined}
              data-level={props.mode === "off" ? undefined : segmentLevel(segment.tokens, mode)}
              onClick={() => {
                props.onSelect(segment.index);
              }}
            >
              <svg className={styles.bar} viewBox="0 0 10 100" preserveAspectRatio="none" focusable="false">
                {bounds.map((b) => (
                  <line key={b} x1="0" x2="10" y1={100 - height(b)} y2={100 - height(b)} className={styles.bin} />
                ))}
                <rect x="1.5" y={100 - height(value)} width="7" height={height(value)} className={styles.value} />
                {clipped && <rect x="1.5" y="0" width="7" height="3" className={styles.clip} />}
              </svg>
              {labelled && (
                <span className={styles.label} dir="auto">
                  {segment.kind === "special" ? "⟂" : segment.text}
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
