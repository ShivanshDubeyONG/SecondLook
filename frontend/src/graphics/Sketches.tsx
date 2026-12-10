// Small explanatory drawings for How it works and the Failure lab. Each draws one real idea of the
// pipeline; none shows a measured value. Each area states once that its diagrams are illustrative
// or conceptual; each drawing given a label is exposed as an image with that description, otherwise
// it is decorative. Motion only settles marks into place, plays once, and stops under reduced motion; the
// resting state is the final drawing, so nothing depends on the animation.
import type { CSSProperties } from "react";
import type { LabVisual } from "../content.ts";
import styles from "./Sketches.module.css";

const delay = (ms: number): CSSProperties => ({ animationDelay: `${String(ms)}ms` });

/** An accessible image when described, decorative otherwise. */
const a11y = (label: string | undefined) =>
  label ? ({ role: "img", "aria-label": label } as const) : ({ "aria-hidden": true } as const);

/** Token confidence: four token pieces of one answer, each with its own uneven mark. */
export function TokenSketch({ label }: { label?: string }) {
  const pieces = [
    { x: 8, w: 52, h: 12 },
    { x: 66, w: 38, h: 18 },
    { x: 110, w: 62, h: 52 },
    { x: 178, w: 46, h: 28 },
  ];
  return (
    <svg className={styles.sketch} viewBox="0 0 232 104" focusable="false" {...a11y(label)}>
      {pieces.map((p, i) => (
        <g key={p.x}>
          <rect className={styles.piece} x={p.x} y="6" width={p.w} height="20" rx="5" />
          <rect
            className={styles.bar}
            data-strong={p.h > 40 || undefined}
            x={p.x + p.w / 2 - 6}
            y={100 - p.h}
            width="12"
            height={p.h}
            rx="2"
            style={delay(i * 90)}
          />
        </g>
      ))}
      <path className={styles.baseline} d="M4 100 H228" />
    </svg>
  );
}

const SAMPLE_Y = [14, 34, 54, 74, 94];

/** Repeated answers: five sample paths converging into two meaning groups. */
export function SamplesSketch({ label }: { label?: string }) {
  const groups = [
    { letter: "A", y: 44, r: 13, members: [0, 1, 2, 3] },
    { letter: "B", y: 92, r: 8, members: [4] },
  ];
  return (
    <svg className={styles.sketch} viewBox="0 0 232 108" focusable="false" {...a11y(label)}>
      {groups.flatMap((g) =>
        g.members.map((m) => (
          <path
            key={m}
            className={styles.path}
            pathLength={1}
            d={`M 24 ${String(SAMPLE_Y[m])} C 110 ${String(SAMPLE_Y[m])}, 110 ${String(g.y)}, ${String(186 - g.r)} ${String(g.y)}`}
            style={delay(m * 70)}
          />
        )),
      )}
      {SAMPLE_Y.map((y, i) => (
        <g key={y}>
          <circle className={styles.node} cx="14" cy={y} r="9" />
          <text className={styles.label} x="14" y={y + 4}>
            {i + 1}
          </text>
        </g>
      ))}
      {groups.map((g) => (
        <g key={g.letter}>
          <circle className={styles.group} cx="186" cy={g.y} r={g.r} />
          <text className={styles.label} data-on-ink="" x="186" y={g.y + 4}>
            {g.letter}
          </text>
        </g>
      ))}
    </svg>
  );
}

/** Failure-lab drawings, one per case. */
export function LabSketch({ visual, label }: { visual: LabVisual; label?: string }) {
  return (
    <svg className={styles.lab} viewBox="0 0 200 112" focusable="false" {...a11y(label)}>
      {visual === "agree-wrong" && (
        <>
          {/* Five samples gather into one group that never touches the reference answer. */}
          {SAMPLE_Y.map((y, i) => (
            <path key={y} className={styles.path} pathLength={1} d={`M 18 ${String(y + 2)} C 70 ${String(y + 2)}, 70 64, 108 64`} style={delay(i * 60)} />
          ))}
          {SAMPLE_Y.map((y) => (
            <circle key={y} className={styles.dot} cx="12" cy={y + 2} r="5" />
          ))}
          <circle className={styles.group} cx="118" cy="64" r="11" />
          <circle className={styles.reference} cx="176" cy="24" r="11" />
          <text className={styles.caption} x="176" y="52">
            reference
          </text>
        </>
      )}
      {visual === "rare-tokens" && (
        <>
          {/* A tall mark on a rare first piece, then low marks, ending at the High risk glyph. */}
          {[64, 34, 10, 8, 6].map((h, i) => (
            <rect key={i} className={styles.bar} data-strong={h > 40 || undefined} x={12 + i * 24} y={102 - h} width="14" height={h} rx="2" style={delay(i * 80)} />
          ))}
          <path className={styles.baseline} d="M6 102 H128" />
          <path className={styles.high} d="M170 44 L190 78 H150 Z" />
        </>
      )}
      {visual === "split-word" && (
        <>
          {/* One word drawn as one shape, cut into three token pieces with their own marks. */}
          <text className={styles.caption} x="100" y="12">
            one word
          </text>
          <rect className={styles.piece} x="16" y="20" width="168" height="24" rx="6" />
          <path className={styles.cut} d="M72 18 V46 M128 18 V46" />
          {[
            { x: 44, h: 50 },
            { x: 100, h: 12 },
            { x: 156, h: 8 },
          ].map((b, i) => (
            <rect key={b.x} className={styles.bar} data-strong={b.h > 40 || undefined} x={b.x - 7} y={108 - b.h} width="14" height={b.h} rx="2" style={delay(i * 90)} />
          ))}
          <path className={styles.baseline} d="M10 108 H190" />
        </>
      )}
      {visual === "no-reference" && (
        <>
          {/* One question, five answers that spread apart: there is nothing for them to converge on. */}
          {SAMPLE_Y.map((y, i) => (
            <path key={y} className={styles.path} pathLength={1} d={`M 22 58 C 80 58, 90 ${String(y + 2)}, 150 ${String(y + 2)}`} style={delay(i * 60)} />
          ))}
          <circle className={styles.group} cx="14" cy="58" r="8" />
          {SAMPLE_Y.map((y) => (
            <circle key={y} className={styles.endpoint} cx="158" cy={y + 2} r="7" />
          ))}
        </>
      )}
    </svg>
  );
}
