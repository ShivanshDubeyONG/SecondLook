// The Uncertainty Lens: an illustration of what SecondLook measures, drawn once on a plate and
// labelled as an illustration. Read top to bottom:
// - A question enters at the top left and becomes one answer on a baseline of token positions.
// - The lens (two offset rings, the brand's second reading) rests on the position where the model
//   hesitated. Next-token alternatives split from it as branches whose width stands for share.
// - Below, the same question is asked again: five sample traces fan out and converge into meaning
//   groups, and one unresolved trace stays apart.
// Nothing here is model output and no number is shown.
// Idle: the drawing assembles once (traces draw, the lens's second ring separates, token marks
// grow, groups settle) and then rests. Analyzing: the five traces split apart and rejoin while the
// request runs. Under reduced motion it is the finished still drawing.
import { motion, useReducedMotion } from "motion/react";
import styles from "./UncertaintyLens.module.css";

/** Token positions along the answer: start, end and the thickness of the uncertainty mark. */
const TOKENS: readonly (readonly [number, number, number])[] = [
  [84, 118, 1.5],
  [124, 150, 1.5],
  [156, 206, 2.5],
  [212, 236, 1.5],
  [244, 296, 6],
  [302, 328, 2],
  [334, 384, 4],
  [390, 414, 1.5],
  [420, 446, 1.5],
];

const Q = { x: 56, y: 60 };
const BASE_Y = 214;
const LENS = { x: 268, y: 192, r: 74 };
const ECHO = { dx: 16, dy: -10 };
const S = { x: 56, y: 420 };
const GROUP_A = { x: 404, y: 500, r: 16 };
const GROUP_B = { x: 404, y: 596, r: 8 };

/** Five sample traces: control heights, the spread ending (while analyzing) and the grouped one. */
const TRACES = [
  { c1: 372, c2: 528, spread: 470, grouped: GROUP_A.y - 8, end: GROUP_A.x - GROUP_A.r - 4, minority: false },
  { c1: 418, c2: 512, spread: 505, grouped: GROUP_A.y - 3, end: GROUP_A.x - GROUP_A.r - 4, minority: false },
  { c1: 466, c2: 494, spread: 540, grouped: GROUP_A.y + 3, end: GROUP_A.x - GROUP_A.r - 4, minority: false },
  { c1: 514, c2: 478, spread: 575, grouped: GROUP_A.y + 8, end: GROUP_A.x - GROUP_A.r - 4, minority: false },
  { c1: 560, c2: 612, spread: 618, grouped: GROUP_B.y, end: GROUP_B.x - GROUP_B.r - 4, minority: true },
] as const;

const trace = (c1: number, c2: number, x: number, y: number) =>
  `M ${String(S.x)} ${String(S.y)} C 190 ${String(c1)}, 290 ${String(c2)}, ${String(x)} ${String(y)}`;

/** Next-token alternatives at the hesitation, as proportional branches. */
const BRANCHES = [
  { d: "M 270 222 C 276 268, 318 290, 392 296", w: 3.4, end: [392, 296, 3.8] },
  { d: "M 270 222 C 272 276, 300 316, 352 332", w: 1.8, end: [352, 332, 2.7] },
  { d: "M 270 222 C 266 282, 280 336, 312 362", w: 0.9, end: [312, 362, 1.9] },
] as const;

const EASE = [0.16, 1, 0.3, 1] as const;

export function UncertaintyLens({ mode = "idle" }: { mode?: "idle" | "analyzing" }) {
  const still = useReducedMotion() ?? false;
  const analyzing = mode === "analyzing";
  // A drawn line: from nothing to its full length once, unless motion is reduced.
  const draw = (delay: number, duration = 0.7) =>
    still
      ? { initial: false as const }
      : {
          initial: { pathLength: 0 },
          animate: { pathLength: 1 },
          transition: { pathLength: { duration, delay, ease: EASE } },
        };
  const settle = (delay: number) =>
    still
      ? { initial: false as const }
      : { initial: { scale: 0.4, opacity: 0 }, animate: { scale: 1, opacity: 1 }, transition: { duration: 0.5, delay, ease: EASE } };

  return (
    <svg className={styles.lens} data-mode={mode} viewBox="0 0 480 640" aria-hidden="true" focusable="false">
      {/* Crop marks: the plate is a printed sheet. */}
      <path className={styles.crop} d="M8 26 V8 H26 M454 8 H472 V26 M472 614 V632 H454 M26 632 H8 V614" />

      {/* Question → answer. */}
      <motion.path className={styles.guide} d={`M ${String(Q.x)} ${String(Q.y + 8)} V ${String(BASE_Y - 14)} Q ${String(Q.x)} ${String(BASE_Y)} 70 ${String(BASE_Y)}`} {...draw(0.1, 0.6)} />
      <motion.circle className={styles.node} cx={Q.x} cy={Q.y} r="7" {...settle(0)} />
      <text className={styles.label} x={Q.x + 18} y={Q.y + 4}>
        question
      </text>

      {/* The answer: word shapes above token positions, uncertainty marks beneath. */}
      <text className={styles.label} x="84" y="166">
        one answer
      </text>
      {TOKENS.map(([x1, x2], i) => (
        <rect key={`w${String(i)}`} className={styles.word} x={x1} y={BASE_Y - 28} width={x2 - x1} height="13" />
      ))}
      <motion.path className={styles.baseline} d={`M 70 ${String(BASE_Y)} H 452`} {...draw(0.45, 0.6)} />
      {TOKENS.map(([x1, x2, w], i) => (
        <rect
          key={`t${String(i)}`}
          className={styles.token}
          data-hot={w >= 4 || undefined}
          x={x1}
          y={BASE_Y + 3}
          width={x2 - x1}
          height={w}
          style={{ animationDelay: `${String(700 + i * 50)}ms` }}
        />
      ))}

      {/* The lens: the first reading, and its second contour sliding out of register. */}
      <circle className={styles.lensFill} cx={LENS.x} cy={LENS.y} r={LENS.r} />
      <motion.circle className={styles.lensRing} cx={LENS.x} cy={LENS.y} r={LENS.r} {...draw(0.5, 0.8)} />
      <motion.circle
        className={styles.lensEcho}
        cy={LENS.y + ECHO.dy}
        r={LENS.r}
        initial={still ? false : { cx: LENS.x, opacity: 0 }}
        animate={
          analyzing && !still
            ? { cx: [LENS.x + ECHO.dx, LENS.x + ECHO.dx + 10, LENS.x + ECHO.dx], opacity: 1 }
            : { cx: LENS.x + ECHO.dx, opacity: 1 }
        }
        transition={
          analyzing
            ? { cx: { duration: 2.8, repeat: Infinity, ease: "easeInOut" }, opacity: { duration: 0.3 } }
            : { duration: 0.9, delay: 1.05, ease: EASE }
        }
      />
      <path
        className={styles.tick}
        d={`M ${String(LENS.x)} ${String(LENS.y - LENS.r - 16)} v 10 M ${String(LENS.x)} ${String(LENS.y + LENS.r + 6)} v 10 M ${String(LENS.x - LENS.r - 16)} ${String(LENS.y)} h 10 M ${String(LENS.x + LENS.r + 6)} ${String(LENS.y)} h 10`}
      />

      {/* Next-token alternatives at the hesitation, widths standing for share. */}
      {BRANCHES.map((b, i) => (
        <motion.path key={`b${String(i)}`} className={styles.branch} d={b.d} strokeWidth={b.w} {...draw(1.2 + i * 0.08, 0.7)} />
      ))}
      {BRANCHES.map((b, i) => (
        <motion.circle key={`e${String(i)}`} className={styles.branchEnd} cx={b.end[0]} cy={b.end[1]} r={b.end[2]} {...settle(1.7 + i * 0.08)} />
      ))}
      <text className={styles.label} x="452" y="388" textAnchor="end">
        next-token alternatives
      </text>

      {/* The same question again: five samples fan out and gather into meaning groups. */}
      {/* Dashed, so it fades in rather than draws (drawing would replace the dash pattern). */}
      <motion.path
        className={styles.repeat}
        d={`M ${String(Q.x)} ${String(BASE_Y + 14)} V ${String(S.y - 8)}`}
        initial={still ? false : { opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.5, delay: 1.3 }}
      />
      <motion.circle className={styles.node} cx={S.x} cy={S.y} r="5.5" {...settle(1.6)} />
      <text className={styles.label} x={S.x + 14} y={S.y - 14}>
        five samples
      </text>
      {TRACES.map((t, i) => {
        const grouped = trace(t.c1, t.c2, t.end, t.grouped);
        const spread = trace(t.c1, t.c2, t.end, t.spread);
        return (
          <motion.path
            key={`s${String(i)}`}
            className={styles.sample}
            data-minority={t.minority || undefined}
            initial={still ? false : { pathLength: 0, d: grouped }}
            animate={analyzing && !still ? { pathLength: 1, d: [grouped, spread, grouped] } : { pathLength: 1, d: grouped }}
            transition={
              analyzing
                ? { d: { duration: 4.2, repeat: Infinity, ease: "easeInOut", delay: i * 0.1 }, pathLength: { duration: 0.6 } }
                : { pathLength: { duration: 1.1, delay: 1.7 + i * 0.1, ease: EASE } }
            }
          />
        );
      })}
      <motion.circle className={styles.group} cx={GROUP_A.x} cy={GROUP_A.y} r={GROUP_A.r} {...settle(2.5)} />
      <motion.circle className={styles.group} data-minority="" cx={GROUP_B.x} cy={GROUP_B.y} r={GROUP_B.r} {...settle(2.65)} />
      <text className={styles.label} x="452" y="440" textAnchor="end">
        meaning groups
      </text>
    </svg>
  );
}
