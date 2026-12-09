// The Uncertainty Lens: an illustration of what SecondLook measures, drawn once and labelled as an
// illustration. One answer sits on a baseline of token positions; the lens rests on the position
// where the model hesitated, with next-token alternatives branching from it as lines whose width
// stands for share. Below, five sample paths leave the question and gather into meaning groups.
// Nothing here is a model output and no number is shown. Idle: a slow reading head travels the
// answer and the lens leans toward the pointer. Analyzing: the sample paths separate and gather
// again. Under reduced motion it is a still drawing.
import { motion, useMotionValue, useReducedMotion, useSpring } from "motion/react";
import type { PointerEvent } from "react";
import styles from "./UncertaintyLens.module.css";

/** Token positions along the answer: start, end and how thick the uncertainty mark is drawn. */
const TOKENS: readonly (readonly [number, number, number])[] = [
  [84, 128, 1.5],
  [136, 166, 1.5],
  [174, 236, 2.5],
  [244, 270, 1.5],
  [278, 338, 6],
  [346, 376, 2],
  [384, 448, 4],
  [456, 494, 1.5],
  [502, 540, 1.5],
];

const BASE_Y = 178;
const LENS = { x: 308, y: 168, r: 62 };
const ORIGIN = { x: 44, y: 336 };
const GROUP_A = { x: 508, y: 360, r: 15 };
const GROUP_B = { x: 508, y: 462, r: 7.5 };

/** Five sample paths: control heights shared by both drawings, and the two endings. */
const PATHS = [
  { c1: 292, c2: 300, spread: 296, grouped: GROUP_A.y - 6, minority: false },
  { c1: 322, c2: 344, spread: 336, grouped: GROUP_A.y - 2, minority: false },
  { c1: 352, c2: 372, spread: 382, grouped: GROUP_A.y + 2, minority: false },
  { c1: 394, c2: 398, spread: 424, grouped: GROUP_A.y + 6, minority: false },
  { c1: 430, c2: 478, spread: 480, grouped: GROUP_B.y, minority: true },
] as const;

const pathD = (c1: number, c2: number, end: number) =>
  `M ${String(ORIGIN.x)} ${String(ORIGIN.y)} C 190 ${String(c1)}, 330 ${String(c2)}, ${String(GROUP_A.x - 18)} ${String(end)}`;

/** Next-token alternatives at the lens position, as proportional lines. */
const BRANCHES = [
  { d: "M 308 182 C 316 226, 344 246, 388 252", w: 3.2 },
  { d: "M 308 182 C 312 232, 330 268, 368 286", w: 1.7 },
  { d: "M 308 182 C 306 236, 314 286, 334 314", w: 0.9 },
] as const;

export function UncertaintyLens({ mode = "idle" }: { mode?: "idle" | "analyzing" }) {
  const reduce = useReducedMotion() ?? false;
  const still = reduce;
  const lean = useMotionValue(0);
  const leanX = useSpring(lean, { stiffness: 60, damping: 18 });

  function onPointerMove(event: PointerEvent<SVGSVGElement>) {
    if (still) return;
    const box = event.currentTarget.getBoundingClientRect();
    lean.set(((event.clientX - box.left) / box.width - 0.5) * 26);
  }

  const analyzing = mode === "analyzing";

  return (
    <svg
      className={styles.lens}
      data-mode={mode}
      viewBox="0 0 600 520"
      aria-hidden="true"
      focusable="false"
      onPointerMove={onPointerMove}
      onPointerLeave={() => {
        lean.set(0);
      }}
    >
      {/* Question → answer: the origin point and its rise to the answer baseline. */}
      <path className={styles.guide} d={`M ${String(ORIGIN.x)} ${String(ORIGIN.y)} V ${String(BASE_Y + 22)} Q ${String(ORIGIN.x)} ${String(BASE_Y)} 70 ${String(BASE_Y)}`} />
      <circle className={styles.origin} cx={ORIGIN.x} cy={ORIGIN.y} r="6" />
      <text className={styles.label} x={ORIGIN.x - 40} y={ORIGIN.y + 38}>
        question
      </text>

      {/* The answer: word shapes above token positions, uncertainty marks beneath. */}
      <text className={styles.label} x="84" y="118">
        one answer
      </text>
      {TOKENS.map(([x1, x2], i) => (
        <rect key={`w${String(i)}`} className={styles.word} x={x1} y={BASE_Y - 26} width={x2 - x1} height="13" rx="3" />
      ))}
      <line className={styles.baseline} x1="70" x2="552" y1={BASE_Y} y2={BASE_Y} />
      {TOKENS.map(([x1, x2, w], i) => (
        <line
          key={`t${String(i)}`}
          className={styles.token}
          data-hot={w >= 4 || undefined}
          x1={x1}
          x2={x2}
          y1={BASE_Y + 3 + w / 2}
          y2={BASE_Y + 3 + w / 2}
          strokeWidth={w}
        />
      ))}

      {/* Reading head: travels the answer one position at a time. */}
      {!still && (
        <motion.line
          className={styles.head}
          y1={BASE_Y - 34}
          y2={BASE_Y + 14}
          initial={{ x1: 84, x2: 84 }}
          animate={{ x1: [84, 540, 84], x2: [84, 540, 84] }}
          transition={{ duration: analyzing ? 5 : 14, repeat: Infinity, ease: "easeInOut" }}
        />
      )}

      {/* Next-token alternatives at the hesitation, widths standing for share. */}
      {BRANCHES.map((b, i) => (
        <g key={`b${String(i)}`}>
          <path className={styles.branch} d={b.d} strokeWidth={b.w} />
        </g>
      ))}
      <circle className={styles.branchEnd} cx="388" cy="252" r="3.6" />
      <circle className={styles.branchEnd} cx="368" cy="286" r="2.6" />
      <circle className={styles.branchEnd} cx="334" cy="314" r="1.8" />
      <text className={styles.label} x="398" y="256">
        next-token alternatives
      </text>

      {/* The lens itself, leaning toward the pointer. */}
      <motion.g style={{ x: leanX }}>
        <circle className={styles.lensFill} cx={LENS.x} cy={LENS.y} r={LENS.r} />
        <circle className={styles.lensRing} cx={LENS.x} cy={LENS.y} r={LENS.r} />
        <motion.circle
          className={styles.lensTrack}
          cx={LENS.x}
          cy={LENS.y}
          r={LENS.r + 9}
          animate={still ? undefined : { rotate: 360 }}
          transition={{ duration: analyzing ? 10 : 40, repeat: Infinity, ease: "linear" }}
        />
        <path
          className={styles.tick}
          d={`M ${String(LENS.x)} ${String(LENS.y - LENS.r - 16)} v 10 M ${String(LENS.x)} ${String(LENS.y + LENS.r + 6)} v 10 M ${String(LENS.x - LENS.r - 16)} ${String(LENS.y)} h 10 M ${String(LENS.x + LENS.r + 6)} ${String(LENS.y)} h 10`}
        />
      </motion.g>

      {/* Five sample paths gathering into meaning groups. */}
      <text className={styles.label} x="120" y="300">
        five samples
      </text>
      {PATHS.map((p, i) => {
        const grouped = pathD(p.c1, p.c2, p.grouped);
        const spread = pathD(p.c1, p.c2, p.spread);
        return (
          <motion.path
            key={`p${String(i)}`}
            className={styles.sample}
            data-minority={p.minority || undefined}
            initial={still ? false : { pathLength: 0, d: grouped }}
            animate={
              still
                ? { d: grouped }
                : analyzing
                  ? { pathLength: 1, d: [spread, grouped, spread] }
                  : { pathLength: 1, d: grouped }
            }
            transition={
              analyzing
                ? { d: { duration: 4.4, repeat: Infinity, ease: "easeInOut", delay: i * 0.12 }, pathLength: { duration: 0.8 } }
                : { pathLength: { duration: 1.6, delay: 0.25 + i * 0.14, ease: [0.16, 1, 0.3, 1] } }
            }
          />
        );
      })}
      <circle className={styles.group} cx={GROUP_A.x} cy={GROUP_A.y} r={GROUP_A.r} />
      <circle className={styles.group} data-minority="" cx={GROUP_B.x} cy={GROUP_B.y} r={GROUP_B.r} />
      <text className={styles.label} x={GROUP_A.x - 34} y={GROUP_A.y - 30}>
        meaning groups
      </text>
    </svg>
  );
}
