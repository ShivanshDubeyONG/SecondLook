// The opening illustration (D58): what SecondLook does, in six labelled steps, read top to bottom.
//   01 A question enters (top left).
//   02 The local model writes one answer: word shapes on a baseline.
//   03 Token uncertainty appears along that answer: one bar per token, one hot token under the
//      lens (two offset rings, the brand's second reading).
//   04 The same question is asked again: five sample paths branch from it.
//   05 The samples settle into meaning groups: four into one, one alone.
//   06 The measured signals run down the right-hand rule into a risk scale, where a marker settles
//      in one state region (● consistent, ◐ uncertain, ▲ high risk).
// Nothing here is model output and no number is shown; the caption says so.
//
// Motion: the steps assemble once, in order, within about 1.55s (path drawing, opacity, scale and
// one horizontal travel), then the drawing rests. It never loops, also not while analyzing. Under
// reduced motion it is the finished drawing at once. It stays inside its own plate.
import { motion, useReducedMotion } from "motion/react";
import styles from "./UncertaintyLens.module.css";

/** Token positions along the answer: start, end and the height of the uncertainty bar. */
const TOKENS: readonly (readonly [number, number, number])[] = [
  [76, 108, 4],
  [114, 140, 3],
  [146, 194, 6],
  [200, 224, 3],
  [246, 296, 15],
  [302, 328, 5],
  [334, 380, 11],
  [386, 410, 3],
  [416, 436, 3],
];
const HOT = 4;

const Q = { x: 48, y: 52 };
const BASE_Y = 150;
const LENS = { x: 271, y: 160, r: 25 };
const S = { x: 48, y: 300 };
const GROUP_A = { x: 340, y: 316, r: 14 };
const GROUP_B = { x: 340, y: 388, r: 7 };
const BUS_X = 456;
const SCALE = { y: 470, x1: 48, x2: BUS_X, t1: 170, t2: 330 };
const MARKER_X = 250;

/** Five sample paths: two control heights, and where each ends (four in A, one in B). */
const PATHS: readonly { c1: number; c2: number; y: number; x: number; alone?: true }[] = [
  { c1: 300, c2: 300, y: GROUP_A.y - 8, x: GROUP_A.x - GROUP_A.r - 4 },
  { c1: 318, c2: 312, y: GROUP_A.y - 3, x: GROUP_A.x - GROUP_A.r - 4 },
  { c1: 336, c2: 324, y: GROUP_A.y + 3, x: GROUP_A.x - GROUP_A.r - 4 },
  { c1: 354, c2: 336, y: GROUP_A.y + 8, x: GROUP_A.x - GROUP_A.r - 4 },
  { c1: 392, c2: 400, y: GROUP_B.y, x: GROUP_B.x - GROUP_B.r - 4, alone: true },
];

const EASE = [0.16, 1, 0.3, 1] as const;
const n = (v: number) => String(v);
const MID = (SCALE.t1 + SCALE.t2) / 2;

/** The accessible description of the whole drawing. */
export const STORY_LABEL =
  "Illustration of the six steps: a question; one answer; token uncertainty along that answer; five sampled answers branching from the question; the samples settling into two meaning groups; a risk state settling on a scale.";

/** The last moment of the entrance, in seconds: the risk marker settles. */
export const STORY_SECONDS = 1.55;

export function UncertaintyLens({ mode = "idle" }: { mode?: "idle" | "analyzing" }) {
  const still = useReducedMotion() ?? false;
  const draw = (delay: number, duration = 0.3) =>
    still
      ? { initial: false as const }
      : {
          initial: { pathLength: 0 },
          animate: { pathLength: 1 },
          transition: { pathLength: { duration, delay, ease: EASE } },
        };
  const appear = (delay: number, duration = 0.2) =>
    still ? { initial: false as const } : { initial: { opacity: 0 }, animate: { opacity: 1 }, transition: { duration, delay } };
  const settle = (delay: number) =>
    still
      ? { initial: false as const }
      : { initial: { scale: 0.4, opacity: 0 }, animate: { scale: 1, opacity: 1 }, transition: { duration: 0.25, delay, ease: EASE } };

  return (
    <svg className={styles.lens} data-mode={mode} viewBox="0 0 480 520" role="img" aria-label={STORY_LABEL} focusable="false">
      {/* Crop marks: the plate is a printed sheet. */}
      <path className={styles.crop} d="M8 26 V8 H26 M454 8 H472 V26 M472 494 V512 H454 M26 512 H8 V494" />

      {/* 01 The question. */}
      <motion.circle className={styles.node} cx={Q.x} cy={Q.y} r="7" {...settle(0)} />
      <text className={styles.label} x={Q.x + 18} y={Q.y + 5}>
        <tspan className={styles.step}>01</tspan> question
      </text>

      {/* 02 One answer: word shapes on a baseline. */}
      <motion.path
        className={styles.guide}
        d={`M ${n(Q.x)} ${n(Q.y + 8)} V ${n(BASE_Y - 12)} Q ${n(Q.x)} ${n(BASE_Y)} ${n(Q.x + 12)} ${n(BASE_Y)} H ${n(BUS_X)}`}
        {...draw(0.05, 0.4)}
      />
      <text className={styles.label} x="76" y="110">
        <tspan className={styles.step}>02</tspan> one answer
      </text>
      <motion.g {...appear(0.2, 0.15)}>
        {TOKENS.map(([x1, x2], i) => (
          <rect key={`w${n(i)}`} className={styles.word} x={x1} y={BASE_Y - 24} width={x2 - x1} height="12" />
        ))}
      </motion.g>

      {/* 03 Token uncertainty along that answer, and the lens on the hot token. */}
      {TOKENS.map(([x1, x2, h], i) => (
        <rect
          key={`t${n(i)}`}
          className={styles.token}
          data-hot={i === HOT || undefined}
          x={x1}
          y={BASE_Y + 4}
          width={x2 - x1}
          height={h}
          style={{ animationDelay: `${n(400 + i * 30)}ms` }}
        />
      ))}
      <motion.circle className={styles.lensRing} cx={LENS.x} cy={LENS.y} r={LENS.r} {...draw(0.55, 0.3)} />
      <motion.circle
        className={styles.lensEcho}
        cx={LENS.x + 7}
        cy={LENS.y - 5}
        r={LENS.r}
        initial={still ? false : { x: -7, y: 5, opacity: 0 }}
        animate={{ x: 0, y: 0, opacity: 1 }}
        transition={{ duration: 0.3, delay: 0.7, ease: EASE }}
      />
      <text className={styles.label} x={BUS_X - 16} y="216" textAnchor="end">
        <tspan className={styles.step}>03</tspan> token uncertainty
      </text>

      {/* 04 The same question again: five sample paths branch from it. */}
      <motion.path className={styles.repeat} d={`M ${n(Q.x)} ${n(BASE_Y + 10)} V ${n(S.y - 8)}`} {...appear(0.5)} />
      <motion.circle className={styles.node} cx={S.x} cy={S.y} r="5.5" {...settle(0.6)} />
      <text className={styles.label} x={S.x + 16} y={S.y - 18}>
        <tspan className={styles.step}>04</tspan> five samples
      </text>
      {PATHS.map((p, i) => (
        <motion.path
          key={`s${n(i)}`}
          className={styles.sample}
          data-alone={p.alone}
          d={`M ${n(S.x)} ${n(S.y)} C 150 ${n(p.c1)}, 230 ${n(p.c2)}, ${n(p.x)} ${n(p.y)}`}
          {...draw(0.65 + i * 0.04, 0.45)}
        />
      ))}

      {/* 05 Meaning groups: four samples in one, one alone. */}
      <motion.circle className={styles.group} cx={GROUP_A.x} cy={GROUP_A.y} r={GROUP_A.r} {...settle(1.0)} />
      <motion.circle className={styles.group} data-alone="" cx={GROUP_B.x} cy={GROUP_B.y} r={GROUP_B.r} {...settle(1.05)} />
      <text className={styles.label} x={BUS_X - 16} y="282" textAnchor="end">
        <tspan className={styles.step}>05</tspan> meaning groups
      </text>

      {/* 06 The measured signals run down the right-hand rule into the risk scale. */}
      <motion.path className={styles.bus} d={`M ${n(BUS_X)} ${n(BASE_Y)} V ${n(SCALE.y)}`} {...draw(1.05, 0.25)} />
      <motion.path className={styles.bus} d={`M ${n(GROUP_A.x + GROUP_A.r)} ${n(GROUP_A.y)} H ${n(BUS_X)}`} {...draw(1.1, 0.15)} />
      <motion.path className={styles.scale} d={`M ${n(SCALE.x1)} ${n(SCALE.y)} H ${n(SCALE.x2)}`} {...draw(1.1, 0.25)} />
      <path
        className={styles.threshold}
        d={`M ${n(SCALE.t1)} ${n(SCALE.y - 12)} V ${n(SCALE.y + 12)} M ${n(SCALE.t2)} ${n(SCALE.y - 12)} V ${n(SCALE.y + 12)}`}
      />
      <motion.g {...appear(1.15)}>
        <circle className={styles.glyphLow} cx={(SCALE.x1 + SCALE.t1) / 2} cy={SCALE.y - 28} r="5" />
        <circle className={styles.glyphMid} cx={MID} cy={SCALE.y - 28} r="5" />
        <path className={styles.glyphMidFill} d={`M ${n(MID)} ${n(SCALE.y - 33)} A 5 5 0 0 0 ${n(MID)} ${n(SCALE.y - 23)} Z`} />
        <path className={styles.glyphHigh} d={`M ${n((SCALE.t2 + SCALE.x2) / 2)} ${n(SCALE.y - 34)} l 6 11 h -12 Z`} />
      </motion.g>
      <motion.g
        initial={still ? false : { x: SCALE.x1 - MARKER_X, opacity: 0 }}
        animate={{ x: 0, opacity: 1 }}
        transition={{ x: { duration: 0.35, delay: 1.2, ease: EASE }, opacity: { duration: 0.1, delay: 1.2 } }}
      >
        <path className={styles.needle} d={`M ${n(MARKER_X)} ${n(SCALE.y - 13)} V ${n(SCALE.y + 13)}`} />
        <circle className={styles.markerRing} cx={MARKER_X} cy={SCALE.y} r="7" />
      </motion.g>
      <text className={styles.label} x={SCALE.x1} y={SCALE.y + 36}>
        <tspan className={styles.step}>06</tspan> risk state
      </text>
    </svg>
  );
}
