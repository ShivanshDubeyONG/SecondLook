// The opening illustration (D59): what SecondLook measures, as two lanes from one question.
//
//   01 question: the shared start.
//   Token risk lane (above): 02 one answer, 03 token signal (one bar per token, one surprising
//      token), then the fitted token-only risk score with its two thresholds. This lane is the
//      deployed risk model.
//   Agreement guard lane (below): 04 five samples, 05 meaning groups (three samples in one group,
//      two in another), then the Consistent guard. Agreement is shown as evidence and gates the
//      Consistent state; it never enters the fitted risk score.
//   06 state: the two lanes meet only here. The score feeds the whole state rule; the guard points
//      at Consistent alone. The three possible states are drawn side by side, none selected.
// Nothing here is model output and no number is shown; the caption says so, and says that neither
// lane checks whether an answer is true.
//
// Layout: where the drawing is narrower than STACK_BELOW (phones, and the narrow two-column plate
// around 1100px) the same lanes are drawn stacked in a taller drawing, so the labels keep a reading
// size instead of shrinking with the wide drawing.
// Motion (D60, D61): each time the Analyze illustration appears (decided by the caller, see
// lib/intro.ts) the explanation assembles once in reading order over INTRO_SECONDS, following
// INTRO: a short hold, the question, the token lane, the agreement lane overlapping its end, the
// meaning groups and guard, then both lanes meeting at the state. Path drawing, opacity, scale
// between 0.96 and 1, a 4px rise for labels and two one-time pulses (the question, the guard); no
// springs, loops or glow. Without intro, and under reduced motion, it draws the finished frame at once.
// The finished frame is the same in every case. It stays inside its own plate.
import { motion, useReducedMotion } from "motion/react";
import { type RefObject, useLayoutEffect, useRef, useState } from "react";
import styles from "./UncertaintyLens.module.css";

type Pt = { readonly x: number; readonly y: number };

/** Tokens of the one answer, in lane coordinates: start, end and the height of the signal bar. */
const TOKENS: readonly (readonly [number, number, number])[] = [
  [8, 30, 4],
  [34, 52, 3],
  [56, 88, 6],
  [92, 108, 3],
  [116, 148, 15],
  [152, 170, 5],
  [174, 200, 9],
];
const HOT = 4;
const WORD_Y = 40;
const BAR_Y = 56;

/** The five sample paths: which meaning group each settles into, and its offset at the group. */
const SAMPLES: readonly { group: "a" | "b"; dy: number }[] = [
  { group: "a", dy: -5 },
  { group: "a", dy: 0 },
  { group: "a", dy: 5 },
  { group: "b", dy: -3 },
  { group: "b", dy: 3 },
];

/** Where each part sits. Lane parts are in lane coordinates; the rest in drawing coordinates. */
type Layout = {
  readonly view: readonly [number, number];
  readonly q: Pt;
  readonly tokenLane: Pt;
  readonly agreeLane: Pt;
  /** The trunk below the question, the branch into the token lane, the spine to the samples. */
  readonly trunk: string;
  readonly tokenBranch: string;
  readonly sampleSpine: string;
  /** Token lane: the arrow from the signal to the score, its head, the score scale and label. */
  readonly scoreArrow: string;
  readonly scoreHead: string;
  readonly scale: { readonly x1: number; readonly x2: number; readonly y: number };
  readonly scoreLabel: Pt;
  /** Agreement lane: the two meaning groups, the arrow to the guard, its head, the guard. */
  readonly groupA: Pt;
  readonly groupB: Pt;
  readonly guardArrow: string;
  readonly guardHead: string;
  readonly guard: Pt;
  readonly guardLabel: Pt & { readonly split: boolean };
  readonly groupsLabel: Pt;
  /** State: the rule the score feeds, the three glyphs, the two links that meet there. */
  readonly stateRule: string;
  readonly glyphs: { readonly low: Pt; readonly mid: Pt; readonly high: Pt };
  readonly scoreLink: string;
  readonly scoreLinkHead: string;
  readonly guardLink: string;
  readonly guardLinkHead: string;
  readonly stateLabel: Pt;
};

const WIDE: Layout = {
  view: [560, 410],
  q: { x: 28, y: 40 },
  tokenLane: { x: 56, y: 92 },
  agreeLane: { x: 56, y: 252 },
  trunk: "M 28 48 V 126",
  tokenBranch: "M 28 126 Q 28 138 40 138 H 60",
  sampleSpine: "M 28 126 V 314 Q 28 326 40 326 H 57",
  scoreArrow: "M 208 60 H 238",
  scoreHead: "M 232 56 L 238 60 L 232 64",
  scale: { x1: 248, x2: 392, y: 60 },
  scoreLabel: { x: 248, y: 86 },
  groupA: { x: 176, y: 50 },
  groupB: { x: 176, y: 104 },
  guardArrow: "M 196 77 H 240",
  guardHead: "M 234 73 L 240 77 L 234 81",
  guard: { x: 262, y: 77 },
  guardLabel: { x: 234, y: 112, split: false },
  groupsLabel: { x: 24, y: 140 },
  stateRule: "M 478 244 V 340",
  glyphs: { high: { x: 500, y: 255 }, mid: { x: 500, y: 292 }, low: { x: 500, y: 329 } },
  scoreLink: "M 452 152 H 466 Q 478 152 478 164 V 238",
  scoreLinkHead: "M 474 232 L 478 238 L 482 232",
  guardLink: "M 334 329 H 486",
  guardLinkHead: "M 480 325 L 486 329 L 480 333",
  stateLabel: { x: 466, y: 374 },
};

const STACKED: Layout = {
  view: [356, 594],
  q: { x: 20, y: 28 },
  tokenLane: { x: 44, y: 76 },
  agreeLane: { x: 44, y: 280 },
  trunk: "M 20 36 V 110",
  tokenBranch: "M 20 110 Q 20 122 32 122 H 48",
  sampleSpine: "M 20 110 V 342 Q 20 354 32 354 H 45",
  scoreArrow: "M 208 60 H 216 Q 228 60 228 72 V 106",
  scoreHead: "M 224 100 L 228 106 L 232 100",
  scale: { x1: 120, x2: 290, y: 118 },
  scoreLabel: { x: 120, y: 144 },
  groupA: { x: 150, y: 50 },
  groupB: { x: 150, y: 104 },
  guardArrow: "M 170 77 H 174 Q 186 77 186 89 V 134",
  guardHead: "M 182 128 L 186 134 L 190 128",
  guard: { x: 186, y: 154 },
  guardLabel: { x: 208, y: 150, split: true },
  groupsLabel: { x: 12, y: 140 },
  stateRule: "M 100 552 H 334",
  glyphs: { high: { x: 118, y: 530 }, mid: { x: 174, y: 530 }, low: { x: 230, y: 530 } },
  scoreLink: "M 334 194 Q 346 194 346 206 V 540 Q 346 552 334 552",
  scoreLinkHead: "M 340 548 L 334 552 L 340 556",
  guardLink: "M 230 448 V 520",
  guardLinkHead: "M 226 514 L 230 520 L 234 514",
  stateLabel: { x: 100, y: 580 },
};

/** The primary easing, and a firmer one for the final state reveal. */
const EASE = [0.16, 1, 0.3, 1] as const;
const FIRM = [0.3, 0, 0.15, 1] as const;

/**
 * The Analyze timeline, in seconds from mount: when each phase starts. The sequence ends at
 * INTRO_SECONDS, when the caption's reading rule has appeared.
 */
export const INTRO = {
  hold: 0.2,
  question: 0.2,
  tokenLane: 0.5,
  tokenSignal: 1.2,
  agreementLane: 1.45,
  groupsAndGuard: 2.55,
  state: 3.2,
  settle: 4.0,
} as const;
export const INTRO_SECONDS = 4.2;
const n = (v: number) => String(v);

/** The accessible description of the whole drawing: the same distinction the lanes draw. */
export const STORY_LABEL =
  "Illustration in two lanes from one question. Token risk lane: the model writes one answer, and the uncertainty of its tokens sets a fitted token-only risk score. Agreement guard lane: five fresh samples settle into meaning groups; all five agreeing is required for Consistent, but agreement is not an input to the risk model. The lanes meet only at the state, one of Consistent, Uncertain or High risk. Neither lane checks whether an answer is true.";


/** Below this drawn width (px) the two-lane row would need labels under 11px, so the lanes stack. */
export const STACK_BELOW = 460;

/** Whether the drawing is narrower than STACK_BELOW: measured on the drawing itself, so a narrow
    column on a wide screen stacks too. Its width never depends on the layout, so this cannot loop. */
function useStacked(ref: RefObject<SVGSVGElement | null>) {
  const [stacked, setStacked] = useState(false);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const apply = (width: number) => {
      if (width > 0) setStacked(width < STACK_BELOW);
    };
    apply(el.getBoundingClientRect().width);
    if (typeof ResizeObserver !== "function") return undefined;
    const observer = new ResizeObserver((entries) => {
      apply(entries[0]?.contentRect.width ?? 0);
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
    };
  }, [ref]);
  return stacked;
}

export function UncertaintyLens({ mode = "idle", intro = false }: { mode?: "idle" | "analyzing"; intro?: boolean }) {
  // The first frame already knows: under reduced motion, or when the caller asks for the still frame, nothing animates.
  const reduced = useReducedMotion() ?? false;
  const play = intro && !reduced;
  const svg = useRef<SVGSVGElement>(null);
  const stacked = useStacked(svg);
  const L = stacked ? STACKED : WIDE;

  const still = { initial: false as const };
  // A path is hidden until its draw begins: a zero-length dash with round caps would show a dot.
  const draw = (delay: number, duration = 0.3) =>
    play
      ? {
          initial: { pathLength: 0, opacity: 0 },
          animate: { pathLength: 1, opacity: 1 },
          transition: { pathLength: { duration, delay, ease: EASE }, opacity: { duration: 0.01, delay } },
        }
      : still;
  const appear = (delay: number, duration = 0.2) =>
    play ? { initial: { opacity: 0 }, animate: { opacity: 1 }, transition: { duration, delay, ease: EASE } } : still;
  /** Labels: fade in while rising 4px into place. */
  const rise = (delay: number, duration = 0.25) =>
    play ? { initial: { opacity: 0, y: 4 }, animate: { opacity: 1, y: 0 }, transition: { duration, delay, ease: EASE } } : still;
  /** Marks: fade in while settling from 96% to full size. */
  const settle = (delay: number, duration = 0.3) =>
    play ? { initial: { opacity: 0, scale: 0.96 }, animate: { opacity: 1, scale: 1 }, transition: { duration, delay, ease: EASE } } : still;
  /** Marks that earn one emphasis: settle, then one restrained pulse, then rest. */
  const pulse = (delay: number, duration = 0.6) =>
    play
      ? {
          initial: { opacity: 0, scale: 0.96 },
          animate: { opacity: [0, 1, 1, 1], scale: [0.96, 1, 1.12, 1] },
          transition: { duration, delay, ease: EASE, times: [0, 0.4, 0.7, 1] },
        }
      : still;
  /** The final state glyphs: a firmer, shorter settle. */
  const reveal = (delay: number, duration = 0.15) =>
    play ? { initial: { opacity: 0, scale: 0.96 }, animate: { opacity: 1, scale: 1 }, transition: { duration, delay, ease: FIRM } } : still;
  /** CSS-driven token bars: a delay while playing, no animation at all otherwise. */
  const bar = (i: number) =>
    play
      ? { animationDelay: i === HOT ? `${n(1300 + i * 50)}ms, 1800ms` : `${n(1300 + i * 50)}ms` }
      : undefined;

  const { scale, groupA, groupB, guard, guardLabel, glyphs } = L;
  const t1 = scale.x1 + (scale.x2 - scale.x1) / 3;
  const t2 = scale.x1 + ((scale.x2 - scale.x1) * 2) / 3;
  const target = (g: "a" | "b") => (g === "a" ? { ...groupA, r: 9 } : { ...groupB, r: 7 });
  const bracketX = groupA.x + 20;

  return (
    <svg
      ref={svg}
      className={styles.lens}
      data-mode={mode}
      data-intro={play ? "play" : "still"}
      data-layout={stacked ? "stacked" : "wide"}
      viewBox={`0 0 ${n(L.view[0])} ${n(L.view[1])}`}
      role="img"
      aria-label={STORY_LABEL}
      focusable="false"
    >
      {/* 01 The question (from 0.2s, after a short hold): the shared start of both lanes. */}
      <motion.circle className={styles.node} data-role="origin" cx={L.q.x} cy={L.q.y} r="7" {...pulse(0.2, 0.6)} />
      <motion.text className={styles.label} x={L.q.x + 18} y={L.q.y + 5} {...rise(0.3)}>
        <tspan className={styles.step}>01</tspan> question
      </motion.text>
      <motion.path className={styles.line} d={L.trunk} {...draw(0.45, 0.2)} />
      <motion.path className={styles.line} d={L.tokenBranch} {...draw(0.55, 0.25)} />

      {/* Token risk lane (0.5–2.1s): one answer, its token signal, the fitted token-only risk score. */}
      <g transform={`translate(${n(L.tokenLane.x)} ${n(L.tokenLane.y)})`} data-lane="token">
        <motion.text className={styles.laneTitle} x="0" y="0" {...rise(0.6)}>
          Token risk
        </motion.text>
        <motion.text className={styles.label} x="0" y="26" {...rise(0.7)}>
          <tspan className={styles.step}>02</tspan> one answer
        </motion.text>
        {TOKENS.map(([x1, x2], i) => (
          <motion.rect
            key={`w${n(i)}`}
            className={styles.word}
            x={x1}
            y={WORD_Y}
            width={x2 - x1}
            height="12"
            {...appear(0.8 + i * 0.06, 0.15)}
          />
        ))}
        {TOKENS.map(([x1, x2, h], i) => (
          <rect
            key={`t${n(i)}`}
            className={styles.token}
            data-hot={i === HOT || undefined}
            x={x1}
            y={BAR_Y}
            width={x2 - x1}
            height={h}
            style={bar(i)}
          />
        ))}
        <motion.text className={styles.label} x="0" y="96" {...rise(1.2)}>
          <tspan className={styles.step}>03</tspan> token signal
        </motion.text>
        <motion.path className={styles.line} d={L.scoreArrow} {...draw(1.65, 0.2)} />
        <motion.path className={styles.head} d={L.scoreHead} {...appear(1.8, 0.1)} />
        <motion.path className={styles.scale} d={`M ${n(scale.x1)} ${n(scale.y)} H ${n(scale.x2)}`} {...draw(1.75, 0.25)} />
        <motion.path
          className={styles.threshold}
          d={`M ${n(t1)} ${n(scale.y - 8)} V ${n(scale.y + 8)} M ${n(t2)} ${n(scale.y - 8)} V ${n(scale.y + 8)}`}
          {...appear(1.9, 0.15)}
        />
        <motion.text className={styles.label} x={L.scoreLabel.x} y={L.scoreLabel.y} data-role="score" {...rise(1.85)}>
          <tspan x={L.scoreLabel.x}>fitted token-only</tspan>{" "}
          <tspan x={L.scoreLabel.x} dy="16">
            risk score
          </tspan>
        </motion.text>
      </g>

      {/* Agreement guard lane (from 1.45s, overlapping the token lane's end): five samples, their
          meaning groups, the Consistent guard. */}
      <motion.path className={styles.line} d={L.sampleSpine} {...draw(1.45, 0.35)} />
      <g transform={`translate(${n(L.agreeLane.x)} ${n(L.agreeLane.y)})`} data-lane="agreement">
        <motion.text className={styles.laneTitle} x="0" y="0" {...rise(1.6)}>
          Agreement guard
        </motion.text>
        <motion.text className={styles.label} x="0" y="26" {...rise(1.7)}>
          <tspan className={styles.step}>04</tspan> five samples
        </motion.text>
        <motion.circle className={styles.node} cx="6" cy="74" r="5" {...settle(1.8, 0.25)} />
        {SAMPLES.map((s, i) => {
          const g = target(s.group);
          const end = { x: g.x - g.r - 3, y: g.y + s.dy };
          return (
            <motion.path
              key={`s${n(i)}`}
              className={styles.sample}
              data-sample={s.group}
              d={`M 11 74 C 60 74, ${n(end.x - 60)} ${n(end.y)}, ${n(end.x)} ${n(end.y)}`}
              // The dashed second group keeps its CSS dash, which path drawing would override: it
              // fades in on the same stagger instead, so the finished frame stays the still one.
              {...(s.group === "b" ? appear(1.9 + i * 0.08, 0.5) : draw(1.9 + i * 0.08, 0.5))}
            />
          );
        })}
        <motion.circle className={styles.group} data-group="a" cx={groupA.x} cy={groupA.y} r="9" {...settle(2.55)} />
        <motion.circle className={styles.group} data-group="b" cx={groupB.x} cy={groupB.y} r="7" {...settle(2.62)} />
        <motion.text className={styles.label} x={L.groupsLabel.x} y={L.groupsLabel.y} {...rise(2.65)}>
          <tspan className={styles.step}>05</tspan> meaning groups
        </motion.text>
        <motion.path
          className={styles.line}
          d={`M ${n(bracketX - 4)} ${n(groupA.y)} H ${n(bracketX)} V ${n(groupB.y)} H ${n(bracketX - 4)}`}
          {...draw(2.75, 0.2)}
        />
        <motion.path className={styles.line} d={L.guardArrow} {...draw(2.8, 0.2)} />
        <motion.path className={styles.head} d={L.guardHead} {...appear(2.95, 0.1)} />
        <motion.path
          className={styles.guard}
          data-role="guard-mark"
          d={`M ${n(guard.x)} ${n(guard.y - 14)} L ${n(guard.x + 14)} ${n(guard.y)} L ${n(guard.x)} ${n(guard.y + 14)} L ${n(guard.x - 14)} ${n(guard.y)} Z`}
          {...pulse(2.95, 0.6)}
        />
        <motion.text className={styles.label} x={guardLabel.x} y={guardLabel.y} data-role="guard" {...rise(3.05)}>
          {guardLabel.split ? (
            <>
              <tspan x={guardLabel.x}>consistent</tspan>{" "}
              <tspan x={guardLabel.x} dy="16">
                guard
              </tspan>
            </>
          ) : (
            "consistent guard"
          )}
        </motion.text>
      </g>

      {/* 06 The lanes meet only here (from 3.2s): the score feeds the whole state rule; the guard
          points at Consistent alone. Three possible states, revealed in turn, none selected. */}
      <motion.path className={styles.link} d={L.scoreLink} {...draw(3.2, 0.35)} />
      <motion.path className={styles.head} d={L.scoreLinkHead} {...appear(3.5, 0.1)} />
      <motion.path className={styles.link} data-link="guard" d={L.guardLink} {...draw(3.3, 0.3)} />
      <motion.path className={styles.head} d={L.guardLinkHead} {...appear(3.55, 0.1)} />
      <motion.path className={styles.scale} d={L.stateRule} {...draw(3.35, 0.3)} />
      <motion.text className={styles.label} x={L.stateLabel.x} y={L.stateLabel.y} {...rise(3.6, 0.2)}>
        <tspan className={styles.step}>06</tspan> state
      </motion.text>
      <g data-role="states">
        <motion.circle
          className={styles.glyphLow}
          data-state="consistent"
          cx={glyphs.low.x}
          cy={glyphs.low.y}
          r="6"
          {...reveal(3.65)}
        />
        <motion.g data-state="uncertain" {...reveal(3.75)}>
          <circle className={styles.glyphMid} cx={glyphs.mid.x} cy={glyphs.mid.y} r="6" />
          <path
            className={styles.glyphMidFill}
            d={`M ${n(glyphs.mid.x)} ${n(glyphs.mid.y - 6)} A 6 6 0 0 0 ${n(glyphs.mid.x)} ${n(glyphs.mid.y + 6)} Z`}
          />
        </motion.g>
        <motion.path
          className={styles.glyphHigh}
          data-state="high"
          d={`M ${n(glyphs.high.x)} ${n(glyphs.high.y - 7)} l 7 12 h -14 Z`}
          {...reveal(3.85)}
        />
      </g>
    </svg>
  );
}
