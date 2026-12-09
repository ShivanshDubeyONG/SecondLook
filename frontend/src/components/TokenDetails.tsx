// Token uncertainty (folded under the result summary): the answer again with its token marks in the
// text, the token profile, the mark mode and scale legend, and the served caption. Selecting a
// token opens it in the token inspector beside this panel.
import { useState } from "react";
import type { About, AppResult } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { BINS, LEVEL_WORDS, type Level, type MarkMode } from "../lib/levels.ts";
import type { SegmentPlan } from "../lib/segments.ts";
import styles from "./TokenDetails.module.css";
import { Segmented } from "./Segmented.tsx";
import { TokenMarks } from "./TokenMarks.tsx";
import { TokenProfile } from "./TokenProfile.tsx";

const MODES: MarkMode[] = ["surprisal", "entropy", "off"];
const LEVELS: Level[] = [0, 1, 2, 3, 4];

function rangeText(mode: Exclude<MarkMode, "off">, level: Level): string {
  if (mode === "surprisal") {
    const p = ["> 90%", "50–90%", "20–50%", "5–20%", "< 5%"][level];
    return `p ${p ?? ""}`;
  }
  const b = BINS.entropy;
  const ranges = [
    `< ${String(b[0])}`,
    `${String(b[0])}–${String(b[1])}`,
    `${String(b[1])}–${String(b[2])}`,
    `${String(b[2])}–${String(b[3])}`,
    `≥ ${String(b[3])}`,
  ];
  return `${ranges[level] ?? ""} nats`;
}

export function TokenDetails(props: {
  answer: NonNullable<AppResult["answer"]>;
  about: About;
  plan: SegmentPlan;
  mode: MarkMode;
  onMode: (mode: MarkMode) => void;
  selected: number | null;
  onSelect: (index: number | null) => void;
}) {
  const { answer, plan, mode } = props;
  const [rangesOpen, setRangesOpen] = useState(false);
  const textTokens = answer.tokens.filter((t) => !t.is_special_token).length;
  const meta = [
    COPY.result.meta.tokens(textTokens),
    COPY.result.meta.greedy,
    answer.is_truncated ? COPY.result.meta.cut : COPY.result.meta.eos,
  ].join(" · ");

  return (
    <div className={styles.stage}>
      <p className={styles.meta}>{meta}</p>
      {plan.layout === "inline" ? (
        <div className={styles.answer} dir="auto">
          <TokenMarks plan={plan} mode={mode} selected={props.selected} onSelect={props.onSelect} label={COPY.marks.tokensLabel} />
          {answer.is_truncated && (
            <span className={styles.cut} aria-hidden="true">
              {" "}⁄⁄ {COPY.result.cutMark}
            </span>
          )}
        </div>
      ) : (
        <>
          <p className={styles.answer} dir="auto" aria-hidden="true">
            {answer.text}
          </p>
          <p className={styles.note}>{COPY.marks.offsetsUnavailable}</p>
          <div className={styles.strip}>
            <TokenMarks plan={plan} mode={mode} selected={props.selected} onSelect={props.onSelect} label={COPY.marks.stripLabel} />
          </div>
        </>
      )}
      <TokenProfile segments={plan.segments} mode={mode} selected={props.selected} onSelect={props.onSelect} />

      <div className={styles.controls}>
        <Segmented
          legend={COPY.marks.legend}
          name="mark-mode"
          value={mode}
          options={MODES.map((m) => ({ value: m, label: COPY.marks.modes[m] }))}
          onChange={props.onMode}
        />
        {mode === "off" ? (
          <p className={styles.modeHelp}>{COPY.marks.offNote}</p>
        ) : (
          <p className={styles.modeHelp}>{COPY.marks.modeHelp[mode]}</p>
        )}
      </div>

      {mode !== "off" && (
        <figure className={styles.scale} aria-labelledby="scale-caption">
          <figcaption id="scale-caption" className={styles.scaleCaption}>
            <span>
              {COPY.marks.scale} · {COPY.marks.modes[mode]}
            </span>
            <button
              type="button"
              className="link-button"
              aria-expanded={rangesOpen}
              aria-controls="scale-ranges"
              onClick={() => {
                setRangesOpen((open) => !open);
              }}
            >
              {COPY.marks.scaleToggle}
            </button>
          </figcaption>
          <ol className={styles.bins}>
            {LEVELS.map((level) => (
              <li key={level} className={styles.bin}>
                <span className={styles.swatch} data-level={level} aria-hidden="true">
                  Aa
                </span>
                <span className={styles.binWord}>{LEVEL_WORDS[level]}</span>
                <span className={styles.binRange} hidden={!rangesOpen}>
                  {rangeText(mode, level)}
                </span>
              </li>
            ))}
          </ol>
          <p id="scale-ranges" className={styles.scaleNote} hidden={!rangesOpen}>
            {COPY.marks.scaleNote}
          </p>
        </figure>
      )}
      <p className={styles.caption}>{props.about.honesty.token_caption}</p>
    </div>
  );
}
