// "Three readings of this answer" as a workspace for the current analysis (D56): what happened for
// this answer, never how the system did overall (that is the Evidence page).
//
//   A. Token profile: every generated token in order, its bar the token's surprisal (−ln p) on fixed
//      display bins; hover or focus shows the exact surprisal, probability and entropy and the
//      recorded next-token alternatives. One tab stop; the arrow keys move between tokens.
//   B. Five-sample constellation: one path per sampled answer, ending in its real meaning group;
//      the paths start together and separate once into their groups. The legend names each group
//      by its members and its first member's text; the full texts are in "Five sampled answers".
//   C. Risk position: the raw score z on the frozen thresholds, the marker travelling once to its
//      place, the calibrated risk, the assigned state, and each range's group-level final-test
//      observed error, labelled as such. No per-feature contribution is shown: the result does not
//      report one.
//
// Every value is read from the result (or, for the group-level line, from the generated results
// module); nothing is recomputed into a new claim. A tall bar means surprising to the model, not
// wrong; the majority group is not marked as correct.
import { motion, useReducedMotion } from "motion/react";
import { useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import type { About, AppResult, RiskState, Token } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { collate, type Group } from "../lib/collation.ts";
import { guardBlocked, notableTokens, scoreRange, thresholdAxis } from "../lib/evidence.ts";
import { formatNats, formatProbability, formatRate, formatRisk, visibleWhitespace } from "../lib/format.ts";
import { BINS } from "../lib/levels.ts";
import { RESULTS } from "../results/results.gen.ts";
import styles from "./AnalysisWorkspace.module.css";
import { StateGlyph } from "./StateGlyph.tsx";

const E = COPY.evidence;
const W = COPY.workspace;
const T = COPY.technical.risk;
const LABEL_LIMIT = 16;
const signed = (value: number, digits = 2) => (value < 0 ? `−${Math.abs(value).toFixed(digits)}` : value.toFixed(digits));

// --- A. token profile -------------------------------------------------------------------------

/** Token text for display: trimmed, or with its whitespace made visible when it is only whitespace. */
function shown(text: string): string {
  return text.trim() || visibleWhitespace(text);
}

function tokenLabel(token: Token): string {
  if (token.is_special_token) return "⟂";
  return shown(token.token_text);
}

function TokenChart({ tokens, about }: { tokens: readonly Token[]; about: About }) {
  const notable = notableTokens(tokens).surprisal;
  const initial = notable ? tokens.indexOf(notable) : 0;
  const [active, setActive] = useState(Math.max(0, initial));
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const cap = BINS.surprisal[3] * 1.5;
  const height = (value: number) => Math.max(2, Math.min(1, value / cap) * 100);
  const labelled = tokens.length <= LABEL_LIMIT;
  const token = tokens[active];
  const count = tokens.length;

  function onKey(event: KeyboardEvent<HTMLOListElement>) {
    let next: number | null = null;
    if (event.key === "ArrowRight") next = Math.min(count - 1, active + 1);
    else if (event.key === "ArrowLeft") next = Math.max(0, active - 1);
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = count - 1;
    if (next === null) return;
    event.preventDefault();
    setActive(next);
    buttons.current[next]?.focus();
  }

  return (
    <div className={styles.tokenChart}>
      <p className={styles.reading}>
        {W.tokenSummary(count)}{" "}
        {notable ? E.tokenReading(notable.token_text.trim() || notable.token_text, formatNats(notable.surprisal)) : E.tokenNone}
      </p>
      <div className={styles.chartArea}>
        <p className={`${styles.axis ?? ""} mono`} aria-hidden="true">
          {COPY.marks.profileAxis(COPY.marks.modes.surprisal)}
        </p>
        <div className={styles.scroller}>
          {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- arrow keys move between the token buttons (one tab stop) */}
          <ol className={styles.bars} aria-label={COPY.marks.tokensLabel} data-labelled={labelled || undefined} onKeyDown={onKey}>
            {tokens.map((t, i) => {
              const clipped = t.surprisal > cap;
              return (
                <li key={t.generation_index} className={styles.barItem}>
                  <button
                    ref={(node) => {
                      buttons.current[i] = node;
                    }}
                    type="button"
                    className={styles.bar}
                    tabIndex={i === active ? 0 : -1}
                    aria-pressed={i === active}
                    aria-label={W.tokenName({
                      index: i + 1,
                      count,
                      text: t.is_special_token ? COPY.marks.endOfAnswer : t.token_text,
                      surprisal: formatNats(t.surprisal),
                      probability: formatProbability(t.selected_probability),
                      entropy: formatNats(t.entropy),
                    })}
                    data-special={t.is_special_token || undefined}
                    onPointerEnter={() => {
                      setActive(i);
                    }}
                    onFocus={() => {
                      setActive(i);
                    }}
                    onClick={() => {
                      setActive(i);
                    }}
                    style={{ "--h": `${String(height(t.surprisal))}%`, "--i": String(Math.min(i, 16)) } as CSSProperties}
                  >
                    <span className={styles.column} aria-hidden="true">
                      <span className={styles.fill} />
                      {clipped && <span className={styles.clip} />}
                    </span>
                    {labelled && (
                      <span className={styles.barLabel} aria-hidden="true" dir="auto">
                        {tokenLabel(t)}
                      </span>
                    )}
                  </button>
                </li>
              );
            })}
          </ol>
        </div>
      </div>
      {token && (
        <div className={styles.readout} aria-hidden="true">
          <p className={styles.readoutHead}>
            <span className={`${styles.readoutIndex ?? ""} mono`}>{COPY.reader.position(active + 1, count)}</span>
            <span className={styles.readoutToken} dir="auto">
              {token.is_special_token ? COPY.marks.endOfAnswer : `“${shown(token.token_text)}”`}
            </span>
          </p>
          <dl className={styles.readoutValues}>
            <div>
              <dt>{COPY.reader.surprisal}</dt>
              <dd className="mono">{formatNats(token.surprisal)}</dd>
            </div>
            <div>
              <dt>{COPY.reader.probability}</dt>
              <dd className="mono">{formatProbability(token.selected_probability)}</dd>
            </div>
            <div>
              <dt>{COPY.reader.entropy}</dt>
              <dd className="mono">{formatNats(token.entropy)}</dd>
            </div>
          </dl>
          <p className={styles.altHead}>{about.honesty.alternatives_label}</p>
          {token.top_alternatives.length > 0 ? (
            <ul className={styles.alts}>
              {[{ text: token.token_text, p: token.selected_probability, chosen: true }, ...token.top_alternatives.filter((a) => a.token_id !== token.token_id).slice(0, 3).map((a) => ({ text: a.token_text, p: a.probability, chosen: false }))].map((a, i) => (
                <li key={`${String(i)}-${a.text}`} data-chosen={a.chosen || undefined}>
                  <span className={styles.altText} dir="auto">
                    {shown(a.text)}
                  </span>
                  <span className={styles.altBar}>
                    <span style={{ width: `${String(Math.max(1, a.p * 100))}%` }} />
                  </span>
                  <span className="mono">{formatProbability(a.p)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className={styles.muted}>{W.noAlternatives}</p>
          )}
        </div>
      )}
      <p className={styles.hint}>{W.tokenHint}</p>
      <p className={styles.caption}>{about.honesty.token_caption}</p>
    </div>
  );
}

// --- B. five-sample constellation ------------------------------------------------------------

const VIEW_W = 320;
const VIEW_H = 200;
const ORIGIN = { x: 26, y: 100 };
const END_X = 252;

function pathTo(y: number): string {
  return `M${String(ORIGIN.x)} ${String(ORIGIN.y)} C120 ${String(ORIGIN.y)} 150 ${String(y)} ${String(END_X)} ${String(y)}`;
}

function Constellation({ result }: { result: AppResult }) {
  const reduce = useReducedMotion() ?? false;
  const samples = result.samples ?? [];
  const groups: Group[] = result.semantic ? collate(result.semantic, samples) : [];
  const total = samples.length;

  // Each group gets a band of the drawing; its members fan out slightly inside the band.
  const ends = new Map<string, number>();
  const groupY: number[] = [];
  if (groups.length > 0) {
    const band = (VIEW_H - 40) / groups.length;
    groups.forEach((g, gi) => {
      const centre = 20 + band * gi + band / 2;
      groupY.push(centre);
      g.members.forEach((m, mi) => {
        const spread = Math.min(9, band / (g.members.length + 1));
        ends.set(m.sample_answer_id, centre + (mi - (g.members.length - 1) / 2) * spread);
      });
    });
  } else {
    samples.forEach((s, i) => ends.set(s.sample_answer_id, 24 + ((VIEW_H - 48) / Math.max(1, total - 1)) * i));
  }

  if (total === 0) return <p className={styles.reading}>{E.samplesNone}</p>;

  const reading = groups.length === 0 ? E.samplesUngrouped(total) : E.samplesReading(groups.length, total);
  return (
    <div className={styles.constellation}>
      <p className={styles.reading}>{reading}</p>
      <div className={styles.constellationBody}>
        <svg
          className={styles.constellationSvg}
          viewBox={`0 0 ${String(VIEW_W)} ${String(VIEW_H)}`}
          role="img"
          aria-label={groups.length > 0 ? W.constellationName(groups.length, total) : E.samplesUngrouped(total)}
          focusable="false"
        >
          <circle cx={ORIGIN.x} cy={ORIGIN.y} r="9" className={styles.origin} />
          <text x={ORIGIN.x} y={ORIGIN.y + 4} textAnchor="middle" className={styles.originText}>
            {W.origin}
          </text>
          {samples.map((s, i) => {
            const y = ends.get(s.sample_answer_id) ?? ORIGIN.y;
            return (
              <g key={s.sample_answer_id}>
                <motion.path
                  className={styles.trace}
                  initial={reduce ? false : { d: pathTo(ORIGIN.y) }}
                  animate={{ d: pathTo(y) }}
                  transition={{ duration: 0.9, delay: 0.25 + i * 0.05, ease: [0.16, 1, 0.3, 1] }}
                />
                <motion.circle
                  className={styles.sampleDot}
                  cx={END_X}
                  r="3.5"
                  initial={reduce ? false : { cy: ORIGIN.y }}
                  animate={{ cy: y }}
                  transition={{ duration: 0.9, delay: 0.25 + i * 0.05, ease: [0.16, 1, 0.3, 1] }}
                />
              </g>
            );
          })}
          {groups.map((g, gi) => {
            // The group's bar spans exactly its own members' dots (radius 3.5), so it visibly
            // gathers them and nothing else (D62).
            const ys = g.members.map((m) => ends.get(m.sample_answer_id) ?? groupY[gi] ?? 0);
            return (
              <g key={g.clusterIndex}>
                <line
                  x1={END_X + 12}
                  x2={END_X + 12}
                  y1={Math.min(...ys) - 3.5}
                  y2={Math.max(...ys) + 3.5}
                  className={styles.groupBar}
                  data-group-bar={g.letter}
                />
                <text x={END_X + 22} y={(groupY[gi] ?? 0) + 5} className={styles.groupLetter}>
                  {g.letter}
                </text>
              </g>
            );
          })}
        </svg>
        {groups.length > 0 && (
          <ul className={styles.groupList}>
            {groups.map((g) => (
              <li key={g.clusterIndex}>
                <p className={styles.groupHead}>
                  <span className={`${styles.groupTag ?? ""} mono`}>{g.letter}</span>
                  <span>{COPY.collation.groupLabel(g.letter)}</span>
                  <span className="mono">{COPY.collation.count(g.size, total)}</span>
                  {g.fullyMatchesMain && <span className={`${styles.mainTag ?? ""} mono`}>{COPY.collation.mainMarker}</span>}
                </p>
                <p className={styles.groupText} dir="auto">
                  “{g.members[0]?.text ?? ""}”
                </p>
                <p className={styles.groupMembers}>{COPY.collation.samples(g.members.map((m) => m.sample_index + 1))}</p>
              </li>
            ))}
          </ul>
        )}
      </div>
      {/* The full raw-generation warning stays beside Five sampled answers (D50); this is the
          drawing's own reading note, not a second copy of it (D57). */}
      <p className={styles.caution}>{W.pathsNote}</p>
    </div>
  );
}

// --- C. risk position -------------------------------------------------------------------------

const REGION_STATE: Record<"lower" | "middle" | "high", RiskState> = {
  lower: "consistent",
  middle: "uncertain",
  high: "high_risk",
};

function RiskPosition({ result, riskLabel, onShowTechnical }: { result: AppResult; riskLabel: string; onShowTechnical: () => void }) {
  const reduce = useReducedMotion() ?? false;
  const risk = result.risk;
  if (!risk) return <p className={styles.reading}>{E.riskNone}</p>;
  const axis = thresholdAxis(risk);
  const pct = (v: number) => Math.max(0, Math.min(100, axis.at(v) * 100));
  const low = pct(risk.consistent_threshold_z);
  const high = pct(risk.high_risk_threshold_z);
  const at = pct(risk.z);
  const range = scoreRange(risk);
  const regions = [
    { id: "lower" as const, left: 0, width: low },
    { id: "middle" as const, left: low, width: high - low },
    { id: "high" as const, left: high, width: 100 - high },
  ];
  const observed = (state: RiskState) => RESULTS.finalTest.states.find((s) => s.id === state)?.observedError?.value ?? null;

  return (
    <div className={styles.riskPosition}>
      <p className={styles.riskValue}>
        <strong className="mono">{formatRisk(risk.estimated_risk_of_incorrect_answer)}</strong>
        <span>{riskLabel}</span>
      </p>
      <p className={styles.stateLine}>
        <StateGlyph state={result.state.risk_state} size={18} />
        <span>{result.state.ui_label}</span>
      </p>
      <figure className={styles.scaleFigure}>
        <div
          className={styles.scale}
          role="img"
          aria-label={W.riskScaleName(signed(risk.z), result.state.ui_label)}
        >
          {regions.map((r) => (
            <span
              key={r.id}
              className={styles.region}
              data-state={REGION_STATE[r.id]}
              data-current={range === r.id || undefined}
              style={{ left: `${String(r.left)}%`, width: `${String(r.width)}%` }}
            />
          ))}
          <span className={styles.threshold} style={{ left: `${String(low)}%` }} />
          <span className={styles.threshold} style={{ left: `${String(high)}%` }} />
          <motion.span
            className={styles.marker}
            initial={reduce ? false : { left: "0%" }}
            animate={{ left: `${String(at)}%` }}
            transition={{ duration: 0.9, delay: 0.3, ease: [0.16, 1, 0.3, 1] }}
          >
            <span className={`${styles.markerLabel ?? ""} mono`} data-edge={at < 15 ? "start" : at > 85 ? "end" : undefined}>
              z {signed(risk.z)}
            </span>
          </motion.span>
        </div>
        <div className={`${styles.scaleTicks ?? ""} mono`} aria-hidden="true">
          <span style={{ left: `${String(low)}%` }}>{signed(risk.consistent_threshold_z)}</span>
          <span style={{ left: `${String(high)}%` }}>{signed(risk.high_risk_threshold_z)}</span>
        </div>
        <figcaption className={styles.scaleCaption}>
          {T.axisCaption(axis.min, axis.max)} {T.lowThreshold} {signed(risk.consistent_threshold_z)} · {T.highThreshold}{" "}
          {signed(risk.high_risk_threshold_z)} · {T.current}: z {signed(risk.z)} ({T.regions[range]})
        </figcaption>
      </figure>
      {guardBlocked(risk) && <p className={styles.caution}>{T.guardBlocked}</p>}
      <div className={styles.groupLevel}>
        <p className={`${styles.groupLevelHead ?? ""} mono`}>{W.groupLevel}</p>
        <ul>
          {regions.map((r) => {
            const value = observed(REGION_STATE[r.id]);
            const label = RESULTS.finalTest.states.find((s) => s.id === REGION_STATE[r.id])?.label ?? "";
            return (
              <li key={r.id} data-current={range === r.id || undefined}>
                <StateGlyph state={REGION_STATE[r.id]} size={14} />
                <span>{label}</span>
                <span className="mono">{value === null ? COPY.technical.unknown : `${formatRate(Number(value))} ${W.observedError}`}</span>
              </li>
            );
          })}
        </ul>
      </div>
      <p className={styles.muted}>{W.scoreSource}</p>
      <button type="button" className={styles.toTechnical} onClick={onShowTechnical}>
        <span>{W.toTechnical}</span>
        <svg viewBox="0 0 16 16" aria-hidden="true" focusable="false">
          <path d="M8 3v9M4.5 8.5L8 12l3.5-3.5" />
        </svg>
      </button>
    </div>
  );
}

// --- the workspace ----------------------------------------------------------------------------

export function AnalysisWorkspace({
  result,
  about,
  onShowTechnical,
}: {
  result: AppResult;
  about: About;
  onShowTechnical: () => void;
}) {
  const answer = result.answer;
  const tokens = useMemo(() => answer?.tokens ?? [], [answer]);
  return (
    <section className={styles.workspace} aria-labelledby="evidence-heading" data-state={result.state.risk_state}>
      <header className={styles.head}>
        <h3 id="evidence-heading" className={styles.heading}>
          {E.heading}
        </h3>
        {result.question !== null && (
          <p className={styles.question} dir="auto">
            <span className={`${styles.questionLabel ?? ""} mono`}>{W.question}</span>
            <span className={styles.questionText}>{result.question}</span>
          </p>
        )}
      </header>
      <div className={styles.tiles}>
        <section className={styles.tile} data-tile="tokens" aria-labelledby="reading-tokens">
          <h4 id="reading-tokens" className={styles.tileTitle}>
            <span className={`${styles.index ?? ""} mono`} aria-hidden="true">
              A
            </span>
            {E.tokens}
          </h4>
          {tokens.length > 0 ? <TokenChart tokens={tokens} about={about} /> : <p className={styles.reading}>{E.tokenNone}</p>}
        </section>
        <section className={styles.tile} data-tile="samples" aria-labelledby="reading-samples">
          <h4 id="reading-samples" className={styles.tileTitle}>
            <span className={`${styles.index ?? ""} mono`} aria-hidden="true">
              B
            </span>
            {E.samples}
          </h4>
          <Constellation result={result} />
        </section>
        <section className={styles.tile} data-tile="risk" aria-labelledby="reading-risk">
          <h4 id="reading-risk" className={styles.tileTitle}>
            <span className={`${styles.index ?? ""} mono`} aria-hidden="true">
              C
            </span>
            {E.risk}
          </h4>
          <RiskPosition result={result} riskLabel={about.honesty.risk_label} onShowTechnical={onShowTechnical} />
        </section>
      </div>
    </section>
  );
}
