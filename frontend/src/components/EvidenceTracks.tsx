// Layer two of a result: three readings of the same answer as tracks — token signal, sample
// agreement and the risk model. Each draws a real value from the result and opens the matching
// detailed section below. The drawings are decorative; each track's text carries its meaning.
import type { AppResult } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { TokenField } from "../graphics/TokenField.tsx";
import { collate } from "../lib/collation.ts";
import { notableTokens } from "../lib/evidence.ts";
import { formatNats, formatRisk } from "../lib/format.ts";
import styles from "./EvidenceTracks.module.css";

export type Track = "tokens" | "samples" | "technical";

function Chevron() {
  return (
    <svg className={styles.chevron} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M4 6l4 4 4-4" />
    </svg>
  );
}

export function EvidenceTracks({
  result,
  open,
  onOpen,
}: {
  result: AppResult;
  open: Record<Track, boolean>;
  onOpen: (track: Track) => void;
}) {
  const E = COPY.evidence;
  const answer = result.answer;
  const notable = answer ? notableTokens(answer.tokens).surprisal : null;
  const samples = result.samples ?? [];
  const semantic = result.semantic;
  const groups = semantic ? collate(semantic, samples) : [];
  const risk = result.risk;
  const riskValue = risk?.estimated_risk_of_incorrect_answer ?? null;

  const tokenReading = notable ? E.tokenReading(notable.token_text.trim() || notable.token_text, formatNats(notable.surprisal)) : E.tokenNone;
  const sampleReading =
    groups.length === 0 ? (samples.length > 0 ? E.samplesUngrouped(samples.length) : E.samplesNone) : E.samplesReading(groups.length, samples.length);
  const riskReading = riskValue === null ? E.riskNone : E.riskReading(formatRisk(riskValue));

  return (
    <section className={styles.tracks} aria-labelledby="evidence-heading" data-state={result.state.risk_state}>
      <h3 id="evidence-heading" className={styles.heading}>
        {E.heading}
      </h3>
      <ol className={styles.list}>
        {answer && (
          <li>
            <button type="button" className={styles.track} aria-expanded={open.tokens} onClick={() => { onOpen("tokens"); }}>
              <span className={`${styles.index ?? ""} mono`} aria-hidden="true">01</span>
              <span className={styles.title}>{E.tokens}</span>
              <span className={styles.visual}>
                <TokenField tokens={answer.tokens} />
              </span>
              <span className={styles.reading}>{tokenReading}</span>
              <Chevron />
            </button>
          </li>
        )}
        {samples.length > 0 && (
          <li>
            <button type="button" className={styles.track} aria-expanded={open.samples} onClick={() => { onOpen("samples"); }}>
              <span className={`${styles.index ?? ""} mono`} aria-hidden="true">02</span>
              <span className={styles.title}>{E.samples}</span>
              <span className={styles.visual} aria-hidden="true">
                <span className={styles.groups}>
                  {groups.length > 0
                    ? groups.map((g) => (
                        <span key={g.clusterIndex} className={styles.group} data-main={g.fullyMatchesMain || undefined}>
                          {g.members.map((m) => (
                            <span key={m.sample_answer_id} className={styles.dot} />
                          ))}
                          <span className={`${styles.letter ?? ""} mono`}>{g.letter}</span>
                        </span>
                      ))
                    : samples.map((s) => <span key={s.sample_answer_id} className={styles.dot} data-loose="" />)}
                </span>
              </span>
              <span className={styles.reading}>{sampleReading}</span>
              <Chevron />
            </button>
          </li>
        )}
        <li>
          <button type="button" className={styles.track} aria-expanded={open.technical} onClick={() => { onOpen("technical"); }}>
            <span className={`${styles.index ?? ""} mono`} aria-hidden="true">03</span>
            <span className={styles.title}>{E.risk}</span>
            <span className={styles.visual} aria-hidden="true">
              <span className={styles.scale}>
                <span className={styles.scaleTrack} />
                {riskValue !== null && (
                  <span className={styles.scaleMark} style={{ left: `${String(Math.max(0, Math.min(1, riskValue)) * 100)}%` }} />
                )}
                <span className={`${styles.scaleEnd ?? ""} mono`}>0%</span>
                <span className={`${styles.scaleEnd ?? ""} mono`} data-end="high">100%</span>
              </span>
            </span>
            <span className={styles.reading}>{riskReading}</span>
            <Chevron />
          </button>
        </li>
      </ol>
      <p className={styles.note}>{E.note}</p>
    </section>
  );
}
