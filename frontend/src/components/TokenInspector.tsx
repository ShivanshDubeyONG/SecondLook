// The token inspector: everything about the selected token, in words, exact numbers and measured
// bars. Every sentence describes the model's next-token distribution at one step; none relates a
// token to truth or correctness.
import type { Token } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { formatNats, formatProbability, visibleWhitespace } from "../lib/format.ts";
import { BINS, LEVEL_WORDS, levelOf } from "../lib/levels.ts";
import { distinctAlternatives, explain, remainingProbability } from "../lib/reader.ts";
import type { Segment } from "../lib/segments.ts";
import styles from "./TokenInspector.module.css";

function Bar({ value, ticks = [] }: { value: number; ticks?: readonly number[] }) {
  // SVG attributes, not inline styles: the backend's Content-Security-Policy forbids those.
  const width = Math.max(0, Math.min(1, value)) * 100;
  return (
    <svg className={styles.bar} viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <rect x="0" y="0" width="100" height="6" className={styles.barTrack} />
      <rect x="0" y="0" width={width} height="6" className={styles.barValue} />
      {ticks.map((t) => (
        <line key={t} x1={t * 100} x2={t * 100} y1="0" y2="6" className={styles.tick} />
      ))}
    </svg>
  );
}

function Measure(props: { label: string; value: string; level?: string; fraction: number; ticks?: readonly number[] }) {
  return (
    <div className={styles.measure}>
      <dt>{props.label}</dt>
      <dd className="tabular">
        <span className={styles.measureValue}>{props.value}</span>
        {props.level && <span className={styles.level}>{COPY.reader.level(props.level)}</span>}
      </dd>
      <dd className={styles.measureBar}>
        <Bar value={props.fraction} {...(props.ticks ? { ticks: props.ticks } : {})} />
      </dd>
    </div>
  );
}

function natsScale(mode: "surprisal" | "entropy") {
  const bounds = BINS[mode];
  const cap = bounds[3] * 1.5;
  return { cap, ticks: bounds.map((b) => b / cap) };
}

function TokenDetails({ token, alternativesLabel }: { token: Token; alternativesLabel: string }) {
  const alternatives = distinctAlternatives(token);
  const remaining = remainingProbability(token);
  const s = natsScale("surprisal");
  const e = natsScale("entropy");
  return (
    <div className={styles.details}>
      <dl className={styles.measures}>
        <Measure
          label={COPY.reader.probability}
          value={formatProbability(token.selected_probability)}
          fraction={token.selected_probability}
        />
        <Measure
          label={COPY.reader.surprisal}
          value={formatNats(token.surprisal)}
          level={LEVEL_WORDS[levelOf(token.surprisal, "surprisal")]}
          fraction={token.surprisal / s.cap}
          ticks={s.ticks}
        />
        <Measure
          label={COPY.reader.entropy}
          value={formatNats(token.entropy)}
          level={LEVEL_WORDS[levelOf(token.entropy, "entropy")]}
          fraction={token.entropy / e.cap}
          ticks={e.ticks}
        />
      </dl>
      <p className={styles.scaleCaption}>{COPY.reader.scaleCaption}</p>
      <ul className={styles.explanation}>
        {explain(token).map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <h5 className={styles.subheading}>{alternativesLabel}</h5>
      <ol className={styles.alternatives}>
        <li className={styles.alternative} data-chosen="true">
          <span className={styles.altText}>{visibleWhitespace(token.token_text)}</span>
          <span className={styles.altTag}>{COPY.reader.chosenRow}</span>
          <span className={`${styles.altValue ?? ""} tabular`}>{formatProbability(token.selected_probability)}</span>
          <Bar value={token.selected_probability} />
        </li>
        {alternatives.map((alt) => (
          <li key={alt.token_id} className={styles.alternative}>
            <span className={styles.altText}>{visibleWhitespace(alt.token_text)}</span>
            <span className={styles.altTag}>{alt.is_special_token ? COPY.marks.endOfAnswer : ""}</span>
            <span className={`${styles.altValue ?? ""} tabular`}>{formatProbability(alt.probability)}</span>
            <Bar value={alt.probability} />
          </li>
        ))}
        {remaining !== null && (
          <li className={styles.alternative} data-derived="true">
            <span className={styles.altText}>{COPY.reader.remaining}</span>
            <span className={styles.altTag} />
            <span className={`${styles.altValue ?? ""} tabular`}>{formatProbability(remaining)}</span>
            <Bar value={remaining} />
            <span className={styles.derivedNote}>{COPY.reader.remainingNote}</span>
          </li>
        )}
      </ol>
      <p className={styles.tokenId}>{COPY.reader.tokenId(token.token_id)}</p>
    </div>
  );
}

export function TokenInspector(props: {
  segment: Segment | null;
  count: number;
  alternativesLabel: string;
  notable: { surprisal: number | null; entropy: number | null; surprisalText: string; entropyText: string };
  onSelect: (index: number) => void;
  onPrevious: () => void;
  onNext: () => void;
  onClear: () => void;
}) {
  const { segment, count, notable } = props;
  const first = segment?.tokens[0];
  return (
    <aside className={styles.inspector} data-selected={segment !== null || undefined} aria-labelledby="reader-heading">
      <span className={styles.link} aria-hidden="true" />
      <div className={styles.head}>
        <h4 id="reader-heading" className={styles.heading}>
          {COPY.reader.heading}
        </h4>
        {segment !== null && first !== undefined && (
          <p className={styles.position}>
            <span className={`${styles.positionTag ?? ""} tabular`} aria-hidden="true">
              {segment.index + 1}
            </span>
            <span className="tabular">{COPY.reader.position(segment.index + 1, count)}</span>
            <span className={styles.step}> · {COPY.reader.generationStep(first.generation_index)}</span>
          </p>
        )}
      </div>
      <div className={styles.nav}>
        <button type="button" className="btn" data-size="small" onClick={props.onPrevious} disabled={segment !== null && segment.index === 0}>
          <span aria-hidden="true">‹</span> {COPY.reader.previous}
        </button>
        <button type="button" className="btn" data-size="small" onClick={props.onNext} disabled={segment !== null && segment.index === count - 1}>
          {COPY.reader.next} <span aria-hidden="true">›</span>
        </button>
        {segment !== null && (
          <button type="button" onClick={props.onClear} className={`link-button ${styles.clear ?? ""}`}>
            {COPY.reader.clear}
          </button>
        )}
      </div>
      <div aria-live="polite" className={styles.body}>
        {segment === null || first === undefined ? (
          <div className={styles.empty}>
            <p>{COPY.reader.empty}</p>
            {(notable.surprisal !== null || notable.entropy !== null) && (
              <div className={styles.jumps}>
                <p className="kicker">{COPY.reader.jumpHeading}</p>
                {notable.surprisal !== null && (
                  <button
                    type="button"
                    className={styles.jumpButton}
                    onClick={() => {
                      if (notable.surprisal !== null) props.onSelect(notable.surprisal);
                    }}
                  >
                    <span>{COPY.reader.jumpSurprisal}</span>
                    <span className={styles.jumpToken}>{visibleWhitespace(notable.surprisalText)}</span>
                  </button>
                )}
                {notable.entropy !== null && (
                  <button
                    type="button"
                    className={styles.jumpButton}
                    onClick={() => {
                      if (notable.entropy !== null) props.onSelect(notable.entropy);
                    }}
                  >
                    <span>{COPY.reader.jumpEntropy}</span>
                    <span className={styles.jumpToken}>{visibleWhitespace(notable.entropyText)}</span>
                  </button>
                )}
              </div>
            )}
          </div>
        ) : (
          <div key={segment.index} className={styles.reading}>
            <p className={styles.chosenLabel}>{COPY.reader.chosen}</p>
            <p className={styles.chosen} dir="auto">
              {segment.kind === "special" ? first.token_text : visibleWhitespace(segment.leading + segment.text)}
            </p>
            {segment.kind === "special" && <p className={styles.note}>{COPY.reader.special}</p>}
            {segment.kind === "text" && /\s/u.test(segment.leading + segment.text) && (
              <p className={styles.note}>{COPY.reader.whitespace}</p>
            )}
            {segment.tokens.length > 1 && <p className={styles.note}>{COPY.reader.fragments(segment.tokens.length)}</p>}
            {segment.tokens.map((token, i) => (
              <section
                key={token.generation_index}
                className={styles.fragment}
                aria-label={segment.tokens.length > 1 ? COPY.reader.fragment(i + 1) : undefined}
              >
                {segment.tokens.length > 1 && (
                  <p className={styles.fragmentHeading}>
                    {COPY.reader.fragment(i + 1)} · <span className={styles.mono}>{visibleWhitespace(token.token_text)}</span>
                  </p>
                )}
                <TokenDetails token={token} alternativesLabel={props.alternativesLabel} />
              </section>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}
