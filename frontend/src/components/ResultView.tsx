// A result in three layers: the summary (question, answer, state, risk, explanation); three
// evidence tracks (token signal, sample agreement, risk model) that each open their detail; and
// the three folded sections: token uncertainty with the token inspector, the five sampled answers
// and their meaning groups, and the technical details. Every detail is closed until asked for.
import { useMemo, useState, type ReactNode } from "react";
import type { About, AppResult } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { notableTokens } from "../lib/evidence.ts";
import type { MarkMode } from "../lib/levels.ts";
import { buildSegments } from "../lib/segments.ts";
import { EvidenceTracks, type Track } from "./EvidenceTracks.tsx";
import { Fold } from "./Fold.tsx";
import { MeaningGroups } from "./MeaningGroups.tsx";
import styles from "./ResultView.module.css";
import { Summary } from "./Summary.tsx";
import { Technical } from "./Technical.tsx";
import { TokenDetails } from "./TokenDetails.tsx";
import { TokenInspector } from "./TokenInspector.tsx";

export function ResultView(props: {
  result: AppResult;
  about: About;
  tagline: string;
  notice?: ReactNode;
  replay: boolean;
  onAskAnother: () => void;
}) {
  const { result, about } = props;
  const D = COPY.result.details;
  const [mode, setMode] = useState<MarkMode>("surprisal");
  const [selected, setSelected] = useState<number | null>(null);
  const [tokensOpen, setTokensOpen] = useState(false);
  const [samplesOpen, setSamplesOpen] = useState(false);
  const [technicalOpen, setTechnicalOpen] = useState(false);

  function openTrack(track: Track) {
    const opening = !{ tokens: tokensOpen, samples: samplesOpen, technical: technicalOpen }[track];
    if (track === "tokens") setTokensOpen(opening);
    if (track === "samples") setSamplesOpen(opening);
    if (track === "technical") setTechnicalOpen(opening);
    if (!opening) return;
    const target = { tokens: "tokens-heading", samples: "samples-heading", technical: "technical-heading" }[track];
    requestAnimationFrame(() => {
      const smooth = typeof window.matchMedia === "function" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      document.getElementById(target)?.scrollIntoView({ block: "start", behavior: smooth ? "smooth" : "auto" });
    });
  }
  const answer = result.answer;
  const plan = useMemo(() => (answer ? buildSegments(answer) : null), [answer]);
  const count = plan?.segments.length ?? 0;
  const segment = plan && selected !== null ? (plan.segments[selected] ?? null) : null;

  const segmentOf = (generationIndex: number) =>
    plan?.segments.find((s) => s.tokens.some((t) => t.generation_index === generationIndex))?.index ?? null;
  const notable = answer ? notableTokens(answer.tokens) : { surprisal: null, entropy: null };
  const surprisalIndex = notable.surprisal ? segmentOf(notable.surprisal.generation_index) : null;
  const entropyIndex = notable.entropy ? segmentOf(notable.entropy.generation_index) : null;
  const sampleCount = result.samples?.length ?? 0;

  return (
    <article className={styles.result} aria-labelledby="answer-heading">
      <Summary
        result={result}
        about={about}
        tagline={props.tagline}
        notice={props.notice}
        showSaved={result.saved && !props.replay}
        onAskAnother={props.onAskAnother}
      />

      <EvidenceTracks
        result={result}
        open={{ tokens: tokensOpen, samples: samplesOpen, technical: technicalOpen }}
        onOpen={openTrack}
      />

      {answer && plan && (
        <Fold
          id="tokens"
          heading={D.tokens}
          summary={D.tokensSummary}
          open={tokensOpen}
          onToggle={() => {
            setTokensOpen((open) => !open);
          }}
        >
          <div className={styles.tokens}>
            <div className={styles.tokenMain}>
              <TokenDetails
                answer={answer}
                about={about}
                plan={plan}
                mode={mode}
                onMode={setMode}
                selected={selected}
                onSelect={setSelected}
              />
            </div>
            <div className={styles.inspector}>
              <TokenInspector
                segment={segment}
                count={count}
                alternativesLabel={about.honesty.alternatives_label}
                notable={{
                  surprisal: surprisalIndex,
                  entropy: entropyIndex,
                  surprisalText: notable.surprisal?.token_text ?? "",
                  entropyText: notable.entropy?.token_text ?? "",
                }}
                onSelect={setSelected}
                onPrevious={() => {
                  setSelected((s) => (s === null ? 0 : Math.max(0, s - 1)));
                }}
                onNext={() => {
                  setSelected((s) => (s === null ? 0 : Math.min(count - 1, s + 1)));
                }}
                onClear={() => {
                  setSelected(null);
                }}
              />
            </div>
          </div>
        </Fold>
      )}

      {sampleCount > 0 && (
        <Fold
          id="samples"
          heading={D.samples}
          summary={D.samplesSummary}
          note={D.samplesDisclaimer}
          open={samplesOpen}
          onToggle={() => {
            setSamplesOpen((open) => !open);
          }}
        >
          <MeaningGroups result={result} agreementNote={about.honesty.agreement_note} />
        </Fold>
      )}

      <Technical
        result={result}
        about={about}
        open={technicalOpen}
        onToggle={() => {
          setTechnicalOpen((o) => !o);
        }}
        onSelectToken={(generationIndex) => {
          const index = segmentOf(generationIndex);
          if (index === null) return;
          setTokensOpen(true);
          setSelected(index);
          requestAnimationFrame(() => {
            document.getElementById("reader-heading")?.scrollIntoView({ block: "nearest" });
          });
        }}
      />
    </article>
  );
}
