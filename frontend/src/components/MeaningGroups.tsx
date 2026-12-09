// Meaning groups as a collation: the main answer is the base reading and the five samples are
// variant readings grouped by meaning. Group order is the algorithm's own; size implies nothing,
// and the largest group is never presented as the right one. Selecting a sample shows how the
// language-inference model compared it with the main answer.
import { useId, useState } from "react";
import type { AppResult, EquivalenceEvidence, Sample } from "../api/types.ts";
import { COPY } from "../copy.ts";
import { RELATIONSHIP_TEXT, collate, wordDifferences } from "../lib/collation.ts";
import { Convergence } from "../graphics/Convergence.tsx";
import { formatProbability } from "../lib/format.ts";
import styles from "./MeaningGroups.module.css";

function Reading({ sample, base, marks }: { sample: Sample; base: string | null; marks: boolean }) {
  const pieces = base !== null && marks ? wordDifferences(sample.text, base) : null;
  return (
    <span className={styles.readingText} dir="auto">
      {pieces
        ? pieces.map((piece, i) =>
            piece.differs ? (
              <span key={i} className={styles.differs} data-differs="">
                {piece.text}
                {piece.hasDigit && (
                  <>
                    <span className={styles.numberMark} aria-hidden="true">
                      #
                    </span>
                    <span className="sr-only"> ({COPY.collation.numberMark})</span>
                  </>
                )}
              </span>
            ) : (
              <span key={i}>{piece.text}</span>
            ),
          )
        : sample.text}
      {sample.is_truncated && (
        <span className={styles.cutOff}>
          <span aria-hidden="true">⁄⁄ </span>
          {COPY.collation.cutOff}
        </span>
      )}
    </span>
  );
}

function Positions({ members, total }: { members: readonly Sample[]; total: number }) {
  const filled = new Set(members.map((m) => m.sample_index));
  return (
    <span className={styles.positions} aria-hidden="true">
      {Array.from({ length: total }, (_, i) => (
        <span key={i} className={styles.position} data-filled={filled.has(i) || undefined}>
          {i + 1}
        </span>
      ))}
    </span>
  );
}

function Direction({ from, to, probability, label }: { from: string; to: string; probability: number; label: string }) {
  return (
    <div className={styles.direction}>
      <dt>{COPY.collation.direction(from, to)}</dt>
      <dd className="tabular">
        {formatProbability(probability)} <span className={styles.dirLabel}>{label}</span>
      </dd>
      <dd className={styles.dirBar}>
        <svg viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <rect x="0" y="0" width="100" height="4" className={styles.track} />
          <rect x="0" y="0" width={Math.max(0, Math.min(1, probability)) * 100} height="4" className={styles.fill} />
        </svg>
      </dd>
    </div>
  );
}

function SampleDetail({ sample, letter, evidence }: { sample: Sample; letter: string | null; evidence: EquivalenceEvidence | undefined }) {
  const n = sample.sample_index + 1;
  const mainFirst = evidence?.first_answer_id === "primary";
  const main = COPY.collation.mainShort;
  const self = COPY.collation.sampleShort(n);
  return (
    <div className={styles.detail}>
      <p className={styles.detailHeading}>{COPY.collation.detailHeading(n)}</p>
      {letter && <p className={styles.detailMeta}>{COPY.collation.detailGroup(letter)}</p>}
      {evidence ? (
        <>
          <dl className={styles.directions}>
            <Direction
              from={mainFirst ? main : self}
              to={mainFirst ? self : main}
              probability={evidence.first_to_second_entailment_probability}
              label={evidence.first_to_second_label}
            />
            <Direction
              from={mainFirst ? self : main}
              to={mainFirst ? main : self}
              probability={evidence.second_to_first_entailment_probability}
              label={evidence.second_to_first_label}
            />
          </dl>
          <p className={styles.detailVerdict}>
            {evidence.is_equivalent ? COPY.collation.detailEquivalent : COPY.collation.detailNotEquivalent}{" "}
            <code>{evidence.rule_version}</code>
          </p>
        </>
      ) : (
        <p className={styles.detailMeta}>{COPY.collation.detailNoEvidence}</p>
      )}
    </div>
  );
}

export function MeaningGroups({ result, agreementNote }: { result: AppResult; agreementNote: string }) {
  const [marks, setMarks] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);
  const toggleId = useId();
  const samples = result.samples ?? [];
  const base = result.answer?.text ?? null;
  const semantic = result.semantic;
  if (samples.length === 0) return null;

  const groups = semantic ? collate(semantic, samples) : [];
  const relation = semantic?.primary_relationship;
  const equivalent = new Set(relation?.equivalent_sample_ids ?? []);
  const total = semantic?.features.sample_count ?? samples.length;
  const primaryEvidence = new Map(
    (relation?.evidence ?? []).map((e) => [e.first_answer_id === "primary" ? e.second_answer_id : e.first_answer_id, e]),
  );
  const selectedSample = samples.find((s) => s.sample_answer_id === selected) ?? null;
  const selectedGroup = groups.find((g) => g.members.some((m) => m.sample_answer_id === selected)) ?? null;
  const matching = groups.filter((g) => g.fullyMatchesMain).map((g) => g.letter);

  function row(sample: Sample, inMainGroup: boolean) {
    const isSelected = selected === sample.sample_answer_id;
    const n = sample.sample_index + 1;
    return (
      <li key={sample.sample_answer_id} className={styles.reading}>
        {semantic ? (
          <button
            type="button"
            className={styles.readingButton}
            aria-pressed={isSelected}
            onClick={() => {
              setSelected(isSelected ? null : sample.sample_answer_id);
            }}
          >
            <span className={`${styles.sampleNumber ?? ""} tabular`}>
              <span className="sr-only">{COPY.collation.sampleNumber(n)}</span>
              <span aria-hidden="true">{n}</span>
            </span>
            <Reading sample={sample} base={base} marks={marks} />
            {!inMainGroup && equivalent.has(sample.sample_answer_id) && (
              <span className={styles.same}>{COPY.collation.sameMeaning}</span>
            )}
          </button>
        ) : (
          <span className={styles.readingStatic}>
            <span className={`${styles.sampleNumber ?? ""} tabular`}>
              <span className="sr-only">{COPY.collation.sampleNumber(n)}</span>
              <span aria-hidden="true">{n}</span>
            </span>
            <Reading sample={sample} base={base} marks={marks} />
          </span>
        )}
      </li>
    );
  }

  return (
    <section className={styles.collation} aria-labelledby="collation-heading">
      <div className={styles.head}>
        <h4 id="collation-heading" className={styles.heading}>
          {COPY.collation.heading}
        </h4>
        {semantic && (
          <p className={styles.summary}>{groups.length === 1 ? COPY.collation.agree : COPY.collation.differ(groups.length)}</p>
        )}
      </div>

      {base !== null && (
        <div className={styles.overview}>
          <div className={styles.base} data-linked={matching.length > 0 || undefined}>
            <p className="kicker">{COPY.collation.mainLabel}</p>
            <p className={styles.baseText} dir="auto">
              {base}
            </p>
            {relation && <p className={styles.relation}>{RELATIONSHIP_TEXT[relation.primary_relationship]}</p>}
            <p className={styles.baseNote}>{COPY.collation.baseNote}</p>
          </div>
          {semantic && groups.length > 0 && (
            <Convergence groups={groups} total={total} selected={selectedSample?.sample_index ?? null} />
          )}
        </div>
      )}

      {base !== null && (
        <div className={styles.toolbar}>
          <label className={styles.toggle} htmlFor={toggleId}>
            <input
              id={toggleId}
              type="checkbox"
              checked={marks}
              onChange={(event) => {
                setMarks(event.target.checked);
              }}
            />
            <span>{COPY.collation.diffToggle}</span>
          </label>
          {marks && (
            <ul className={styles.legend} aria-label={COPY.collation.diffToggle}>
              <li>
                <span className={styles.differs} aria-hidden="true">
                  word
                </span>{" "}
                {COPY.collation.legendDiffers}
              </li>
              <li>
                <span className={styles.numberMark} aria-hidden="true">
                  #
                </span>{" "}
                {COPY.collation.legendNumber}
              </li>
            </ul>
          )}
          <p className={styles.toggleNote}>{COPY.collation.diffNote}</p>
        </div>
      )}

      {semantic ? (
        <div className={styles.body}>
          <ol className={styles.groups}>
            {groups.map((group) => (
              <li key={group.clusterIndex} className={styles.group} data-main={group.fullyMatchesMain || undefined}>
                <div className={styles.groupHead}>
                  <span className={styles.letter} aria-hidden="true">
                    {group.letter}
                  </span>
                  <h5 className={styles.groupName}>{COPY.collation.groupLabel(group.letter)}</h5>
                  <Positions members={group.members} total={total} />
                  <span className="sr-only">{COPY.collation.positions(group.members.map((m) => m.sample_index + 1))}</span>
                  <span className={`${styles.count ?? ""} tabular`}>{COPY.collation.count(group.size, total)}</span>
                  {group.fullyMatchesMain && (
                    <span className={styles.mainMarker} aria-hidden="true">
                      ≡ {COPY.collation.mainMarker}
                    </span>
                  )}
                </div>
                {group.fullyMatchesMain && <p className={styles.agrees}>{COPY.collation.agreesWithGroup}</p>}
                <ul className={styles.readings}>{group.members.map((sample) => row(sample, group.fullyMatchesMain))}</ul>
              </li>
            ))}
          </ol>
          <div className={styles.detailPane} aria-live="polite">
            {selectedSample ? (
              <SampleDetail
                sample={selectedSample}
                letter={selectedGroup?.letter ?? null}
                evidence={primaryEvidence.get(selectedSample.sample_answer_id)}
              />
            ) : (
              <p className={styles.selectHint}>{COPY.collation.selectHint}</p>
            )}
          </div>
        </div>
      ) : (
        <div className={styles.ungrouped}>
          <h5 className={styles.groupName}>{COPY.collation.samplesHeading}</h5>
          <p className={styles.toggleNote}>{COPY.collation.notGrouped}</p>
          <ul className={styles.readings}>{samples.map((sample) => row(sample, false))}</ul>
        </div>
      )}

      <div className={styles.notes}>
        <p>{agreementNote}</p>
        {semantic && <p>{COPY.collation.misgroup}</p>}
      </div>
    </section>
  );
}
