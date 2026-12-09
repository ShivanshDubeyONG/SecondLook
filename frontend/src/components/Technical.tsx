// Technical details, collapsed by default: the risk calculation against the frozen thresholds,
// token features, the stored meaning comparisons, timings, versions and the served evaluation
// context. Everything shown is read from the result or GET /v1/about; nothing is recomputed into
// a new claim, and display ranges are labelled as such.
import { useId, useRef, useState, type KeyboardEvent } from "react";
import type { About, AppResult, EquivalenceEvidence, RiskState } from "../api/types.ts";
import { COPY } from "../copy.ts";
import {
  evidenceIndex,
  guardBlocked,
  pairKey,
  scoreRange,
  thresholdAxis,
  timingParts,
  type AnswerId,
} from "../lib/evidence.ts";
import { formatNats, formatProbability, formatRisk, visibleWhitespace } from "../lib/format.ts";
import { CopyValue } from "./CopyValue.tsx";
import { StateGlyph } from "./StateGlyph.tsx";
import styles from "./Technical.module.css";

const T = COPY.technical;
type Tab = keyof typeof T.tabs;
const TABS: Tab[] = ["risk", "tokens", "meaning", "timings", "versions", "evaluation"];

const fixed = (value: number, digits = 4) => value.toFixed(digits);
const signed = (value: number, digits = 3) => (value < 0 ? `−${Math.abs(value).toFixed(digits)}` : value.toFixed(digits));

// --- risk -------------------------------------------------------------------------------------

function ThresholdStrip({ risk }: { risk: NonNullable<AppResult["risk"]> }) {
  const axis = thresholdAxis(risk);
  const pct = (v: number) => `${String(Math.max(0, Math.min(100, axis.at(v) * 100)))}%`;
  const low = risk.consistent_threshold_z;
  const high = risk.high_risk_threshold_z;
  const ticks: number[] = [];
  for (let v = axis.min; v <= axis.max; v += 1) ticks.push(v);
  const captionId = useId();
  const range = scoreRange(risk);
  const zAt = axis.at(risk.z);
  const anchor = zAt < 0.12 ? "start" : zAt > 0.88 ? "end" : "middle";
  return (
    <figure className={styles.strip}>
      <svg className={styles.stripSvg} role="img" aria-labelledby={captionId} width="100%" height="96" focusable="false">
        <rect x="0" y="30" width={pct(low)} height="22" className={styles.regionLower} />
        <rect x={pct(low)} y="30" width={`${String((axis.at(high) - axis.at(low)) * 100)}%`} height="22" className={styles.regionMiddle} />
        <rect x={pct(high)} y="30" width={`${String((1 - axis.at(high)) * 100)}%`} height="22" className={styles.regionHigh} />
        <line x1="0" x2="100%" y1="52" y2="52" className={styles.axisLine} />
        {ticks.map((v) => (
          <g key={v}>
            <line x1={pct(v)} x2={pct(v)} y1="52" y2="57" className={styles.axisLine} />
            <text x={pct(v)} y="72" textAnchor={v === axis.min ? "start" : v === axis.max ? "end" : "middle"} className={styles.tickText}>
              {signed(v, 0)}
            </text>
          </g>
        ))}
        <line x1={pct(low)} x2={pct(low)} y1="24" y2="60" className={styles.threshold} />
        <line x1={pct(high)} x2={pct(high)} y1="24" y2="60" className={styles.threshold} />
        <line x1={pct(risk.z)} x2={pct(risk.z)} y1="18" y2="56" className={styles.zLine} />
        <circle cx={pct(risk.z)} cy="18" r="5" className={styles.zDot} />
        <text x={pct(risk.z)} y="10" textAnchor={anchor} className={styles.zText}>
          z {signed(risk.z)}
        </text>
        <text x={pct(low)} y="90" textAnchor="end" className={styles.thresholdText}>
          {signed(low)}
        </text>
        <text x={pct(high)} y="90" textAnchor="start" className={styles.thresholdText}>
          {signed(high)}
        </text>
      </svg>
      <figcaption id={captionId} className={styles.stripCaption}>
        <span>{T.risk.axisCaption(axis.min, axis.max)}</span>
        <span>
          {T.risk.lowThreshold} {signed(low)} · {T.risk.highThreshold} {signed(high)} · {T.risk.current}: z {signed(risk.z)} (
          {T.risk.regions[range]})
        </span>
      </figcaption>
    </figure>
  );
}

function RiskPanel({ result }: { result: AppResult }) {
  const { risk } = result;
  if (!risk) return <p className={styles.muted}>{T.noRisk}</p>;
  const values = risk.feature_values as Record<string, number>;
  const blocked = guardBlocked(risk);
  const shareOfFive = Math.round(risk.dominant_cluster_share * (result.semantic?.features.sample_count ?? 5));
  return (
    <div className={styles.panelGrid}>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{T.risk.features}</h4>
        <table className={styles.table}>
          <tbody>
            {risk.feature_order.map((name) => (
              <tr key={name}>
                <th scope="row">
                  {T.risk.featureNames[name] ?? name}
                  <code className={styles.key}>{name}</code>
                </th>
                <td className="tabular">
                  {name === "answer_token_count" ? String(values[name] ?? "") : fixed(values[name] ?? Number.NaN)}
                </td>
              </tr>
            ))}
            <tr className={styles.totalRow}>
              <th scope="row">{T.risk.z}</th>
              <td className="tabular">{fixed(risk.z)}</td>
            </tr>
            <tr>
              <th scope="row">{T.risk.calibrated}</th>
              <td className="tabular">
                {fixed(risk.estimated_risk_of_incorrect_answer)} ({formatRisk(risk.estimated_risk_of_incorrect_answer)})
              </td>
            </tr>
            <tr>
              <th scope="row">{T.risk.method}</th>
              <td>
                <code>{risk.method}</code> · <code>{risk.score}</code>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div className={styles.block}>
        <ThresholdStrip risk={risk} />
        <dl className={styles.facts}>
          <div>
            <dt>{T.risk.guard}</dt>
            <dd>
              <strong>{risk.agreement_guard_met ? T.risk.guardMet : T.risk.guardNotMet}</strong> · {T.risk.dominantShare}{" "}
              <span className="tabular">
                {fixed(risk.dominant_cluster_share, 2)} ({shareOfFive} of {result.semantic?.features.sample_count ?? 5})
              </span>
            </dd>
          </div>
        </dl>
        <p className={styles.muted}>{T.risk.guardRule}</p>
        {blocked && <p className={styles.callout}>{T.risk.guardBlocked}</p>}
        <p className={styles.muted}>{T.risk.rule}</p>
      </div>
    </div>
  );
}

// --- tokens -----------------------------------------------------------------------------------

function TokensPanel({ result, onSelectToken }: { result: AppResult; onSelectToken: (generationIndex: number) => void }) {
  const answer = result.answer;
  if (!answer) return <p className={styles.muted}>{T.tokens.noAnswer}</p>;
  const f = answer.basic_token_features as Record<string, number | boolean>;
  const order = ["mean_nll", "logprob_p10", "mean_token_entropy", "answer_token_count", "minimum_selected_probability_diagnostic", "is_truncated"];
  const specials = answer.tokens.filter((t) => t.is_special_token);
  const show = (name: string) => {
    const v = f[name];
    if (typeof v === "boolean") return v ? T.tokens.yes : T.tokens.no;
    if (typeof v !== "number") return COPY.technical.unknown;
    if (name === "answer_token_count") return String(v);
    if (name === "minimum_selected_probability_diagnostic") return formatProbability(v);
    return fixed(v);
  };
  return (
    <div className={styles.panelGrid}>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{T.tokens.features}</h4>
        <table className={styles.table}>
          <tbody>
            {order.map((name) => (
              <tr key={name} data-diagnostic={name === "minimum_selected_probability_diagnostic" || undefined}>
                <th scope="row">
                  {T.tokens.names[name] ?? name}
                  <code className={styles.key}>{name}</code>
                  {name === "minimum_selected_probability_diagnostic" && <span className={styles.diagnostic}>{T.tokens.diagnostic}</span>}
                </th>
                <td className="tabular">{show(name)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <h4 className={styles.blockHeading}>{T.tokens.specialHeading}</h4>
        {specials.length === 0 ? (
          <p className={styles.muted}>{T.tokens.noSpecial}</p>
        ) : (
          <ul className={styles.plainList}>
            {specials.map((t) => (
              <li key={t.generation_index}>
                <code>{t.token_text}</code> · {COPY.reader.generationStep(t.generation_index)} · {formatProbability(t.selected_probability)}
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{T.tokens.table}</h4>
        <div className={styles.scroll}>
          <table className={`${styles.table ?? ""} ${styles.dataTable ?? ""}`}>
            <thead>
              <tr>
                <th scope="col">{T.tokens.columns.index}</th>
                <th scope="col">{T.tokens.columns.token}</th>
                <th scope="col">{T.tokens.columns.probability}</th>
                <th scope="col">{T.tokens.columns.surprisal}</th>
                <th scope="col">{T.tokens.columns.entropy}</th>
              </tr>
            </thead>
            <tbody>
              {answer.tokens.map((t) => (
                <tr key={t.generation_index}>
                  <td className="tabular">{t.generation_index}</td>
                  <td>
                    <button
                      type="button"
                      className={styles.tokenButton}
                      aria-label={T.tokens.selectToken(visibleWhitespace(t.token_text))}
                      onClick={() => {
                        onSelectToken(t.generation_index);
                      }}
                    >
                      <code>{visibleWhitespace(t.token_text)}</code>
                    </button>
                    {t.is_special_token && <span className={styles.tag}>{T.tokens.special}</span>}
                  </td>
                  <td className="tabular">{formatProbability(t.selected_probability)}</td>
                  <td className="tabular">{formatNats(t.surprisal)}</td>
                  <td className="tabular">{formatNats(t.entropy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// --- meaning ----------------------------------------------------------------------------------

const ANSWER_IDS: AnswerId[] = ["primary", "sample-0", "sample-1", "sample-2", "sample-3", "sample-4"];

function answerName(id: string): string {
  if (id === "primary") return COPY.collation.mainLabel;
  return COPY.collation.sampleNumber(Number(id.replace("sample-", "")) + 1);
}

function shortName(id: string): string {
  if (id === "primary") return COPY.collation.mainShort;
  return COPY.collation.sampleShort(Number(id.replace("sample-", "")) + 1);
}

function MeaningPanel({ result }: { result: AppResult }) {
  const semantic = result.semantic;
  const [selected, setSelected] = useState<string | null>(null);
  if (!semantic) return <p className={styles.muted}>{T.meaning.none}</p>;
  const index = evidenceIndex(semantic);
  const ids = ANSWER_IDS.slice(0, 1 + semantic.features.sample_count);
  const chosen: EquivalenceEvidence | undefined = selected ? index.get(selected) : undefined;
  const features = semantic.features as Record<string, number>;
  return (
    <div className={styles.panelGrid}>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{T.meaning.matrix}</h4>
        <p className={styles.muted}>{T.meaning.matrixNote}</p>
        <div className={styles.scroll}>
          <table className={styles.matrix}>
            <thead>
              <tr>
                <td />
                {ids.map((id) => (
                  <th key={id} scope="col" abbr={answerName(id)}>
                    {shortName(id)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ids.map((row, r) => (
                <tr key={row}>
                  <th scope="row" abbr={answerName(row)}>
                    {shortName(row)}
                  </th>
                  {ids.map((col, c) => {
                    if (c <= r) return <td key={col} className={styles.emptyCell} />;
                    const key = pairKey(row, col);
                    const e = index.get(key);
                    if (!e) return <td key={col} className={styles.emptyCell} />;
                    return (
                      <td key={col}>
                        <button
                          type="button"
                          className={styles.cell}
                          data-equivalent={e.is_equivalent || undefined}
                          aria-pressed={selected === key}
                          aria-label={T.meaning.cellLabel(answerName(row), answerName(col), e.is_equivalent)}
                          onClick={() => {
                            setSelected(selected === key ? null : key);
                          }}
                        >
                          <span aria-hidden="true">{e.is_equivalent ? "≡" : "·"}</span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.muted}>
          {T.meaning.rule}: <code>{semantic.rule_version}</code> · {T.meaning.algorithm}: <code>{semantic.algorithm_version}</code>
        </p>
      </div>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{T.meaning.detail}</h4>
        <div aria-live="polite">
          {chosen ? (
            <dl className={styles.facts}>
              <div>
                <dt>{COPY.collation.direction(answerName(chosen.first_answer_id), answerName(chosen.second_answer_id))}</dt>
                <dd className="tabular">
                  {T.meaning.entailment} {fixed(chosen.first_to_second_entailment_probability, 3)} · {T.meaning.label}{" "}
                  <code>{chosen.first_to_second_label}</code>
                </dd>
              </div>
              <div>
                <dt>{COPY.collation.direction(answerName(chosen.second_answer_id), answerName(chosen.first_answer_id))}</dt>
                <dd className="tabular">
                  {T.meaning.entailment} {fixed(chosen.second_to_first_entailment_probability, 3)} · {T.meaning.label}{" "}
                  <code>{chosen.second_to_first_label}</code>
                </dd>
              </div>
              <div>
                <dt>{T.meaning.rule}</dt>
                <dd>
                  <strong>{chosen.is_equivalent ? T.meaning.equivalent : T.meaning.notEquivalent}</strong> ·{" "}
                  <code>{chosen.rule_version}</code>
                </dd>
              </div>
            </dl>
          ) : (
            <p className={styles.muted}>{T.meaning.detailHint}</p>
          )}
        </div>
        <h4 className={styles.blockHeading}>{T.meaning.features}</h4>
        <table className={styles.table}>
          <tbody>
            {Object.keys(T.meaning.featureNames).map((name) => (
              <tr key={name}>
                <th scope="row">{T.meaning.featureNames[name]}</th>
                <td className="tabular">
                  {name === "cluster_count" || name === "sample_count" ? String(features[name] ?? "") : fixed(features[name] ?? Number.NaN, 3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className={styles.callout}>{T.meaning.caution}</p>
      </div>
    </div>
  );
}

// --- timings ----------------------------------------------------------------------------------

function TimingsPanel({ result }: { result: AppResult }) {
  const { parts, total } = timingParts(result.timings);
  const share = (s: number | null) => (total && s !== null && total > 0 ? s / total : 0);
  // Left edges as running sums of the measured shares.
  const laid = parts.reduce<{ key: string; x: number; w: number }[]>((acc, p) => {
    const prev = acc.at(-1);
    return [...acc, { key: p.key, x: prev ? prev.x + prev.w : 0, w: share(p.seconds) * 100 }];
  }, []);
  return (
    <div className={styles.block}>
      {total !== null && total > 0 && (
        <figure className={styles.timeStrip}>
          <svg width="100%" height="18" aria-hidden="true" focusable="false">
            {laid.map((p) =>
              p.w > 0 ? (
                <rect key={p.key} x={`${String(p.x)}%`} y="0" width={`${String(p.w)}%`} height="18" className={styles.timeSegment} data-stage={p.key} />
              ) : null,
            )}
          </svg>
          <figcaption className={styles.muted}>{T.timings.strip}</figcaption>
        </figure>
      )}
      <table className={`${styles.table ?? ""} ${styles.dataTable ?? ""}`}>
        <thead>
          <tr>
            <th scope="col">{T.tabs.timings}</th>
            <th scope="col">{T.timings.total}</th>
            <th scope="col">%</th>
          </tr>
        </thead>
        <tbody>
          {parts.map((p) => (
            <tr key={p.key}>
              <th scope="row">
                <span className={styles.swatch} data-stage={p.key} aria-hidden="true" />
                {T.timings.stages[p.key]}
              </th>
              <td className="tabular">{p.seconds === null ? T.timings.notRun : T.timings.seconds(p.seconds)}</td>
              <td className="tabular">{p.seconds === null || !total ? "—" : `${(share(p.seconds) * 100).toFixed(1)}%`}</td>
            </tr>
          ))}
          <tr className={styles.totalRow}>
            <th scope="row">{T.timings.total}</th>
            <td className="tabular">{total === null ? T.timings.notRun : T.timings.seconds(total)}</td>
            <td />
          </tr>
        </tbody>
      </table>
    </div>
  );
}

// --- versions ---------------------------------------------------------------------------------

function VersionsPanel({ result }: { result: AppResult }) {
  const v = result.versions;
  const V = T.versions;
  const artifacts = v.risk_artifacts;
  const sampling = v.sampling as Record<string, number>;
  const runtime = v.runtime as unknown as Record<string, string | null>;
  return (
    <div className={styles.versionGrid}>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{V.answerModel}</h4>
        <dl className={styles.facts}>
          <div>
            <dt>{V.answerModel}</dt>
            <dd>
              <code>{v.model.model_name}</code>
            </dd>
          </div>
          <div>
            <dt>{V.revision}</dt>
            <dd>
              <CopyValue value={v.model.revision} what={`${V.answerModel} ${V.revision}`} />
            </dd>
          </div>
          <div>
            <dt>{V.dtype}</dt>
            <dd>
              <code>{v.model.dtype}</code>
            </dd>
          </div>
          <div>
            <dt>{V.prompt}</dt>
            <dd>
              <code>{v.prompt_version}</code>
            </dd>
          </div>
          <div>
            <dt>{V.maxTokens}</dt>
            <dd className="tabular">{v.primary_generation.max_new_tokens}</dd>
          </div>
          <div>
            <dt>{V.alternatives}</dt>
            <dd className="tabular">{v.primary_generation.num_alternatives}</dd>
          </div>
        </dl>
        <h4 className={styles.blockHeading}>{V.sampling}</h4>
        <dl className={styles.facts}>
          {Object.keys(V.samplingNames).map((k) => (
            <div key={k}>
              <dt>{V.samplingNames[k]}</dt>
              <dd className="tabular">{String(sampling[k] ?? COPY.technical.unknown)}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{V.nli}</h4>
        <dl className={styles.facts}>
          <div>
            <dt>{V.nli}</dt>
            <dd>
              <code>{v.nli.model_id}</code>
            </dd>
          </div>
          <div>
            <dt>{V.revision}</dt>
            <dd>
              <CopyValue value={v.nli.revision} what={`${V.nli} ${V.revision}`} />
            </dd>
          </div>
          <div>
            <dt>{V.dtype}</dt>
            <dd>
              <code>{v.nli.dtype}</code>
            </dd>
          </div>
        </dl>
        <h4 className={styles.blockHeading}>{V.pipeline}</h4>
        <dl className={styles.facts}>
          <div>
            <dt>{V.app}</dt>
            <dd>
              <code>{v.app_version}</code> · <code>{result.schema_version}</code>
            </dd>
          </div>
          <div>
            <dt>{V.analysisSchema}</dt>
            <dd>
              <code>{v.analysis_schema_version}</code>
            </dd>
          </div>
          <div>
            <dt>{V.pipelineVersion}</dt>
            <dd>
              <code>{v.analysis_pipeline_version}</code>
            </dd>
          </div>
          <div>
            <dt>{V.liveRisk}</dt>
            <dd>
              <code>{v.live_risk_version}</code>
            </dd>
          </div>
          {result.analysis_id && (
            <div>
              <dt>{V.analysisId}</dt>
              <dd>
                <CopyValue value={result.analysis_id} what={V.analysisId} />
              </dd>
            </div>
          )}
        </dl>
      </div>
      <div className={styles.block}>
        <h4 className={styles.blockHeading}>{V.artifacts}</h4>
        <dl className={styles.facts}>
          {(["combiner", "calibrator", "state_policy"] as const).map((name) => (
            <div key={name}>
              <dt>{V.artifactNames[name]}</dt>
              <dd className={styles.hashes}>
                <span>
                  <span className={styles.hashLabel}>{V.artifactHash}</span>
                  <CopyValue value={artifacts[name].artifact_sha256} what={`${V.artifactNames[name] ?? name} ${V.artifactHash} SHA-256`} />
                </span>
                <span>
                  <span className={styles.hashLabel}>{V.fileHash}</span>
                  <CopyValue value={artifacts[name].file_sha256} what={`${V.artifactNames[name] ?? name} ${V.fileHash} SHA-256`} />
                </span>
              </dd>
            </div>
          ))}
          <div>
            <dt>{V.combinerProtocol}</dt>
            <dd>
              <CopyValue value={artifacts.combiner_protocol_id} what={V.combinerProtocol} />
            </dd>
          </div>
          <div>
            <dt>{V.calibrationProtocol}</dt>
            <dd>
              <CopyValue value={artifacts.calibration_protocol_id} what={V.calibrationProtocol} />
            </dd>
          </div>
          <div>
            <dt>{V.calibrationRun}</dt>
            <dd>
              <CopyValue value={artifacts.calibration_run_id} what={V.calibrationRun} />
            </dd>
          </div>
        </dl>
        <h4 className={styles.blockHeading}>{V.runtime}</h4>
        <dl className={styles.facts}>
          {Object.keys(V.runtimeNames).map((k) => (
            <div key={k}>
              <dt>{V.runtimeNames[k]}</dt>
              <dd>
                <code>{runtime[k] ?? V.none}</code>
              </dd>
            </div>
          ))}
          <div>
            <dt>{V.devices}</dt>
            <dd>
              {v.runtime.devices.map((d) => (
                <code key={d.device} className={styles.device}>
                  {d.device}
                  {d.gpu_name ? ` · ${d.gpu_name}` : ""}
                </code>
              ))}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}

// --- evaluation -------------------------------------------------------------------------------

function EvaluationPanel({ about, state }: { about: About; state: RiskState }) {
  const ctx = about.evaluation_context;
  const E = T.evaluation;
  const label = (s: RiskState) => about.states.find((x) => x.risk_state === s)?.ui_label ?? s;
  const rows = (["consistent", "uncertain", "high_risk"] as const).flatMap((s) => {
    const entry = ctx.states[s];
    return entry ? [[s, entry] as const] : [];
  });
  return (
    <div className={styles.block}>
      <dl className={styles.facts}>
        <div>
          <dt>{E.source}</dt>
          <dd>{ctx.source}</dd>
        </div>
        <div>
          <dt>{E.columns.records}</dt>
          <dd>{E.records(ctx.records, ctx.determinate)}</dd>
        </div>
      </dl>
      <div className={styles.scroll}>
        <table className={`${styles.table ?? ""} ${styles.dataTable ?? ""}`}>
          <thead>
            <tr>
              <th scope="col">{E.columns.state}</th>
              <th scope="col">{E.columns.records}</th>
              <th scope="col">{E.columns.correct}</th>
              <th scope="col">{E.columns.incorrect}</th>
              <th scope="col">{E.columns.ambiguous}</th>
              <th scope="col">{E.columns.rate}</th>
              <th scope="col">{E.columns.interval}</th>
              <th scope="col">{E.columns.promise}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([s, entry]) => (
              <tr key={s} data-current={s === state || undefined}>
                <th scope="row">
                  <span className={styles.stateCell}>
                    <StateGlyph state={s} size={14} />
                    {label(s)}
                  </span>
                  {s === state && <span className={styles.tag}>{E.thisState}</span>}
                </th>
                <td className="tabular">{entry.records.toLocaleString("en")}</td>
                <td className="tabular">{entry.correct.toLocaleString("en")}</td>
                <td className="tabular">{entry.incorrect.toLocaleString("en")}</td>
                <td className="tabular">{entry.ambiguous.toLocaleString("en")}</td>
                <td className="tabular">{fixed(entry.observed_error_rate)}</td>
                <td className="tabular">
                  {fixed(entry.error_rate_ci95[0] ?? Number.NaN)}–{fixed(entry.error_rate_ci95[1] ?? Number.NaN)}
                </td>
                <td>
                  {entry.promise === null || entry.bound === null ? (
                    E.noPromise
                  ) : (
                    <>
                      <span className={styles.promise}>{entry.promise}</span>{" "}
                      {entry.promise_met ? E.promiseMet(entry.bound) : E.promiseMissed(entry.bound)}
                    </>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {state === "not_assessed" && <p className={styles.muted}>{E.notAssessedNote}</p>}
      <h4 className={styles.blockHeading}>{E.caveats}</h4>
      <ul className={styles.caveats}>
        {ctx.caveats.map((c) => (
          <li key={c}>{c}</li>
        ))}
      </ul>
      <dl className={styles.facts}>
        <div>
          <dt>{E.report}</dt>
          <dd>
            <CopyValue value={ctx.report_sha256} what={E.report} />
          </dd>
        </div>
        <div>
          <dt>{E.run}</dt>
          <dd>
            <CopyValue value={ctx.final_test_run_id} what={E.run} />
          </dd>
        </div>
      </dl>
    </div>
  );
}

// --- container --------------------------------------------------------------------------------

export function Technical({
  result,
  about,
  onSelectToken,
  open: openProp,
  onToggle,
}: {
  result: AppResult;
  about: About;
  onSelectToken: (generationIndex: number) => void;
  /** Controlled when given (the evidence tracks open it too); otherwise closed by default. */
  open?: boolean;
  onToggle?: () => void;
}) {
  const [openState, setOpenState] = useState(false);
  const open = openProp ?? openState;
  const [tab, setTab] = useState<Tab>("risk");
  const tabRefs = useRef<Partial<Record<Tab, HTMLButtonElement | null>>>({});
  const base = useId();

  function onTabKey(event: KeyboardEvent<HTMLDivElement>) {
    const i = TABS.indexOf(tab);
    let next: Tab | undefined;
    if (event.key === "ArrowRight") next = TABS[(i + 1) % TABS.length];
    else if (event.key === "ArrowLeft") next = TABS[(i - 1 + TABS.length) % TABS.length];
    else if (event.key === "Home") next = TABS[0];
    else if (event.key === "End") next = TABS[TABS.length - 1];
    if (!next) return;
    event.preventDefault();
    setTab(next);
    tabRefs.current[next]?.focus();
  }

  return (
    <section className={styles.technical} aria-labelledby="technical-heading" data-open={open || undefined}>
      <div className={styles.head}>
        <div>
          <h3 id="technical-heading" className={styles.heading}>
            {T.heading}
          </h3>
          <p className={styles.summary}>{T.summary}</p>
        </div>
        <button
          type="button"
          className="btn"
          aria-expanded={open}
          aria-controls={`${base}-body`}
          aria-label={open ? T.hide : T.show}
          onClick={() => {
            if (onToggle) onToggle();
            else setOpenState((o) => !o);
          }}
        >
          {open ? COPY.result.details.hide : COPY.result.details.show}
          <span aria-hidden="true" className={styles.chevron}>
            {open ? "−" : "+"}
          </span>
        </button>
      </div>
      <div id={`${base}-body`} hidden={!open} className={styles.body}>
        {open && (
          <>
            {/* eslint-disable-next-line jsx-a11y/interactive-supports-focus -- focus is on the tabs (roving tabindex) */}
            <div role="tablist" aria-label={T.heading} className={styles.tabs} onKeyDown={onTabKey}>
              {TABS.map((t) => (
                <button
                  key={t}
                  ref={(node) => {
                    tabRefs.current[t] = node;
                  }}
                  type="button"
                  role="tab"
                  id={`${base}-tab-${t}`}
                  aria-selected={tab === t}
                  aria-controls={`${base}-panel`}
                  tabIndex={tab === t ? 0 : -1}
                  className={styles.tab}
                  onClick={() => {
                    setTab(t);
                  }}
                >
                  {T.tabs[t]}
                </button>
              ))}
            </div>
            <div role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-tab-${tab}`} className={styles.panel}>
              {tab === "risk" && <RiskPanel result={result} />}
              {tab === "tokens" && <TokensPanel result={result} onSelectToken={onSelectToken} />}
              {tab === "meaning" && <MeaningPanel result={result} />}
              {tab === "timings" && <TimingsPanel result={result} />}
              {tab === "versions" && <VersionsPanel result={result} />}
              {tab === "evaluation" && <EvaluationPanel about={about} state={result.state.risk_state} />}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
