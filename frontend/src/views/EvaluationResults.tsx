// The Results area: frozen aggregate final-test evidence, read from the generated module that
// mirrors the tracked reports (scripts/sync-results.mjs). No number here is typed by hand, nothing
// is recomputed beyond determinate = correct + incorrect, and no record-level data exists in the app.
// The report paths and SHA-256 hashes stay in the generated module and its checks; they are cited
// in the README and docs rather than listed on the page (D58).
//
// Reading order (D59): what was achieved and whether the states separate (ResultsHero), why the
// deployed model is token-only (the selection strip), then the two evidence curves: does abstaining
// help (selective risk) and is the estimated risk calibrated (equal-mass reliability). The detail
// tables follow, then the limits. The equal-width reliability figure stays in the final-test report
// and its checked copy stays in src/results/figures; the page no longer shows it.
import type { Ref } from "react";
import { METHOD_NAMES, METHOD_ROLES, RESULTS_COPY as C } from "../content.ts";
import { RESULTS } from "../results/results.gen.ts";
import type { Estimate, StateResult } from "../results/types.ts";
import reliabilityEqualMass from "../results/figures/reliability_equal_mass.svg";
import selectiveRisk from "../results/figures/selective_risk.svg";
import type { RiskState } from "../api/types.ts";
import { Disclosure } from "../components/Disclosure.tsx";
import { StateGlyph } from "../components/StateGlyph.tsx";
import { ResultsHero } from "./ResultsHero.tsx";
import { SelectionDecision } from "./SelectionDecision.tsx";
import styles from "./Sections.module.css";

/** The two report figures the page shows, in reading order, with their bundled URLs. */
const VISIBLE_FIGURES: readonly (readonly [string, string])[] = [
  ["selective_risk", selectiveRisk],
  ["reliability_equal_mass", reliabilityEqualMass],
];

const n = (value: number) => value.toLocaleString("en");

export function formatEstimate(estimate: Estimate | null): string {
  if (!estimate) return "n/a";
  return estimate.low !== null && estimate.high !== null
    ? `${estimate.value} [${estimate.low}, ${estimate.high}]`
    : estimate.value;
}

function Interval({ estimate }: { estimate: Estimate | null }) {
  if (!estimate) return <>n/a</>;
  return (
    <>
      <span className={styles.value}>{estimate.value}</span>
      {estimate.low !== null && estimate.high !== null && (
        <span className={styles.interval}>
          {" "}
          [{estimate.low}, {estimate.high}]
        </span>
      )}
    </>
  );
}

const determinate = (s: StateResult) => s.correct + s.incorrect;

function promiseText(state: StateResult): string {
  const p = state.promise;
  if (!p) return state.records === 0 ? C.states.none : C.states.noPromise;
  const target = RESULTS.calibrationTargets[state.id]?.target ?? p.target;
  const narrow = Math.abs(Number(p.bound) - Number(p.target)) < 0.001;
  const outcome = p.met ? (narrow ? C.states.metNarrowly : C.states.met) : C.states.notMet;
  return `${C.states.promise(p.side, p.bound, p.comparison, target)}: ${outcome}`;
}

export function EvaluationResults({ headingRef }: { headingRef?: Ref<HTMLHeadingElement> }) {
  const { finalTest, selection, sources } = RESULTS;
  const pop = finalTest.population;
  const deployed = finalTest.methods.find((m) => m.deployed);
  const consistent = finalTest.states.find((s) => s.id === "consistent");
  const training = new Map(selection.trainingAuroc.map((t) => [t.id, t.auroc]));

  return (
    <article className={styles.section} aria-labelledby="results-heading">
      <header className={styles.intro}>
        <p className={styles.scope}>
          <span className={`${styles.scopeLabel ?? ""} mono`}>{C.scope.label}</span>
          <span className={styles.scopeNote}>{C.scope.note}</span>
        </p>
        <h2 id="results-heading" data-echo={C.heading} ref={headingRef} tabIndex={-1} className={styles.title}>
          {C.heading}
        </h2>
        <p className={styles.lead}>{C.lead}</p>
      </header>

      <ResultsHero />

      {/* The reading notes are theory: one quiet closed disclosure, not a feature panel (D58). */}
      <Disclosure label={C.reading.heading} className={styles.reading} bodyClassName={styles.readingBody} testId="reading">
        <ul className={styles.notes}>
          {C.reading.items.map((item) => (
            <li key={item}>{item}</li>
          ))}
          <li>{C.reading.bootstrap(finalTest.bootstrap.resamples)}</li>
        </ul>
      </Disclosure>

      <SelectionDecision />

      {/* The evidence curves (D59): two tracked report figures, each in its own band with a
          question, a takeaway, the unchanged figure on report paper and a precise caption. */}
      <section className={styles.block} aria-labelledby="figures-heading" data-testid="curves">
        <h3 id="figures-heading" className={styles.subheading}>
          {C.figures.heading}
        </h3>
        <p className={styles.note}>{C.figures.note}</p>
        {VISIBLE_FIGURES.map(([id, url]) => {
          const text = C.figures.items[id];
          const figure = sources.figures.find((f) => f.id === id);
          if (!text || !figure) return null;
          return (
            <section key={id} className={styles.curve} aria-labelledby={`curve-${id}`} data-curve={id}>
              <div className={styles.curveText}>
                <h4 id={`curve-${id}`} className={styles.curveQuestion}>
                  <span className={styles.curveLetter} aria-hidden="true">
                    {text.letter}
                  </span>
                  {text.question}
                </h4>
                <p className={styles.takeaway}>{text.takeaway}</p>
                <a
                  className={styles.fullSize}
                  href={url}
                  target="_blank"
                  rel="noopener"
                  aria-label={`${C.figures.fullSize}: ${text.title} (${C.figures.opensInNewTab})`}
                >
                  {C.figures.fullSize}
                  <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true" focusable="false">
                    <path d="M5 3h8v8M13 3 3 13" fill="none" stroke="currentColor" strokeWidth="1.75" />
                  </svg>
                </a>
              </div>
              <figure className={styles.chart} data-figure={id}>
                <div className={styles.paper}>
                  <img src={url} alt={text.alt} width={figure.width} height={figure.height} decoding="async" />
                </div>
                <figcaption>
                  <strong>{text.title}.</strong> {text.caption}
                </figcaption>
              </figure>
            </section>
          );
        })}
        <p className={styles.note} data-testid="more-diagnostics">
          {C.figures.more}
        </p>
      </section>

      <section className={styles.block} aria-labelledby="population-heading">
        <h3 id="population-heading" className={styles.subheading}>
          {C.population.heading}
        </h3>
        <dl className={styles.figures} data-testid="population">
          {(
            [
              [C.population.records, n(pop.records)],
              [C.population.complete, n(pop.complete)],
              [C.population.cantTell, n(pop.cantTell)],
              [C.population.determinate, n(pop.determinate)],
              [C.population.correct, n(pop.correct)],
              [C.population.ambiguous, n(pop.ambiguous)],
              [C.population.incorrect, n(pop.incorrect)],
            ] as const
          ).map(([label, value]) => (
            <div key={label} className={styles.figure}>
              <dt>{label}</dt>
              <dd className="tabular">{value}</dd>
            </div>
          ))}
          <div className={`${styles.figure ?? ""} ${styles.wide ?? ""}`}>
            <dt>{C.population.prevalence}</dt>
            <dd className="tabular">
              <Interval estimate={pop.incorrectPrevalence} />
            </dd>
          </div>
        </dl>
        <p className={styles.note}>{C.population.prevalenceNote}</p>
      </section>

      {deployed && (
        <section className={styles.block} aria-labelledby="deployed-heading">
          <h3 id="deployed-heading" className={styles.subheading}>
            {C.deployed.heading}
          </h3>
          <dl className={styles.metrics} data-testid="deployed-metrics">
            {(
              [
                ["auroc", deployed.auroc],
                ["auprc", deployed.auprc],
                ["brier", deployed.brier],
                ["logLoss", deployed.logLoss],
                ["eceEqualMass", deployed.eceEqualMass],
              ] as const
            ).map(([key, estimate]) => (
              <div key={key} className={styles.metric}>
                <dt>{C.deployed.metrics[key].name}</dt>
                <dd className={`tabular ${styles.metricValue ?? ""}`}>
                  <Interval estimate={estimate} />
                </dd>
                <dd className={styles.metricHelp}>{C.deployed.metrics[key].help}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      <section className={styles.block} aria-labelledby="states-heading">
        <h3 id="states-heading" className={styles.subheading}>
          {C.states.heading}
        </h3>
        <p className={styles.note}>{C.states.lead}</p>
        {/* A scrolling table must be reachable by keyboard (WCAG 2.1.1), hence the tabIndex. */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex */}
        <div className={styles.tableWrap} role="region" aria-labelledby="states-caption" tabIndex={0}>
          <table className={styles.table} data-testid="state-table">
            <caption id="states-caption" className={styles.caption}>
              {C.states.caption}
            </caption>
            <thead>
              <tr>
                <th scope="col">{C.states.columns.state}</th>
                <th scope="col">{C.states.columns.records}</th>
                <th scope="col">{C.states.columns.correct}</th>
                <th scope="col">{C.states.columns.incorrect}</th>
                <th scope="col">{C.states.columns.ambiguous}</th>
                <th scope="col">{C.states.columns.determinate}</th>
                <th scope="col">{C.states.columns.error}</th>
                <th scope="col">{C.states.columns.interval}</th>
                <th scope="col">{C.states.columns.promise}</th>
              </tr>
            </thead>
            <tbody>
              {finalTest.states.map((state) => {
                const calibration = RESULTS.calibrationTargets[state.id];
                return (
                  <tr key={state.id} data-state={state.id}>
                    <th scope="row">
                      <span className={styles.stateName}>
                        <StateGlyph state={state.id as RiskState} size={14} />
                        {state.label}
                      </span>
                    </th>
                    <td className="tabular">{n(state.records)}</td>
                    <td className="tabular">{n(state.correct)}</td>
                    <td className="tabular">{n(state.incorrect)}</td>
                    <td className="tabular">{n(state.ambiguous)}</td>
                    <td className="tabular">{n(determinate(state))}</td>
                    <td className="tabular">{state.observedError?.value ?? "n/a"}</td>
                    <td className="tabular">
                      {state.observedError?.low != null && state.observedError.high != null
                        ? `[${state.observedError.low}, ${state.observedError.high}]`
                        : "n/a"}
                    </td>
                    <td>
                      {promiseText(state)}
                      {calibration && <span className={styles.cellNote}>{C.states.calibration(calibration.bound)}</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {consistent && <p className={styles.note}>{C.states.consistentNote(consistent.incorrect, determinate(consistent))}</p>}
        <p className={styles.note}>{C.states.boundsNote}</p>
      </section>

      <section className={styles.block} aria-labelledby="methods-heading">
        <h3 id="methods-heading" className={styles.subheading}>
          {C.methods.heading}
        </h3>
        {/* A scrolling table must be reachable by keyboard (WCAG 2.1.1), hence the tabIndex. */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex */}
        <div className={styles.tableWrap} role="region" aria-labelledby="methods-caption" tabIndex={0}>
          <table className={styles.table} data-testid="method-table">
            <caption id="methods-caption" className={styles.caption}>
              {C.methods.caption}
            </caption>
            <thead>
              <tr>
                <th scope="col">{C.methods.columns.method}</th>
                <th scope="col">{C.methods.columns.role}</th>
                <th scope="col">{C.methods.columns.training}</th>
                <th scope="col">{C.methods.columns.auroc}</th>
                <th scope="col">{C.methods.columns.auprc}</th>
                <th scope="col">{C.methods.columns.brier}</th>
                <th scope="col">{C.methods.columns.logLoss}</th>
                <th scope="col">{C.methods.columns.ece}</th>
              </tr>
            </thead>
            <tbody>
              {finalTest.methods.map((method) => (
                <tr key={method.id} data-method={method.id} data-deployed={method.deployed || undefined}>
                  <th scope="row">{METHOD_NAMES[method.id] ?? method.id}</th>
                  <td className={styles.role}>{METHOD_ROLES[method.id] ?? ""}</td>
                  <td className="tabular">{training.get(method.id) ?? "n/a"}</td>
                  <td className="tabular">
                    <Interval estimate={method.auroc} />
                  </td>
                  <td className="tabular">
                    <Interval estimate={method.auprc} />
                  </td>
                  <td className="tabular">
                    <Interval estimate={method.brier} />
                  </td>
                  <td className="tabular">
                    <Interval estimate={method.logLoss} />
                  </td>
                  <td className="tabular">
                    <Interval estimate={method.eceEqualMass} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>{C.methods.trainingNote}</p>
      </section>

      <section className={styles.block} aria-labelledby="limits-heading">
        <h3 id="limits-heading" className={styles.subheading}>
          {C.limits.heading}
        </h3>
        <ul className={styles.notes}>
          {C.limits.items.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

    </article>
  );
}
