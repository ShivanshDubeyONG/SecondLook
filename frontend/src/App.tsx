// The SecondLook page. Four areas, chosen by URL fragment: Analyze (ask a question, the local model
// answers it, and the page shows the answer with its state; evidence is folded below), Results,
// How it works and Failure lab. Analysis state lives here, so switching areas never loses a result. Saved results can be replayed. One analysis at a time. The
// only value this page stores is the theme choice; saving a result is an explicit per-question
// opt-in handled by the backend. In development, `dev` adds the synthetic-scenario controls
// (never in production).
import { MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import {
  ApiError,
  analyze,
  deleteAllHistory,
  deleteHistoryRecord,
  getAbout,
  getHistoryRecord,
  getReady,
  listHistory,
  type ApiFailure,
} from "./api/client.ts";
import type { About, AppResult, HistoryList } from "./api/types.ts";
import styles from "./App.module.css";
import { AnalysisRibbon } from "./components/AnalysisRibbon.tsx";
import { Analyzing } from "./components/Analyzing.tsx";
import { Footer } from "./components/Footer.tsx";
import { Header } from "./components/Header.tsx";
import { Nav } from "./components/Nav.tsx";
import { HistoryDrawer, type HistoryState } from "./components/HistoryDrawer.tsx";
import { Help } from "./components/Help.tsx";
import { QuestionForm } from "./components/QuestionForm.tsx";
import { ReplayBanner } from "./components/ReplayBanner.tsx";
import { ResultView } from "./components/ResultView.tsx";
import { COPY } from "./copy.ts";
import { UncertaintyLens } from "./graphics/UncertaintyLens.tsx";
import { readinessAnnouncement, type Readiness } from "./lib/readiness.ts";
import { applyTheme, readThemeSetting, writeThemeSetting, type ThemeSetting } from "./lib/theme.ts";
import { useView, type View } from "./lib/views.ts";
import { EvaluationResults } from "./views/EvaluationResults.tsx";
import { FailureLab } from "./views/FailureLab.tsx";
import { HowItWorks } from "./views/HowItWorks.tsx";

export interface DevHooks {
  /** Rendered at the top of every result: the synthetic-fixture marker. */
  notice?: ReactNode;
  /** Rendered above the page: the developer scenario selector. */
  panel?: ReactNode;
  initialQuestion?: string;
  /** Component tests only: submit initialQuestion once ready. The dev tools never set it. */
  autoSubmit?: boolean;
}

type Live =
  | { kind: "idle" }
  | { kind: "analyzing"; question: string; startedAt: number }
  | { kind: "result"; result: AppResult };

const POLL_LOADING_MS = 2000;
const POLL_DOWN_MS = 5000;

function failureOf(error: unknown): ApiFailure {
  return error instanceof ApiError ? error.failure : { kind: "unreachable" };
}

function failureMessage(failure: ApiFailure): string {
  switch (failure.kind) {
    case "unreachable":
      return `${COPY.errors.unreachable} ${COPY.errors.unreachableHint}`;
    case "schema":
      return COPY.errors.schema(failure.detail);
    case "http":
      return failure.message;
  }
}

const isHistoryDown = (failure: ApiFailure) => failure.kind === "http" && failure.code === "history_unavailable";

export function App({ dev }: { dev?: DevHooks }) {
  const [theme, setTheme] = useState<ThemeSetting>(() => readThemeSetting());
  const [view, setView] = useView();
  const viewHeading = useRef<HTMLHeadingElement>(null);
  const shownView = useRef<View>(view);
  const [readiness, setReadiness] = useState<Readiness>({ kind: "checking" });
  const [about, setAbout] = useState<About | null>(null);
  const [live, setLive] = useState<Live>({ kind: "idle" });
  const [replay, setReplay] = useState<AppResult | null>(null);
  const [question, setQuestion] = useState(dev?.initialQuestion ?? "");
  const [save, setSave] = useState(false);
  const [notice, setNotice] = useState<{ id: number; text: string } | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState<HistoryState>({ kind: "loading" });
  const [historyDown, setHistoryDown] = useState(false);
  const historyButton = useRef<HTMLButtonElement>(null);
  const autoSubmitted = useRef(false);
  const noticeId = useRef(0);
  // Bumped by Start over: remounts the Analyze poster and the footer, closing their disclosures.
  const [resetKey, setResetKey] = useState(0);

  // Theme: apply now, and follow the system while the setting is "system".
  useEffect(() => {
    applyTheme(theme);
    if (theme !== "system" || typeof matchMedia !== "function") return undefined;
    const query = matchMedia("(prefers-color-scheme: light)");
    const follow = () => {
      applyTheme("system");
    };
    query.addEventListener("change", follow);
    return () => {
      query.removeEventListener("change", follow);
    };
  }, [theme]);

  // Readiness: poll while loading or unreachable; stop once ready or unavailable.
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function poll() {
      let next: Readiness;
      try {
        const ready = await getReady();
        next =
          ready.status === "ready"
            ? { kind: "ready", busy: ready.busy, components: ready.components }
            : ready.status === "loading"
              ? { kind: "loading", message: ready.message, components: ready.components }
              : { kind: "unavailable", message: ready.message, components: ready.components };
      } catch (error) {
        const failure = failureOf(error);
        next = failure.kind === "schema" ? { kind: "schema", detail: failure.detail } : { kind: "unreachable" };
      }
      if (cancelled) return;
      setReadiness(next);
      if (next.kind === "loading") timer = setTimeout(() => void poll(), POLL_LOADING_MS);
      if (next.kind === "unreachable") timer = setTimeout(() => void poll(), POLL_DOWN_MS);
    }
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  // About: once the server answers at all.
  const serverUp = readiness.kind === "ready" || readiness.kind === "loading" || readiness.kind === "unavailable";
  const [aboutFailure, setAboutFailure] = useState<ApiFailure | null>(null);
  useEffect(() => {
    if (!serverUp || about !== null) return undefined;
    let cancelled = false;
    getAbout()
      .then((value) => {
        if (!cancelled) setAbout(value);
      })
      .catch((error: unknown) => {
        if (!cancelled) setAboutFailure(failureOf(error));
      });
    return () => {
      cancelled = true;
    };
  }, [serverUp, about]);

  const readyHistory = readiness.kind === "ready" || readiness.kind === "loading" || readiness.kind === "unavailable"
    ? readiness.components.history
    : null;

  const applyHistory = useCallback((outcome: { list: HistoryList } | { error: unknown }) => {
    if ("list" in outcome) {
      setHistory({ kind: "ready", records: outcome.list.records, retention: outcome.list.retention_limit });
      setHistoryDown(false);
      return;
    }
    const failure = failureOf(outcome.error);
    if (isHistoryDown(failure)) {
      setHistory({ kind: "unavailable" });
      setHistoryDown(true);
    } else {
      setHistory({ kind: "error", message: failureMessage(failure) });
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      applyHistory({ list: await listHistory() });
    } catch (error) {
      applyHistory({ error });
    }
  }, [applyHistory]);

  // History summaries, for the masthead count and the drawer. Reading them runs no model.
  useEffect(() => {
    if (!serverUp) return undefined;
    let cancelled = false;
    listHistory().then(
      (list) => {
        if (!cancelled) applyHistory({ list });
      },
      (error: unknown) => {
        if (!cancelled) applyHistory({ error });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [serverUp, applyHistory]);

  const showNotice = useCallback((text: string) => {
    noticeId.current += 1;
    setNotice({ id: noticeId.current, text });
  }, []);

  const run = useCallback(
    async (text: string, withSave: boolean) => {
      setNotice(null);
      setReplay(null);
      setLive({ kind: "analyzing", question: text, startedAt: Date.now() });
      // The analyzing panel replaces the headline above the field: start the view at its top.
      window.scrollTo(0, 0);
      setAnnouncement(COPY.analyzing.heading);
      try {
        const result = await analyze(text, withSave);
        setLive({ kind: "result", result });
        setAnnouncement(COPY.result.announceDone(result.state.ui_label));
        if (result.saved) void refreshHistory();
      } catch (error) {
        const failure = failureOf(error);
        setLive((previous) => (previous.kind === "analyzing" ? { kind: "idle" } : previous));
        setAnnouncement("");
        if (isHistoryDown(failure)) setHistoryDown(true);
        showNotice(failureMessage(failure));
      }
    },
    [showNotice, refreshHistory],
  );

  const canAnalyze = readiness.kind === "ready" && !readiness.busy && about !== null;

  // Component tests only (dev.autoSubmit): submit the question once everything is ready.
  useEffect(() => {
    if (!dev?.autoSubmit || autoSubmitted.current || !canAnalyze || !dev.initialQuestion) return;
    autoSubmitted.current = true;
    void run(dev.initialQuestion, false);
  }, [dev, canAnalyze, run]);

  // After an analysis or a replay, move focus to the answer.
  const shown = replay ?? (live.kind === "result" ? live.result : null);
  useEffect(() => {
    if (shown) document.getElementById("answer-heading")?.focus();
  }, [shown]);

  // After switching area, start at the top and move focus to the area's heading.
  useEffect(() => {
    if (shownView.current === view) return;
    shownView.current = view;
    window.scrollTo(0, 0);
    if (view === "analyze") document.getElementById(shown ? "answer-heading" : "question")?.focus();
    else viewHeading.current?.focus();
    // Only a change of area moves focus.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  async function openRecord(recordId: string) {
    try {
      const record = await getHistoryRecord(recordId);
      setReplay(record);
      setHistoryOpen(false);
      setView("analyze");
      setAnnouncement(COPY.replay.announce);
    } catch (error) {
      const failure = failureOf(error);
      if (isHistoryDown(failure)) {
        setHistory({ kind: "unavailable" });
        setHistoryDown(true);
      } else setHistory({ kind: "error", message: failureMessage(failure) });
    }
  }

  async function deleteRecord(recordId: string): Promise<boolean> {
    try {
      await deleteHistoryRecord(recordId);
      if (replay?.record_id === recordId) setReplay(null);
      await refreshHistory();
      return true;
    } catch (error) {
      setHistory({ kind: "error", message: failureMessage(failureOf(error)) });
      return false;
    }
  }

  async function deleteAll(): Promise<number | null> {
    try {
      const { deleted } = await deleteAllHistory();
      setReplay(null);
      await refreshHistory();
      return deleted;
    } catch (error) {
      setHistory({ kind: "error", message: failureMessage(failureOf(error)) });
      return null;
    }
  }

  function closeHistory() {
    setHistoryOpen(false);
    historyButton.current?.focus();
  }

  let blocked: string | null = null;
  if (readiness.kind === "loading") blocked = readiness.message;
  else if (readiness.kind === "unavailable") blocked = readiness.message;
  else if (readiness.kind === "ready" && readiness.busy) blocked = COPY.errors.busy;

  let pageProblem: string | null = null;
  if (readiness.kind === "unreachable") pageProblem = `${COPY.errors.unreachable} ${COPY.errors.unreachableHint}`;
  else if (readiness.kind === "schema") pageProblem = COPY.errors.schema(readiness.detail);
  else if (aboutFailure) pageProblem = failureMessage(aboutFailure);

  const saveUnavailable = historyDown || readyHistory === "unavailable" ? COPY.history.unavailable : null;
  // Every page carries all six permanent limitations behind the footer's Limitations dialog (D58);
  // every result shows its own honesty line (docs/UI_BEHAVIOUR.md §1, §6; D52).
  const limitations = about?.honesty.limitations ?? [];

  function askAnother() {
    setReplay(null);
    setNotice(null);
    setLive({ kind: "idle" });
    setQuestion("");
    requestAnimationFrame(() => {
      document.getElementById("question")?.focus();
    });
  }

  // The brand link (D56): start over on Analyze. Clears the question, the shown result or replay, any
  // notice and every open disclosure or drawer; keeps History, the theme, readiness and the loaded
  // models. There is no cancellation, so an analysis in flight is left to finish and stays shown.
  function startOver() {
    setHistoryOpen(false);
    setReplay(null);
    setNotice(null);
    setSave(false);
    if (live.kind !== "analyzing") {
      setLive({ kind: "idle" });
      setQuestion("");
    }
    setResetKey((k) => k + 1);
    setAnnouncement(COPY.brand.announce);
    shownView.current = "analyze";
    setView("analyze");
    window.scrollTo(0, 0);
    requestAnimationFrame(() => {
      const field = document.getElementById("question");
      if (field instanceof HTMLTextAreaElement && !field.disabled) field.focus();
      else document.getElementById("main")?.focus();
    });
  }

  const form = (
    <QuestionForm
      question={question}
      onQuestion={setQuestion}
      maxLength={about?.max_question_length ?? null}
      canAnalyze={canAnalyze}
      analyzing={live.kind === "analyzing"}
      blockedMessage={blocked}
      blockedFailure={readiness.kind === "unavailable"}
      save={save}
      onSave={setSave}
      saveUnavailable={saveUnavailable}
      saveNotice={COPY.ask.saveNotice}
      onAnalyze={(text) => void run(text, save && saveUnavailable === null)}
    />
  );

  const tagline = about?.honesty.tagline ?? COPY.fallbackTagline;
  // Areas and states fade in; nothing waits on an exit, so focus moves at once. The containers hold
  // controls, so they never translate (D57): a control must not be moving when it can be clicked.
  // Movement belongs to titles, rules and drawings.
  const enter = { initial: { opacity: 0 }, animate: { opacity: 1 } };

  return (
    <MotionConfig reducedMotion="user" transition={{ duration: 0.38, ease: [0.16, 1, 0.3, 1] }}>
      <a className="skip-link" href="#main">
        {COPY.skipLink}
      </a>
      {dev?.panel}
      <div className={styles.page}>
        <Header
          nav={<Nav view={view} onView={setView} />}
          theme={theme}
          onTheme={(setting) => {
            writeThemeSetting(setting);
            setTheme(setting);
          }}
          historyCount={history.kind === "ready" ? history.records.length : null}
          historyOpen={historyOpen}
          onHistory={() => {
            setHistoryOpen(true);
            void refreshHistory();
          }}
          historyButtonRef={historyButton}
          onStartOver={startOver}
        />
        <main id="main" className={styles.main} tabIndex={-1}>
          <h1 className="sr-only">{COPY.product}</h1>
          {pageProblem && (
            <p className={styles.problem} role="alert">
              {pageProblem}
            </p>
          )}
          {view !== "analyze" && (
            <motion.div key={view} {...enter}>
              {/* Learn pages carry the current analysis, when there is one, with a way back to it. */}
              {shown && (view === "how-it-works" || view === "failure-lab") && (
                <AnalysisRibbon
                  result={shown}
                  variant={view === "how-it-works" ? "how" : "lab"}
                  onReturn={() => {
                    setView("analyze");
                  }}
                />
              )}
              {view === "results" && <EvaluationResults headingRef={viewHeading} />}
              {view === "how-it-works" && <HowItWorks headingRef={viewHeading} />}
              {view === "failure-lab" && <FailureLab headingRef={viewHeading} />}
            </motion.div>
          )}
          {view === "analyze" && replay && (
            <ReplayBanner
              savedAt={replay.created_at}
              hasCurrent={live.kind !== "idle"}
              canAskAgain={canAnalyze && live.kind !== "analyzing" && replay.question !== null}
              onBack={() => {
                setReplay(null);
              }}
              onAskAgain={() => {
                const text = replay.question ?? "";
                setQuestion(text);
                void run(text, false);
              }}
            />
          )}
          {view !== "analyze" ? null : shown && about ? (
            <ResultView
              key={`${shown.created_at}-${shown.record_id ?? "live"}`}
              tagline={tagline}
              result={shown}
              about={about}
              notice={dev?.notice}
              replay={replay !== null}
              onAskAnother={askAnother}
            />
          ) : (
            <motion.section key={`ask-${String(resetKey)}`} className={styles.ask} data-live={live.kind} aria-labelledby={live.kind === "analyzing" ? undefined : "ask-heading"} {...enter}>
              {/* The poster headline spans the page; its second line carries an outline echo drawn
                  by CSS from data-echo, with empty alternative text so it is never read twice. */}
              {live.kind !== "analyzing" && (
                <h2 id="ask-heading" className={styles.headline}>
                  <span className={styles.first}>{COPY.ask.headline}</span>{" "}
                  <span className={styles.accent} data-echo={COPY.ask.headlineAccent}>
                    {COPY.ask.headlineAccent}
                  </span>
                </h2>
              )}
              <div className={styles.askMain}>
                {live.kind === "analyzing" ? (
                  <Analyzing startedAt={live.startedAt} />
                ) : (
                  <div className={styles.intro}>
                    <p className={styles.tagline}>{tagline}</p>
                    <p className={styles.support}>{COPY.ask.support}</p>
                  </div>
                )}
                {form}
                {notice && (
                  <p key={notice.id} className={styles.problem} role="alert">
                    {notice.text}
                  </p>
                )}
                {live.kind !== "analyzing" && <Help about={about} />}
              </div>
              <figure className={styles.illustration}>
                <div className={`plate ${styles.plate ?? ""}`}>
                  <UncertaintyLens mode={live.kind === "analyzing" ? "analyzing" : "idle"} />
                </div>
                <figcaption className={styles.caption}>
                  {COPY.lens.caption}
                  <span className={styles.captionNote}>{COPY.lens.note}</span>
                </figcaption>
              </figure>
            </motion.section>
          )}
        </main>
      </div>
      <Footer key={resetKey} limitations={limitations} version={about?.app_version ?? null} />
      {historyOpen && (
        <HistoryDrawer
          state={history}
          retentionLimit={about?.history_retention_limit ?? null}
          replayingId={replay?.record_id ?? null}
          onClose={closeHistory}
          onOpenRecord={(id) => void openRecord(id)}
          onDelete={deleteRecord}
          onDeleteAll={deleteAll}
        />
      )}
      <p className="sr-only" role="status" aria-live="polite">
        {announcement}
      </p>
      {/* Readiness is spoken, not displayed (D58): loading, ready and busy are announced here;
          failures have their own visible alerts. */}
      <p className="sr-only" role="status" aria-live="polite" data-testid="readiness" data-readiness={readiness.kind}>
        {readinessAnnouncement(readiness)}
      </p>
    </MotionConfig>
  );
}
