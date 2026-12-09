// The masthead: identity and the permanent honesty line, local-only status, model readiness,
// the History entry and the theme control. The section navigation sits below it (Nav.tsx).
import type { Ref } from "react";
import type { ReadyComponents } from "../api/types.ts";
import { COPY } from "../copy.ts";
import type { ThemeSetting } from "../lib/theme.ts";
import styles from "./Header.module.css";
import { ThemeControl } from "./ThemeControl.tsx";

export type Readiness =
  | { kind: "checking" }
  | { kind: "ready"; busy: boolean; components: ReadyComponents }
  | { kind: "loading"; message: string; components: ReadyComponents }
  | { kind: "unavailable"; message: string; components: ReadyComponents }
  | { kind: "unreachable" }
  | { kind: "schema"; detail: string };

export function readinessText(readiness: Readiness): string {
  switch (readiness.kind) {
    case "checking":
      return COPY.readiness.checking;
    case "ready":
      return readiness.busy ? COPY.readiness.busy : COPY.readiness.ready;
    case "loading":
      return COPY.readiness.loading;
    case "unavailable":
    case "schema":
      return COPY.readiness.unavailable;
    case "unreachable":
      return COPY.readiness.unreachable;
  }
}

export function Header({
  historyButtonRef,
  ...props
}: {
  tagline: string;
  readiness: Readiness;
  theme: ThemeSetting;
  onTheme: (setting: ThemeSetting) => void;
  historyCount: number | null;
  historyOpen: boolean;
  onHistory: () => void;
  historyButtonRef: Ref<HTMLButtonElement>;
}) {
  const { readiness } = props;
  return (
    <header className={styles.header}>
      <div className={styles.identity}>
        <p className={styles.wordmark}>{COPY.product}</p>
        <p className={styles.tagline}>{props.tagline}</p>
      </div>
      <div className={styles.status}>
        <p className={styles.readiness} data-readiness={readiness.kind} data-busy={(readiness.kind === "ready" && readiness.busy) || undefined}>
          <span className={styles.dot} aria-hidden="true" />
          <span className={styles.statusLabel}>{COPY.readiness.label}</span>{" "}
          <span className={styles.readinessValue}>{readinessText(readiness)}</span>
        </p>
      </div>
      <div className={styles.tools}>
        <button
          ref={historyButtonRef}
          type="button"
          className={`btn ${styles.historyButton ?? ""}`}
          aria-haspopup="dialog"
          aria-expanded={props.historyOpen}
          onClick={props.onHistory}
        >
          <span>{COPY.history.button}</span>
          {props.historyCount !== null && props.historyCount > 0 && (
            <span className={`${styles.count ?? ""} tabular`}>
              <span aria-hidden="true">{props.historyCount}</span>
              <span className="sr-only">, {COPY.history.count(props.historyCount)}</span>
            </span>
          )}
        </button>
        <ThemeControl value={props.theme} onChange={props.onTheme} />
      </div>
    </header>
  );
}
